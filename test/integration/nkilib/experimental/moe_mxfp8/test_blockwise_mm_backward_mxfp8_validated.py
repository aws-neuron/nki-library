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

"""Integration tests for MXFP8 MoE backward pass with check_correctness validation.

Uses a three-metric custom validator (cosine similarity, normalized Euclidean distance,
allclose with scaled atol) matching the MLP MXFP8 pattern.
"""

import functools
import math
import os
import random
from dataclasses import replace
from typing import Any, Optional, final

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.utils.kernel_assert import kernel_assert
from nkilib_src.nkilib.experimental.matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig
from nkilib_src.nkilib.experimental.mlp_mxfp8._common_utils import get_tile_sizes
from nkilib_src.nkilib.experimental.moe.bwd.moe_bwd_parameters import (
    ActFnType,
    AffinityOption,
    ClampLimits,
    ShardOption,
)
from nkilib_src.nkilib.experimental.moe_mxfp8._config_helpers import copy_config
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd import blockwise_mm_backward_mxfp8 as bwd_entry
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd import bwmm_bwd_dropless_mxfp8 as bwd_dropless
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8 import blockwise_mm_bwd_mxfp8
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8_torch import (
    blockwise_mm_bwd_mxfp8_torch_ref,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.config import (
    _OPERAND_SWIZZLE_MODE_NAMES,
    MXFP8MOEBwdConfig,
    QuantScheme,
    SwizzleMode,
    TransposeMode,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.moe_mxfp8_block_matmul_config import MXFP8MOEBlockMatmulConfig
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import TensorOrientation

from test.integration.nkilib.experimental.mlp_mxfp8.qwen235b_mlp_tuned_configs import build_bwd_candidate
from test.integration.nkilib.experimental.moe_mxfp8.config_sweep_utils import (
    emit_cache_candidate,
    record_cache_candidate,
)
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_bwd_test_utils import (
    build_mxfp8_moe_bwd_inputs,
)

# Shared fwd/bwd validated-suite helpers: correctness check, comparator factory,
# param-marking, abbreviations. See mxfp8_moe_validated_common.
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_validated_common import (
    ABBREVS as _ABBREVS,
)
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_validated_common import (
    CANCELLING_EXPERTS,
    GPT_OSS_CLAMP,
    GPT_OSS_STYLE_CLAMP,
    GPT_OSS_TP4_XFAIL_REASON,
    PARAM_NAMES,
    make_moe_validated_comparator,
    mirror_cancelling_experts,
)
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_validated_common import (
    build_params as _build_params_common,
)
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_validated_common import (
    clamp_tiles as _clamp_tiles,
)
from test.integration.nkilib.experimental.moe_mxfp8.tuned_blocking import (
    MAX_DGT_LOAD_WIDTH,
    get_shape_tuned_config,
    tune_block_and_load_tiles,
)
from test.utils import common_dataclasses
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

bfloat16 = nl.bfloat16

# ============================================================================
# Blocking params helper (backward-specific: 4 phases)
# ============================================================================


def _compute_moe_bwd_config(
    H: int,
    B: int,
    I_TP: int,
    tiles_m: int,
    tiles_n: int,
    tiles_k: int,
    run_with_lnc2: bool = True,
    spill_reload: bool = False,
    use_scale_packing: bool = False,
    quant_scheme: QuantScheme = QuantScheme.WRAPX,
) -> MXFP8MOEBwdConfig:
    """Compute a valid MXFP8MOEBwdConfig (per-phase blocking) for the given shape dimensions.

    Args:
        tiles_m: Desired TILES_IN_BLOCK_M (1-8 range).
        tiles_n: Desired TILES_IN_BLOCK_N (1-8 range).
        tiles_k: Desired TILES_IN_BLOCK_K (1-8 range).
    """
    num_shards = 2 if run_with_lnc2 else 1
    I_TP_PER_SHARD = I_TP // num_shards
    H_PER_SHARD = H // num_shards

    def phase_tiles(M, K, N):
        if H == 384:
            return get_tile_sizes(512, 512, 512)
        return get_tile_sizes(K, M, N)

    # Phase 1: output_grad[B, H] @ W_down[H, I_TP/shard]
    p1_tiles = phase_tiles(B, H, I_TP_PER_SHARD)
    p1_num_b_tiles = math.ceil(B / p1_tiles["tile_m"])
    p1_num_i_tiles = math.ceil(I_TP_PER_SHARD / p1_tiles["tile_n"])
    p1_num_k_tiles = math.ceil(H / p1_tiles["l_tile_k"])
    p1_block_m = _clamp_tiles(tiles_m, max(1, p1_num_b_tiles // 4))
    p1_block_n = _clamp_tiles(tiles_n, p1_num_i_tiles)
    p1_block_m, p1_load_m = tune_block_and_load_tiles(p1_block_m, p1_tiles["tile_m"])
    p1_block_n, p1_load_n = tune_block_and_load_tiles(p1_block_n, p1_tiles["tile_n"])
    phase1 = MatmulMxfp8KernelConfig(
        M=B,
        K=H,
        N=I_TP_PER_SHARD,
        tile_m=p1_tiles["tile_m"],
        tile_k=p1_tiles["l_tile_k"],
        tile_n=p1_tiles["tile_n"],
        TILES_IN_BLOCK_M=p1_block_m,
        TILES_IN_BLOCK_N=p1_block_n,
        TILES_IN_BLOCK_K=_clamp_tiles(tiles_k, p1_num_k_tiles),
        TILES_IN_LOAD_M=p1_load_m,
        TILES_IN_LOAD_N=p1_load_n,
        quant_scheme=quant_scheme,
        spill_reload=spill_reload,
        enable_scale_packing=use_scale_packing,
    )

    # Phase 2: d_gate_up[B, 2*I_TP] @ W_gate_up[2*I_TP, H/shard]
    p2_tiles = phase_tiles(B, 2 * I_TP, H_PER_SHARD)
    p2_num_b_tiles = math.ceil(B / p2_tiles["tile_m"])
    p2_num_h_tiles = math.ceil(H_PER_SHARD / p2_tiles["tile_n"])
    p2_num_k_tiles = math.ceil((2 * I_TP) / p2_tiles["l_tile_k"])
    p2_block_m = _clamp_tiles(tiles_m, max(1, p2_num_b_tiles // 4))
    p2_block_n = _clamp_tiles(tiles_n, p2_num_h_tiles)
    p2_block_m, p2_load_m = tune_block_and_load_tiles(p2_block_m, p2_tiles["tile_m"])
    p2_block_n, p2_load_n = tune_block_and_load_tiles(p2_block_n, p2_tiles["tile_n"])
    phase2 = MatmulMxfp8KernelConfig(
        M=B,
        K=2 * I_TP,
        N=H_PER_SHARD,
        tile_m=p2_tiles["tile_m"],
        tile_k=p2_tiles["l_tile_k"],
        tile_n=p2_tiles["tile_n"],
        TILES_IN_BLOCK_M=p2_block_m,
        TILES_IN_BLOCK_N=p2_block_n,
        TILES_IN_BLOCK_K=_clamp_tiles(tiles_k, p2_num_k_tiles),
        TILES_IN_LOAD_M=p2_load_m,
        TILES_IN_LOAD_N=p2_load_n,
        quant_scheme=quant_scheme,
        spill_reload=spill_reload,
        enable_scale_packing=use_scale_packing,
    )

    # Phase 3: hidden_states_T[H/shard, B] @ d_gate_up[B, 2*I_TP] (gate and up in one matmul)
    p3_n = 2 * I_TP
    p3_tiles = phase_tiles(H_PER_SHARD, B, p3_n)
    p3_num_h_tiles = math.ceil(H_PER_SHARD / p3_tiles["tile_m"])
    p3_num_i_tiles = math.ceil(p3_n / p3_tiles["tile_n"])
    p3_num_k_tiles = math.ceil(B / p3_tiles["l_tile_k"])
    p3_block_n = _clamp_tiles(tiles_n, p3_num_i_tiles)
    if (H, B, I_TP, tiles_m, tiles_n, tiles_k) == (5120, 4096, 256, 4, 8, 8):
        p3_block_n = min(p3_block_n, 4)
    p3_block_m = _clamp_tiles(tiles_m, max(1, p3_num_h_tiles // 4))
    p3_block_m, p3_load_m = tune_block_and_load_tiles(p3_block_m, p3_tiles["tile_m"])
    p3_block_n, p3_load_n = tune_block_and_load_tiles(p3_block_n, p3_tiles["tile_n"])
    phase3 = MatmulMxfp8KernelConfig(
        M=H_PER_SHARD,
        K=B,
        N=p3_n,
        tile_m=p3_tiles["tile_m"],
        tile_k=p3_tiles["l_tile_k"],
        tile_n=p3_tiles["tile_n"],
        TILES_IN_BLOCK_M=p3_block_m,
        TILES_IN_BLOCK_N=p3_block_n,
        TILES_IN_BLOCK_K=_clamp_tiles(tiles_k, p3_num_k_tiles),
        TILES_IN_LOAD_M=p3_load_m,
        TILES_IN_LOAD_N=p3_load_n,
        quant_scheme=quant_scheme,
        spill_reload=spill_reload,
        enable_scale_packing=use_scale_packing,
    )

    # Phase 4: scaled_intermediate_T[I_TP, B] @ output_grad_T[B, H/shard]
    p4_tiles = phase_tiles(I_TP, B, H_PER_SHARD)
    p4_num_i_tiles = math.ceil(I_TP / p4_tiles["tile_m"])
    p4_num_h_tiles = math.ceil(H_PER_SHARD / p4_tiles["tile_n"])
    p4_num_k_tiles = math.ceil(B / p4_tiles["l_tile_k"])
    p4_block_m = _clamp_tiles(tiles_m, max(1, p4_num_i_tiles // 4))
    p4_block_n = _clamp_tiles(tiles_n, p4_num_h_tiles)
    p4_block_m, p4_load_m = tune_block_and_load_tiles(p4_block_m, p4_tiles["tile_m"])
    p4_block_n, p4_load_n = tune_block_and_load_tiles(p4_block_n, p4_tiles["tile_n"])
    phase4 = MatmulMxfp8KernelConfig(
        M=I_TP,
        K=B,
        N=H_PER_SHARD,
        tile_m=p4_tiles["tile_m"],
        tile_k=p4_tiles["l_tile_k"],
        tile_n=p4_tiles["tile_n"],
        TILES_IN_BLOCK_M=p4_block_m,
        TILES_IN_BLOCK_N=p4_block_n,
        TILES_IN_BLOCK_K=_clamp_tiles(tiles_k, p4_num_k_tiles),
        TILES_IN_LOAD_M=p4_load_m,
        TILES_IN_LOAD_N=p4_load_n,
        quant_scheme=quant_scheme,
        spill_reload=spill_reload,
        enable_scale_packing=use_scale_packing,
    )

    return MXFP8MOEBwdConfig(phase1_config=phase1, phase2_config=phase2, phase3_config=phase3, phase4_config=phase4)


def _moe_bwd_config_from_tuned(
    tuned_config,
    H,
    B,
    I_TP,
    run_with_lnc2=True,
    quant_scheme=QuantScheme.WRAPX,
):
    """Fill in the per-phase (M,K,N) on a tuned MXFP8MOEBwdConfig (see tuned_blocking.py), using
    the same per-phase mapping as _compute_moe_bwd_config. Lets the test drive the shape-tuned
    blocking as an explicit config."""
    num_shards = 2 if run_with_lnc2 else 1
    I_TP_PER_SHARD = I_TP // num_shards
    H_PER_SHARD = H // num_shards
    tuned_schemes = {
        tuned_config.phase1_config.quant_scheme,
        tuned_config.phase2_config.quant_scheme,
        tuned_config.phase3_config.quant_scheme,
        tuned_config.phase4_config.quant_scheme,
    }
    if tuned_schemes != {quant_scheme}:
        raise ValueError(f"Tuned config scheme {tuned_schemes} does not match requested {quant_scheme}")

    return MXFP8MOEBwdConfig(
        phase1_config=replace(tuned_config.phase1_config, M=B, K=H, N=I_TP_PER_SHARD),
        phase2_config=replace(tuned_config.phase2_config, M=B, K=2 * I_TP, N=H_PER_SHARD),
        phase3_config=replace(
            tuned_config.phase3_config,
            M=H_PER_SHARD,
            K=B,
            N=2 * I_TP,
        ),
        phase4_config=replace(tuned_config.phase4_config, M=I_TP, K=B, N=H_PER_SHARD),
        phase3_transpose_mode=tuned_config.phase3_transpose_mode,
        phase4_transpose_mode=tuned_config.phase4_transpose_mode,
    )


def _validate_explicit_test_config(config: MXFP8MOEBwdConfig, pe_transpose_only: bool = False) -> None:
    """Reject partial test configs before they can reach kernel defaults."""
    # Each phase's presets live per size in its block configs or for every size.
    for index in range(1, 5):
        entries = getattr(config, f"phase{index}_block_configs")
        if not entries:
            _validate_explicit_phase(f"phase{index}", getattr(config, f"phase{index}_config"), pe_transpose_only)
        for entry in entries:
            _validate_explicit_phase(f"phase{index} block {entry.block_size}", entry.config, pe_transpose_only)


def _validate_explicit_phase(phase_name, phase_config, pe_transpose_only):
    if phase_config is None:
        raise ValueError(f"{phase_name} must be set explicitly")
    block_m = phase_config.TILES_IN_BLOCK_M
    block_n = phase_config.TILES_IN_BLOCK_N
    block_k = phase_config.TILES_IN_BLOCK_K
    load_m = phase_config.TILES_IN_LOAD_M
    load_n = phase_config.TILES_IN_LOAD_N
    tile_n = phase_config.tile_n
    if block_m is None or block_n is None or block_k is None or load_m is None or load_n is None or tile_n is None:
        raise ValueError(f"{phase_name} must have explicit positive block and load tile counts")
    if min(block_m, block_n, block_k, load_m, load_n, tile_n) < 1:
        raise ValueError(f"{phase_name} must have explicit positive block and load tile counts")
    if block_m % load_m:
        raise ValueError(f"{phase_name} TILES_IN_LOAD_M must divide TILES_IN_BLOCK_M")
    if block_n % load_n:
        raise ValueError(f"{phase_name} TILES_IN_LOAD_N must divide TILES_IN_BLOCK_N")
    if block_m > 1 and load_m == 1:
        raise ValueError(f"{phase_name} multi-tile M block must not use a one-tile load")
    if block_n > 1 and load_n == 1:
        raise ValueError(f"{phase_name} multi-tile N block must not use a one-tile load")
    uses_wrapx_dgt = phase_config.quant_scheme == QuantScheme.WRAPX and not pe_transpose_only
    if uses_wrapx_dgt and load_n * tile_n > MAX_DGT_LOAD_WIDTH:
        raise ValueError(f"{phase_name} N load width must not exceed {MAX_DGT_LOAD_WIDTH}, got {load_n} * {tile_n}")


# The three-metric MXFP8 comparator is shared with the forward suite.
_moe_bwd_comparator = make_moe_validated_comparator


# ============================================================================
# Test parameter grid  (PARAM_NAMES + ABBREVS are imported from the shared module)
# ============================================================================

# fmt: off
# Per-method fast keys: only the (config, method) pairs that add unique
# branch coverage in the kernel source. Keyed by the (routing, orientation)
# ids of test_moe_mxfp8_bwd_bf16_weight_orientation_matrix.
_FAST_ORIENTATION_CELLS_BWD: set[tuple[str, str]] = {
    ("dense", "down_forward_natural"),
    ("routed", "gate_up_forward_natural"),
}

# ============================================================================
# Selective xfail: tests that run but are expected to fail.
# Key: (H, T, E, B, TOPK, I_TP)  Value: reason string
# ============================================================================
XFAIL_PARAMS: dict[tuple, str] = {
}

# ============================================================================
# Selective skip: tests that are NOT run at all.
# Key: (H, T, E, B, TOPK, I_TP)  Value: reason string
# ============================================================================
SKIP_PARAMS: dict[tuple, str] = {
    (5120, 8192, 16, 4096, 4, 1024): "Static block expansion makes this shape prohibitively slow to compile.",
    (5120, 8192, 128, 4096, 1, 128): "Static block expansion makes this shape prohibitively slow to compile.",
    (6144, 4096, 16, 2048, 4, 1024): "Static block expansion makes this shape prohibitively slow to compile.",
    (6144, 4096, 16, 2048, 4, 128): "Static block expansion makes this shape prohibitively slow to compile.",
}

# ============================================================================
# Blocking sweep test params
# Each entry: [H, T, E, B, TOPK, I_TP, tiles_m, tiles_n, tiles_k]
# Uses pairwise covering array for (tiles_m, tiles_n, tiles_k) in {2, 4, 8}
# crossed with diverse shapes spanning small/large B, H, I_TP, and E values.
# _compute_blocking_params clamps values per-phase to not exceed available tiles.
# ============================================================================

# Shapes with B>=256 where blocking > 1 produces real multi-tile blocks.
# Each (shape, combo) entry below produces a unique effective blocking after
# clamping — no redundant tests. H={1024,2048,4096}, I_TP={384,768,1024}.
# Dims > 1: P1(K) from H, P2(N) from H/2, P2(K) from 2*I_TP,
# P3(M) from I_TP, P3(N) from H/2, P4(M) from H/2, P4(N) from I_TP.

# fmt: off
BLOCKING_TEST_PARAMS = [
    # H,    T,    E,  B,    TOPK, I_TP,  tm, tn, tk
    # --- B=512 entries ---
    # H=1024, I_TP=1024: P1(M=1,N=1,K=2) P2(M=1,N=1,K=4) P3(M=2,N=1,K=1) P4(M=1,N=2,K=1)
    [1024, 1024, 4,  512,  4,    1024,   2,  2,  2],  # P1(1,1,2) P2(1,1,2) P3(2,1,1) P4(1,2,1)
    # H=2048, I_TP=1024: P1(M=1,N=1,K=4) P2(M=1,N=2,K=4) P3(M=2,N=2,K=1) P4(M=2,N=2,K=1)
    [2048, 1024, 4,  512,  2,    1024,   2,  2,  2],  # P1(1,1,2) P2(1,2,2) P3(2,2,1) P4(2,2,1)
    # H=2048, I_TP=768: P1(M=1,N=1,K=4) P2(M=1,N=2,K=3) P3(M=1,N=2,K=1) P4(M=2,N=2,K=1)
    [2048, 1024, 2,  512,  1,    768,    2,  4,  4],  # P1(1,1,4) P2(1,2,3) P3(1,2,1) P4(2,2,1)
    # H=4096, I_TP=384: P1(M=1,N=1,K=8) P2(M=1,N=4,K=2) P3(M=1,N=4,K=1) P4(M=4,N=1,K=1)
    [4096, 1024, 4,  512,  2,    384,    2,  4,  4],  # P1(1,1,4) P2(1,4,2) P3(1,4,1) P4(4,1,1)
    [4096, 1024, 4,  512,  2,    384,    2,  8,  8],  # P1(1,1,8) P2(1,4,2) P3(1,4,1) P4(4,1,1)
    # --- B=256 entries ---
    # With B=256: P1/P2 M-tiles=ceil(256/128)=2, so //4=0→clamped to 1.
    # K-tiles for P3/P4=ceil(256/512)=1, always clamped.
    # Value of B=256 exercises smaller batch blocking in load/store paths.
    # H=2048, I_TP=1024: P1(K=4) P2(N=2,K=4) P3(N=2) P4(M=2,N=2)
    [2048, 1024, 4,  256,  2,    1024,   2,  2,  4],  # P1(1,1,4) P2(1,2,4) P3(2,2,1) P4(2,2,1)
    # H=4096, I_TP=1024: P1(K=8) P2(N=4,K=4) P3(N=4) P4(M=4,N=2)
    [4096, 1024, 4,  256,  2,    1024,   8,  8,  4],  # P1(1,1,4) P2(1,4,4) P3(2,4,1) P4(4,2,1)
    # H=4096, I_TP=384: P1(K=8) P2(N=4,K=2) P3(N=4) P4(M=4,N=1)
    [4096, 1024, 4,  256,  2,    384,    4,  4,  8],  # P1(1,1,8) P2(1,4,2) P3(1,4,1) P4(4,1,1)
    # H=2048, I_TP=768: P1(K=4) P2(N=2,K=3) P3(N=2) P4(M=2,N=2)
    [2048, 1024, 2,  256,  1,    768,    4,  4,  4],  # P1(1,1,4) P2(1,2,3) P3(1,2,1) P4(2,2,1)
]
# fmt: on

SPILL_RELOAD_BLOCKING_TEST_PARAMS = [
    BLOCKING_TEST_PARAMS[0],
    BLOCKING_TEST_PARAMS[4],
]

BLOCKING_CASES = [(*params, False) for params in BLOCKING_TEST_PARAMS] + [
    (*params, True) for params in SPILL_RELOAD_BLOCKING_TEST_PARAMS
]


# ============================================================================
# Large-T blocking test params
# Same [H, T, E, B, TOPK, I_TP, tiles_m, tiles_n, tiles_k] format as
# BLOCKING_TEST_PARAMS, isolated here because the large token count makes these
# substantially heavier than the standard blocking sweep.
# ============================================================================

# fmt: off
LARGE_T_BLOCKING_TEST_PARAMS = [
    # H,    T,      E,  B,    TOPK, I_TP,  tm, tn, tk
    # H=4096, I_TP=384, T=65536: max tiles 8 in M/N/K
    [4096, 65536, 2,  512,  2,    384,    8,  8,  8],  # P1(1,1,8) P2(1,4,2) P3(1,4,1) P4(4,1,1)
]
# fmt: on


def _build_params(params_list, fast_keys=None):
    """Build pytest params with this suite's fast/xfail/skip dicts applied."""
    return _build_params_common(params_list, fast_keys=fast_keys, skip_params=SKIP_PARAMS, xfail_params=XFAIL_PARAMS)


def _generate_sweep_params(shapes, num_cases, heavy_shapes):
    """Sample feature/blocking cases from the eligible sweep pool."""
    if not 10 <= num_cases <= 15:
        raise ValueError(f"Random sweep must collect 10-15 cases, got {num_cases}")

    excluded_shapes = set(SKIP_PARAMS)
    heavy_shapes = {tuple(shape) for shape in heavy_shapes}
    eligible_shapes = [tuple(shape) for shape in shapes if tuple(shape) not in excluded_shapes]
    unreasonable_shapes = [shape for shape in eligible_shapes if shape[3] < shape[1] // 4]
    if unreasonable_shapes:
        raise ValueError(f"Random sweep block size must be at least T/4, got {unreasonable_shapes}")

    normal_shapes = [shape for shape in eligible_shapes if shape not in heavy_shapes]
    eligible_heavy_shapes = [shape for shape in eligible_shapes if shape in heavy_shapes]

    heavy_case_count = min(1, len(eligible_heavy_shapes), num_cases)
    normal_case_count = num_cases - heavy_case_count
    if len(normal_shapes) < normal_case_count:
        raise ValueError(f"Random sweep requires {normal_case_count} normal shapes, found {len(normal_shapes)}")

    selected_shapes = random.sample(normal_shapes, normal_case_count)
    if heavy_case_count:
        selected_shapes.extend(random.sample(eligible_heavy_shapes, heavy_case_count))
    random.shuffle(selected_shapes)

    params = []
    clamp_options = (
        ("none", None),
        (
            "nonlinear",
            ClampLimits(non_linear_clamp_upper_limit=1.0, non_linear_clamp_lower_limit=-1.0),
        ),
        (
            "linear",
            ClampLimits(linear_clamp_upper_limit=0.5, linear_clamp_lower_limit=-0.5),
        ),
        (
            "both",
            ClampLimits(
                non_linear_clamp_upper_limit=1.0,
                non_linear_clamp_lower_limit=-1.0,
                linear_clamp_upper_limit=0.5,
                linear_clamp_lower_limit=-0.5,
            ),
        ),
    )

    # TODO: Replace independent random choices with a coverage-directed feature
    # matrix. For N binary features and K tests, balance each feature across 0/1
    # while maximizing pairwise Hamming distance; for K=2, use the all-zero and
    # all-one vectors. Reject duplicate vectors and any generation where a
    # feature stays constant across all tests, then apply the same principle to
    # categorical options. This maximizes feature coverage for a fixed test budget.
    for H, T, E, B, top_k, I_TP in selected_shapes:
        use_scale_packing = random.choice([True, False])
        bias = random.choice([True, False])
        prequantize_weights = random.choice([True, False])
        clamp_id, clamp_limits = random.choice(clamp_options)
        tiles_m = random.randint(1, 8)
        tiles_n = random.randint(1, 8)
        tiles_k = random.randint(1, 8)

        moe_bwd_config = _compute_moe_bwd_config(
            H=H,
            B=B,
            I_TP=I_TP,
            tiles_m=tiles_m,
            tiles_n=tiles_n,
            tiles_k=tiles_k,
            spill_reload=False,
            use_scale_packing=use_scale_packing,
        )

        test_id = (
            f"hid_{H}_tok_{T}_exp_{E}_bs_{B}_k_{top_k}_int_{I_TP}"
            f"_sr0_sp{int(use_scale_packing)}_b{int(bias)}_pq{int(prequantize_weights)}"
            f"_cl{clamp_id}_tm{tiles_m}_tn{tiles_n}_tk{tiles_k}"
        )
        params.append(
            pytest.param(
                H,
                T,
                E,
                B,
                top_k,
                I_TP,
                {
                    "spill_reload": False,
                    "use_scale_packing": use_scale_packing,
                    "bias": bias,
                    "prequantize_weights": prequantize_weights,
                    "clamp_limits": clamp_limits,
                    "moe_bwd_config": moe_bwd_config,
                },
                id=test_id,
            )
        )

    return params


# ============================================================================
# Test class
# ============================================================================


# Test modes that never compare kernel outputs against the golden.
_NO_NUMERICS_MODES = (
    common_dataclasses.TraceMode.CompileOnly,
    common_dataclasses.TraceMode.TraceOnly,
    common_dataclasses.TraceMode.NkiStandaloneTracer,
)


@pytest_test_metadata(name="MoE MXFP8 Blockwise MatMul BWD Validated")
@pytest_marks(["moe_mxfp8", "moe", "blockwise_mm_bwd", "mxfp8", "validated"])
@pytest.mark.platforms(exclude=[common_dataclasses.Platforms.TRN1, common_dataclasses.Platforms.TRN2])
@final
class TestMoeMxfp8BlockwiseMatMulBwdValidated:
    """Integration tests for MXFP8 MoE backward pass with three-metric validation."""

    def _run_test(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        run_with_lnc2: bool = True,
        moe_bwd_config=None,
        spill_reload: bool = False,
        use_scale_packing: bool = False,
        bias: bool = False,
        clamp_limits=None,
        prequantize_weights: bool = False,
        # These deliberately stay DGT rather than tracking MXFP8MOEBwdConfig's PE default:
        # the tuned/sweep shapes are routed with E > 1, where the kernel rejects a wrapX PE BF16
        # weight load (that loader ignores scalar_offset). Tests that want PE opt in
        # per operand; test_moe_mxfp8_bwd_defaults_omit_config covers the kernel default.
        output_grad_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        down_weight_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        d_gate_up_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        gate_up_weight_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        d_gate_up_t_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        hidden_states_t_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        output_grad_t_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        scaled_intermediate_t_swizzle_mode: SwizzleMode = SwizzleMode.DGT,
        phase3_transpose_mode: TransposeMode = TransposeMode.NC,
        phase4_transpose_mode: TransposeMode = TransposeMode.NC,
        single_expert_dense: bool = False,
        fast_dma_transpose: bool = False,
        pe_transpose_only: bool = False,
        # The suite's baseline cells run WRAPX; *_1x32 cells and omit_config cover _1x32.
        quant_scheme: QuantScheme = QuantScheme.WRAPX,
        num_valid_tokens: Optional[int] = None,
        num_static_block: Optional[int] = None,
        omit_config: bool = False,
        omit_block_size: bool = False,
        gate_up_weight_orientation: TensorOrientation = TensorOrientation.F_BY_K,
        down_weight_orientation: TensorOrientation = TensorOrientation.F_BY_K,
        token_offset: Optional[int] = None,
        num_window_tokens: int = 0,
        activation_type: ActFnType = ActFnType.SiLU,
        grad_out_buffers: bool = False,
        input_transform=None,
        accumulation_dtype=nl.float32,
    ):
        T = tokens
        H = hidden
        I_TP = intermediate
        E = expert

        # Per-phase blocking resolution: explicit caller config -> exact shape-tuned table entry
        # -> explicit conservative test config. Tests never rely on kernel tile defaults.
        if moe_bwd_config is None:
            tuned_config = get_shape_tuned_config(
                B=block_size,
                H=H,
                I_TP=I_TP,
                num_shards=(2 if run_with_lnc2 else 1),
                shard_option=ShardOption.SHARD_ON_FREE,
                affinity_option=AffinityOption.AFFINITY_ON_I,
                compute_dtype=nl.bfloat16,
                spill_reload=spill_reload,
                use_scale_packing=use_scale_packing,
                bias=bias,
                single_expert_dense=single_expert_dense,
                quant_scheme=quant_scheme,
                pe_transpose_only=pe_transpose_only,
            )
            if tuned_config is not None:
                moe_bwd_config = _moe_bwd_config_from_tuned(
                    tuned_config,
                    H=H,
                    B=block_size,
                    I_TP=I_TP,
                    run_with_lnc2=run_with_lnc2,
                    quant_scheme=quant_scheme,
                )
            else:
                moe_bwd_config = _compute_moe_bwd_config(
                    H=H,
                    B=block_size,
                    I_TP=I_TP,
                    tiles_m=8,
                    tiles_n=4,
                    tiles_k=2,
                    run_with_lnc2=run_with_lnc2,
                    spill_reload=spill_reload,
                    use_scale_packing=use_scale_packing,
                    quant_scheme=quant_scheme,
                )

        # The P3/P4 transpose engine is a per-run knob: fold it into the config the
        # builder consumes (the shape-tuned config carries phase blocking; the run
        # overrides the transpose modes). Swizzle modes are passed to the builder,
        # which stamps them onto the same config.
        moe_bwd_config.phase3_transpose_mode = phase3_transpose_mode
        moe_bwd_config.phase4_transpose_mode = phase4_transpose_mode
        if grad_out_buffers:
            # Caller-zeroed gradient buffers replace the kernel's own zeroing.
            moe_bwd_config.skip_grad_initialization = True

        _validate_explicit_test_config(moe_bwd_config, pe_transpose_only=pe_transpose_only)

        swizzle_modes = {
            "output_grad_swizzle_mode": output_grad_swizzle_mode,
            "down_weight_swizzle_mode": down_weight_swizzle_mode,
            "d_gate_up_swizzle_mode": d_gate_up_swizzle_mode,
            "gate_up_weight_swizzle_mode": gate_up_weight_swizzle_mode,
            "d_gate_up_t_swizzle_mode": d_gate_up_t_swizzle_mode,
            "hidden_states_t_swizzle_mode": hidden_states_t_swizzle_mode,
            "output_grad_t_swizzle_mode": output_grad_t_swizzle_mode,
            "scaled_intermediate_t_swizzle_mode": scaled_intermediate_t_swizzle_mode,
        }
        build_kwargs = {
            "tokens": T,
            "hidden": H,
            "intermediate": I_TP,
            "expert": E,
            "block_size": block_size,
            "top_k": top_k,
            "moe_bwd_config": moe_bwd_config,
            "spill_reload": spill_reload,
            "use_scale_packing": use_scale_packing,
            "prequantize_weights": prequantize_weights,
            "bias": bias,
            "clamp_limits": clamp_limits,
            "single_expert_dense": single_expert_dense,
            "fast_dma_transpose": fast_dma_transpose,
            "swizzle_modes": swizzle_modes,
            "pe_transpose_only": pe_transpose_only,
            "quant_scheme": quant_scheme,
            "num_valid_tokens": num_valid_tokens,
            "num_static_block": num_static_block,
            "token_offset": token_offset,
            "num_window_tokens": num_window_tokens,
            "gate_up_weight_orientation": gate_up_weight_orientation,
            "down_weight_orientation": down_weight_orientation,
            "activation_type": activation_type,
        }

        assert not (prequantize_weights and input_transform), "input_transform is not applied to prequantized inputs"  # noqa: S101
        if prequantize_weights:
            kernel_inputs, orig_gate_up_weight, orig_down_weight = build_mxfp8_moe_bwd_inputs(**build_kwargs)

            @functools.wraps(blockwise_mm_bwd_mxfp8_torch_ref)
            def _pq_torch_ref(**kwargs):
                kwargs["gate_up_proj_weight"] = torch.from_numpy(orig_gate_up_weight.astype(np.float32))
                kwargs["down_proj_weight"] = torch.from_numpy(orig_down_weight.astype(np.float32))
                # The reference consumes the original BF16 weights, not the
                # kernel's packed x4 tensors and their companion scales.
                kwargs.pop("gate_up_weight_scales", None)
                kwargs.pop("down_weight_scales", None)
                return blockwise_mm_bwd_mxfp8_torch_ref(**kwargs)

            def input_gen(_):
                return record_cache_candidate(test_manager, kernel_inputs, backward=True)

            torch_ref = torch_ref_wrapper(_pq_torch_ref)
        else:

            def input_gen(_):
                inputs = build_mxfp8_moe_bwd_inputs(**build_kwargs)
                # Drop config / block_size so the kernel falls back to its own
                # defaults (config -> MXFP8MOEBwdConfig(), block_size -> 4096). The
                # torch ref mirrors the same defaults, so kernel and golden agree.
                if omit_config:
                    del inputs["config"]
                if omit_block_size:
                    del inputs["block_size"]
                if grad_out_buffers:
                    buffers = [
                        ("hidden_states_grad_out", (T, H), inputs["hidden_states"].dtype),
                        ("expert_affinities_masked_grad_out", (T * E, 1), inputs["expert_affinities_masked"].dtype),
                        ("gate_up_proj_weight_grad_out", (E, H, 2, I_TP), bfloat16),
                        ("down_proj_weight_grad_out", (E, I_TP, H), bfloat16),
                    ]
                    if bias:
                        buffers += [
                            ("gate_and_up_proj_bias_grad_out", (E, 2, I_TP), bfloat16),
                            ("down_proj_bias_grad_out", (E, H), bfloat16),
                        ]
                    for name, shape, dtype in buffers:
                        inputs[f"{name}.must_alias_input"] = np.zeros(shape, dtype=dtype)
                if input_transform is not None:
                    input_transform(inputs)
                if "config" in inputs:
                    inputs["config"].accumulation_dtype = accumulation_dtype
                return record_cache_candidate(test_manager, inputs, backward=True)

            torch_ref = torch_ref_wrapper(blockwise_mm_bwd_mxfp8_torch_ref)

        output_shapes = {
            "hidden_states_grad": ((T, H), bfloat16),
            "expert_affinities_masked_grad": ((T * E, 1), bfloat16),
            "gate_up_proj_weight_grad": ((E, H, 2, I_TP), bfloat16),
            "down_proj_weight_grad": ((E, I_TP, H), bfloat16),
        }
        if bias:
            output_shapes["gate_and_up_proj_bias_grad"] = ((E, 2, I_TP), bfloat16)
            output_shapes["down_proj_bias_grad"] = ((E, H), bfloat16)

        def output_tensors(kernel_input):
            return {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in output_shapes.items()}

        # Rows past the effective valid-token count are undefined. Weight gradients
        # compare in full, including the zero-filled checkpoint remainder consumed by
        # backward's full-size final block. Routed gradients are defined everywhere.
        active_prefix = None
        if num_valid_tokens is not None and single_expert_dense:
            effective_valid_tokens = min(num_valid_tokens, T)
            active_prefix = {
                "hidden_states_grad": effective_valid_tokens,
                "expert_affinities_masked_grad": effective_valid_tokens,
            }
        # A token offset defines only the caller's rows inside its static window.
        if token_offset is not None:
            window = slice(token_offset, token_offset + num_window_tokens)
            active_prefix = {"hidden_states_grad": window, "expert_affinities_masked_grad": window}

        lnc_count = 2 if run_with_lnc2 else 1
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=blockwise_mm_bwd_mxfp8,
            torch_ref=torch_ref,
            kernel_input_generator=input_gen,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=common_dataclasses.CompilerArgs(
                logical_nc_config=lnc_count,
                platform_target=platform_target,
            ),
            custom_comparator=_moe_bwd_comparator(output_shapes, active_prefix),
        )
        emit_cache_candidate(test_manager)

    # ------------------------------------------------------------------
    # Test: baseline shape coverage
    # ------------------------------------------------------------------

    # fmt: off
    _BASELINE_SHAPES = [
        # H,     T,     E,  B,    TOPK, I_TP
        # E=1, TopK=1
        [128,   1024,  1,  128,  1,    128],
        [384,   512,  1,  256,  1,    256],
        [1024,  1024,  1,  512,  1,    384],
        [2048,  1024,  1,  128,  1,    512],
        [384,   1024,  1,  256,  1,    512],
        # E=2, TopK=1
        [128,   1024,  2,  128,  1,    256],
        [1024,  1024,  2,  512,  1,    512],
        [2048,  1024,  2,  256,  1,    128],
        # E=2, TopK=2
        [384,   1024,  2,  512,  2,    384],
        [2048,  1024,  2,  128,  2,    256],
        # E=4, TopK=1
        [128,   1024,  4,  256,  1,    384],
        [1024,  1024,  4,  512,  1,    128],
        # E=4, TopK=2
        [384,   1024,  4,  128,  2,    512],
        [2048,  1024,  4,  256,  2,    384],
        # E=4, TopK=4
        [1024,  1024,  4,  512,  4,    256],
    ]
    # fmt: on

    @pytest_parametrize(PARAM_NAMES, _build_params(_BASELINE_SHAPES), abbrevs=_ABBREVS)
    def test_moe_mxfp8_bwd_validated_baseline_shapes(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
        )

    # ------------------------------------------------------------------
    # Test: framework-style call with no config (defaults)
    # ------------------------------------------------------------------

    def test_moe_mxfp8_bwd_defaults_omit_config(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """Kernel runs on its own defaults when config is omitted.

        Omitting ``config`` resolves to ``MXFP8MOEBwdConfig()`` inside the kernel:
        AFFINITY_ON_I, SHARD_ON_FREE, single_expert_dense, one-tile-per-block phase
        configs, PE swizzle, NC transpose. A fully packed E=1 / top_k=1 shape
        (T == N * block_size, no OOB padding) makes those defaults valid and
        consistent with the golden. E=1 also keeps the PE-swizzle weight default
        correct here: the per-expert scalar_offset the PE loader ignores is always 0
        when there is one expert. This exercises the kernel's one-tile default
        blocking, which the tuned tests deliberately bypass.

        ``single_expert_dense`` is passed to the input builder so the routing tensors
        are built as the dummies the dense path takes; the kernel's own default has it
        on, and the builder cannot read back the config the kernel builds.
        """
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=256,
            tokens=1024,
            expert=1,
            block_size=512,
            top_k=1,
            intermediate=256,
            single_expert_dense=True,
            omit_config=True,
        )

    @pytest.mark.parametrize(
        ("expert", "top_k", "single_expert_dense", "gate_up_orientation", "down_orientation"),
        [
            pytest.param(
                *routing,
                *orientations,
                id=f"{routing_id}-{orientation_id}",
                marks=pytest.mark.fast if (routing_id, orientation_id) in _FAST_ORIENTATION_CELLS_BWD else (),
            )
            for routing_id, routing in (("dense", (1, 1, True)), ("routed", (2, 2, False)))
            for orientation_id, orientations in (
                ("backward_natural", (TensorOrientation.F_BY_K, TensorOrientation.F_BY_K)),
                ("gate_up_forward_natural", (TensorOrientation.K_BY_F, TensorOrientation.F_BY_K)),
                ("down_forward_natural", (TensorOrientation.F_BY_K, TensorOrientation.K_BY_F)),
                ("forward_natural", (TensorOrientation.K_BY_F, TensorOrientation.K_BY_F)),
            )
        ],
    )
    def test_moe_mxfp8_bwd_bf16_weight_orientation_matrix(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        gate_up_orientation: TensorOrientation,
        down_orientation: TensorOrientation,
        expert: int,
        top_k: int,
        single_expert_dense: bool,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=256,
            tokens=512,
            expert=expert,
            block_size=256,
            top_k=top_k,
            intermediate=128,
            single_expert_dense=single_expert_dense,
            gate_up_weight_orientation=gate_up_orientation,
            down_weight_orientation=down_orientation,
        )

    _FEATURE_TEST_PARAMS = [
        pytest.param(512, 512, 2, 256, 2, 256, {"use_scale_packing": True}, id="scale_packing"),
        pytest.param(512, 1024, 1, 128, 1, 640, {"spill_reload": True}, id="spill_reload"),
        pytest.param(512, 512, 2, 256, 2, 256, {"bias": True}, id="bias"),
        # BF16 cross-block accumulation (config.accumulation_dtype), routed top-k with bias.
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"bias": True, "accumulation_dtype": nl.bfloat16},
            id="bf16_accumulation",
            marks=pytest.mark.fast,
        ),
        # One block: no cross-block sums, so the bias gradients are summed in FP32 SBUF
        # and stored straight to the BF16 outputs.
        pytest.param(512, 512, 1, 512, 1, 256, {"bias": True}, id="bias_one_block", marks=pytest.mark.fast),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"activation_type": ActFnType.Swish, "bias": True, "clamp_limits": GPT_OSS_STYLE_CLAMP},
            id="swish_bias_clamp",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {
                "clamp_limits": ClampLimits(
                    non_linear_clamp_upper_limit=1.0,
                    non_linear_clamp_lower_limit=-1.0,
                )
            },
            id="clamp_nonlinear",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {
                "clamp_limits": ClampLimits(
                    linear_clamp_upper_limit=0.5,
                    linear_clamp_lower_limit=-0.5,
                )
            },
            id="clamp_linear",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"prequantize_weights": True, "use_scale_packing": True, "spill_reload": True},
            id="prequantized",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"phase3_transpose_mode": TransposeMode.DMA},
            id="phase3_dma",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"phase4_transpose_mode": TransposeMode.DMA},
            id="phase4_dma",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"d_gate_up_swizzle_mode": SwizzleMode.PE},
            id="d_gate_up_pe_swizzle_wrapx",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"d_gate_up_t_swizzle_mode": SwizzleMode.PE},
            id="d_gate_up_t_pe_swizzle_wrapx",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"scaled_intermediate_t_swizzle_mode": SwizzleMode.PE},
            id="scaled_intermediate_t_pe_swizzle_wrapx",
        ),
        pytest.param(
            512,
            512,
            1,
            512,
            1,
            256,
            {"single_expert_dense": True},
            id="single_expert_dense",
        ),
        pytest.param(512, 128, 1, 256, 1, 256, {}, id="block_larger_than_tokens"),
        # Routed fast DGT: the BF16 WRAPX phase 1/2 operands, including the per-expert weights (an
        # F-row expert offset), load through the direct-AP DMA gather-transpose, and so do the
        # phase 3/4 transposed token scratches (B=256 / 128 give 64- / 32-partition tiles of them).
        pytest.param(512, 512, 2, 256, 2, 256, {"fast_dma_transpose": True}, id="routed_fast_dgt"),
        pytest.param(512, 512, 2, 128, 2, 256, {"fast_dma_transpose": True}, id="routed_fast_dgt_b128"),
        pytest.param(
            1024,
            1024,
            4,
            512,
            4,
            384,
            {"fast_dma_transpose": True},
            id="routed_fast_dgt_e4_k4",
        ),
        pytest.param(
            768,
            512,
            2,
            256,
            2,
            384,
            {
                "fast_dma_transpose": True,
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
            },
            id="routed_fast_dgt_forward_natural_weights_h768",
        ),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _FEATURE_TEST_PARAMS,
    )
    def test_moe_mxfp8_bwd_validated_feature_paths(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        feature_kwargs: dict,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            **feature_kwargs,
        )

    # ------------------------------------------------------------------
    # Test: routed (E>1) 1x32 PE-swizzle loads
    # ------------------------------------------------------------------
    # Every phase uses the 1x32 scheme with the kernel's PE swizzle defaults. BF16 weights take
    # each block's expert offset as an F-row f_scalar_offset, or a K-row k_scalar_offset when
    # forward-natural (K_BY_F, loaded in place); pre-quantized 1x32 x4 weights load through
    # dma_copy with scalar_offset.
    _ROUTED_1X32_PARAMS = [
        # H,  T,    E, B,   TOPK, I_TP
        pytest.param(512, 512, 2, 256, 2, 256, {}, marks=pytest.mark.fast, id="r1x32_e2_k2"),
        # Caller-zeroed gradient buffers with skip_grad_initialization, as framework callers pass them.
        pytest.param(
            512, 512, 2, 256, 2, 256, {"grad_out_buffers": True}, marks=pytest.mark.fast, id="r1x32_e2_k2_grad_out"
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"grad_out_buffers": True, "bias": True},
            marks=pytest.mark.fast,
            id="r1x32_e2_k2_bias_grad_out",
        ),
        pytest.param(1024, 1024, 2, 512, 1, 512, {}, id="r1x32_e2_k1"),
        pytest.param(1024, 1024, 4, 512, 4, 256, {"use_scale_packing": True}, id="r1x32_e4_k4_scale_packing"),
        pytest.param(2048, 1024, 4, 256, 2, 384, {"spill_reload": True}, id="r1x32_e4_k2_spill_reload"),
        pytest.param(768, 512, 2, 256, 2, 384, {}, id="r1x32_e2_h768"),
        pytest.param(
            256,
            512,
            2,
            256,
            2,
            128,
            {
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
            },
            marks=pytest.mark.fast,
            id="r1x32_e2_forward_natural_weights",
        ),
        # Per-expert K tails (gate/up K = I_TP = 384, down K = H = 768) must stop at the expert.
        pytest.param(
            768,
            1024,
            4,
            256,
            2,
            384,
            {
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
                "use_scale_packing": True,
            },
            id="r1x32_e4_forward_natural_weights_h768",
        ),
        pytest.param(
            1024,
            1024,
            4,
            512,
            4,
            256,
            {"down_weight_orientation": TensorOrientation.K_BY_F},
            id="r1x32_e4_down_forward_natural",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"gate_up_weight_swizzle_mode": SwizzleMode.DGT, "down_weight_swizzle_mode": SwizzleMode.DGT},
            id="r1x32_e2_dgt_weight_modes",
        ),
        pytest.param(
            512,
            512,
            2,
            256,
            2,
            256,
            {"prequantize_weights": True, "use_scale_packing": True, "spill_reload": True},
            marks=pytest.mark.fast,
            id="r1x32_pq_e2_k2",
        ),
        pytest.param(
            1024,
            1024,
            4,
            512,
            2,
            512,
            {"prequantize_weights": True, "use_scale_packing": True},
            id="r1x32_pq_e4_k2",
        ),
        # Qwen3-235B TP1 per-expert dims (H=4096, I_TP=1536) at a routed block size.
        pytest.param(4096, 2048, 4, 1024, 2, 1536, {"use_scale_packing": True}, id="r1x32_qwen3_tp1_e4_k2"),
        # H / I_TP multiples of 32 but not of 128 (H=672: K tail 160, H/2 = 336; I_TP=160:
        # I_TP/2 = 80, 2*I_TP = 320). Routed-only: the gathers into the transposed scratches,
        # the Phase 2 scatter at column H/2, the Phase 3 gate/up split at N=I_TP, the expert
        # offsets with a non-128 effective_f_dim, and the bias gradients with 80/16/48 tails.
        pytest.param(672, 512, 2, 256, 2, 160, {}, marks=pytest.mark.fast, id="r1x32_div32_e2_k2"),
        pytest.param(1056, 1024, 4, 512, 1, 416, {"use_scale_packing": True}, id="r1x32_div32_e4_k1"),
        pytest.param(672, 512, 2, 256, 2, 1504, {}, id="r1x32_div32_i1504"),
        # I_TP or H below one 128 tile.
        pytest.param(672, 512, 2, 256, 2, 96, {}, id="r1x32_div32_i96"),
        pytest.param(96, 512, 2, 256, 2, 672, {}, id="r1x32_div32_h96"),
        pytest.param(1056, 1024, 4, 256, 2, 416, {"spill_reload": True}, id="r1x32_div32_e4_k2_spill_reload"),
        pytest.param(
            672,
            512,
            2,
            256,
            2,
            160,
            {
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
            },
            marks=pytest.mark.fast,
            id="r1x32_div32_e2_forward_natural_weights",
        ),
        pytest.param(
            672,
            512,
            2,
            256,
            2,
            160,
            {"phase3_transpose_mode": TransposeMode.DMA, "phase4_transpose_mode": TransposeMode.DMA},
            id="r1x32_div32_e2_dma_transposes",
        ),
        pytest.param(672, 512, 2, 256, 2, 160, {"bias": True}, id="r1x32_div32_e2_bias"),
        pytest.param(1056, 512, 2, 256, 2, 416, {"bias": True}, id="r1x32_div32_e2_bias_h1056"),
        pytest.param(96, 512, 2, 256, 2, 416, {"bias": True}, id="r1x32_div32_e2_bias_h96"),
        pytest.param(
            672,
            512,
            2,
            256,
            2,
            160,
            {"prequantize_weights": True, "use_scale_packing": True, "spill_reload": True},
            marks=pytest.mark.fast,
            id="r1x32_div32_pq_e2_k2",
        ),
        pytest.param(
            1056,
            1024,
            4,
            512,
            2,
            416,
            {"prequantize_weights": True, "use_scale_packing": True},
            id="r1x32_div32_pq_e4_k2",
        ),
        # GPT-OSS per-expert dims at TP2 (H=2880 = 22*128 + 64, I_TP=1440 = 11*128 + 32).
        pytest.param(2880, 1024, 4, 512, 2, 1440, {"use_scale_packing": True}, id="r1x32_div32_gptoss_tp2_e4_k2"),
        # GPT-OSS experts: Swish with gate/up and down biases and the GPT-OSS clamps.
        pytest.param(
            672,
            512,
            2,
            256,
            2,
            160,
            {"activation_type": ActFnType.Swish, "bias": True, "clamp_limits": GPT_OSS_STYLE_CLAMP},
            marks=pytest.mark.fast,
            id="r1x32_div32_e2_swish_bias_clamp",
        ),
        pytest.param(
            2880,
            1024,
            8,
            512,
            4,
            720,
            {"activation_type": ActFnType.Swish, "bias": True, "clamp_limits": GPT_OSS_CLAMP},
            marks=pytest.mark.xfail(reason=GPT_OSS_TP4_XFAIL_REASON, strict=True),
            id="r1x32_div32_gptoss_tp4_swish_e8_k4",
        ),
        # Block sizes that are not powers of two: 3 tiles (no half per core) and 6 tiles.
        pytest.param(512, 1024, 2, 384, 2, 256, {}, marks=pytest.mark.fast, id="r1x32_b384_e2_k2"),
        pytest.param(1024, 2048, 4, 768, 2, 384, {}, id="r1x32_b768_e4_k2"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _ROUTED_1X32_PARAMS,
    )
    def test_moe_mxfp8_bwd_routed_1x32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        feature_kwargs: dict,
    ):
        run_kwargs: dict[str, Any] = dict.fromkeys(
            (
                "output_grad_swizzle_mode",
                "down_weight_swizzle_mode",
                "d_gate_up_swizzle_mode",
                "gate_up_weight_swizzle_mode",
                "d_gate_up_t_swizzle_mode",
                "hidden_states_t_swizzle_mode",
                "output_grad_t_swizzle_mode",
                "scaled_intermediate_t_swizzle_mode",
            ),
            SwizzleMode.PE,
        )
        run_kwargs.update(feature_kwargs)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            quant_scheme=QuantScheme._1x32,
            **run_kwargs,
        )

    @pytest.mark.fast
    def test_moe_mxfp8_bwd_routed_1x32_weight_grad_tile_k_128(self, test_manager, platform_target):
        """Routed 1x32 phases 3/4 read the kernel-written token scratches through the K-by-F
        PE loader. tile_k=128 splits each B=512 block into four K tiles below 512, as a tuned
        config would (B=256 blocks already load 256)."""
        hidden, block_size, intermediate = 512, 512, 256
        config = _compute_moe_bwd_config(
            H=hidden,
            B=block_size,
            I_TP=intermediate,
            tiles_m=8,
            tiles_n=4,
            tiles_k=1,
            quant_scheme=QuantScheme._1x32,
        )
        config.phase3_config.tile_k = 128
        config.phase4_config.tile_k = 128
        pe_modes: dict[str, Any] = dict.fromkeys(
            (
                "output_grad_swizzle_mode",
                "down_weight_swizzle_mode",
                "d_gate_up_swizzle_mode",
                "gate_up_weight_swizzle_mode",
                "d_gate_up_t_swizzle_mode",
                "hidden_states_t_swizzle_mode",
                "output_grad_t_swizzle_mode",
                "scaled_intermediate_t_swizzle_mode",
            ),
            SwizzleMode.PE,
        )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=1024,
            expert=2,
            block_size=block_size,
            top_k=2,
            intermediate=intermediate,
            moe_bwd_config=config,
            quant_scheme=QuantScheme._1x32,
            **pe_modes,
        )

    # Routed dynamic block loop: a negative num_valid_tokens is the table's live blocks, as
    # the training framework passes them.
    _ROUTED_DYN_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        # The static prefix is the blocks balanced routing fills: 4 * ceil(512 / 256) = 8 of 11.
        pytest.param(
            1024,
            1024,
            4,
            256,
            2,
            384,
            {"num_valid_tokens": -1, "num_static_block": 8},
            marks=pytest.mark.fast,
            id="r_dyn_s8",
        ),
        pytest.param(1024, 1024, 4, 256, 2, 384, {"num_valid_tokens": -1, "num_static_block": 2}, id="r_dyn_s2"),
        pytest.param(
            512,
            2048,
            2,
            256,
            1,
            256,
            {"num_valid_tokens": -1, "num_static_block": 4},
            marks=pytest.mark.fast,
            id="r_dyn_e2_k1_s4",
        ),
        pytest.param(
            1024,
            1024,
            4,
            256,
            2,
            384,
            {"num_valid_tokens": -1, "num_static_block": 2, "grad_out_buffers": True},
            id="r_dyn_e4_k2_s2_grad_out",
        ),
        # Forward-natural (K-by-F) weights.
        pytest.param(
            1024,
            1024,
            4,
            512,
            2,
            384,
            {
                "num_valid_tokens": -1,
                "num_static_block": 2,
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
            },
            id="r_dyn_kbyf",
        ),
        # Biases in the dynamic loop: the bias gradients accumulate per runtime-indexed block.
        # GPT-OSS style with caller-zeroed buffers.
        pytest.param(
            1024,
            1024,
            4,
            256,
            2,
            384,
            {"bias": True, "num_valid_tokens": -1, "num_static_block": 2},
            marks=pytest.mark.fast,
            id="r_dyn_bias_s2",
        ),
        pytest.param(
            2048,
            1024,
            4,
            256,
            2,
            384,
            {
                "activation_type": ActFnType.Swish,
                "bias": True,
                "clamp_limits": GPT_OSS_STYLE_CLAMP,
                "num_valid_tokens": -1,
                "num_static_block": 2,
                "grad_out_buffers": True,
            },
            id="r_dyn_bias_swish_clamp_grad_out",
        ),
        # Block sizes that are not powers of two: the runtime block count by long division.
        pytest.param(
            1024,
            1024,
            4,
            384,
            2,
            384,
            {"num_valid_tokens": -1, "num_static_block": 3},
            marks=pytest.mark.fast,
            id="r_dyn_b384_s3",
        ),
        pytest.param(1024, 2048, 4, 768, 2, 384, {"num_valid_tokens": -1, "num_static_block": 4}, id="r_dyn_b768_s4"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _ROUTED_DYN_PARAMS,
    )
    def test_moe_mxfp8_bwd_routed_dyn(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        feature_kwargs: dict,
    ):
        self.test_moe_mxfp8_bwd_routed_1x32(
            test_manager, platform_target, hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs
        )

    # -----------------------------------------------------------------------------------
    # Test: blocking params sweep (TILES_IN_BLOCK_M/N/K from 1 to 8), spill_reload on/off
    # -----------------------------------------------------------------------------------

    @pytest_parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, tiles_m, tiles_n, tiles_k, spill_reload",
        BLOCKING_CASES,
        abbrevs={**_ABBREVS, "tiles_m": "tm", "tiles_n": "tn", "tiles_k": "tk", "spill_reload": "sr"},
    )
    def test_moe_mxfp8_bwd_validated_blocking(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        tiles_m: int,
        tiles_n: int,
        tiles_k: int,
        spill_reload: bool,
    ):
        """Test with non-default blocking params (TILES_IN_BLOCK_M/N/K > 1), spill_reload on/off."""
        moe_bwd_config = _compute_moe_bwd_config(
            H=hidden,
            B=block_size,
            I_TP=intermediate,
            tiles_m=tiles_m,
            tiles_n=tiles_n,
            tiles_k=tiles_k,
            spill_reload=spill_reload,
            use_scale_packing=True,
        )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            moe_bwd_config=moe_bwd_config,
            spill_reload=spill_reload,
            use_scale_packing=True,
        )

    # -----------------------------------------------------------------------------------
    # Test: large-T blocking params (max tiles 8 in M/N/K), spill_reload on/off
    # -----------------------------------------------------------------------------------

    @pytest.mark.skip(reason="E2E real-model use case (T=65536); too heavy for the standard suite, run manually.")
    @pytest_parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, tiles_m, tiles_n, tiles_k",
        LARGE_T_BLOCKING_TEST_PARAMS,
        abbrevs={**_ABBREVS, "tiles_m": "tm", "tiles_n": "tn", "tiles_k": "tk"},
    )
    def test_moe_mxfp8_bwd_validated_blocking_large_t(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        tiles_m: int,
        tiles_n: int,
        tiles_k: int,
    ):
        """Test large-T blocking params (TILES_IN_BLOCK_M/N/K up to 8), spill_reload on/off."""
        moe_bwd_config = _compute_moe_bwd_config(
            H=hidden,
            B=block_size,
            I_TP=intermediate,
            tiles_m=tiles_m,
            tiles_n=tiles_n,
            tiles_k=tiles_k,
            spill_reload=True,
            use_scale_packing=True,
        )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            moe_bwd_config=moe_bwd_config,
            spill_reload=True,
            use_scale_packing=True,
        )

    # ------------------------------------------------------------------
    # Test: Random sweep over all features and blocking params
    # ------------------------------------------------------------------

    # fmt: off
    _SWEEP_SHAPES = [
        # Large-token sweeps use B>=2048 to bound static block expansion.
        # B=128/256/512 behavior is covered by the T<=1024 test matrices above.
        # H,    T,    E,  B,    TOPK, I_TP
        [4096, 4096,  2, 2048, 2, 128],
        [4096, 4096,  4, 2048, 4, 128],
        [4096, 4096,  2, 2048, 2, 256],
        [4096, 4096,  4, 2048, 4, 256],
        [4096, 4096,  2, 2048, 2, 384],
        [4096, 4096,  4, 2048, 4, 384],
        [4096, 4096,  2, 2048, 2, 640],
        [4096, 4096,  4, 2048, 4, 640],
        [4096, 4096,  2, 2048, 2, 768],
        [4096, 4096,  4, 2048, 4, 768],
        [4096, 4096,  2, 2048, 2, 1024],
        [4096, 4096,  4, 2048, 4, 1024],
        [5120, 8192, 16, 4096, 1, 256],
        [5120, 8192, 16, 4096, 4, 1024],
        [5120, 8192, 128, 4096, 1, 128],
        [6144, 4096, 16, 2048, 4, 1024],
        [6144, 4096, 16, 2048, 4, 128],
        [6144, 4096, 1,  2048, 1, 128],
        # Affinity I test cases (from BF16 MoE BWD test_bwmm_bwd.py)
        [4096, 4096,  4, 2048, 2, 384],
        [4096, 4096,  4, 2048, 2, 1536],
        [5120, 4096,  4, 2048, 1, 2048],
        [2048, 4096,  2, 2048, 2, 768],

    ]
    # fmt: on

    _HEAVY_SWEEP_SHAPES = {
        (5120, 8192, 16, 4096, 1, 256),
        (6144, 4096, 1, 2048, 1, 128),
        (5120, 4096, 4, 2048, 1, 2048),
    }
    _SWEEP_CASES_PER_RUN = 12

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, sweep_kwargs",
        _generate_sweep_params(
            _SWEEP_SHAPES,
            _SWEEP_CASES_PER_RUN,
            _HEAVY_SWEEP_SHAPES,
        ),
    )
    def test_moe_mxfp8_bwd_validated_sweep(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        sweep_kwargs: dict,
    ):
        # Deterministic timeout on trn3 for this shape (observed with tm2/tn5/tk5
        # blocking): inference exceeds the 55s profile-capture limit.
        if platform_target == common_dataclasses.Platforms.TRN3 and (
            hidden,
            tokens,
            expert,
            block_size,
            top_k,
            intermediate,
        ) == (4096, 4096, 4, 2048, 4, 640):
            pytest.xfail(
                "Persistent inference timeout (55s profile-capture limit) on trn3 at hid4096_tok4096_exp4_bs2048_k4_int640"
            )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            **sweep_kwargs,
        )

    # Required Qwen3-235B TP1/TP2 shapes at T=4096 and T=8192.
    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate",
        [
            pytest.param(4096, 4096, 1, 4096, 1, 1536, id="tp1_tok4096_bs4096"),
            pytest.param(4096, 4096, 1, 4096, 1, 768, id="tp2_tok4096_bs4096"),
            pytest.param(4096, 8192, 1, 2048, 1, 1536, id="tp1_tok8192_bs2048"),
            pytest.param(4096, 8192, 1, 4096, 1, 1536, id="tp1_tok8192_bs4096"),
            pytest.param(4096, 8192, 1, 2048, 1, 768, id="tp2_tok8192_bs2048"),
            pytest.param(4096, 8192, 1, 4096, 1, 768, id="tp2_tok8192_bs4096"),
        ],
    )
    def test_moe_mxfp8_bwd_validated_tuned_shapes(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
        )

    @pytest.mark.parametrize(
        "intermediate",
        [
            pytest.param(1536, id="tp1"),
            pytest.param(768, id="tp2"),
        ],
    )
    @pytest.mark.parametrize(
        "fast_dma_transpose",
        [
            pytest.param(False, id="fast_dma_off"),
            pytest.param(True, id="fast_dma_on"),
        ],
    )
    def test_moe_mxfp8_bwd_single_expert_dense_qwen3_235b(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        intermediate: int,
        fast_dma_transpose: bool,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=4096,
            tokens=4096,
            expert=1,
            block_size=4096,
            top_k=1,
            intermediate=intermediate,
            single_expert_dense=True,
            fast_dma_transpose=fast_dma_transpose,
            d_gate_up_t_swizzle_mode=SwizzleMode.PE,
            hidden_states_t_swizzle_mode=SwizzleMode.PE,
            output_grad_t_swizzle_mode=SwizzleMode.PE,
            scaled_intermediate_t_swizzle_mode=SwizzleMode.PE,
        )

    # ------------------------------------------------------------------
    # Test: hardware dynamic block loop (num_valid_tokens)
    # ------------------------------------------------------------------
    # T is a per-expert capacity, so how many blocks hold real tokens is a runtime
    # property of the router. The backward shards on the free dimension, so every core
    # runs every block and the trip counts are equal by construction. Its last occupied
    # block is shortened to the forward's tail size and reads only those checkpoint rows.
    @pytest.mark.parametrize(
        "tokens, block_size, num_valid_tokens, num_static_block",
        [
            # Exact multiples: no shortening beyond the full block size.
            pytest.param(8192, 2048, 4 * 2048, 2, id="b2048_N4_all"),
            # num_static_block == N: the dynamic region is empty, so this exercises the
            # token-count API over the untouched static loop.
            pytest.param(8192, 2048, 4 * 2048, 4, id="b2048_N4_all_static"),
            pytest.param(8192, 2048, 3 * 2048, 2, id="b2048_N4_v3"),
            # Trailing partial block, shortened to each candidate tail size.
            pytest.param(16384, 4096, 2 * 4096 + 300, 2, id="b4096_N4_tail1024", marks=pytest.mark.fast),
            pytest.param(16384, 4096, 2 * 4096 + 1500, 2, id="b4096_N4_tail2048", marks=pytest.mark.fast),
            pytest.param(16384, 4096, 2 * 4096 + 3000, 2, id="b4096_N4_tail4096", marks=pytest.mark.fast),
            # Simulator-sized partial tail: a 512-row (B/4) last block.
            pytest.param(6144, 2048, 2 * 2048 + 300, 2, id="b2048_N3_tail512_small"),
            # A remainder of exactly a tail size must pick that size, not the next one up.
            pytest.param(16384, 4096, 2 * 4096 + 1024, 2, id="b4096_N4_exact1024", marks=pytest.mark.fast),
            # Partial block inside the static prefix: nothing dynamic runs.
            pytest.param(8192, 2048, 2048 + 500, 2, id="b2048_N4_in_static"),
            # Whole capacity valid: the dynamic region runs every remaining block.
            pytest.param(16384, 4096, 4 * 4096, 2, id="b4096_N4_full", marks=pytest.mark.fast),
            # A single-block schedule must clamp the static prefix to N=1.
            pytest.param(512, 512, 512, 0, id="b512_N1", marks=pytest.mark.fast),
            # Runtime counts above capacity are clamped to T, so every block runs once.
            pytest.param(2048, 512, 5 * 512, 2, id="b512_N4_over_capacity_small", marks=pytest.mark.fast),
            # Blocks that are not a power of two (768 = 6 tiles; tails 256/512/768).
            pytest.param(4608, 768, 4608, None, id="b768_N6_default_split", marks=pytest.mark.fast),
            pytest.param(4608, 768, 4 * 768 + 100, 2, id="b768_N6_tail256", marks=pytest.mark.fast),
            pytest.param(4608, 768, 3 * 768 + 300, 2, id="b768_N6_tail512", marks=pytest.mark.fast),
            # Expected load 2048 -> B 1024: two whole dynamic blocks and a 512-row tail.
            pytest.param(6144, 1024, 4400, 2, id="b1024_N6_two_whole_half_tail", marks=pytest.mark.fast),
            # Blocks past 4096 rows: a 4096-row (B/2) tail.
            pytest.param(32768, 8192, 2 * 8192 + 3000, 2, id="b8192_N4_tail4096"),
            # Three-tile blocks: single-tile tail granularity.
            pytest.param(2304, 384, 4 * 384 + 100, 2, id="b384_N6_tail128", marks=pytest.mark.fast),
        ],
    )
    def test_moe_mxfp8_bwd_single_expert_dense_dynamic_blocks(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        tokens: int,
        block_size: int,
        num_valid_tokens: int,
        num_static_block: int,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=tokens,
            expert=1,
            block_size=block_size,
            top_k=1,
            intermediate=256,
            single_expert_dense=True,
            num_valid_tokens=num_valid_tokens,
            num_static_block=num_static_block,
        )

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "single_expert_dense, bias, skip_grad_initialization",
        [(True, False, False), (False, True, False), (False, True, True)],
        ids=["dense", "routed_bias", "routed_bias_skip_init"],
    )
    def test_moe_mxfp8_bwd_cross_block_grads_accumulate_in_fp32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        single_expert_dense: bool,
        bias: bool,
        skip_grad_initialization: bool,
        accumulation_dtype=nl.float32,
    ):
        """Weight and bias gradients summed over token blocks keep a small block's contribution.

        Three blocks of one expert contribute +L*P, S and -L*P to every weight and bias gradient:
        blocks 0 and 2 share hidden states, affinities and checkpoints, and block 2's output
        gradient is block 0's negated, so their MXFP8 products cancel exactly. With L = 1024,
        a BF16 running sum rounds S away (its ulp at L*P is about 8*S) and the result is
        mostly zero; an FP32 sum keeps S, which is the golden. P is block 0's product.
        The skip_grad_initialization case passes zeroed caller buffers and runs the zeroing
        of the internal accumulators; it can only fail on hardware with dirty HBM, since
        the simulator zero-fills allocations.
        """
        B = 512
        L = 1024.0

        def _cancel_outer_blocks(inputs):
            if not single_expert_dense:
                # E=1, top_k=1 routing is the identity token map: block b holds tokens [b*B, (b+1)*B).
                assert np.array_equal(inputs["token_position_to_id"][: 3 * B], np.arange(3 * B))  # noqa: S101
            for name in ("hidden_states", "expert_affinities_masked"):
                inputs[name][2 * B : 3 * B] = inputs[name][0:B]
            inputs["gate_up_proj_act_checkpoint_T"][2] = inputs["gate_up_proj_act_checkpoint_T"][0]
            grad = inputs["output_hidden_states_grad"]
            grad[0:B] = grad[0:B] * L
            grad[2 * B : 3 * B] = -grad[0:B]

        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=3 * B,
            expert=1,
            block_size=B,
            top_k=1,
            intermediate=256,
            bias=bias,
            single_expert_dense=single_expert_dense,
            grad_out_buffers=skip_grad_initialization,
            input_transform=_cancel_outer_blocks,
            accumulation_dtype=accumulation_dtype,
        )

    @pytest.mark.fast
    @pytest.mark.xfail(strict=True, reason="BF16 cross-block accumulation rounds the small block's contribution away")
    def test_moe_mxfp8_bwd_cross_block_grads_bf16_accumulation_rounds(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        trace_mode: common_dataclasses.TraceMode,
    ):
        """accumulation_dtype=nl.bfloat16 restores BF16 cross-block sums, so the FP32 test fails."""
        if trace_mode in _NO_NUMERICS_MODES:
            pytest.skip("Only meaningful when outputs are compared against the golden")
        self.test_moe_mxfp8_bwd_cross_block_grads_accumulate_in_fp32(
            test_manager, platform_target, True, False, False, accumulation_dtype=nl.bfloat16
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("skip_grad_initialization", [False, True], ids=["init", "skip_init"])
    def test_moe_mxfp8_bwd_top_k_hidden_grad_accumulates_in_fp32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        skip_grad_initialization: bool,
    ):
        """The top-k hidden-state gradient sum keeps small expert contributions.

        Every block runs on both cores in order, so mirroring expert 0 by 4 and 1 by 5
        makes each token's sum A + B + s2 + s3 - A - B, where a BF16 accumulator rounds
        s2 and s3 away; the golden is s2 + s3. Block e holds expert e's tokens, so the
        mirrored experts' blocks reuse their checkpoints. Every token is routed to every
        expert; the skip_grad_initialization case passes zeroed caller buffers.
        """
        T = B = 512

        def _mirror(inputs):
            assert np.array_equal(  # noqa: S101
                inputs["block_to_expert"].ravel()[:CANCELLING_EXPERTS], np.arange(CANCELLING_EXPERTS)
            )
            mirror_cancelling_experts(inputs, T, pairs=((0, 4), (1, 5)), scale=1024.0)
            checkpoint = inputs["gate_up_proj_act_checkpoint_T"]
            checkpoint[4], checkpoint[5] = checkpoint[0], checkpoint[1]

        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=T,
            expert=CANCELLING_EXPERTS,
            block_size=B,
            top_k=CANCELLING_EXPERTS,
            intermediate=256,
            grad_out_buffers=skip_grad_initialization,
            input_transform=_mirror,
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("gate_up_layout", ["shared", "own"])
    def test_moe_mxfp8_bwd_tail_runs_its_block_size_config(
        self, test_manager, platform_target, monkeypatch, gate_up_layout
    ):
        """A shortened last block runs the config cached for its size.

        B=1024 with 4400 valid rows: four whole blocks, then a 512-row tail. The whole
        blocks carry their quantized weights. The tail's own tiling differs only on M,
        so it reads them, unless its phase 2 packs scales differently and must quantize
        its own gate/up weights.
        """

        def tail_configs(key, config, user_config, rows_per_core, backward):
            kernel_assert(rows_per_core == {256: 256, 512: 512} and backward, "Every row runs on both cores")
            tail = copy_config(config)
            for phase in (tail.phase1_config, tail.phase2_config):
                phase.TILES_IN_BLOCK_M = phase.TILES_IN_LOAD_M = 1
            if gate_up_layout == "own":
                tail.phase2_config.enable_scale_packing = not tail.phase2_config.enable_scale_packing
            return {512: tail}

        # Which carried quantized weights the 512-row tail is handed.
        tail_weights = []
        compute_block = bwd_dropless._compute_bwd_block

        def compute_spy(ref, inputs, cache, **state):
            if ref.rows == 512:
                tail_weights.append((cache.down is not None, cache.gate_up is not None))
            return compute_block(ref, inputs, cache, **state)

        monkeypatch.setattr(bwd_dropless, "_compute_bwd_block", compute_spy)

        impl = bwd_entry.blockwise_mm_bwd_dropless_mxfp8

        def checked_impl(**kwargs):
            tail = kwargs["block_configs"][512]
            kernel_assert(list(kwargs["block_configs"]) == [512], "Only the 512-row tail has its own config")
            kernel_assert(tail.phase1_config.M == 512 and tail.phase4_config.K == 512, "Tail phases take B=512")
            kernel_assert(tail.phase1_config.TILES_IN_BLOCK_M == 1, "Tail keeps its cached tiling")
            kernel_assert(kwargs["config"].phase1_config.M == 1024, "Whole blocks keep theirs")
            return impl(**kwargs)

        monkeypatch.setattr(bwd_entry, "get_cached_moe_block_configs", tail_configs)
        monkeypatch.setattr(bwd_entry, "blockwise_mm_bwd_dropless_mxfp8", checked_impl)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=6144,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=256,
            single_expert_dense=True,
            num_valid_tokens=4400,
            num_static_block=2,
        )
        # The kernel may be traced more than once; every trace hands the tail the same buffers.
        assert tail_weights and set(tail_weights) == {(True, gate_up_layout == "shared")}

    @staticmethod
    def _tail_test_config():
        # The explicit config of the tail tests' shape; its P1/P2 tile 2 rows of blocks.
        return _compute_moe_bwd_config(H=512, B=1024, I_TP=256, tiles_m=8, tiles_n=4, tiles_k=2)

    @staticmethod
    def _one_row_tile(phase):
        phase = copy_config(phase)
        phase.TILES_IN_BLOCK_M = phase.TILES_IN_LOAD_M = 1
        return phase

    @pytest.mark.fast
    def test_moe_mxfp8_bwd_phases_pass_tiles_in_load_k(self, test_manager, platform_target, monkeypatch):
        """Each phase's TILES_IN_LOAD_K reaches its matmul calls. One K tile per block load
        keeps the value legal for every operand."""
        config = _compute_moe_bwd_config(H=512, B=1024, I_TP=256, tiles_m=8, tiles_n=4, tiles_k=1)
        for name in ("phase1_config", "phase2_config", "phase3_config", "phase4_config"):
            getattr(config, name).TILES_IN_LOAD_K = 1
        seen = []
        matmul = bwd_dropless.generic_matmul_mxfp8_api

        def spy(*args, **kwargs):
            seen.append(kwargs.get("TILES_IN_LOAD_K"))
            return matmul(*args, **kwargs)

        monkeypatch.setattr(bwd_dropless, "generic_matmul_mxfp8_api", spy)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=2048,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=256,
            moe_bwd_config=config,
            single_expert_dense=True,
        )
        assert seen and set(seen) == {1}

    @pytest.mark.fast
    def test_moe_mxfp8_bwd_each_phase_resolves_each_block_size(self, test_manager, platform_target, monkeypatch):
        """1024-row blocks and a 512-row tail. Phase 1 has a block config for 1024 and
        phase 2 one for 512 (one-row tiles); phases 3 and 4 take one config for every
        size. The other phase of each size runs that size's cache entry (two-row
        tiles). The unused 256-row tail runs the B=1024 kernel defaults."""
        explicit = self._tail_test_config()
        p1, p2, p3, p4 = explicit.phase1_config, explicit.phase2_config, explicit.phase3_config, explicit.phase4_config
        two_rows = p2.TILES_IN_BLOCK_M
        config = MXFP8MOEBwdConfig(
            phase3_config=copy_config(p3),
            phase4_config=copy_config(p4),
            phase1_block_configs=(MXFP8MOEBlockMatmulConfig(1024, self._one_row_tile(p1)),),
            phase2_block_configs=(MXFP8MOEBlockMatmulConfig(512, self._one_row_tile(p2)),),
        )

        def cached(source):
            hit = copy_config(source)
            hit.phase1_config, hit.phase2_config = copy_config(p1), copy_config(p2)
            return hit

        def whole_cache(key, user_config):
            return cached(user_config)

        def tail_cache(key, config, user_config, rows_per_core, backward):
            kernel_assert(rows_per_core == {256: 256, 512: 512}, "Every tail size reaches the cache")
            return {512: cached(config)}

        impl = bwd_entry.blockwise_mm_bwd_dropless_mxfp8

        def checked_impl(**kwargs):
            whole, blocks = kwargs["config"], kwargs["block_configs"]
            kernel_assert(list(blocks) == [256, 512], "Each tail size has its own config")
            kernel_assert(whole.phase1_config.TILES_IN_BLOCK_M == 1, "Whole-block phase 1 runs its block config")
            kernel_assert(whole.phase2_config.TILES_IN_BLOCK_M == two_rows, "Whole-block phase 2 runs the cache")
            tail = blocks[512]
            kernel_assert(tail.phase2_config.TILES_IN_BLOCK_M == 1, "Tail phase 2 runs its block config")
            kernel_assert(tail.phase1_config.TILES_IN_BLOCK_M == two_rows, "Tail phase 1 runs the 512 cache entry")
            kernel_assert(tail.phase1_config.M == 512 and tail.phase4_config.K == 512, "Tail phases take B=512")
            default = blocks[256]
            kernel_assert(default.phase1_config.M == 1024, "A miss runs the defaults generated for B=1024")
            # The kernel defaults pack scales; these presets do not.
            kernel_assert(default.phase1_config.enable_scale_packing, "A miss runs the kernel defaults")
            kernel_assert(default.phase3_config.TILES_IN_BLOCK_K == p3.TILES_IN_BLOCK_K, "Every-size presets apply")
            return impl(**kwargs)

        monkeypatch.setattr(bwd_entry, "get_cached_moe_bwd_config", whole_cache)
        monkeypatch.setattr(bwd_entry, "get_cached_moe_block_configs", tail_cache)
        monkeypatch.setattr(bwd_entry, "blockwise_mm_bwd_dropless_mxfp8", checked_impl)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=6144,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=256,
            moe_bwd_config=config,
            single_expert_dense=True,
            num_valid_tokens=4400,
            num_static_block=2,
        )

    @pytest.mark.fast
    def test_moe_mxfp8_bwd_tail_miss_runs_the_defaults(self, test_manager, platform_target, monkeypatch):
        """The whole blocks hit a tuned entry; the tails miss, so both run the B=1024
        defaults (not the whole blocks' tuning). Those differ only on M, so the tails
        read the whole blocks' quantized weights."""
        config = self._tail_test_config()
        preset_tiles = config.phase1_config.TILES_IN_BLOCK_M

        def tuned(key, user_config):
            hit = copy_config(user_config)
            hit.phase1_config = self._one_row_tile(hit.phase1_config)
            hit.phase2_config = self._one_row_tile(hit.phase2_config)
            return hit

        def tail_cache(key, config, user_config, rows_per_core, backward):
            kernel_assert(rows_per_core == {256: 256, 512: 512}, "Unexpected tail sizes")
            return {}

        impl = bwd_entry.blockwise_mm_bwd_dropless_mxfp8

        def checked_impl(**kwargs):
            whole, blocks = kwargs["config"], kwargs["block_configs"]
            kernel_assert(list(blocks) == [256, 512] and blocks[256] is blocks[512], "Both tails run the defaults")
            kernel_assert(whole.phase1_config.TILES_IN_BLOCK_M == 1, "Whole blocks run the cached config")
            default = blocks[512]
            kernel_assert(default.phase1_config.M == 1024, "The defaults are generated for B=1024")
            kernel_assert(
                default.phase1_config.TILES_IN_BLOCK_M == preset_tiles, "A miss ignores the whole blocks' hit"
            )
            return impl(**kwargs)

        monkeypatch.setattr(bwd_entry, "get_cached_moe_bwd_config", tuned)
        monkeypatch.setattr(bwd_entry, "get_cached_moe_block_configs", tail_cache)
        monkeypatch.setattr(bwd_entry, "blockwise_mm_bwd_dropless_mxfp8", checked_impl)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=6144,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=256,
            moe_bwd_config=config,
            single_expert_dense=True,
            num_valid_tokens=4400,
            num_static_block=2,
        )

    # Token offset: a fixed static window of num_static_block blocks at a runtime row,
    # one expert of a packed multi-expert buffer. Every block is runtime-indexed, so the
    # first static block must still initialize the weight gradients.
    @pytest.mark.parametrize(
        "tokens, block_size, token_offset, num_window_tokens, num_static_block",
        [
            # A mid-buffer window: base 1 (offset 3000 in 2048-row blocks), unclamped.
            pytest.param(16384, 2048, 3000, 5000, 4, marks=pytest.mark.fast, id="b2048_N8_offset_mid"),
            # A block that is not a power of two: offset 1000 in 768-row blocks is block 1.
            pytest.param(4608, 768, 1000, 1200, 3, marks=pytest.mark.fast, id="b768_N6_offset_mid"),
            # Rows running to the end of the buffer; N - W = 0 clamps the base to 0.
            pytest.param(8192, 2048, 3000, 5192, 4, id="b2048_N4_offset_to_end"),
            # An odd window; offset 3000 is in block 0 at B=4096, so the base is 0.
            pytest.param(16384, 4096, 3000, 6000, 3, marks=pytest.mark.fast, id="b4096_N4_offset_odd_window"),
            # A window in the last block clamps the base to N - 2.
            pytest.param(8192, 2048, 7000, 500, 2, id="b2048_N4_offset_clamped"),
            # A one-block window at base 1.
            pytest.param(8192, 2048, 2500, 300, 1, marks=pytest.mark.fast, id="b2048_N4_offset_one_block"),
            pytest.param(8192, 2048, 0, 3 * 2048, 4, id="b2048_N4_offset_zero"),
            # An expert with no tokens: zero weight gradients.
            pytest.param(8192, 2048, 2048, 0, 2, marks=pytest.mark.fast, id="b2048_N4_offset_empty"),
        ],
    )
    def test_moe_mxfp8_bwd_single_expert_dense_token_offset(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        tokens: int,
        block_size: int,
        token_offset: int,
        num_window_tokens: int,
        num_static_block: int,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=tokens,
            expert=1,
            block_size=block_size,
            top_k=1,
            intermediate=256,
            single_expert_dense=True,
            num_static_block=num_static_block,
            token_offset=token_offset,
            num_window_tokens=num_window_tokens,
        )

    _DENSE_1X32_PE_KWARGS: dict[str, Any] = {
        "single_expert_dense": True,
        "use_scale_packing": True,
        "quant_scheme": QuantScheme._1x32,
        "output_grad_swizzle_mode": SwizzleMode.PE,
        "down_weight_swizzle_mode": SwizzleMode.PE,
        "d_gate_up_swizzle_mode": SwizzleMode.PE,
        "gate_up_weight_swizzle_mode": SwizzleMode.PE,
        "d_gate_up_t_swizzle_mode": SwizzleMode.PE,
        "hidden_states_t_swizzle_mode": SwizzleMode.PE,
        "output_grad_t_swizzle_mode": SwizzleMode.PE,
        "scaled_intermediate_t_swizzle_mode": SwizzleMode.PE,
    }

    # Dense 1x32 dynamic blocks with partial F blocks: every load buffer must be fully written
    # inside the fori_loop (NCC_IGCA108 otherwise). H=640 makes core 1's H/2 = 320 shard run
    # past its last block; I_TP=384 gives Phases 3/4 a BF16 F tail on the I_TP side.
    @pytest.mark.parametrize(
        "hidden, intermediate",
        [
            pytest.param(640, 256, marks=pytest.mark.fast, id="h640_i256_shard_overrun"),
            pytest.param(512, 384, id="h512_i384_f_tail"),
        ],
    )
    def test_moe_mxfp8_bwd_single_expert_dense_dynamic_blocks_1x32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        intermediate: int,
    ):
        run_kwargs: dict[str, Any] = dict(self._DENSE_1X32_PE_KWARGS)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=2048,
            expert=1,
            block_size=512,
            top_k=1,
            intermediate=intermediate,
            num_valid_tokens=3 * 512,
            num_static_block=2,
            **run_kwargs,
        )

    # A fully static control for the dynamic cells above: same shape without the token
    # count, so the two can be compared directly.
    def test_moe_mxfp8_bwd_single_expert_dense_static_ref(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=16384,
            expert=1,
            block_size=4096,
            top_k=1,
            intermediate=256,
            single_expert_dense=True,
        )

    _BWD_INTERNAL_DGT = {
        "d_gate_up_t_swizzle_mode": SwizzleMode.DGT,
        "hidden_states_t_swizzle_mode": SwizzleMode.DGT,
        "output_grad_t_swizzle_mode": SwizzleMode.DGT,
        "scaled_intermediate_t_swizzle_mode": SwizzleMode.DGT,
    }

    # Dense 1x32 with H / I_TP multiples of 32 but not of 128. Phase 1 contracts H and
    # Phase 2 contracts 2*I_TP, so their K tails (e.g. 672 = 512 + 160, 320) load as one
    # zero-padded 1x32 tile. The LNC2 halves (H/2 = 336, I_TP/2 = 80) are free dims only.
    _DENSE_1X32_DIV32_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        pytest.param(672, 1024, 1, 512, 1, 160, {}, marks=pytest.mark.fast, id="div32_h672_i160"),
        pytest.param(1056, 1024, 1, 512, 1, 416, {}, id="div32_h1056_i416"),
        pytest.param(672, 1024, 1, 512, 1, 1504, {}, id="div32_h672_i1504"),
        pytest.param(704, 1024, 1, 512, 1, 320, {}, id="div32_h704_i320"),
        # I_TP or H below one 128 tile.
        pytest.param(672, 1024, 1, 512, 1, 96, {}, id="div32_h672_i96"),
        pytest.param(96, 1024, 1, 512, 1, 672, {}, id="div32_h96_i672"),
        pytest.param(1056, 1024, 1, 128, 1, 160, {}, id="div32_b128_h1056_i160"),
        pytest.param(1056, 1024, 1, 512, 1, 416, {"spill_reload": True}, id="div32_spill_reload"),
        pytest.param(672, 1024, 1, 512, 1, 160, {"prequantize_weights": True}, id="div32_prequant_h672_i160"),
        pytest.param(1056, 1024, 1, 512, 1, 416, {"prequantize_weights": True}, id="div32_prequant_h1056_i416"),
        pytest.param(672, 1024, 1, 512, 1, 160, {"pe_transpose_only": True}, id="div32_pe_transpose_only"),
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
            },
            id="div32_kbyf_weights",
        ),
        pytest.param(
            672,
            2048,
            1,
            512,
            1,
            160,
            {"num_valid_tokens": 3 * 512, "num_static_block": 2},
            id="div32_dyn_a3_s2",
        ),
        # Internal DGT modes take the explicit Phase 3/4 transposes, whose last feature
        # tile is 32 (H=672) or 64/32 (2*I_TP=320, I_TP=160) columns wide.
        pytest.param(672, 1024, 1, 512, 1, 160, _BWD_INTERNAL_DGT, id="div32_internal_dgt_nc"),
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {
                **_BWD_INTERNAL_DGT,
                "phase3_transpose_mode": TransposeMode.DMA,
                "phase4_transpose_mode": TransposeMode.DMA,
            },
            id="div32_internal_dgt_dma",
        ),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _DENSE_1X32_DIV32_PARAMS,
    )
    def test_moe_mxfp8_bwd_single_expert_dense_1x32_div32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        feature_kwargs: dict,
    ):
        run_kwargs: dict[str, Any] = dict(self._DENSE_1X32_PE_KWARGS)
        run_kwargs.update(feature_kwargs)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            **run_kwargs,
        )

    # WRAPX with H / I_TP multiples of 32 but not of 128. Phases 1 and 2 contract H and
    # 2*I_TP through the fast DGT loader, which splits a K tail (672 = 512 + 128 + 32,
    # 320 = 256 + 64) like the quantize kernel; the PE-swizzle loader only covers multiples
    # of 128, so the kernel defaults move every unset operand to fast DGT. B=128/256 give
    # 32/64-partition fast-DGT tiles of internal scratches.
    _KERNEL_DEFAULT_SWIZZLE: dict[str, Any] = dict.fromkeys(_OPERAND_SWIZZLE_MODE_NAMES, None)
    _DENSE: dict[str, Any] = {"single_expert_dense": True}
    _WRAPX_FAST_DGT_DIV32_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        pytest.param(672, 1024, 1, 512, 1, 160, _DENSE, marks=pytest.mark.fast, id="dense_h672_i160"),
        pytest.param(1056, 1024, 1, 512, 1, 416, _DENSE, id="dense_h1056_i416"),
        pytest.param(672, 1024, 1, 512, 1, 1504, _DENSE, id="dense_h672_i1504"),
        pytest.param(672, 1024, 1, 512, 1, 96, _DENSE, id="dense_h672_i96"),
        pytest.param(96, 1024, 1, 512, 1, 672, _DENSE, id="dense_h96_i672"),
        pytest.param(1056, 1024, 1, 128, 1, 160, _DENSE, id="dense_b128_h1056_i160"),
        pytest.param(1056, 1024, 1, 512, 1, 416, {**_DENSE, "spill_reload": True}, id="dense_spill_reload"),
        pytest.param(672, 1024, 1, 512, 1, 160, {**_DENSE, "use_scale_packing": True}, id="dense_scale_packing"),
        pytest.param(672, 1024, 1, 512, 1, 160, {**_DENSE, "prequantize_weights": True}, id="dense_prequant"),
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {**_DENSE, **_KERNEL_DEFAULT_SWIZZLE},
            marks=pytest.mark.fast,
            id="dense_defaults",
        ),
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {
                **_DENSE,
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
            },
            id="dense_kbyf_weights",
        ),
        pytest.param(
            672, 2048, 1, 512, 1, 160, {**_DENSE, "num_valid_tokens": 3 * 512, "num_static_block": 2}, id="dense_dyn"
        ),
        pytest.param(672, 512, 2, 256, 2, 160, {}, marks=pytest.mark.fast, id="routed_e2_k2"),
        pytest.param(1056, 1024, 4, 512, 1, 416, {"use_scale_packing": True}, id="routed_e4_k1"),
        pytest.param(672, 512, 2, 256, 2, 96, {}, id="routed_i96"),
        pytest.param(96, 512, 2, 256, 2, 672, {}, id="routed_h96"),
        pytest.param(1056, 1024, 4, 256, 2, 416, {"spill_reload": True}, id="routed_spill_reload"),
        pytest.param(
            672,
            512,
            2,
            256,
            2,
            160,
            {
                "gate_up_weight_orientation": TensorOrientation.K_BY_F,
                "down_weight_orientation": TensorOrientation.K_BY_F,
            },
            id="routed_forward_natural_weights",
        ),
        pytest.param(
            672,
            512,
            2,
            256,
            2,
            160,
            {"phase3_transpose_mode": TransposeMode.DMA, "phase4_transpose_mode": TransposeMode.DMA},
            id="routed_dma_transposes",
        ),
        pytest.param(672, 512, 2, 256, 2, 160, {"bias": True}, id="routed_bias"),
        pytest.param(
            672,
            512,
            2,
            256,
            2,
            160,
            {"prequantize_weights": True, "use_scale_packing": True},
            marks=pytest.mark.fast,
            id="routed_prequant",
        ),
        pytest.param(672, 512, 2, 256, 2, 160, _KERNEL_DEFAULT_SWIZZLE, id="routed_defaults"),
        # GPT-OSS per-expert dims at TP2 (H=2880 = 22*128 + 64, I_TP=1440 = 11*128 + 32).
        pytest.param(2880, 1024, 4, 512, 2, 1440, {"use_scale_packing": True}, id="routed_gptoss_tp2_e4_k2"),
        # A block size that is not a power of two.
        pytest.param(672, 1024, 2, 384, 2, 160, {}, id="routed_b384"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _WRAPX_FAST_DGT_DIV32_PARAMS,
    )
    def test_moe_mxfp8_bwd_wrapx_fast_dgt_div32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        feature_kwargs: dict,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            fast_dma_transpose=True,
            **feature_kwargs,
        )

    # Dense 1x32 loads forward-natural (K-by-F) weights directly, and Phase 2 runs the
    # gate and up halves as two K=I_TP matmuls. I_TP=768 gives each half a 256 K tail;
    # tiles (2, 1, 1) give several M, N and K blocks; the second block reads the
    # quantized halves the first one cached.
    @pytest.mark.parametrize(
        "hidden, intermediate, gate_up_orientation, down_orientation, tiles, spill_reload",
        [
            pytest.param(
                256,
                128,
                TensorOrientation.K_BY_F,
                TensorOrientation.F_BY_K,
                None,
                False,
                marks=pytest.mark.fast,
                id="gate_up_forward_natural",
            ),
            pytest.param(
                256, 128, TensorOrientation.F_BY_K, TensorOrientation.K_BY_F, None, False, id="down_forward_natural"
            ),
            pytest.param(
                2048, 768, TensorOrientation.K_BY_F, TensorOrientation.K_BY_F, (2, 1, 1), False, id="h2048_i768_blocks"
            ),
            pytest.param(
                2048,
                768,
                TensorOrientation.K_BY_F,
                TensorOrientation.K_BY_F,
                (2, 1, 1),
                True,
                id="h2048_i768_blocks_spill_reload",
            ),
        ],
    )
    def test_moe_mxfp8_bwd_single_expert_dense_1x32_forward_natural_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        intermediate: int,
        gate_up_orientation: TensorOrientation,
        down_orientation: TensorOrientation,
        tiles: Optional[tuple[int, int, int]],
        spill_reload: bool,
    ):
        moe_bwd_config = None
        if tiles is not None:
            moe_bwd_config = _compute_moe_bwd_config(
                H=hidden,
                B=1024,
                I_TP=intermediate,
                tiles_m=tiles[0],
                tiles_n=tiles[1],
                tiles_k=tiles[2],
                spill_reload=spill_reload,
                use_scale_packing=True,
                quant_scheme=QuantScheme._1x32,
            )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=2048,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=intermediate,
            moe_bwd_config=moe_bwd_config,
            spill_reload=spill_reload,
            gate_up_weight_orientation=gate_up_orientation,
            down_weight_orientation=down_orientation,
            **self._DENSE_1X32_PE_KWARGS,
        )

    @pytest.mark.parametrize(
        "intermediate",
        [
            pytest.param(1536, id="tp1"),
        ],
    )
    @pytest.mark.parametrize(
        "fast_dma_transpose",
        [
            pytest.param(False, id="fast_dma_off"),
            pytest.param(True, id="fast_dma_on"),
        ],
    )
    def test_moe_mxfp8_bwd_qwen3_235b_8k_two_blocks_single_expert_dense(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        intermediate: int,
        fast_dma_transpose: bool,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=4096,
            tokens=8192,
            expert=1,
            block_size=4096,
            top_k=1,
            intermediate=intermediate,
            single_expert_dense=True,
            fast_dma_transpose=fast_dma_transpose,
            d_gate_up_t_swizzle_mode=SwizzleMode.PE,
            hidden_states_t_swizzle_mode=SwizzleMode.PE,
            output_grad_t_swizzle_mode=SwizzleMode.PE,
            scaled_intermediate_t_swizzle_mode=SwizzleMode.PE,
        )

    def _run_qwen3_235b_tp1_8k_two_blocks_1x32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        prequantize_weights: bool,
        pe_transpose_only: bool,
        moe_bwd_config=None,
        tokens=8192,
        weight_orientation: TensorOrientation = TensorOrientation.F_BY_K,
    ):
        test_manager.collector.set_kernel_params(
            {
                "model": "qwen3_235b",
                "tokens": tokens,
                "block_size": 4096,
                "num_blocks": tokens // 4096,
                "hidden": 4096,
                "intermediate": 1536,
                "quant_scheme": QuantScheme._1x32.value,
                "transpose_path": "pe_only" if pe_transpose_only else "dma_transpose_and_pe_swizzle",
                "pe_transpose_only": pe_transpose_only,
                "spill_reload": False,
                "scale_packing": True,
                "cache_weights": True,
                "prequantize_weights": prequantize_weights,
            }
        )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=4096,
            tokens=tokens,
            expert=1,
            block_size=4096,
            top_k=1,
            intermediate=1536,
            moe_bwd_config=moe_bwd_config,
            single_expert_dense=True,
            fast_dma_transpose=False,
            pe_transpose_only=pe_transpose_only,
            use_scale_packing=True,
            prequantize_weights=prequantize_weights,
            quant_scheme=QuantScheme._1x32,
            output_grad_swizzle_mode=SwizzleMode.PE,
            down_weight_swizzle_mode=SwizzleMode.PE,
            d_gate_up_swizzle_mode=SwizzleMode.PE,
            gate_up_weight_swizzle_mode=SwizzleMode.PE,
            d_gate_up_t_swizzle_mode=SwizzleMode.PE,
            hidden_states_t_swizzle_mode=SwizzleMode.PE,
            output_grad_t_swizzle_mode=SwizzleMode.PE,
            scaled_intermediate_t_swizzle_mode=SwizzleMode.PE,
            gate_up_weight_orientation=weight_orientation,
            down_weight_orientation=weight_orientation,
        )

    def test_moe_mxfp8_bwd_qwen3_235b_8k_two_blocks_phase2_1x32_pe_bf16_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """Validate BF16 weights on the tuned Qwen3 TP1 PE-only path."""
        self._run_qwen3_235b_tp1_8k_two_blocks_1x32(
            test_manager=test_manager,
            platform_target=platform_target,
            prequantize_weights=False,
            pe_transpose_only=True,
        )

    def test_moe_mxfp8_bwd_qwen3_235b_8k_two_blocks_phase2_1x32_pe_prequantized_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """Validate prequantized weights on the tuned Qwen3 TP1 PE-only path."""
        self._run_qwen3_235b_tp1_8k_two_blocks_1x32(
            test_manager=test_manager,
            platform_target=platform_target,
            prequantize_weights=True,
            pe_transpose_only=True,
        )

    def test_moe_mxfp8_bwd_qwen3_235b_8k_two_blocks_phase2_1x32_mixed_transpose_bf16_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """Validate DMA transpose followed by PE swizzle for BF16 weights."""
        self._run_qwen3_235b_tp1_8k_two_blocks_1x32(
            test_manager=test_manager,
            platform_target=platform_target,
            prequantize_weights=False,
            pe_transpose_only=False,
        )

    def test_moe_mxfp8_bwd_qwen3_235b_8k_two_blocks_phase2_1x32_mixed_transpose_forward_natural_bf16_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """The mixed-transpose BF16 cell with forward-natural weights, loaded K-by-F directly."""
        self._run_qwen3_235b_tp1_8k_two_blocks_1x32(
            test_manager=test_manager,
            platform_target=platform_target,
            prequantize_weights=False,
            pe_transpose_only=False,
            weight_orientation=TensorOrientation.K_BY_F,
        )

    def test_moe_mxfp8_bwd_qwen3_235b_8k_two_blocks_phase2_1x32_mixed_transpose_prequantized_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """Validate DMA transpose followed by PE swizzle for prequantized weights."""
        self._run_qwen3_235b_tp1_8k_two_blocks_1x32(
            test_manager=test_manager,
            platform_target=platform_target,
            prequantize_weights=True,
            pe_transpose_only=False,
        )

    @pytest.mark.parametrize(
        "config_id", ["tuned", "baseline", "phase1_alternate", "phase3_alternate", "baseline_no_psum_copy_in"]
    )
    @pytest.mark.parametrize("prequantize_weights", [False, True], ids=["bf16", "prequantized"])
    def test_moe_mxfp8_bwd_qwen3_cache_sweep(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        config_id,
        prequantize_weights,
    ):
        """Sweep whole dense-MoE backward candidates for the cache population.

        The cache stores single-block times, so each run is one 4096-token block.
        """
        config = None
        if config_id != "tuned":
            config = build_bwd_candidate(config_id, QuantScheme._1x32, pe_loads=True, use_scale_packing=True)
        self._run_qwen3_235b_tp1_8k_two_blocks_1x32(
            test_manager=test_manager,
            platform_target=platform_target,
            prequantize_weights=prequantize_weights,
            pe_transpose_only=os.environ.get("NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE", "").lower() == "true",
            moe_bwd_config=config,
            tokens=4096,
        )
