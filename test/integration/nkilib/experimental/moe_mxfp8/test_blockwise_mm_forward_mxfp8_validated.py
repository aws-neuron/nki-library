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

"""Integration tests for MXFP8 MoE forward pass with check_correctness validation.

Mirrors the MXFP8 MoE backward validated suite. Uses the same three-metric custom
validator (cosine similarity, normalized Euclidean distance, allclose with scaled
atol) and validates every emitted output: the layer output and both activation
checkpoint (gate_up_proj_act_checkpoint_T).
"""

import functools
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional, cast, final

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig
from nkilib.experimental.mlp_mxfp8._common_utils import (
    L_TILE_K,
    TILE_M,
    TILE_N,
)
from nkilib.experimental.moe.bwd.moe_bwd_parameters import ActFnType, ClampLimits
from nkilib.experimental.moe_mxfp8._config_helpers import copy_config, validate_token_offset
from nkilib.experimental.moe_mxfp8.config_helpers import ExecutionMode
from nkilib.experimental.moe_mxfp8.fwd import blockwise_mm_forward_mxfp8 as fwd_entry
from nkilib.experimental.moe_mxfp8.fwd import bwmm_fwd_dropless_mxfp8 as fwd_dropless
from nkilib.experimental.moe_mxfp8.fwd.blockwise_mm_forward_mxfp8 import (
    _loads_bf16_weight_via_pe,
    _validate_inputs_and_derive_dims,
    _validate_kernel_options,
    _wrapx_operands_fast_dgt,
    blockwise_mm_fwd_mxfp8,
)
from nkilib.experimental.moe_mxfp8.fwd.blockwise_mm_forward_mxfp8_torch import (
    _dynamic_checkpoint_extent,
    blockwise_mm_fwd_mxfp8_torch_ref,
)
from nkilib.experimental.moe_mxfp8.fwd.config import (
    MXFP8MOEFwdConfig,
    _auto_generate_moe_fwd_configs,
)
from nkilib.experimental.moe_mxfp8.moe_mxfp8_block_matmul_config import MXFP8MOEBlockMatmulConfig
from nkilib.experimental.mxfp_utils.mxfp8_utils._dyn_blocks import (
    BlockSharding,
    first_block_for_offset,
    resolve_blocks,
    tail_sizes_for,
)
from nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import (
    QuantScheme,
    SwizzleMode,
    TensorDescriptor,
    TensorOrientation,
)

from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_fwd_test_utils import (
    build_mxfp8_moe_fwd_inputs,
    routed_valid_rows,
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
from test.utils import common_dataclasses
from test.utils.pytest_parametrize import pytest_parametrize
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

bfloat16 = nl.bfloat16

# ============================================================================
# Blocking params helper (forward-specific: 2 phases, gate/up + down)
# ============================================================================


# Test modes that never compare kernel outputs against the golden.
_NO_NUMERICS_MODES = (
    common_dataclasses.TraceMode.CompileOnly,
    common_dataclasses.TraceMode.TraceOnly,
    common_dataclasses.TraceMode.NkiStandaloneTracer,
)


@dataclass
class BlockingParams:
    """Container for per-phase MatmulMxfp8KernelConfig blocking overrides.

    The forward has two matmul phases (gate/up and down), versus the backward's
    four.
    """

    gate_up: MatmulMxfp8KernelConfig
    down: MatmulMxfp8KernelConfig


def _compute_blocking_params(
    H: int,
    B: int,
    I_TP: int,
    tiles_m: int,
    tiles_n: int,
    tiles_k: int,
) -> BlockingParams:
    """Compute valid BlockingParams for the given shape dimensions.

    SHARD_ON_BLOCK partitions whole blocks across cores, so each block's two
    GEMMs run on a single core over the full (unsharded) H / I_TP — the blocking
    math does not divide by num_shards (unlike the backward's SHARD_ON_FREE).

    The M-block factor is effectively multiplied by 4 inside the matmul, so we
    clamp to available tiles // 4 to avoid exceeding the dimension.

    Args:
        tiles_m: Desired TILES_IN_BLOCK_M (1-8 range).
        tiles_n: Desired TILES_IN_BLOCK_N (1-8 range).
        tiles_k: Desired TILES_IN_BLOCK_K (1-8 range).
    """
    # Gate/up: hidden_block[B, H] @ W_gate_up[H, 2*I_TP]
    # M -> B (tile_m=128), N -> I_TP (tile_n=512), K -> H (l_tile_k=512)
    gu_num_b_tiles = math.ceil(B / TILE_M)
    gu_num_i_tiles = math.ceil(I_TP / TILE_N)
    gu_num_k_tiles = math.ceil(H / L_TILE_K)
    gate_up = MatmulMxfp8KernelConfig(
        M=B,
        K=H,
        N=I_TP,
        TILES_IN_BLOCK_M=_clamp_tiles(tiles_m, max(1, gu_num_b_tiles // 4)),
        TILES_IN_BLOCK_N=_clamp_tiles(tiles_n, gu_num_i_tiles),
        TILES_IN_BLOCK_K=_clamp_tiles(tiles_k, gu_num_k_tiles),
    )

    # Down: scaled_intermediate[B, I_TP] @ W_down[I_TP, H]
    # M -> B (tile_m=128), N -> H (tile_n=512), K -> I_TP (l_tile_k=512)
    d_num_b_tiles = math.ceil(B / TILE_M)
    d_num_h_tiles = math.ceil(H / TILE_N)
    d_num_k_tiles = math.ceil(I_TP / L_TILE_K)
    down = MatmulMxfp8KernelConfig(
        M=B,
        K=I_TP,
        N=H,
        TILES_IN_BLOCK_M=_clamp_tiles(tiles_m, max(1, d_num_b_tiles // 4)),
        TILES_IN_BLOCK_N=_clamp_tiles(tiles_n, d_num_h_tiles),
        TILES_IN_BLOCK_K=_clamp_tiles(tiles_k, d_num_k_tiles),
    )

    return BlockingParams(gate_up=gate_up, down=down)


# I_TP=1280 with BLOCK_N=1024 leaves a 256-wide final N-block for the
# K_BY_F gate/up free-axis slice.
_KBYF_RAGGED_BLOCKING = _compute_blocking_params(H=1024, B=512, I_TP=1280, tiles_m=1, tiles_n=2, tiles_k=1)


# The three-metric MXFP8 comparator is shared with the backward suite.
_moe_fwd_comparator = make_moe_validated_comparator


# ============================================================================
# Test parameter grid  (PARAM_NAMES + ABBREVS are imported from the shared module)
# ============================================================================

# fmt: off
# Per-method fast keys: only the (config, method) pairs that add unique
# branch coverage. Keyed by the (routing, orientation) ids of
# test_moe_mxfp8_fwd_bf16_weight_orientation_matrix.
_FAST_ORIENTATION_CELLS_FWD: set[tuple[str, str]] = {
    ("routed", "backward_natural"),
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
}


# ============================================================================
# Blocking sweep test params
# Each entry: [H, T, E, B, TOPK, I_TP, tiles_m, tiles_n, tiles_k]
# Pairwise covering array for (tiles_m, tiles_n, tiles_k) in {2, 4, 8}
# crossed with diverse shapes. _compute_blocking_params clamps per-phase.
# ============================================================================

# fmt: off
BLOCKING_TEST_PARAMS = [
    # H,    T,    E,  B,    TOPK, I_TP,  tm, tn, tk
    # --- B=512 entries ---
    [1024, 1024, 4,  512,  4,    1024,   2,  2,  2],
    [2048, 1024, 4,  512,  2,    1024,   2,  2,  2],
    [2048, 1024, 2,  512,  1,    768,    2,  4,  4],
    [4096, 1024, 4,  512,  2,    384,    2,  4,  4],
    [4096, 1024, 4,  512,  2,    384,    2,  8,  8],
    # --- B=256 entries ---
    [2048, 1024, 4,  256,  2,    1024,   2,  2,  4],
    [2048, 1024, 4,  256,  2,    1024,   4,  4,  8],
    [4096, 1024, 4,  256,  2,    1024,   8,  8,  4],
    [4096, 1024, 4,  256,  2,    384,    4,  4,  8],
    [2048, 1024, 2,  256,  1,    768,    4,  4,  4],
]
# fmt: on


def _build_params(params_list, fast_keys=None):
    """Build pytest params with this suite's fast/xfail/skip dicts applied."""
    return _build_params_common(params_list, fast_keys=fast_keys, skip_params=SKIP_PARAMS, xfail_params=XFAIL_PARAMS)


def _generate_sweep_params(shapes, num_configs_per_shape, seed=42):
    """Generate randomized test params: each shape x num_configs random feature/blocking combos."""
    import random

    params = []
    for shape in shapes:
        H, T, E, B, top_k, I_TP = shape
        rng = random.Random(seed ^ hash(tuple(shape)))

        for _i in range(num_configs_per_shape):
            spill_reload = rng.choice([True, False])
            use_scale_packing = rng.choice([True, False])
            bias = rng.choice([True, False])
            # Pre-quantized weights not yet supported in the forward (see kernel).
            prequantize_weights = False
            clamp_limits = rng.choice(
                [
                    None,
                    ClampLimits(non_linear_clamp_upper_limit=1.0, non_linear_clamp_lower_limit=-1.0),
                    ClampLimits(linear_clamp_upper_limit=0.5, linear_clamp_lower_limit=-0.5),
                    ClampLimits(
                        non_linear_clamp_upper_limit=1.0,
                        non_linear_clamp_lower_limit=-1.0,
                        linear_clamp_upper_limit=0.5,
                        linear_clamp_lower_limit=-0.5,
                    ),
                ]
            )

            tiles_m = rng.randint(1, 8)
            tiles_n = rng.randint(1, 8)
            tiles_k = rng.randint(1, 8)

            blocking = _compute_blocking_params(
                H=H,
                B=B,
                I_TP=I_TP,
                tiles_m=tiles_m,
                tiles_n=tiles_n,
                tiles_k=tiles_k,
            )

            # Independently randomize whether the gate/up checkpoint is saved so the
            # sweep exercises the skip path (checkpoint not computed/stored/returned).
            # Drawn last so the existing feature/tile draws stay stable.
            save_gate_up_proj_act = rng.choice([True, False])

            test_id = (
                f"hid_{H}_tok_{T}_exp_{E}_bs_{B}_k_{top_k}_int_{I_TP}"
                f"_sr{int(spill_reload)}_sp{int(use_scale_packing)}"
                f"_b{int(bias)}_pq{int(prequantize_weights)}"
                f"_tm{tiles_m}_tn{tiles_n}_tk{tiles_k}"
                f"_cg{int(save_gate_up_proj_act)}"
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
                        "spill_reload": spill_reload,
                        "use_scale_packing": use_scale_packing,
                        "bias": bias,
                        "prequantize_weights": prequantize_weights,
                        "clamp_limits": clamp_limits,
                        "blocking_params": blocking,
                        "save_gate_up_proj_act": save_gate_up_proj_act,
                    },
                    id=test_id,
                )
            )
    return params


def _fake_tensor(shape, dtype=nl.bfloat16):
    return SimpleNamespace(shape=shape, dtype=dtype)


def _build_no_indirect_validator_inputs(
    tokens=256,
    hidden=128,
    intermediate=128,
    expert=1,
    block_size=128,
    token_position_shape=(1,),
    block_to_expert_shape=(1, 1),
    weights_k_by_f=False,
):
    gate_up_shape = (expert, hidden, 2, intermediate) if weights_k_by_f else (expert, intermediate, 2, hidden)
    down_shape = (expert, intermediate, hidden) if weights_k_by_f else (expert, hidden, intermediate)
    return {
        "hidden_states": _fake_tensor((tokens, hidden)),
        "gate_up_proj_weight": _fake_tensor(gate_up_shape),
        "down_proj_weight": _fake_tensor(down_shape),
        "token_position_to_id": _fake_tensor(token_position_shape, dtype=nl.int32),
        "block_to_expert": _fake_tensor(block_to_expert_shape, dtype=nl.int32),
        "expert_affinities_masked": _fake_tensor((tokens * expert, 1)),
        "block_size": block_size,
        "single_expert_dense": True,
        "gate_up_weight_orientation": (TensorOrientation.K_BY_F if weights_k_by_f else TensorOrientation.F_BY_K),
        "down_weight_orientation": TensorOrientation.K_BY_F if weights_k_by_f else TensorOrientation.F_BY_K,
    }


# ============================================================================
# single_expert_dense input contract tests
# ============================================================================


def test_moe_mxfp8_fwd_single_expert_dense_builder_contract():
    inputs = build_mxfp8_moe_fwd_inputs(
        tokens=256,
        hidden=128,
        intermediate=128,
        expert=1,
        block_size=128,
        top_k=1,
        single_expert_dense=True,
    )

    config = inputs["config"]
    assert config.execution_mode.is_dense
    assert inputs["token_position_to_id"].shape == (1,)
    assert inputs["block_to_expert"].shape == (1, 1)
    assert inputs["gate_up_proj_weight"].shape[0] == 1
    assert inputs["down_proj_weight"].shape[0] == 1
    assert inputs["expert_affinities_masked"].shape == (256, 1)
    assert not config.is_tensor_update_accumulating
    assert not config.skip_dma.skip_token
    assert not config.skip_dma.skip_weight


@pytest.mark.fast
@pytest.mark.parametrize(
    "override_kwargs, match",
    [
        pytest.param({"expert": 2}, "expert=1", id="multiple_experts"),
        pytest.param({"top_k": 2}, "top_k=1", id="top_k_gt_one"),
        pytest.param({"tokens": 768, "block_size": 512}, "tokens divisible by block_size", id="partial_block"),
    ],
)
def test_moe_mxfp8_fwd_single_expert_dense_input_contract(override_kwargs, match):
    kwargs = {
        "tokens": 1024,
        "hidden": 128,
        "intermediate": 128,
        "expert": 1,
        "block_size": 128,
        "top_k": 1,
        "single_expert_dense": True,
    }
    kwargs.update(override_kwargs)
    with pytest.raises(AssertionError, match=match):
        build_mxfp8_moe_fwd_inputs(**kwargs)


@pytest.mark.fast
@pytest.mark.parametrize(
    "N, num_static_block, has_dynamic, expected",
    [
        # No token count -> fully static, whatever was requested.
        pytest.param(8, None, False, (8, 0), id="no_dynamic"),
        pytest.param(8, 4, False, (8, 0), id="no_dynamic_with_value"),
        # None -> auto: N - num_shards (mirrors the bf16 kernel's N - E).
        pytest.param(8, None, True, (6, 2), id="auto_n8"),
        pytest.param(4, None, True, (2, 2), id="auto_n4"),
        # Auto floors at min(num_shards, N), so short schedules remain in bounds.
        pytest.param(2, None, True, (2, 0), id="auto_n2_floor"),
        pytest.param(1, None, True, (1, 0), id="auto_n1_clamped_to_capacity"),
        pytest.param(3, None, True, (2, 1), id="auto_n3"),
        # Explicit values are clamped to [min(num_shards, N), N]; parity is preserved
        # because an odd static count splits its last block across the cores.
        pytest.param(8, 2, True, (2, 6), id="explicit_min"),
        pytest.param(8, 3, True, (3, 5), id="explicit_odd_kept"),
        pytest.param(8, 5, True, (5, 3), id="explicit_odd_both_odd"),
        pytest.param(8, 8, True, (8, 0), id="explicit_full"),
        pytest.param(8, 99, True, (8, 0), id="explicit_over_n"),
        pytest.param(8, 1, True, (2, 6), id="explicit_below_num_shards"),
        pytest.param(8, 0, True, (2, 6), id="explicit_zero"),
        pytest.param(1, 0, True, (1, 0), id="explicit_n1_clamped_to_capacity"),
    ],
)
def test_moe_mxfp8_fwd_resolve_static_blocks(N, num_static_block, has_dynamic, expected):
    schedule = resolve_blocks(N, block_size=512, num_static_block=num_static_block, has_dynamic=has_dynamic)
    assert (schedule.n_static, schedule.n_dynamic) == expected


@pytest.mark.fast
@pytest.mark.parametrize(
    "N, num_static_block, block_size, expected",
    [
        # Even static prefix: nothing to halve, the loop walks every static block.
        pytest.param(8, 4, 512, (4, False, True), id="even_static"),
        # Odd static prefix: the last block is held back for the half-split.
        pytest.param(8, 3, 512, (2, True, True), id="odd_static_splits"),
        pytest.param(8, 5, 512, (4, True, True), id="odd_static_splits_5"),
        pytest.param(1, 0, 512, (0, True, True), id="single_block_splits"),
        # Three tiles don't halve: neither region can half-split, so the static loop
        # walks all of them and the dynamic region takes the clamped path.
        pytest.param(8, 3, 384, (3, False, False), id="no_split_possible"),
        # No token count at all: fully static. An even count walks every block...
        pytest.param(8, None, 512, (8, False, True), id="static_only"),
        # ...while an odd one halves its last block across the cores, as with a token count.
        pytest.param(9, None, 512, (8, True, True), id="static_only_odd_splits"),
    ],
)
def test_moe_mxfp8_fwd_resolve_blocks_tail_split(N, num_static_block, block_size, expected):
    schedule = resolve_blocks(
        N,
        block_size=block_size,
        num_static_block=num_static_block,
        has_dynamic=num_static_block is not None,
    )
    assert (schedule.static_whole, schedule.split_static_tail, schedule.can_split_halves) == expected


@pytest.mark.fast
@pytest.mark.parametrize(
    "block_size, expected",
    [
        # block_size / 4, / 2 and / 1, rounded up to whole tiles: two tiles for a block
        # that halves across the cores, so the shortened block halves too.
        pytest.param(4096, [1024, 2048, 4096], id="b4096_all_three"),
        pytest.param(2048, [512, 1024, 2048], id="b2048_all_three"),
        pytest.param(1024, [256, 512, 1024], id="b1024_all_three"),
        pytest.param(512, [256, 512], id="b512_quarter_rounds_up"),
        pytest.param(256, [256], id="b256_no_shortening"),
        pytest.param(128, [128], id="b128_no_shortening"),
        pytest.param(8192, [2048, 4096, 8192], id="b8192_all_three"),
        # Not a power of two.
        pytest.param(768, [256, 512, 768], id="b768_rounded_to_two_tiles"),
        pytest.param(1280, [512, 768, 1280], id="b1280_rounded_to_two_tiles"),
        # Three tiles do not halve, so single tiles suffice.
        pytest.param(384, [128, 256, 384], id="b384_unsplit_one_tile"),
    ],
)
def test_moe_mxfp8_fwd_tail_sizes_for(block_size, expected):
    assert tail_sizes_for(block_size) == expected


@pytest.mark.fast
@pytest.mark.parametrize(
    "block_size, remainder, expected",
    [
        # The selected size is the smallest that covers the remainder.
        pytest.param(4096, 1, 1024, id="one_token"),
        pytest.param(4096, 300, 1024, id="small"),
        pytest.param(4096, 1024, 1024, id="exactly_1024"),
        pytest.param(4096, 1025, 2048, id="just_over_1024"),
        pytest.param(4096, 1500, 2048, id="mid"),
        pytest.param(4096, 2048, 2048, id="exactly_2048"),
        pytest.param(4096, 3000, 4096, id="large"),
        pytest.param(2048, 1500, 2048, id="b2048_mid"),
        pytest.param(2048, 300, 512, id="b2048_quarter"),
        pytest.param(512, 100, 256, id="b512_quarter_rounds_up"),
        pytest.param(768, 300, 512, id="b768_half"),
    ],
)
def test_moe_mxfp8_fwd_tail_size_selection(block_size, remainder, expected):
    # Mirrors the device selector: the first candidate >= the remainder wins.
    sizes = tail_sizes_for(block_size)
    assert next(size for size in sizes if remainder <= size) == expected


@pytest.mark.fast
def test_moe_mxfp8_fwd_resolve_blocks_takes_any_whole_tile_block():
    # The dynamic loop divides by the block size, so it need not be a power of two...
    schedule = resolve_blocks(4, block_size=768, num_static_block=2, has_dynamic=True)
    assert (schedule.n_static, schedule.n_dynamic, schedule.tail_sizes) == (2, 2, [256, 512, 768])
    # A block that doesn't halve never splits its single-tile tail across the cores.
    schedule = resolve_blocks(6, block_size=384, num_static_block=2, has_dynamic=True)
    assert (schedule.can_split_halves, schedule.tail_sizes) == (False, [128, 256, 384])
    # ...but it must be whole tiles.
    with pytest.raises(AssertionError, match="block_size must be a positive multiple of 128"):
        resolve_blocks(4, block_size=200, num_static_block=2, has_dynamic=True)


@pytest.mark.fast
@pytest.mark.parametrize(
    "token_offset, n_window, expected_first",
    [
        pytest.param(0, 2, 0, id="zero"),
        pytest.param(700, 4, 1, id="mid_block"),
        pytest.param(1024, 2, 2, id="block_boundary"),
        # The window must stay inside the 8-block buffer.
        pytest.param(3594, 2, 6, id="clamped"),
        pytest.param(1636, 6, 2, id="clamped_wide"),
        # A window wider than the buffer is clamped to it.
        pytest.param(3000, 12, 0, id="window_wider_than_buffer"),
    ],
)
def test_moe_mxfp8_fwd_token_offset_first_block(token_offset, n_window, expected_first):
    assert first_block_for_offset(token_offset, 512, 8, n_window) == expected_first


@pytest.mark.fast
def test_moe_mxfp8_fwd_resolve_blocks_splits_an_odd_static_schedule():
    # An odd static schedule, such as a token-offset window, halves its last block
    # across the cores without a dynamic tail too...
    schedule = resolve_blocks(3, block_size=512)
    assert (schedule.n_static, schedule.split_static_tail, schedule.static_whole) == (3, True, 2)
    # ...unless the block cannot be halved...
    assert not resolve_blocks(3, block_size=384).split_static_tail
    # ...and shard-on-free runs every block on both cores anyway.
    assert not resolve_blocks(3, block_size=512, sharding=BlockSharding.SHARD_ON_FREE).split_static_tail


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"shape": (2,)}, "token_offset shape", marks=pytest.mark.fast, id="shape"),
        pytest.param({"dtype": nl.float32}, "token_offset dtype", marks=pytest.mark.fast, id="dtype"),
        pytest.param(
            {"mode": ExecutionMode.ROUTED_MOE}, "requires ExecutionMode.DENSE_MOE", marks=pytest.mark.fast, id="routed"
        ),
        pytest.param(
            {"num_valid_tokens": (2,)},
            r"num_valid_tokens with a \[1\] token_offset must be \[1\]",
            marks=pytest.mark.fast,
            id="count_shape",
        ),
        pytest.param({"window": None}, "needs config.num_static_block", id="no_window"),
        pytest.param({"window": 0}, "needs config.num_static_block", marks=pytest.mark.fast, id="empty_window"),
    ],
)
def test_moe_mxfp8_fwd_token_offset_contract(overrides, match):
    config = MXFP8MOEFwdConfig(
        execution_mode=overrides.get("mode", ExecutionMode.DENSE_MOE),
        num_static_block=overrides.get("window", 4),
    )
    token_offset = _fake_tensor(overrides.get("shape", (1,)), overrides.get("dtype", nl.int32))
    count_shape = overrides.get("num_valid_tokens")
    num_valid_tokens = _fake_tensor(count_shape, nl.int32) if count_shape else None
    with pytest.raises(AssertionError, match=match):
        validate_token_offset(token_offset, num_valid_tokens, config)


@pytest.mark.parametrize("window", [1, 8, 12], ids=["one_block", "whole_buffer", "wider_than_buffer"])
def test_moe_mxfp8_fwd_token_offset_contract_accepts_window(window):
    # Windows wider than the buffer are clamped to N by the kernel.
    config = MXFP8MOEFwdConfig(execution_mode=ExecutionMode.DENSE_MOE, num_static_block=window)
    validate_token_offset(_fake_tensor((1,), nl.int32), None, config)
    # A dynamic tail from the offset takes the rows from it as num_valid_tokens.
    validate_token_offset(_fake_tensor((1,), nl.int32), _fake_tensor((1,), nl.int32), config)


def test_moe_mxfp8_fwd_num_valid_tokens_accepts_routed():
    config = MXFP8MOEFwdConfig(execution_mode=ExecutionMode.ROUTED_MOE, reuse_spilled_weights=False)
    _validate_kernel_options(config=config, num_valid_tokens=_fake_tensor((1,), nl.int32))


@pytest.mark.parametrize(
    "shape, dtype, match",
    [
        pytest.param((8,), nl.int32, r"must be \[1\]", id="wrong_length"),
        pytest.param((1, 1), nl.int32, r"must be \[1\]", id="wrong_rank", marks=pytest.mark.fast),
        pytest.param((1,), nl.float32, "must be int32", id="wrong_dtype", marks=pytest.mark.fast),
    ],
)
def test_moe_mxfp8_fwd_num_valid_tokens_shape_contract(shape, dtype, match):
    kwargs = _build_no_indirect_validator_inputs(tokens=1024, block_size=128)
    kwargs["num_valid_tokens"] = _fake_tensor(shape, dtype)
    with pytest.raises(AssertionError, match=match):
        _validate_inputs_and_derive_dims(**kwargs)


@pytest.mark.fast
def test_moe_mxfp8_fwd_num_valid_tokens_accepts_scalar():
    kwargs = _build_no_indirect_validator_inputs(tokens=1024, block_size=128)
    kwargs["num_valid_tokens"] = _fake_tensor((1,), nl.int32)
    assert _validate_inputs_and_derive_dims(**kwargs)[4] == 8


def test_moe_mxfp8_fwd_num_valid_tokens_allows_single_dynamic_block():
    kwargs = _build_no_indirect_validator_inputs(tokens=512, block_size=512)
    kwargs["num_valid_tokens"] = _fake_tensor((1,), nl.int32)
    assert _validate_inputs_and_derive_dims(**kwargs)[4] == 1


@pytest.mark.fast
def test_moe_mxfp8_fwd_static_single_block_must_halve_into_tiles():
    # The single block is split across the cores, so it needs an even tile count.
    assert _validate_inputs_and_derive_dims(**_build_no_indirect_validator_inputs(tokens=512, block_size=512))[4] == 1
    with pytest.raises(AssertionError, match="halves into whole tiles"):
        _validate_inputs_and_derive_dims(**_build_no_indirect_validator_inputs(tokens=384, block_size=384))


@pytest.mark.fast(cases=[{"activation_type": ActFnType.SiLU}])
@pytest.mark.parametrize("activation_type", [ActFnType.SiLU, ActFnType.Swish])
def test_moe_mxfp8_fwd_accepts_silu_and_swish(activation_type):
    _validate_kernel_options(config=MXFP8MOEFwdConfig(activation_type=activation_type))


@pytest.mark.fast
def test_moe_mxfp8_fwd_rejects_other_activations():
    with pytest.raises(AssertionError, match="supports ActFnType.SiLU and ActFnType.Swish"):
        _validate_kernel_options(config=MXFP8MOEFwdConfig(activation_type=ActFnType.GELU))


_BIAS_FLAG_MATCH = "must be provided exactly when config.bias=True"
_BIAS_ROUTED_MATCH = "only supported in routed MoE"


@pytest.mark.parametrize(
    "config_bias, gate_up_bias, down_bias, execution_mode, match",
    [
        pytest.param(True, False, False, ExecutionMode.ROUTED_MOE, _BIAS_FLAG_MATCH, id="flag_without_tensors"),
        pytest.param(
            True,
            True,
            False,
            ExecutionMode.ROUTED_MOE,
            _BIAS_FLAG_MATCH,
            marks=pytest.mark.fast,
            id="flag_without_down",
        ),
        pytest.param(False, True, True, ExecutionMode.ROUTED_MOE, _BIAS_FLAG_MATCH, id="tensors_without_flag"),
        # The backward has bias gradients only for routed MoE.
        pytest.param(True, True, True, ExecutionMode.DENSE_MOE, _BIAS_ROUTED_MATCH, id="dense_moe"),
        pytest.param(True, True, True, ExecutionMode.MLP, _BIAS_ROUTED_MATCH, id="mlp_mode"),
    ],
)
def test_moe_mxfp8_fwd_bias_option_contract(config_bias, gate_up_bias, down_bias, execution_mode, match):
    # Routed rejects the dense-only defaults before the bias checks run.
    config = MXFP8MOEFwdConfig(
        bias=config_bias, execution_mode=execution_mode, fast_dma_transpose=False, reuse_spilled_weights=False
    )
    with pytest.raises(AssertionError, match=match):
        _validate_kernel_options(
            config=config,
            gate_and_up_proj_bias=_fake_tensor((1, 2, 128)) if gate_up_bias else None,
            down_proj_bias=_fake_tensor((1, 128)) if down_bias else None,
        )


@pytest.mark.parametrize(
    "gate_up_shape, down_shape, dtype, match",
    [
        pytest.param((1, 2, 128), (1, 128), nl.bfloat16, None, id="valid"),
        pytest.param((1, 128, 2), (1, 128), nl.bfloat16, "gate_and_up_proj_bias shape", id="gate_up_transposed"),
        # The BF16 kernel's [E, 1, H] down bias is rejected: this kernel takes [E, H].
        pytest.param(
            (1, 2, 128),
            (1, 1, 128),
            nl.bfloat16,
            "down_proj_bias shape",
            marks=pytest.mark.fast,
            id="down_bf16_kernel_layout",
        ),
        pytest.param(
            (1, 2, 128), (1, 128), nl.float32, "dtype must match hidden_states", marks=pytest.mark.fast, id="fp32_bias"
        ),
    ],
)
def test_moe_mxfp8_fwd_bias_shape_contract(gate_up_shape, down_shape, dtype, match):
    kwargs = _build_no_indirect_validator_inputs(tokens=256, hidden=128, intermediate=128, block_size=128)
    kwargs["gate_and_up_proj_bias"] = _fake_tensor(gate_up_shape, dtype)
    kwargs["down_proj_bias"] = _fake_tensor(down_shape, dtype)
    if match is None:
        assert _validate_inputs_and_derive_dims(**kwargs) == (256, 128, 128, 1, 2)
        return
    with pytest.raises(AssertionError, match=match):
        _validate_inputs_and_derive_dims(**kwargs)


def test_moe_mxfp8_fwd_single_expert_dense_validator_derives_contiguous_blocks():
    assert _validate_inputs_and_derive_dims(**_build_no_indirect_validator_inputs(tokens=512, block_size=256)) == (
        512,
        128,
        128,
        1,
        2,
    )


@pytest.mark.fast
def test_moe_mxfp8_fwd_kbyf_validator_derives_dims():
    assert _validate_inputs_and_derive_dims(
        **_build_no_indirect_validator_inputs(
            tokens=512,
            block_size=256,
            hidden=128,
            intermediate=256,
            weights_k_by_f=True,
        )
    ) == (512, 128, 256, 1, 2)


@pytest.mark.fast
def test_moe_mxfp8_fwd_kbyf_rejects_forward_natural_shapes():
    kwargs = _build_no_indirect_validator_inputs(
        tokens=512,
        block_size=256,
        hidden=128,
        intermediate=256,
    )
    kwargs["gate_up_weight_orientation"] = TensorOrientation.K_BY_F
    kwargs["down_weight_orientation"] = TensorOrientation.K_BY_F
    with pytest.raises(AssertionError, match="must match backward-natural"):
        _validate_inputs_and_derive_dims(**kwargs)


def test_moe_mxfp8_fwd_kbyf_builder_emits_backward_natural_weights():
    inputs = build_mxfp8_moe_fwd_inputs(
        tokens=512,
        hidden=384,
        intermediate=256,
        expert=1,
        block_size=256,
        top_k=1,
        single_expert_dense=True,
        weights_k_by_f=True,
    )
    assert inputs["gate_up_proj_weight"].shape == (1, 384, 2, 256)
    assert inputs["down_proj_weight"].shape == (1, 256, 384)
    assert inputs["config"].gate_up_weight_td.orientation == TensorOrientation.K_BY_F
    assert inputs["config"].down_weight_td.orientation == TensorOrientation.K_BY_F


@pytest.mark.parametrize("hidden, intermediate", [(672, 160), (1056, 96), (96, 1504)])
def test_moe_mxfp8_fwd_1x32_validator_accepts_div32_dims(hidden, intermediate):
    kwargs = _build_no_indirect_validator_inputs(tokens=1024, hidden=hidden, intermediate=intermediate, block_size=512)
    kwargs["quant_scheme"] = QuantScheme._1x32
    assert _validate_inputs_and_derive_dims(**kwargs) == (1024, hidden, intermediate, 1, 2)


@pytest.mark.fast(cases=[{"hidden": 672, "intermediate": 160}])
@pytest.mark.parametrize("hidden, intermediate", [(672, 160), (96, 416)])
def test_moe_mxfp8_fwd_routed_1x32_validator_accepts_div32_dims(hidden, intermediate):
    kwargs = _build_no_indirect_validator_inputs(
        tokens=512,
        hidden=hidden,
        intermediate=intermediate,
        expert=2,
        block_size=256,
        token_position_shape=(1024,),
        block_to_expert_shape=(4, 1),
    )
    kwargs["single_expert_dense"] = False
    kwargs["quant_scheme"] = QuantScheme._1x32
    assert _validate_inputs_and_derive_dims(**kwargs) == (512, hidden, intermediate, 2, 4)


@pytest.mark.parametrize("hidden, intermediate", [(672, 160), (1056, 96), (96, 1504)])
def test_moe_mxfp8_fwd_wrapx_fast_dgt_validator_accepts_div32_dims(hidden, intermediate):
    kwargs = _build_no_indirect_validator_inputs(tokens=1024, hidden=hidden, intermediate=intermediate, block_size=512)
    kwargs["quant_scheme"] = QuantScheme.WRAPX
    kwargs["wrapx_fast_dgt"] = True
    assert _validate_inputs_and_derive_dims(**kwargs) == (1024, hidden, intermediate, 1, 2)


@pytest.mark.parametrize(
    "swizzle_mode, orientation, prequantized, is_dense, expected",
    [
        pytest.param(SwizzleMode.DGT, TensorOrientation.F_BY_K, False, True, False, id="dgt"),
        pytest.param(SwizzleMode.PE, TensorOrientation.F_BY_K, False, True, True, id="pe_dense"),
        pytest.param(SwizzleMode.PE, TensorOrientation.F_BY_K, False, False, True, id="pe_routed_f_by_k"),
        # Routed K_BY_F WRAPX weights are rebuilt as F_BY_K DGT before the block loop.
        pytest.param(SwizzleMode.PE, TensorOrientation.K_BY_F, False, False, False, id="pe_routed_k_by_f"),
        pytest.param(SwizzleMode.PE, TensorOrientation.K_BY_F, False, True, True, id="pe_dense_k_by_f"),
        pytest.param(SwizzleMode.PE, TensorOrientation.K_BY_F, True, True, False, id="prequantized"),
    ],
)
def test_moe_mxfp8_fwd_loads_bf16_weight_via_pe(swizzle_mode, orientation, prequantized, is_dense, expected):
    config_td = TensorDescriptor(swizzle_mode=swizzle_mode, orientation=orientation, quant_scheme=QuantScheme.WRAPX)
    weight_scales = cast(nl.NkiTensor, object()) if prequantized else None
    assert _loads_bf16_weight_via_pe(config_td, weight_scales, is_dense) == expected


@pytest.mark.parametrize(
    "overrides, gate_up_swizzle, down_swizzle, expected",
    [
        pytest.param({}, SwizzleMode.DGT, SwizzleMode.DGT, True, id="dgt"),
        pytest.param({}, SwizzleMode.PE, SwizzleMode.DGT, False, marks=pytest.mark.fast, id="pe_gate_up"),
        pytest.param({}, SwizzleMode.DGT, SwizzleMode.PE, False, marks=pytest.mark.fast, id="pe_down"),
        pytest.param({"fast_dma_transpose": False}, SwizzleMode.DGT, SwizzleMode.DGT, False, id="no_fast_dma"),
    ],
)
def test_moe_mxfp8_fwd_wrapx_operands_fast_dgt(overrides, gate_up_swizzle, down_swizzle, expected):
    phase = MatmulMxfp8KernelConfig(M=0, K=0, N=0)
    phase.quant_scheme = QuantScheme.WRAPX
    config = MXFP8MOEFwdConfig(
        gate_up_config=phase, down_config=copy_config(phase), execution_mode=ExecutionMode.DENSE_MOE, **overrides
    )
    tds = [
        TensorDescriptor(swizzle_mode=mode, orientation=TensorOrientation.F_BY_K, quant_scheme=QuantScheme.WRAPX)
        for mode in (gate_up_swizzle, down_swizzle)
    ]
    assert _wrapx_operands_fast_dgt(config, tds[0], tds[1], None, None) == expected


@pytest.mark.parametrize(
    "hidden, intermediate, match",
    [
        pytest.param(656, 160, "H=656 must be divisible by 32", id="h"),
        pytest.param(672, 144, "I_TP=144 must be divisible by 32", id="itp"),
    ],
)
def test_moe_mxfp8_fwd_wrapx_fast_dgt_validator_rejects_non_div32_dims(hidden, intermediate, match):
    kwargs = _build_no_indirect_validator_inputs(tokens=1024, hidden=hidden, intermediate=intermediate, block_size=512)
    kwargs["quant_scheme"] = QuantScheme.WRAPX
    kwargs["wrapx_fast_dgt"] = True
    with pytest.raises(AssertionError, match=match):
        _validate_inputs_and_derive_dims(**kwargs)


@pytest.mark.parametrize(
    "hidden, intermediate, quant_scheme, match",
    [
        pytest.param(656, 160, QuantScheme._1x32, "H=656 must be divisible by 32", marks=pytest.mark.fast, id="1x32_h"),
        pytest.param(672, 144, QuantScheme._1x32, "I_TP=144 must be divisible by 32", id="1x32_itp"),
        pytest.param(672, 256, QuantScheme.WRAPX, "H=672 must be divisible by 128", id="wrapx_h"),
        pytest.param(
            512, 160, QuantScheme.WRAPX, "I_TP=160 must be divisible by 128", marks=pytest.mark.fast, id="wrapx_itp"
        ),
    ],
)
def test_moe_mxfp8_fwd_validator_alignment_per_quant_scheme(hidden, intermediate, quant_scheme, match):
    kwargs = _build_no_indirect_validator_inputs(tokens=1024, hidden=hidden, intermediate=intermediate, block_size=512)
    kwargs["quant_scheme"] = quant_scheme
    with pytest.raises(AssertionError, match=match):
        _validate_inputs_and_derive_dims(**kwargs)


@pytest.mark.fast
@pytest.mark.parametrize(
    "override_kwargs, match",
    [
        pytest.param(
            {
                "gate_up_proj_weight": _fake_tensor((2, 128, 2, 128)),
                "down_proj_weight": _fake_tensor((2, 128, 128)),
                "expert_affinities_masked": _fake_tensor((512, 1)),
            },
            "requires exactly one expert weight",
            id="multiple_expert_weights",
        ),
        pytest.param(
            {"token_position_to_id": _fake_tensor((256,), dtype=nl.int32)},
            "dummy token_position_to_id shape",
            id="non_dummy_token_position",
        ),
        pytest.param(
            {"block_to_expert": _fake_tensor((2, 1), dtype=nl.int32)},
            "dummy block_to_expert shape",
            id="non_dummy_block_to_expert",
        ),
        pytest.param(
            {
                "hidden_states": _fake_tensor((384, 128)),
                "expert_affinities_masked": _fake_tensor((384, 1)),
                "block_size": 256,
            },
            "T to be divisible by block_size",
            id="partial_block",
        ),
    ],
)
def test_moe_mxfp8_fwd_single_expert_dense_kernel_contract(override_kwargs, match):
    kwargs = _build_no_indirect_validator_inputs()
    kwargs.update(override_kwargs)
    with pytest.raises(AssertionError, match=match):
        _validate_inputs_and_derive_dims(**kwargs)


@pytest.mark.fast
def test_moe_mxfp8_fwd_prequant_mismatched_weight_scheme_rejected():
    # gate/up and down share one x4 swizzle scheme (the phase-config quant_scheme, which
    # drives the single on-the-fly activation load); supplying weight TDs whose quant_scheme
    # disagrees with it must fail loudly. The entry resolves the scheme (and asserts) before
    # any device work, so a direct call with dummy tensors exercises the check.
    config = MXFP8MOEFwdConfig(
        gate_up_weight_td=TensorDescriptor(quant_scheme=QuantScheme.WRAPX),
        down_weight_td=TensorDescriptor(quant_scheme=QuantScheme._1x32),
    )
    with pytest.raises(AssertionError, match="quant_scheme must match"):
        blockwise_mm_fwd_mxfp8(
            hidden_states=_fake_tensor((256, 128)),
            expert_affinities_masked=_fake_tensor((256, 1)),
            gate_up_proj_weight=_fake_tensor((1, 64, 128), dtype=nl.float8_e4m3fn_x4),
            down_proj_weight=_fake_tensor((1, 32, 128), dtype=nl.float8_e4m3fn_x4),
            token_position_to_id=_fake_tensor((1,), dtype=nl.int32),
            block_to_expert=_fake_tensor((1, 1), dtype=nl.int32),
            config=config,
            gate_up_weight_scales=_fake_tensor((1, 8, 128)),
            down_weight_scales=_fake_tensor((1, 8, 128)),
        )


@pytest.mark.parametrize("field", ["gate_up_weight_td", "down_weight_td"])
@pytest.mark.parametrize(
    "weight_td, match",
    [
        pytest.param(
            TensorDescriptor(swizzle_mode=SwizzleMode.PE),
            "requires swizzle_mode=SwizzleMode.DGT",
            marks=pytest.mark.fast(cases=[{"field": "down_weight_td"}]),
            id="pe_loader_check",
        ),
        pytest.param(
            TensorDescriptor(quant_scheme=QuantScheme._1x32),
            "quant_scheme must match",
            marks=pytest.mark.fast(cases=[{"field": "gate_up_weight_td"}]),
            id="1x32_scheme_check",
        ),
        pytest.param(
            TensorDescriptor(orientation=TensorOrientation.K_BY_F, quant_scheme=QuantScheme._1x32),
            "quant_scheme must match",
            id="1x32_k_by_f_scheme_check",
        ),
    ],
)
def test_moe_mxfp8_fwd_routed_bf16_weight_rejects_non_dgt_loader(field, weight_td, match):
    # With routed WRAPX phase configs the entry must reject, before any device work:
    # - *_loader_check: a PE weight TD (the routed weight-loader check: the wrapX PE loader
    #   ignores the per-expert offset, so every block would read expert 0's weights; DGT and
    #   DGT_FAST apply it).
    # - *_scheme_check: a 1x32 weight TD (the check that a weight TD carries the phase
    #   quant_scheme; it would contract against WRAPX activations).
    config = MXFP8MOEFwdConfig(
        execution_mode=ExecutionMode.ROUTED_MOE,
        fast_dma_transpose=False,
        reuse_spilled_weights=False,
        gate_up_config=MatmulMxfp8KernelConfig(M=0, K=0, N=0, quant_scheme=QuantScheme.WRAPX),
        down_config=MatmulMxfp8KernelConfig(M=0, K=0, N=0, quant_scheme=QuantScheme.WRAPX),
    )
    setattr(config, field, weight_td)
    with pytest.raises(AssertionError, match=match):
        blockwise_mm_fwd_mxfp8(
            hidden_states=_fake_tensor((256, 128)),
            expert_affinities_masked=_fake_tensor((512, 1)),
            gate_up_proj_weight=_fake_tensor((2, 128, 2, 128)),
            down_proj_weight=_fake_tensor((2, 128, 128)),
            token_position_to_id=_fake_tensor((512,), dtype=nl.int32),
            block_to_expert=_fake_tensor((4, 1), dtype=nl.int32),
            block_size=128,
            config=config,
        )


@pytest.mark.parametrize(
    "weight_td",
    [
        pytest.param(None, id="default"),
        pytest.param(TensorDescriptor(quant_scheme=QuantScheme._1x32, swizzle_mode=SwizzleMode.PE), id="1x32_pe"),
        pytest.param(
            TensorDescriptor(orientation=TensorOrientation.K_BY_F, quant_scheme=QuantScheme._1x32), id="1x32_k_by_f"
        ),
    ],
)
def test_moe_mxfp8_fwd_routed_1x32_bf16_weights_accepted(weight_td):
    # The 1x32 loader applies the routed expert offset (f_scalar_offset), so routed 1x32 phase
    # configs pass with the kernel-built or a matching 1x32 PE weight descriptor.
    config = MXFP8MOEFwdConfig(
        execution_mode=ExecutionMode.ROUTED_MOE,
        fast_dma_transpose=False,
        reuse_spilled_weights=False,
        gate_up_config=MatmulMxfp8KernelConfig(M=0, K=0, N=0, quant_scheme=QuantScheme._1x32),
        down_config=MatmulMxfp8KernelConfig(M=0, K=0, N=0, quant_scheme=QuantScheme._1x32),
        gate_up_weight_td=weight_td,
        down_weight_td=weight_td,
    )
    assert config.quant_scheme == QuantScheme._1x32
    _validate_kernel_options(config=config)


# ============================================================================
# Test class
# ============================================================================


@pytest_test_metadata(name="MoE MXFP8 Blockwise MatMul FWD Validated")
@pytest_marks(["moe_mxfp8", "moe", "blockwise_mm_fwd", "mxfp8", "validated"])
@pytest.mark.platforms(exclude=[common_dataclasses.Platforms.TRN1, common_dataclasses.Platforms.TRN2])
@final
class TestMoeMxfp8BlockwiseMatMulFwdValidated:
    """Integration tests for MXFP8 MoE forward pass with three-metric validation."""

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
        blocking_params=None,
        spill_reload: bool = False,
        reuse_spilled_weights: bool = False,
        use_scale_packing: bool = False,
        fast_dma_transpose: bool = False,
        # The suite's baseline cells run WRAPX; *_1x32 and *_default_config cells cover _1x32.
        quant_scheme: QuantScheme = QuantScheme.WRAPX,
        bias: bool = False,
        clamp_limits=None,
        prequantize_weights: bool = False,
        save_gate_up_proj_act=True,
        single_expert_dense: bool = False,
        weights_k_by_f: bool = False,
        gate_up_weight_orientation: Optional[TensorOrientation] = None,
        down_weight_orientation: Optional[TensorOrientation] = None,
        omit_config: bool = False,
        omit_block_size: bool = False,
        omit_phase_configs: bool = False,
        num_valid_tokens: Optional[int] = None,
        num_static_block=None,
        token_offset: Optional[int] = None,
        num_window_tokens: int = 0,
        activation_type: ActFnType = ActFnType.SiLU,
        phase_block_configs: Optional[dict] = None,
        input_transform=None,
        accumulation_dtype=nl.float32,
    ):
        T = tokens
        H = hidden
        I_TP = intermediate
        E = expert

        build_kwargs = {
            "tokens": T,
            "hidden": H,
            "intermediate": I_TP,
            "expert": E,
            "block_size": block_size,
            "top_k": top_k,
            "blocking_params": blocking_params,
            "spill_reload": spill_reload,
            "reuse_spilled_weights": reuse_spilled_weights,
            "use_scale_packing": use_scale_packing,
            "fast_dma_transpose": fast_dma_transpose,
            "quant_scheme": quant_scheme,
            "prequantize_weights": prequantize_weights,
            "bias": bias,
            "clamp_limits": clamp_limits,
            "save_gate_up_proj_act": save_gate_up_proj_act,
            "single_expert_dense": single_expert_dense,
            "weights_k_by_f": weights_k_by_f,
            "gate_up_weight_orientation": gate_up_weight_orientation,
            "down_weight_orientation": down_weight_orientation,
            "num_valid_tokens": num_valid_tokens,
            "num_static_block": num_static_block,
            "token_offset": token_offset,
            "num_window_tokens": num_window_tokens,
            "activation_type": activation_type,
            "phase_block_configs": phase_block_configs,
        }

        assert not (prequantize_weights and input_transform), "input_transform is not applied to prequantized inputs"  # noqa: S101
        if prequantize_weights:
            kernel_inputs, orig_gate_up_weight, orig_down_weight = build_mxfp8_moe_fwd_inputs(**build_kwargs)
            # Drop config / block_size so the kernel falls back to its own defaults
            # (config -> MXFP8MOEFwdConfig(), block_size -> 4096). Passing scales still
            # auto-selects the pre-quantized path, and the default config resolves to
            # 1x32 + scale packing on the single_expert_dense path.
            if omit_config:
                del kernel_inputs["config"]
            if omit_block_size:
                del kernel_inputs["block_size"]
            if omit_phase_configs:
                kernel_inputs["config"].gate_up_config = kernel_inputs["config"].down_config = None

            @functools.wraps(blockwise_mm_fwd_mxfp8_torch_ref)
            def _pq_torch_ref(**kwargs):
                kwargs["gate_up_proj_weight"] = torch.from_numpy(orig_gate_up_weight.astype(np.float32))
                kwargs["down_proj_weight"] = torch.from_numpy(orig_down_weight.astype(np.float32))
                return blockwise_mm_fwd_mxfp8_torch_ref(**kwargs)

            def input_gen(_):
                return kernel_inputs

            torch_ref = torch_ref_wrapper(_pq_torch_ref)
        else:

            def input_gen(_):
                inputs = build_mxfp8_moe_fwd_inputs(**build_kwargs)
                # Drop config / block_size so the kernel falls back to its own
                # defaults (config -> MXFP8MOEFwdConfig(), block_size -> 4096). The
                # torch ref mirrors the same defaults, so kernel and golden agree.
                if omit_config:
                    del inputs["config"]
                if omit_block_size:
                    del inputs["block_size"]
                if omit_phase_configs:
                    inputs["config"].gate_up_config = inputs["config"].down_config = None
                if input_transform is not None:
                    input_transform(inputs)
                if "config" in inputs:
                    inputs["config"].accumulation_dtype = accumulation_dtype
                return inputs

            torch_ref = torch_ref_wrapper(blockwise_mm_fwd_mxfp8_torch_ref)

        # Output names match the kernel's positional outputs (and the torch ref's
        # dict keys); each checkpoint is present only when its save flag is set.
        output_shapes = {
            "output_hidden_states": ((T, H), bfloat16),
        }
        N_blocks = self._n_blocks(T, top_k, E, block_size)
        if save_gate_up_proj_act:
            gate_up_ckpt_shape = (N_blocks, 2, block_size, I_TP)
            output_shapes["gate_up_proj_act_checkpoint_T"] = (gate_up_ckpt_shape, bfloat16)

        def output_tensors(kernel_input):
            return {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in output_shapes.items()}

        # Rows past the effective valid-token count are undefined. Checkpoint blocks in
        # the static prefix are always produced, and the dynamic prefix includes the
        # occupied blocks, except the rows past a shortened final block's size.
        active_prefix: Optional[dict[str, Any]] = None
        if num_valid_tokens is not None:
            if single_expert_dense:
                rows = T
                effective_valid_tokens = min(num_valid_tokens, T)
                active_prefix = {"output_hidden_states": effective_valid_tokens}
            else:
                # Routed counts token_position_to_id rows, and writes every output row.
                rows = N_blocks * block_size
                effective_valid_tokens = min(routed_valid_rows(T, top_k, E, block_size, num_valid_tokens), rows)
                active_prefix = {}
            if save_gate_up_proj_act:
                produced_blocks, shortened_rows = _dynamic_checkpoint_extent(
                    rows, block_size, effective_valid_tokens, num_static_block
                )
                written = np.zeros(output_shapes["gate_up_proj_act_checkpoint_T"][0], dtype=bool)
                written[:produced_blocks] = True
                if shortened_rows is not None:
                    written[produced_blocks - 1, :, shortened_rows:, :] = False
                active_prefix["gate_up_proj_act_checkpoint_T"] = written
        # A token offset writes only the caller's rows inside its static window, and the
        # window's checkpoint slots.
        if token_offset is not None:
            assert num_static_block is not None, "token_offset requires num_static_block"
            active_prefix = {"output_hidden_states": slice(token_offset, token_offset + num_window_tokens)}
            if save_gate_up_proj_act:
                window = min(num_static_block, N_blocks)
                first_block = first_block_for_offset(token_offset, block_size, N_blocks, window)
                active_prefix["gate_up_proj_act_checkpoint_T"] = slice(first_block, first_block + window)

        lnc_count = 2 if run_with_lnc2 else 1
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=blockwise_mm_fwd_mxfp8,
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
            custom_comparator=_moe_fwd_comparator(output_shapes, active_prefix),
        )

    def test_moe_mxfp8_fwd_top_k_sum_accumulates_in_fp32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        accumulation_dtype=nl.float32,
    ):
        """The top-k output sum and the cross-core slab reduce keep small expert contributions.

        Blocks alternate between the cores (block e runs on core e % 2), so mirroring
        expert 0 by 1 and 2 by 3 leaves core 0's slab at A + C + s4 and core 1's at
        -A - C + s5. A BF16 slab or a BF16 reduce rounds s4 and s5 away; the golden
        is s4 + s5.
        """
        T = 512

        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=512,
            tokens=T,
            expert=CANCELLING_EXPERTS,
            block_size=512,
            top_k=CANCELLING_EXPERTS,
            intermediate=256,
            input_transform=lambda inputs: mirror_cancelling_experts(inputs, T, pairs=((0, 1), (2, 3)), scale=1024.0),
            accumulation_dtype=accumulation_dtype,
        )

    @pytest.mark.xfail(strict=True, reason="BF16 top-k accumulation rounds the small experts' contributions away")
    def test_moe_mxfp8_fwd_top_k_sum_bf16_accumulation_rounds(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        trace_mode: common_dataclasses.TraceMode,
    ):
        """accumulation_dtype=nl.bfloat16 restores BF16 top-k sums, so the FP32 test fails."""
        if trace_mode in _NO_NUMERICS_MODES:
            pytest.skip("Only meaningful when outputs are compared against the golden")
        self.test_moe_mxfp8_fwd_top_k_sum_accumulates_in_fp32(
            test_manager, platform_target, accumulation_dtype=nl.bfloat16
        )

    @staticmethod
    def _n_blocks(T, top_k, E, B):
        """Match the kernel's block count: N = ceil((T*top_k - (E-1)) / B) + (E-1)."""
        return math.ceil((T * top_k - (E - 1)) / B) + E - 1

    # ------------------------------------------------------------------
    # Test: all feature configs over a spread of shapes
    # ------------------------------------------------------------------

    # fmt: off
    _ALL_FEATURES = [
        # H,     T,     E,  B,    TOPK, I_TP
        # E=1, TopK=1
        [128,   1024,  1,  128,  1,    128],
        [384,   512,   1,  256,  1,    256],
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

    _FEATURE_CONFIGS = [
        pytest.param({}, id="baseline"),
        pytest.param({"use_scale_packing": True}, id="scale_packing"),
        pytest.param({"spill_reload": True}, id="spill_reload"),
        pytest.param({"bias": True}, id="bias"),
        # Fast DGT on the routed WRAPX operands; weights take their expert as an F-row offset.
        pytest.param({"fast_dma_transpose": True}, id="fast_dgt"),
        pytest.param(
            {
                "clamp_limits": ClampLimits(
                    non_linear_clamp_upper_limit=1.0,
                    non_linear_clamp_lower_limit=-1.0,
                    linear_clamp_upper_limit=0.5,
                    linear_clamp_lower_limit=-0.5,
                )
            },
            id="clamp",
        ),
        # Pre-quantized weights are NOT folded into this shape spread: _ALL_FEATURES
        # includes square (H == I_TP) shapes, which the pre-quantized down path does
        # not yet handle (see _PREQUANT_NO_INDIRECT_PARAMS). Pre-quantized coverage
        # lives in the dedicated test_moe_mxfp8_fwd_prequantized_single_expert_dense (E=1,
        # the deployment path) and test_moe_mxfp8_fwd_prequantized_routed (E>1) methods.
        pytest.param(
            {"save_gate_up_proj_act": False},
            id="no_gate_up_ckpt",
        ),
    ]

    _NO_INDIRECT_LOAD_PARAMS = [
        pytest.param(128, 1024, 1, 128, 1, 128, {}, id="b128_baseline"),
        pytest.param(
            384,
            512,
            1,
            256,
            1,
            256,
            {"use_scale_packing": True},
            id="b256_scale_packing",
        ),
        pytest.param(
            1024,
            1024,
            1,
            512,
            1,
            384,
            {"spill_reload": True},
            id="b512_spill_reload",
        ),
        pytest.param(
            2048,
            1024,
            1,
            128,
            1,
            512,
            {
                "clamp_limits": ClampLimits(
                    non_linear_clamp_upper_limit=1.0,
                    non_linear_clamp_lower_limit=-1.0,
                    linear_clamp_upper_limit=0.5,
                    linear_clamp_lower_limit=-0.5,
                ),
            },
            marks=[
                pytest.mark.fast,
                pytest.mark.keep_fast(
                    reason="only fast row on the DGT load path whose RHS block exceeds the transpose cap: "
                    "down N=2048 loads as two 1024-wide groups"
                ),
            ],
            id="clamp",
        ),
        # Odd-N (N = T // B odd) exercises the LNC2 split-tail path on the
        # contiguous single-expert path. B>=256 splits the tail across cores;
        # B=128 falls back to plain round-robin (B/2=64 not TILE_M-aligned).
        pytest.param(1024, 1280, 1, 256, 1, 384, {}, id="b256_N5_split"),
        pytest.param(2048, 1536, 1, 512, 1, 256, {"spill_reload": True, "use_scale_packing": True}, id="b512_N3_split"),
        pytest.param(1024, 1152, 1, 128, 1, 256, {}, id="b128_N9_no_split"),
        # reuse_spilled_weights: carry the quantized weight spill buffers across the
        # block loop so only the first block each core owns loads+quantizes the
        # weights. Requires single_expert_dense (E=1) and a phase that spills. Each
        # config MUST match its reuse-off counterpart exactly (reuse replays the
        # spilled bytes, so a delta is a real bug). Auto-gen tiling puts these on
        # NUM_M_BLOCKS == NUM_N_BLOCKS == 1, so the in-block reload never fires and
        # cross-block reuse is what makes spilling pay off; see the blocking test for
        # the multi-M-block case.
        #
        # N=4 -> 2 blocks per core, so the second block reads the cache.
        pytest.param(
            1024,
            2048,
            1,
            512,
            1,
            512,
            {"spill_reload": True, "reuse_spilled_weights": True},
            id="b512_N4_reuse",
        ),
        # Odd N=3 + split tail: the tail half-block reads a cache populated by the
        # full-block loop and must not be thrown off by its halved B (weight buffers
        # are sized by H / I_TP only, never B).
        pytest.param(
            2048,
            1536,
            1,
            512,
            1,
            256,
            {"spill_reload": True, "use_scale_packing": True, "reuse_spilled_weights": True},
            id="b512_N3_split_reuse",
        ),
        # fast_dma_transpose: the populating block loads BF16 via the fast 4D DGT
        # path; later blocks skip it. Guards against the fast-DGT flag leaking onto
        # the (quantized) cache TD, where it does not apply.
        pytest.param(
            1024,
            2048,
            1,
            512,
            1,
            512,
            {"spill_reload": True, "fast_dma_transpose": True, "reuse_spilled_weights": True},
            id="b512_N4_reuse_fastdgt",
        ),
        # I_TP=384 < tile_n: auto-gen picks tile_n=128, so the gate/up N axis is
        # tiled 3-ways within one N-block -- a different cache F geometry than above.
        pytest.param(
            1024,
            2048,
            1,
            512,
            1,
            384,
            {"spill_reload": True, "reuse_spilled_weights": True},
            id="b512_N4_reuse_small_tile_n",
        ),
        # N=8 -> 4 blocks per core: the cache is read three times, and B=128 makes
        # each block a single M tile, so the weight load/quantize is the dominant
        # term reuse removes.
        pytest.param(
            512,
            1024,
            1,
            128,
            1,
            256,
            {"spill_reload": True, "reuse_spilled_weights": True},
            id="b128_N8_reuse",
        ),
        # quant_scheme=_1x32: load the unswizzled-BF16 operands via the 1x32
        # PE-swizzle transpose (load_tile_PE_Swizzle_1x32) instead of the DGT /
        # fast_dma_transpose path. Gated to single_expert_dense (E=1). The swizzle mapping
        # must match on both operands of each GEMM, so the kernel applies 1x32 to all
        # four operand TDs; these cases validate that end-to-end against the shared
        # MXFP8 three-metric golden.
        #
        # Minimal N=2 baseline, both LNC2 cores busy.
        pytest.param(512, 1024, 1, 512, 1, 512, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32"),
        # Multi-K-tile on both GEMMs (H=1024, I_TP=1024): exercises the K-tile loop.
        pytest.param(
            1024,
            1024,
            1,
            512,
            1,
            1024,
            {"quant_scheme": QuantScheme._1x32},
            id="b512_1x32_multi_ktile",
        ),
        # 1x32 through the packed-scale path (the 1x32 loader feeds the same
        # quantize/scale-pack machinery as DGT).
        pytest.param(
            512,
            1024,
            1,
            512,
            1,
            512,
            {"use_scale_packing": True, "quant_scheme": QuantScheme._1x32},
            id="b512_1x32_scale_packing",
        ),
        # 1x32 + spill_reload: the populating block loads BF16 via 1x32, quantizes, and
        # spills the swizzled x4; guards against the 1x32 flag leaking onto the
        # (already-quantized) spill/reload TD.
        pytest.param(
            1024,
            1024,
            1,
            512,
            1,
            512,
            {"spill_reload": True, "quant_scheme": QuantScheme._1x32},
            id="b512_1x32_spill_reload",
        ),
        # 1x32 + spill_reload + reuse (N=4 -> 2 blocks/core): clone of b512_N4_reuse with
        # the load mode swapped. The reuse block reloads the quantized x4 via dma_copy
        # (quant_scheme is ignored there), so LHS/RHS stay swizzle-consistent.
        pytest.param(
            1024,
            2048,
            1,
            512,
            1,
            512,
            {"spill_reload": True, "reuse_spilled_weights": True, "quant_scheme": QuantScheme._1x32},
            id="b512_N4_reuse_1x32",
        ),
        # Odd N=3 split-tail: the tail half-block (B/2=256, TILE_M-aligned) runs the 1x32
        # load path too, so all four operand TDs must carry the mode into the half-block.
        pytest.param(1024, 1536, 1, 512, 1, 512, {"quant_scheme": QuantScheme._1x32}, id="b512_N3_split_1x32"),
        # Larger block_size B=1024 (N=2): tile_f (= B for the activation LHS) at 1024.
        pytest.param(1024, 2048, 1, 1024, 1, 512, {"quant_scheme": QuantScheme._1x32}, id="b1024_1x32"),
        # I_TP=768 (down K), H=768 (gate/up K), and both at once (e.g. Qwen3 TP2).
        pytest.param(512, 1024, 1, 512, 1, 768, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32_itp768"),
        pytest.param(768, 1024, 1, 512, 1, 512, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32_h768"),
        pytest.param(768, 1024, 1, 512, 1, 768, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32_k768_both"),
        # 1x32 with H / I_TP multiples of 32 but not of 128. 1x32 does not depend on the K
        # tiling, so each 32/64/96 K tail loads as one zero-padded tile, and the partial
        # N/F tiles are clamped. H is the gate/up K (and the up K-slice offset), I_TP the
        # down K; each is also the other GEMM's N.
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {"quant_scheme": QuantScheme._1x32},
            id="b512_1x32_div32_h672_i160",
        ),
        pytest.param(1056, 1024, 1, 512, 1, 416, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32_div32_h1056_i416"),
        pytest.param(672, 1024, 1, 512, 1, 1504, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32_div32_h672_i1504"),
        # I_TP below one 128 tile, and H below one 128 tile.
        pytest.param(672, 1024, 1, 512, 1, 96, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32_div32_h672_i96"),
        pytest.param(96, 1024, 1, 512, 1, 672, {"quant_scheme": QuantScheme._1x32}, id="b512_1x32_div32_h96_i672"),
        pytest.param(1056, 1024, 1, 128, 1, 160, {"quant_scheme": QuantScheme._1x32}, id="b128_1x32_div32_h1056_i160"),
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {"use_scale_packing": True, "quant_scheme": QuantScheme._1x32},
            id="b512_1x32_div32_scale_packing",
        ),
        pytest.param(
            1056,
            1024,
            1,
            512,
            1,
            416,
            {"spill_reload": True, "quant_scheme": QuantScheme._1x32},
            id="b512_1x32_div32_spill_reload",
        ),
        pytest.param(
            672,
            2048,
            1,
            512,
            1,
            416,
            {"spill_reload": True, "reuse_spilled_weights": True, "quant_scheme": QuantScheme._1x32},
            id="b512_N4_reuse_1x32_div32",
        ),
        pytest.param(1056, 1536, 1, 512, 1, 160, {"quant_scheme": QuantScheme._1x32}, id="b512_N3_split_1x32_div32"),
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {"weights_k_by_f": True, "quant_scheme": QuantScheme._1x32},
            id="b512_kbyf_1x32_div32",
        ),
        pytest.param(
            1056,
            2048,
            1,
            512,
            1,
            416,
            {
                "weights_k_by_f": True,
                "quant_scheme": QuantScheme._1x32,
                "spill_reload": True,
                "reuse_spilled_weights": True,
            },
            id="b512_kbyf_reuse_1x32_div32",
        ),
        pytest.param(
            672,
            3072,
            1,
            512,
            1,
            160,
            {"num_valid_tokens": 5 * 512, "num_static_block": 2, "quant_scheme": QuantScheme._1x32},
            id="b512_N6_dyn_1x32_div32",
        ),
        # Non-tile-aligned H (768=512+256) on fast-DGT: the gate K-slice's partial final tile
        # must be zero-masked (the K window ends inside the block) so its unused partitions don't corrupt the sum.
        pytest.param(
            768, 1024, 1, 512, 1, 512, {"fast_dma_transpose": True}, marks=pytest.mark.fast, id="b512_fastdgt_h768"
        ),
        # Backward-natural BF16 weights: gate/up is sliced on N rather than K.
        # Cover both PE mappings, square-shape orientation ambiguity, ragged K,
        # cached weights, odd-N tail splitting, and a ragged N block.
        pytest.param(
            512,
            1024,
            1,
            512,
            1,
            512,
            {"weights_k_by_f": True, "quant_scheme": QuantScheme._1x32},
            marks=[
                pytest.mark.fast,
                pytest.mark.keep_fast(
                    reason="only fast row with dense K_BY_F 1x32 BF16 weights: "
                    "loaded by the PE loader's per-128-F dma_transpose path"
                ),
            ],
            id="b512_kbyf_1x32",
        ),
        pytest.param(512, 1024, 1, 512, 1, 512, {"weights_k_by_f": True}, id="b512_kbyf_wrapx"),
        pytest.param(
            768,
            2048,
            1,
            512,
            1,
            768,
            {
                "weights_k_by_f": True,
                "quant_scheme": QuantScheme._1x32,
                "spill_reload": True,
                "reuse_spilled_weights": True,
            },
            id="b512_kbyf_k768_reuse",
        ),
        pytest.param(
            1024,
            1536,
            1,
            512,
            1,
            512,
            {"weights_k_by_f": True, "quant_scheme": QuantScheme._1x32},
            id="b512_kbyf_N3_split",
        ),
        pytest.param(
            1024,
            1024,
            1,
            512,
            1,
            1280,
            {
                "weights_k_by_f": True,
                "quant_scheme": QuantScheme._1x32,
                "blocking_params": _KBYF_RAGGED_BLOCKING,
            },
            id="b512_kbyf_ragged_blockn",
        ),
        # --- Hardware dynamic block loop (num_valid_tokens) -----------------------
        # T is a per-expert capacity, so only `active_blocks` of the N blocks hold real
        # tokens; the rest must be skipped. num_static_block is pinned to 2 (the minimum:
        # a multiple of num_shards, and >= num_shards so both cores warm the weight
        # cache) so the dynamic region is large enough to be interesting. Skipped
        # blocks' output rows / checkpoint slots are never written, so the comparator
        # only checks the active prefix.
        #
        # Fully static control for the dyn cells below: same shape with no token count, so
        # every block goes through the statically unrolled loop. b512_N8_dyn_a8_s2 must
        # produce bit-identical output despite routing blocks 2-7 through the fori_loop.
        pytest.param(1024, 4096, 1, 512, 1, 512, {}, id="b512_N8_static_ref"),
        # Odd active count: one whole block per core, then both cores split the last. Also warms the reused weight cache in the static region.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {
                "num_valid_tokens": 5 * 512,
                "num_static_block": 2,
                "spill_reload": True,
                "reuse_spilled_weights": True,
            },
            marks=[
                pytest.mark.fast,
                pytest.mark.keep_fast(
                    reason="only fast row that spills two-tile weights (gate/up K=1024, down N=1024) "
                    "and reuses them in the dynamic loop"
                ),
            ],
            id="b512_N8_dyn_a5_s2",
        ),
        # Even A_dyn=4 -> both cores run 2 dynamic blocks (symmetric control for the above).
        pytest.param(
            1024, 4096, 1, 512, 1, 512, {"num_valid_tokens": 6 * 512, "num_static_block": 2}, id="b512_N8_dyn_a6_s2"
        ),
        # All blocks active: must match the plain static result exactly.
        pytest.param(
            1024, 4096, 1, 512, 1, 512, {"num_valid_tokens": 8 * 512, "num_static_block": 2}, id="b512_N8_dyn_a8_s2"
        ),
        # A_dyn=0 -> the fori_loop must run zero iterations on both cores.
        pytest.param(
            1024, 4096, 1, 512, 1, 512, {"num_valid_tokens": 2 * 512, "num_static_block": 2}, id="b512_N8_dyn_a2_s2"
        ),
        # Odd N=5: exercises the clamp that keeps the last-block index in range.
        pytest.param(
            1024, 1280, 1, 256, 1, 384, {"num_valid_tokens": 3 * 256, "num_static_block": 2}, id="b256_N5_dyn_a3_s2"
        ),
        # The two fast LHS load modes over the staged hidden block (they cannot take a
        # runtime row offset, so the dynamic body hands them a standalone [B, H] tensor).
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"num_valid_tokens": 5 * 512, "num_static_block": 2, "quant_scheme": QuantScheme._1x32},
            id="b512_N8_dyn_1x32",
        ),
        # H=640 leaves the down GEMM's BF16 weight a partial last N block with full K inside the
        # dynamic loop; per-block masking must still write its F tail (NCC_IGCA108 otherwise).
        pytest.param(
            640,
            4096,
            1,
            512,
            1,
            512,
            {"num_valid_tokens": 5 * 512, "num_static_block": 2, "quant_scheme": QuantScheme._1x32},
            id="b512_N8_dyn_1x32_h640_ftail",
        ),
        pytest.param(
            768,
            4096,
            1,
            512,
            1,
            512,
            {"num_valid_tokens": 5 * 512, "num_static_block": 2, "fast_dma_transpose": True},
            id="b512_N8_dyn_fastdgt_h768",
        ),
        # Odd STATIC count only (n_static=3, A_dyn=2): the last static block is split
        # across the cores, and the dynamic region then starts at an odd boundary.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"num_valid_tokens": 5 * 512, "num_static_block": 3},
            id="b512_N8_dyn_oddstatic_s3",
        ),
        # Odd static AND odd dynamic at once (n_static=3, A_dyn=3): both half-splits fire
        # in the same kernel.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"num_valid_tokens": 6 * 512, "num_static_block": 3},
            id="b512_N8_dyn_oddboth_s3",
        ),
        # Shortened trailing block. block_size=4096 gives all three tail sizes, so each
        # cell lands on a different one: the remainder picks the smallest that covers it.
        # (H=512, I_TP=256, T=16384 -> N=4, num_static_block=2.)
        pytest.param(
            512,
            16384,
            1,
            4096,
            1,
            256,
            {"num_valid_tokens": 2 * 4096 + 300, "num_static_block": 2},
            id="b4096_N4_tail1024",
        ),
        # Simulator-sized shortened tails validate the shortened checkpoint slot in
        # the token-major layout.
        pytest.param(
            128,
            6144,
            1,
            2048,
            1,
            128,
            {"num_valid_tokens": 2 * 2048 + 300, "num_static_block": 2},
            marks=[
                pytest.mark.fast,
                pytest.mark.keep_fast(
                    reason="only fast row on the DGT load path whose LHS block exceeds the transpose cap: "
                    "B=2048 (16 tiles) loads as two 1024-row groups"
                ),
            ],
            id="b2048_N3_tail512_small",
        ),
        pytest.param(
            512,
            16384,
            1,
            4096,
            1,
            256,
            {"num_valid_tokens": 2 * 4096 + 1500, "num_static_block": 2},
            id="b4096_N4_tail2048",
        ),
        pytest.param(
            512,
            16384,
            1,
            4096,
            1,
            256,
            {"num_valid_tokens": 2 * 4096 + 3000, "num_static_block": 2},
            id="b4096_N4_tail4096",
        ),
        # Exact multiple of block_size: the last block is unpaired but entirely real,
        # so the selected size is the full block.
        pytest.param(
            512,
            16384,
            1,
            4096,
            1,
            256,
            {"num_valid_tokens": 3 * 4096, "num_static_block": 2},
            id="b4096_N4_last_full",
        ),
        # One whole dynamic block and a partial one: each is split across the cores.
        pytest.param(
            512,
            16384,
            1,
            4096,
            1,
            256,
            {"num_valid_tokens": 3 * 4096 + 300, "num_static_block": 2},
            id="b4096_N4_split_whole_and_tail",
        ),
        # A remainder of exactly a tail size must pick that size, not the next one up.
        pytest.param(
            512,
            16384,
            1,
            4096,
            1,
            256,
            {"num_valid_tokens": 2 * 4096 + 1024, "num_static_block": 2},
            id="b4096_N4_tail_exact1024",
        ),
        # The partial block lands inside the static prefix (n_full=1 <
        # num_static_block=2), so no tail runs.
        pytest.param(
            512,
            8192,
            1,
            2048,
            1,
            256,
            {"num_valid_tokens": 2048 + 500, "num_static_block": 2},
            id="b2048_N4_tail_in_static",
        ),
        # Trailing block with a remainder smaller than one tile row.
        pytest.param(
            512,
            8192,
            1,
            2048,
            1,
            256,
            {"num_valid_tokens": 2 * 2048 + 17, "num_static_block": 2},
            id="b2048_N4_tail_tiny",
        ),
        # Blocks that are not a power of two (768 = 6 tiles; tails 256/512/768).
        pytest.param(128, 4608, 1, 768, 1, 128, {}, id="b768_N6_static"),
        # Two whole dynamic blocks, one per core, then a 256-row tail split across them.
        pytest.param(
            128,
            4608,
            1,
            768,
            1,
            128,
            {"num_valid_tokens": 4 * 768 + 100, "num_static_block": 2},
            id="b768_N6_dyn_tail256",
        ),
        # An unpaired whole block split across the cores, then a 512-row tail.
        pytest.param(
            128,
            4608,
            1,
            768,
            1,
            128,
            {"num_valid_tokens": 3 * 768 + 300, "num_static_block": 2},
            id="b768_N6_dyn_half_whole_tail512",
        ),
        # An unpaired whole block alone.
        pytest.param(
            128,
            4608,
            1,
            768,
            1,
            128,
            {"num_valid_tokens": 3 * 768, "num_static_block": 2},
            id="b768_N6_dyn_half_whole",
        ),
        # Expected load 2048 -> B 1024, two static blocks: 4400 rows run two whole dynamic
        # blocks and a 512-row (B/2) tail.
        pytest.param(
            128,
            6144,
            1,
            1024,
            1,
            128,
            {"num_valid_tokens": 4400, "num_static_block": 2},
            id="b1024_N6_dyn_two_whole_half_tail",
        ),
        # Blocks past 4096 rows: two static 8192-row blocks, then a 4096-row tail.
        pytest.param(
            128,
            32768,
            1,
            8192,
            1,
            128,
            {"num_valid_tokens": 2 * 8192 + 3000, "num_static_block": 2},
            id="b8192_N4_dyn_tail4096",
        ),
        # Three-tile blocks cannot halve: an unpaired partial block is shortened and run
        # by both cores in full...
        pytest.param(
            128,
            2304,
            1,
            384,
            1,
            128,
            {"num_valid_tokens": 4 * 384 + 100, "num_static_block": 2},
            marks=[
                pytest.mark.fast,
                pytest.mark.keep_fast(
                    reason="only fast row whose block cannot halve (B=384) in the dynamic loop: "
                    "shortened last block runs on both cores"
                ),
            ],
            id="b384_N6_dyn_unsplit_tail128",
        ),
        # ...and a partial block paired with a whole one runs at full size.
        pytest.param(
            128,
            2304,
            1,
            384,
            1,
            128,
            {"num_valid_tokens": 3 * 384 + 100, "num_static_block": 2},
            id="b384_N6_dyn_unsplit_paired",
        ),
        # Many small blocks with a large dynamic region (N=32, A_dyn=15).
        pytest.param(
            512,
            4096,
            1,
            128,
            1,
            256,
            {
                "num_valid_tokens": 17 * 128,
                "num_static_block": 2,
                "spill_reload": True,
                "reuse_spilled_weights": True,
            },
            id="b128_N32_dyn_a17_s2",
        ),
        # A static single block is split across the two cores, as the cache sweeps time it.
        pytest.param(512, 512, 1, 512, 1, 256, {}, id="b512_N1_static"),
        # A dynamic single-block schedule clamps its static prefix to N=1 instead of
        # addressing block 1. The odd prefix is split across the two cores.
        pytest.param(
            512,
            512,
            1,
            512,
            1,
            256,
            {"num_valid_tokens": 512, "num_static_block": 0},
            id="b512_N1_dyn",
        ),
        # Runtime counts above capacity are clamped to T, so every block runs once.
        pytest.param(
            128,
            2048,
            1,
            512,
            1,
            128,
            {"num_valid_tokens": 5 * 512, "num_static_block": 2},
            id="b512_N4_dyn_over_capacity_small",
        ),
        # --- Token offset: one expert's rows read in place from a packed buffer ------
        # A fixed static window of num_static_block blocks from the block holding
        # token_offset, sized for the worst case: ceil(rows / B) + 1 covers a window of
        # `rows` rows starting anywhere in a block.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"token_offset": 700, "num_window_tokens": 1500, "num_static_block": 4},
            id="b512_N8_offset_mid",
        ),
        # A trailing expert whose rows run to the end of the buffer: the base clamps to
        # N - 6 so the window stays in range.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"token_offset": 1636, "num_window_tokens": 2460, "num_static_block": 6},
            id="b512_N8_offset_to_end",
        ),
        # A window in the last block clamps the base to N - 2.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"token_offset": 3594, "num_window_tokens": 400, "num_static_block": 2},
            id="b512_N8_offset_clamped",
        ),
        # A block that is not a power of two: the base is a long division (offset 1000
        # in 768-row blocks is block 1), and a late window clamps to N - 2.
        pytest.param(
            128,
            4608,
            1,
            768,
            1,
            128,
            {"token_offset": 1000, "num_window_tokens": 1200, "num_static_block": 3},
            id="b768_N6_offset_mid",
        ),
        pytest.param(
            128,
            4608,
            1,
            768,
            1,
            128,
            {"token_offset": 4000, "num_window_tokens": 500, "num_static_block": 2},
            marks=pytest.mark.fast,
            id="b768_N6_offset_clamped",
        ),
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"token_offset": 0, "num_window_tokens": 3000, "num_static_block": 7},
            id="b512_N8_offset_zero",
        ),
        # An expert with no tokens: every affinity is zero.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"token_offset": 2048, "num_window_tokens": 0, "num_static_block": 2},
            id="b512_N8_offset_empty",
        ),
        # A one-block window: the two cores split its only block.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"token_offset": 1100, "num_window_tokens": 300, "num_static_block": 1},
            id="b512_N8_offset_one_block",
        ),
        # A window wider than the buffer is clamped to N, so the base is 0.
        pytest.param(
            1024,
            4096,
            1,
            512,
            1,
            512,
            {"token_offset": 1000, "num_window_tokens": 3000, "num_static_block": 12},
            id="b512_N8_offset_window_clamped",
        ),
        # B=4096 with an odd window (base 0): the cores split its last block.
        pytest.param(
            1024,
            16384,
            1,
            4096,
            1,
            512,
            {"token_offset": 3000, "num_window_tokens": 6000, "num_static_block": 3},
            id="b4096_N4_offset_odd_window",
        ),
    ]

    # Qwen3-235B per-expert matmuls, TP2 (I_TP = moe_intermediate_size / 2 = 768)
    # and TP1 (intermediate unsharded, I_TP = 1536):
    #   TP2: Gate+Up [B, 4096] @ [4096, 1536], Down [B, 768]  @ [768, 4096].
    #   TP1: Gate+Up [B, 4096] @ [4096, 3072], Down [B, 1536] @ [1536, 4096].
    # Only I_TP differs between the two, so both share one param list.
    # Use pre-packed expert blocks to cover the matmul shape without routing fanout.
    #
    # Single-block (N==1: block_size == tokens) configs split the block across the
    # two cores, as the config-cache sweeps time it. The N==2 configs
    # (tokens == 2*block_size) give each core a whole block.
    qwen3_235B_shapes = [
        pytest.param(4096, tokens, 1, block_size, 1, intermediate, id=f"{tp}_B{block_size}{suffix}")
        for tp, intermediate in (("tp2", 768), ("tp1", 1536))
        for block_size in (1024, 2048, 4096)
        for tokens, suffix in ((2 * block_size, "_N2"), (block_size, ""))
    ]

    @pytest_parametrize(PARAM_NAMES, _build_params(_ALL_FEATURES), abbrevs=_ABBREVS)
    @pytest.mark.parametrize("feature_kwargs", _FEATURE_CONFIGS)
    def test_moe_mxfp8_fwd_validated(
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
            spill_reload=feature_kwargs.get("spill_reload", False),
            use_scale_packing=feature_kwargs.get("use_scale_packing", False),
            bias=feature_kwargs.get("bias", False),
            clamp_limits=feature_kwargs.get("clamp_limits"),
            save_gate_up_proj_act=feature_kwargs.get("save_gate_up_proj_act", True),
            fast_dma_transpose=feature_kwargs.get("fast_dma_transpose", False),
        )

    # ------------------------------------------------------------------
    # Test: single_expert_dense single-expert path
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _NO_INDIRECT_LOAD_PARAMS,
    )
    def test_moe_mxfp8_fwd_single_expert_dense(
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
            single_expert_dense=True,
            **feature_kwargs,
        )

    def test_moe_mxfp8_fwd_token_offset_window_keys_its_rows_per_core(self, test_manager, platform_target, monkeypatch):
        # A one-block window of an 8-block buffer: the cores split its only block, so
        # the lookup keys the 256 rows each core runs, not the buffer's 512-row blocks.
        reader = fwd_entry.get_cached_moe_fwd_config
        rows = []

        def spy(key, user_config):
            rows.append(key.input_shape.rows_per_core)
            return reader(key, user_config)

        monkeypatch.setattr(fwd_entry, "get_cached_moe_fwd_config", spy)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=1024,
            tokens=4096,
            expert=1,
            block_size=512,
            top_k=1,
            intermediate=512,
            single_expert_dense=True,
            token_offset=1100,
            num_window_tokens=300,
            num_static_block=1,
        )
        assert rows and set(rows) == {256}

    # ------------------------------------------------------------------
    # Test: a shortened last block runs the config cached for its size
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("down_layout", ["shared", pytest.param("own", marks=pytest.mark.fast)])
    def test_moe_mxfp8_fwd_tail_runs_its_block_size_config(
        self, test_manager, platform_target, monkeypatch, down_layout
    ):
        # B=1024 with 4400 valid rows: two whole dynamic blocks, then a 512-row tail
        # split across the cores. The whole blocks spill and reuse their weights. The
        # tail's own tiling differs only on M, so it reads their quantized weights,
        # unless its down phase packs scales differently and must quantize its own.
        def tail_configs(key, config, user_config, rows_per_core, backward):
            kernel_assert(key.input_shape.rows_per_core == 1024, "Whole blocks run 1024 rows per core")
            kernel_assert(rows_per_core == {256: 128, 512: 256} and not backward, "Tails halve across the cores")
            tail = copy_config(config)
            tail.gate_up_config.TILES_IN_BLOCK_M = 1
            tail.down_config.TILES_IN_BLOCK_M = 1
            if down_layout == "own":
                tail.down_config.enable_scale_packing = not tail.down_config.enable_scale_packing
            return {512: tail}

        impl = fwd_entry.blockwise_mm_fwd_dropless_mxfp8

        def checked_impl(**kwargs):
            tail = kwargs["block_configs"][512]
            kernel_assert(list(kwargs["block_configs"]) == [512], "Only the 512-row tail has its own config")
            kernel_assert(tail.gate_up_config.M == 512 and tail.down_config.M == 512, "Tail phases take M=512")
            kernel_assert(tail.gate_up_config.TILES_IN_BLOCK_M == 1, "Tail keeps its cached tiling")
            kernel_assert(kwargs["config"].gate_up_config.TILES_IN_BLOCK_M != 1, "Whole blocks keep theirs")
            return impl(**kwargs)

        # Which quantized weights each 256-row tail half is handed.
        tail_weights = []
        gate_up_block, down_block = fwd_dropless._gate_up_swiglu_affinity_block, fwd_dropless._down_projection_block

        def gate_up_spy(**kwargs):
            if kwargs["B"] == 256:
                tail_weights.append(("gate_up", kwargs["gate_wq_td"] is not None))
            return gate_up_block(**kwargs)

        def down_spy(*args, **kwargs):
            if args[4] == 256:
                tail_weights.append(("down", kwargs["downq_td"] is not None))
            return down_block(*args, **kwargs)

        monkeypatch.setattr(fwd_entry, "get_cached_moe_block_configs", tail_configs)
        monkeypatch.setattr(fwd_entry, "blockwise_mm_fwd_dropless_mxfp8", checked_impl)
        monkeypatch.setattr(fwd_dropless, "_gate_up_swiglu_affinity_block", gate_up_spy)
        monkeypatch.setattr(fwd_dropless, "_down_projection_block", down_spy)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=128,
            tokens=6144,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=128,
            single_expert_dense=True,
            num_valid_tokens=4400,
            num_static_block=2,
            spill_reload=True,
            reuse_spilled_weights=True,
        )
        assert tail_weights and set(tail_weights) == {("gate_up", True), ("down", down_layout == "shared")}

    @staticmethod
    def _block_phase(**fields):
        # The builder's phase presets for _run_test's WRAPX spill_reload=True runs.
        presets: dict[str, Any] = {"spill_reload": True, **fields}
        return MatmulMxfp8KernelConfig(M=0, K=0, N=0, quant_scheme=QuantScheme.WRAPX, **presets)

    def _default_phase(self, **fields):
        # The defaults generated for the H=128, I_TP=128, B=1024 runs below (square, so
        # gate/up and down resolve alike) from these every-size phase presets.
        defaults = MXFP8MOEFwdConfig(
            gate_up_config=self._block_phase(**fields), down_config=self._block_phase(**fields)
        )
        _auto_generate_moe_fwd_configs(defaults, block_size=1024, H=128, I_TP=128)
        return defaults.gate_up_config

    @pytest.mark.fast
    @pytest.mark.keep_fast(
        reason="only fast test that sets a phase TILES_IN_LOAD_K: its spy asserts gate/up and down matmuls receive it"
    )
    def test_moe_mxfp8_fwd_phases_pass_tiles_in_load_k(self, test_manager, platform_target, monkeypatch):
        # Each phase's TILES_IN_LOAD_K reaches its matmul calls. One K tile per block load
        # keeps the value legal for every operand.
        seen = []
        matmul = fwd_dropless.generic_matmul_mxfp8_api

        def spy(*args, **kwargs):
            seen.append(kwargs.get("TILES_IN_LOAD_K"))
            return matmul(*args, **kwargs)

        monkeypatch.setattr(fwd_dropless, "generic_matmul_mxfp8_api", spy)
        phase = self._block_phase(TILES_IN_BLOCK_K=1, TILES_IN_LOAD_K=1)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=128,
            tokens=2048,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=128,
            single_expert_dense=True,
            spill_reload=True,
            phase_block_configs={
                "gate_up_block_configs": (MXFP8MOEBlockMatmulConfig(1024, phase),),
                "down_block_configs": (MXFP8MOEBlockMatmulConfig(1024, phase),),
            },
        )
        assert seen and set(seen) == {1}

    @pytest.mark.fast
    def test_moe_mxfp8_fwd_each_phase_resolves_each_block_size(self, test_manager, platform_target, monkeypatch):
        # 1024-row blocks and a 512-row tail. gate/up has a block config for 1024 and down
        # one for 512; the other phase of each size runs that size's cache entry (marked
        # spill_reload=False). The unused 256-row tail, with neither, runs the B=1024
        # kernel defaults.
        def cached_phase():
            return self._block_phase(TILES_IN_BLOCK_M=1, spill_reload=False)

        def whole_cache(key, user_config):
            hit = copy_config(user_config)
            hit.gate_up_config, hit.down_config = cached_phase(), cached_phase()
            return hit

        def tail_cache(key, config, user_config, rows_per_core, backward):
            kernel_assert(rows_per_core == {256: 128, 512: 256}, "Every tail size reaches the cache")
            hit = copy_config(config)
            hit.gate_up_config, hit.down_config = cached_phase(), cached_phase()
            return {512: hit}

        impl = fwd_entry.blockwise_mm_fwd_dropless_mxfp8

        def checked_impl(**kwargs):
            whole, blocks = kwargs["config"], kwargs["block_configs"]
            kernel_assert(list(blocks) == [256, 512], "Each tail size has its own config")
            kernel_assert(whole.gate_up_config.TILES_IN_BLOCK_M == 2, "Whole-block gate/up runs its block config")
            kernel_assert(not whole.down_config.spill_reload, "Whole-block down runs the 1024 cache entry")
            tail = blocks[512]
            kernel_assert(tail.down_config.TILES_IN_BLOCK_M == 2, "Tail down runs its block config")
            kernel_assert(tail.down_config.spill_reload, "Tail down runs its block config")
            kernel_assert(not tail.gate_up_config.spill_reload, "Tail gate/up runs the 512 cache entry")
            kernel_assert(tail.gate_up_config.M == 512 and tail.down_config.M == 512, "Tail phases take M=512")
            # The phases are set per size only, so a miss runs the kernel's own default
            # phase (_default_matmul_config: spill and scale packing on).
            kernel_default = self._default_phase(enable_scale_packing=True)
            kernel_assert(blocks[256].gate_up_config == kernel_default, "A miss runs the B=1024 defaults")
            return impl(**kwargs)

        monkeypatch.setattr(fwd_entry, "get_cached_moe_fwd_config", whole_cache)
        monkeypatch.setattr(fwd_entry, "get_cached_moe_block_configs", tail_cache)
        monkeypatch.setattr(fwd_entry, "blockwise_mm_fwd_dropless_mxfp8", checked_impl)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=128,
            tokens=6144,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=128,
            single_expert_dense=True,
            num_valid_tokens=4400,
            num_static_block=2,
            spill_reload=True,
            reuse_spilled_weights=True,
            phase_block_configs={
                "gate_up_block_configs": (MXFP8MOEBlockMatmulConfig(1024, self._block_phase(TILES_IN_BLOCK_M=2)),),
                "down_block_configs": (MXFP8MOEBlockMatmulConfig(512, self._block_phase(TILES_IN_BLOCK_M=2)),),
            },
        )

    def test_moe_mxfp8_fwd_tail_miss_runs_the_defaults(self, test_manager, platform_target, monkeypatch):
        # The whole blocks hit a tuned entry; the tails miss, so both run the B=1024
        # defaults (not the whole blocks' tuning). Those differ only on M, so the tails
        # read the whole blocks' quantized weights.
        def tuned(key, user_config):
            config = copy_config(user_config)
            config.gate_up_config.TILES_IN_BLOCK_M = config.down_config.TILES_IN_BLOCK_M = 1
            return config

        def tail_cache(key, config, user_config, rows_per_core, backward):
            kernel_assert(rows_per_core == {256: 128, 512: 256}, "Unexpected tail sizes")
            return {}

        impl = fwd_entry.blockwise_mm_fwd_dropless_mxfp8

        def checked_impl(**kwargs):
            config, blocks = kwargs["config"], kwargs["block_configs"]
            kernel_assert(list(blocks) == [256, 512] and blocks[256] is blocks[512], "Both tails run the defaults")
            kernel_assert(config.gate_up_config.TILES_IN_BLOCK_M == 1, "Whole blocks run the cached config")
            kernel_assert(blocks[512].down_config == self._default_phase(), "A miss runs the B=1024 defaults")
            return impl(**kwargs)

        monkeypatch.setattr(fwd_entry, "get_cached_moe_fwd_config", tuned)
        monkeypatch.setattr(fwd_entry, "get_cached_moe_block_configs", tail_cache)
        monkeypatch.setattr(fwd_entry, "blockwise_mm_fwd_dropless_mxfp8", checked_impl)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=128,
            tokens=6144,
            expert=1,
            block_size=1024,
            top_k=1,
            intermediate=128,
            single_expert_dense=True,
            num_valid_tokens=4400,
            num_static_block=2,
            spill_reload=True,
            reuse_spilled_weights=True,
        )

    # ------------------------------------------------------------------
    # Test: framework-style call with no config and no block_size (defaults)
    # ------------------------------------------------------------------

    def test_moe_mxfp8_fwd_defaults_omit_config_and_block_size(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """Kernel runs on its own defaults when config + block_size are omitted.

        Omitting ``config`` -> ``MXFP8MOEFwdConfig()`` and omitting ``block_size`` ->
        4096 inside the kernel (the framework's minimal-setup call). The default config
        is the single-expert dense path (spill/reload, weight reuse and the 1x32
        PE-swizzle load all default on), so the inputs are built dense: E=1, top_k=1,
        T == N * block_size, and dummy routing tensors. The torch ref resolves the same
        defaults, so kernel and golden agree.
        """
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=256,
            tokens=8192,
            expert=1,
            block_size=4096,
            top_k=1,
            intermediate=256,
            single_expert_dense=True,
            omit_config=True,
            omit_block_size=True,
        )

    @pytest.mark.parametrize(
        ("expert", "top_k", "single_expert_dense", "gate_up_orientation", "down_orientation"),
        [
            pytest.param(
                *routing,
                *orientations,
                id=f"{routing_id}-{orientation_id}",
                marks=pytest.mark.fast if (routing_id, orientation_id) in _FAST_ORIENTATION_CELLS_FWD else (),
            )
            for routing_id, routing in (("dense", (1, 1, True)), ("routed", (2, 2, False)))
            for orientation_id, orientations in (
                ("forward_natural", (TensorOrientation.F_BY_K, TensorOrientation.F_BY_K)),
                ("gate_up_backward_natural", (TensorOrientation.K_BY_F, TensorOrientation.F_BY_K)),
                ("down_backward_natural", (TensorOrientation.F_BY_K, TensorOrientation.K_BY_F)),
                ("backward_natural", (TensorOrientation.K_BY_F, TensorOrientation.K_BY_F)),
            )
        ],
    )
    def test_moe_mxfp8_fwd_bf16_weight_orientation_matrix(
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

    # ------------------------------------------------------------------
    # Test: pre-quantized weights on the contiguous single-expert (E=1) path.
    # ------------------------------------------------------------------
    # This is the deployment/inference use case: weights are quantized ONCE, offline,
    # into the forward-natural MXFP8 x4 layout (gate_up [E, H/4, 2*I_TP], down
    # [E, I_TP/4, H]) plus companion MX scales; the kernel skips the on-chip weight
    # quantize + spill and consumes the x4 data + scales directly. The activation
    # (LHS) is still quantized per-block on-chip, via the WRAPX (DGT / fast_dma_transpose)
    # swizzle that matches the offline weight swizzle. Every cell is checked against
    # the three-metric MXFP8 golden fed the original fp32 weights (via _pq_torch_ref).
    # Covers packed scales, multi-K-tile, non-512 dims on BOTH axes (gate/up H and down
    # I_TP in {128, 384, 768}), fast_dma_transpose, spill_reload (spills only the quantized
    # activation), the odd-N split tail, larger block sizes, and the Qwen3-235B TP1/TP2
    # per-expert shapes.
    #
    # NOTE: every shape keeps H != I_TP (a logically-square down weight is a follow-up).
    # Non-512 H is supported: on the E=1 path the x4 gate/up weight is sliced into two
    # standalone K=H views, so each GEMM is an ordinary non-512-aligned-K x4 matmul whose
    # partial last tile is masked by the existing path -- H = 128 / 768 work as well as the
    # 512-aligned shapes.
    _PREQUANT_NO_INDIRECT_PARAMS = [
        # H,    T,    E, B,    TOPK, I_TP, feature_kwargs
        # NOTE: all cases use packed scales (use_scale_packing=True), the standard MXFP8
        # deployment layout. Unpacked pre-quantized scales are a separate follow-up: the
        # oversized-2D golden emits raw uint8 e8m0 bits, which the matmul rejects against
        # the on-the-fly activation's float8_e8m0fnu scales (and the backward does not
        # exercise unpacked pre-quantized weights either).
        pytest.param(128, 1024, 1, 128, 1, 256, {"use_scale_packing": True}, id="pq_b128"),
        # Small I_TP=256 with B=512.
        pytest.param(512, 1024, 1, 512, 1, 256, {"use_scale_packing": True}, id="pq_b512_small"),
        # Multi-K-tile on both GEMMs (H=1024 -> 2 K-tiles, I_TP=1536 -> 3 K-tiles).
        pytest.param(1024, 1024, 1, 512, 1, 1536, {"use_scale_packing": True}, id="pq_multi_ktile"),
        # I_TP=384 < tile_n -> gate/up N tiled 3-ways (different scale F geometry).
        pytest.param(1024, 2048, 1, 512, 1, 384, {"use_scale_packing": True}, id="pq_itp384"),
        # Non-512 gate/up K (H=768 -> gate slice [0,768) = 512+256, a mid-tile K-slice end)
        # and non-512 down K (I_TP=768). Exercises the quantized K-slice boundary clamp.
        pytest.param(768, 1024, 1, 512, 1, 512, {"use_scale_packing": True}, id="pq_h768"),
        pytest.param(512, 1024, 1, 512, 1, 768, {"use_scale_packing": True}, id="pq_itp768"),
        # fast_dma_transpose on the activation LHS (WRAPX, matches the x4 weight swizzle).
        pytest.param(
            1024, 2048, 1, 512, 1, 512, {"use_scale_packing": True, "fast_dma_transpose": True}, id="pq_fastdgt"
        ),
        # spill_reload: weights are already x4 (no weight spill); only the quantized
        # activation is spilled/reloaded, so this guards the is_quantized spill bypass.
        pytest.param(1024, 2048, 1, 512, 1, 512, {"use_scale_packing": True, "spill_reload": True}, id="pq_spill"),
        # Odd N=3 split tail: the tail half-block also runs the prequant load path.
        pytest.param(1024, 1536, 1, 512, 1, 512, {"use_scale_packing": True}, id="pq_N3_split"),
        # Larger block sizes.
        pytest.param(1024, 2048, 1, 1024, 1, 512, {"use_scale_packing": True}, id="pq_b1024"),
        pytest.param(2048, 4096, 1, 2048, 1, 512, {"use_scale_packing": True}, id="pq_b2048"),
        # Qwen3-235B per-expert shapes (H=4096), TP1 (I_TP=1536) and TP2 (I_TP=768),
        # N=2 (both LNC2 cores busy).
        pytest.param(4096, 4096, 1, 2048, 1, 1536, {"use_scale_packing": True}, id="pq_qwen3_tp1"),
        pytest.param(4096, 4096, 1, 2048, 1, 768, {"use_scale_packing": True}, id="pq_qwen3_tp2"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _PREQUANT_NO_INDIRECT_PARAMS,
    )
    def test_moe_mxfp8_fwd_prequantized_single_expert_dense(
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
            single_expert_dense=True,
            prequantize_weights=True,
            **feature_kwargs,
        )

    # ------------------------------------------------------------------
    # Test: pre-quantized weights on the ROUTED (E>1, indirect-load) path.
    # ------------------------------------------------------------------
    # Exercises the per-expert slice of the pre-quantized weight: _set_expert_offset_on_td
    # sets scalar_offset (x4 data) AND scalar_offset_scales (the companion scale tensor)
    # so each block reads its own expert's x4 rows + scales. Covers E in {2, 4} and
    # top_k in {1, 2, 4}. All shapes keep H != I_TP (see the E=1 method's note).
    _PREQUANT_ROUTED_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        pytest.param(1024, 1024, 2, 512, 1, 512, {"use_scale_packing": True}, id="pq_e2_k1"),
        pytest.param(2048, 1024, 2, 128, 2, 256, {"use_scale_packing": True}, id="pq_e2_k2"),
        pytest.param(1024, 1024, 4, 512, 1, 128, {"use_scale_packing": True}, id="pq_e4_k1"),
        pytest.param(2048, 1024, 4, 256, 2, 384, {"use_scale_packing": True}, id="pq_e4_k2"),
        pytest.param(1024, 1024, 4, 512, 4, 256, {"use_scale_packing": True}, id="pq_e4_k4"),
        # Second E=2 shape (smaller I_TP). Packed scales throughout (see the E=1 note
        # on unpacked pre-quantized scales being a follow-up).
        pytest.param(1024, 1024, 2, 512, 1, 256, {"use_scale_packing": True}, id="pq_e2_small"),
        # Non-512 H on the routed path: the gate half's per-expert K-window (H/4 x4 rows) ends
        # mid-load-tile (H=768 = 512+256), exercising the per-half effective_f_dim clamp that
        # replaced the tile-aligned-H guard. gate/up split still via rhs_k_offset on the shared
        # expert-folded weight. (Real routed H is 512-aligned; this is edge-case coverage.)
        pytest.param(768, 1024, 2, 512, 1, 512, {"use_scale_packing": True}, id="pq_e2_h768"),
        pytest.param(768, 1024, 4, 256, 2, 384, {"use_scale_packing": True}, id="pq_e4_h768"),
        # H=256: the up K-window [H/4, H/2) ends on a tile but is half a tile long, so its last
        # tile's K padding must be zeroed even though the window end is block-aligned.
        pytest.param(256, 1024, 2, 512, 1, 512, {"use_scale_packing": True}, id="pq_e2_h256_up_kwindow"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _PREQUANT_ROUTED_PARAMS,
    )
    def test_moe_mxfp8_fwd_prequantized_routed(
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
            prequantize_weights=True,
            **feature_kwargs,
        )

    # ------------------------------------------------------------------
    # Test: routed (E>1) 1x32 PE-swizzle loads.
    # ------------------------------------------------------------------
    # The gathered activations and the weights share the 1x32 K permutation. BF16 weights
    # take each block's expert offset as an F-row f_scalar_offset (both orientations; routed
    # K_BY_F is canonicalized to F_BY_K first); pre-quantized 1x32 x4 weights load through
    # dma_copy with scalar_offset. Covers E in {2, 4}, top_k in {1, 2, 4} and an odd N, whose
    # last block splits across the cores.
    _ROUTED_1X32_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        pytest.param(1024, 1024, 2, 512, 1, 512, {}, id="r1x32_e2_k1"),
        pytest.param(2048, 1024, 2, 128, 2, 256, {}, id="r1x32_e2_k2"),
        pytest.param(1024, 1024, 4, 512, 1, 128, {}, id="r1x32_e4_k1"),
        pytest.param(2048, 1024, 4, 256, 2, 384, {"use_scale_packing": True}, id="r1x32_e4_k2_scale_packing"),
        pytest.param(1024, 1024, 4, 512, 4, 256, {"spill_reload": True}, id="r1x32_e4_k4_spill_reload"),
        pytest.param(768, 1024, 2, 512, 1, 512, {}, id="r1x32_e2_h768"),
        pytest.param(1024, 1024, 2, 256, 2, 512, {"weights_k_by_f": True}, id="r1x32_e2_kbyf"),
        pytest.param(
            512,
            1024,
            4,
            256,
            2,
            384,
            {"gate_up_weight_orientation": TensorOrientation.K_BY_F},
            id="r1x32_e4_gate_up_kbyf",
        ),
        # K-by-F weights load in place: each block's expert is a K-row offset, and the
        # per-expert K tail (H=768, I_TP=384) must stop at the expert, not read the next.
        pytest.param(
            1024,
            1024,
            4,
            256,
            2,
            384,
            {"down_weight_orientation": TensorOrientation.K_BY_F},
            id="r1x32_e4_down_kbyf",
        ),
        pytest.param(768, 1024, 2, 256, 2, 384, {"weights_k_by_f": True}, id="r1x32_e2_kbyf_h768_i384"),
        # Every K-by-F weight tile through the DMA + tensor-copy 1x32 loader.
        pytest.param(
            1024,
            1024,
            4,
            256,
            2,
            512,
            {
                "weights_k_by_f": True,
                "blocking_params": BlockingParams(
                    gate_up=MatmulMxfp8KernelConfig(M=0, K=0, N=0, strided_copy_swizzle_1x32_ratio=1.0),
                    down=MatmulMxfp8KernelConfig(M=0, K=0, N=0, strided_copy_swizzle_1x32_ratio=1.0),
                ),
            },
            id="r1x32_e4_kbyf_strided_copy",
        ),
        pytest.param(
            1024,
            1024,
            2,
            512,
            1,
            512,
            {"prequantize_weights": True, "use_scale_packing": True},
            id="r1x32_pq_e2_k1",
        ),
        pytest.param(
            2048, 1024, 4, 256, 2, 384, {"prequantize_weights": True, "use_scale_packing": True}, id="r1x32_pq_e4_k2"
        ),
        pytest.param(
            1024, 1024, 4, 512, 4, 256, {"prequantize_weights": True, "use_scale_packing": True}, id="r1x32_pq_e4_k4"
        ),
        pytest.param(
            768,
            1024,
            2,
            512,
            1,
            512,
            {"prequantize_weights": True, "use_scale_packing": True},
            id="r1x32_pq_e2_h768_up_kwindow",
        ),
        # Qwen3-235B TP1 per-expert dims (H=4096, I_TP=1536) at a routed block size.
        pytest.param(4096, 2048, 4, 1024, 2, 1536, {"use_scale_packing": True}, id="r1x32_qwen3_tp1_e4_k2"),
        # H / I_TP multiples of 32 but not of 128 (H=672: K tail 160; I_TP=160: F tail 32).
        # Routed-only: the token gather/scatter tails, expert offsets with a non-128
        # effective_f_dim, the pre-quantized up K-window at x4 row H/4 (168, not tile
        # aligned) and the K_BY_F rebuild transposes with 32/80-partition tails.
        pytest.param(672, 1024, 2, 512, 1, 160, {}, id="r1x32_div32_e2_k1"),
        pytest.param(1056, 1024, 4, 256, 2, 416, {"use_scale_packing": True}, id="r1x32_div32_e4_k2"),
        pytest.param(672, 1024, 4, 512, 1, 1504, {}, id="r1x32_div32_e4_i1504"),
        # I_TP or H below one 128 tile.
        pytest.param(672, 1024, 2, 256, 2, 96, {}, id="r1x32_div32_e2_k2_i96"),
        pytest.param(96, 1024, 2, 256, 2, 672, {}, id="r1x32_div32_e2_k2_h96"),
        pytest.param(1056, 1024, 4, 512, 4, 160, {"spill_reload": True}, id="r1x32_div32_e4_k4_spill_reload"),
        pytest.param(
            672, 1024, 2, 256, 2, 160, {"weights_k_by_f": True}, marks=pytest.mark.fast, id="r1x32_div32_e2_kbyf"
        ),
        pytest.param(
            96,
            1024,
            4,
            256,
            2,
            416,
            {"gate_up_weight_orientation": TensorOrientation.K_BY_F},
            id="r1x32_div32_e4_gate_up_kbyf_h96",
        ),
        pytest.param(
            672,
            1024,
            2,
            512,
            1,
            160,
            {"prequantize_weights": True, "use_scale_packing": True},
            marks=pytest.mark.fast,
            id="r1x32_div32_pq_e2_k1",
        ),
        pytest.param(
            1056,
            1024,
            4,
            256,
            2,
            416,
            {"prequantize_weights": True, "use_scale_packing": True},
            id="r1x32_div32_pq_e4_k2",
        ),
        pytest.param(96, 1024, 2, 256, 2, 416, {"prequantize_weights": True}, id="r1x32_div32_pq_h96"),
        # GPT-OSS per-expert dims at TP2 (H=2880, I_TP=1440).
        pytest.param(2880, 1024, 4, 512, 2, 1440, {"use_scale_packing": True}, id="r1x32_div32_gptoss_tp2_e4_k2"),
        # Block sizes that are not powers of two: 3 tiles (no half per core) and 6 tiles.
        pytest.param(512, 1024, 2, 384, 2, 256, {}, id="r1x32_b384_e2_k2"),
        pytest.param(1024, 2048, 4, 768, 2, 384, {}, id="r1x32_b768_e4_k2"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _ROUTED_1X32_PARAMS,
    )
    def test_moe_mxfp8_fwd_routed_1x32(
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
            quant_scheme=QuantScheme._1x32,
            **feature_kwargs,
        )

    # WRAPX with H / I_TP multiples of 32 but not of 128, every BF16 operand on fast DGT.
    # Gate/up contracts H (672 = 512 + 128 + 32) and down contracts I_TP (160 = 128 + 32),
    # split like the quantize kernel; each is also the other GEMM's N. B=128/256 give
    # 32/64-partition fast-DGT tiles of internal scratches.
    _WRAPX_FAST_DGT_DIV32_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        pytest.param(672, 1024, 1, 512, 1, 160, {"single_expert_dense": True}, id="dense_h672_i160"),
        pytest.param(1056, 1024, 1, 512, 1, 416, {"single_expert_dense": True}, id="dense_h1056_i416"),
        pytest.param(672, 1024, 1, 512, 1, 1504, {"single_expert_dense": True}, id="dense_h672_i1504"),
        pytest.param(672, 1024, 1, 512, 1, 96, {"single_expert_dense": True}, id="dense_h672_i96"),
        pytest.param(96, 1024, 1, 512, 1, 672, {"single_expert_dense": True}, id="dense_h96_i672"),
        pytest.param(1056, 1024, 1, 128, 1, 160, {"single_expert_dense": True}, id="dense_b128_h1056_i160"),
        pytest.param(
            672,
            1024,
            1,
            512,
            1,
            160,
            {"single_expert_dense": True, "use_scale_packing": True},
            id="dense_scale_packing",
        ),
        pytest.param(
            672,
            2048,
            1,
            512,
            1,
            416,
            {"single_expert_dense": True, "spill_reload": True, "reuse_spilled_weights": True},
            id="dense_N4_reuse",
        ),
        pytest.param(
            672,
            3072,
            1,
            512,
            1,
            160,
            {"single_expert_dense": True, "num_valid_tokens": 5 * 512, "num_static_block": 2},
            id="dense_N6_dyn",
        ),
        pytest.param(672, 1024, 2, 512, 1, 160, {}, id="routed_e2_k1"),
        pytest.param(1056, 1024, 4, 256, 2, 416, {"use_scale_packing": True}, id="routed_e4_k2"),
        pytest.param(672, 1024, 2, 256, 2, 96, {}, id="routed_i96"),
        pytest.param(96, 1024, 2, 256, 2, 672, {}, id="routed_h96"),
        pytest.param(1056, 1024, 4, 512, 4, 160, {"spill_reload": True}, id="routed_e4_k4_spill_reload"),
        # Routed K_BY_F weights are rebuilt as F_BY_K in HBM and then load through fast DGT. Dense
        # K_BY_F WRAPX weights load through the PE swizzle, which needs multiples of 128.
        pytest.param(672, 1024, 2, 256, 2, 160, {"weights_k_by_f": True}, id="routed_kbyf"),
        pytest.param(
            672,
            1024,
            2,
            512,
            1,
            160,
            {"prequantize_weights": True, "use_scale_packing": True},
            id="routed_prequant",
        ),
        pytest.param(672, 1024, 2, 256, 2, 160, {"bias": True}, id="routed_bias"),
        # GPT-OSS per-expert dims at TP2 (H=2880, I_TP=1440).
        pytest.param(2880, 1024, 4, 512, 2, 1440, {"use_scale_packing": True}, id="routed_gptoss_tp2_e4_k2"),
        # A block size that is not a power of two.
        pytest.param(672, 1024, 2, 384, 2, 160, {}, id="routed_b384"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _WRAPX_FAST_DGT_DIV32_PARAMS,
    )
    def test_moe_mxfp8_fwd_wrapx_fast_dgt_div32(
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
            id="r_dyn_s8",
        ),
        # A long dynamic region: whole pairs, the unpaired half block and a shortened last block.
        pytest.param(
            1024, 1024, 4, 256, 2, 384, {"num_valid_tokens": 7 * 256 + 100, "num_static_block": 2}, id="r_dyn_s2_tail"
        ),
        pytest.param(1024, 1024, 4, 256, 2, 384, {"num_valid_tokens": -1, "num_static_block": 3}, id="r_dyn_s3_odd"),
        pytest.param(
            512,
            2048,
            2,
            256,
            1,
            256,
            {"spill_reload": True, "num_valid_tokens": -1, "num_static_block": 4},
            id="r_dyn_e2_k1_s4_spill",
        ),
        pytest.param(
            1024,
            1024,
            4,
            512,
            2,
            384,
            {"spill_reload": True, "weights_k_by_f": True, "num_valid_tokens": -1, "num_static_block": 2},
            id="r_dyn_kbyf_spill",
        ),
        # Biases in the dynamic loop: each runtime-indexed block loads its expert's biases.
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
            },
            id="r_dyn_bias_swish_clamp",
        ),
        # Block sizes that are not powers of two: the runtime block count by long division;
        # 384 does not halve across the cores, so an odd dynamic count leaves one unpaired.
        pytest.param(
            1024,
            1024,
            4,
            384,
            2,
            384,
            {"num_valid_tokens": -1, "num_static_block": 3},
            id="r_dyn_b384_s3",
        ),
        pytest.param(1024, 2048, 4, 768, 2, 384, {"num_valid_tokens": -1, "num_static_block": 4}, id="r_dyn_b768_s4"),
        # A block that does not halve across the cores and an odd dynamic count: core 0
        # alone runs the unpaired last block (both cores did, adding it twice).
        pytest.param(1024, 1024, 4, 128, 2, 384, {"num_valid_tokens": -1, "num_static_block": 3}, id="r_dyn_b128_s3"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _ROUTED_DYN_PARAMS,
    )
    def test_moe_mxfp8_fwd_routed_dyn(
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
            quant_scheme=QuantScheme._1x32,
            **feature_kwargs,
        )

    @pytest.mark.fast(cases=[{"dynamic": False}])
    @pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dyn"])
    def test_moe_mxfp8_fwd_routed_out_rows_in_hbm(self, test_manager, platform_target, monkeypatch, dynamic):
        """Output rows over the SBUF budget go through an HBM scratch, in the deferred
        static scatter and in the dynamic loop. A zero budget sends every block there."""
        monkeypatch.setattr(fwd_dropless, "_OUT_ROWS_SBUF_BYTES", 0)
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=1024,
            tokens=1024,
            expert=4,
            block_size=256,
            top_k=2,
            intermediate=384,
            quant_scheme=QuantScheme._1x32,
            **({"num_valid_tokens": -1, "num_static_block": 2} if dynamic else {}),
        )

    # ------------------------------------------------------------------
    # Test: gate/up + down biases on each execution mode and load path
    # ------------------------------------------------------------------
    # Routed only (the backward has no dense bias gradients). Every case draws per-expert
    # biases; the WRAPX DGT routed spread is _FEATURE_CONFIGS "bias".
    _BIAS_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        pytest.param(2048, 1024, 4, 256, 2, 384, {"quant_scheme": QuantScheme._1x32}, id="routed_1x32"),
        pytest.param(
            1024,
            1024,
            2,
            256,
            2,
            512,
            {"quant_scheme": QuantScheme._1x32, "weights_k_by_f": True},
            id="routed_1x32_backward_natural_weights",
        ),
        pytest.param(
            512,
            1024,
            4,
            256,
            2,
            384,
            {"quant_scheme": QuantScheme._1x32, "prequantize_weights": True, "use_scale_packing": True},
            id="routed_prequantized",
        ),
        pytest.param(1024, 1024, 4, 512, 4, 256, {"spill_reload": True}, id="routed_spill_reload"),
        # Model-size hidden/intermediate dims, so the bias buffers sit on top of the
        # heuristic tilings' real SBUF footprint.
        pytest.param(4096, 2048, 4, 512, 2, 1536, {"quant_scheme": QuantScheme._1x32}, id="routed_1x32_h4096_i1536"),
        pytest.param(7168, 2048, 4, 512, 2, 2048, {"quant_scheme": QuantScheme._1x32}, id="routed_1x32_h7168_i2048"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _BIAS_PARAMS,
    )
    def test_moe_mxfp8_fwd_bias(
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
            bias=True,
            **feature_kwargs,
        )

    # ------------------------------------------------------------------
    # Test: Swish (x * sigmoid(1.702 x)), the GPT-OSS expert activation
    # ------------------------------------------------------------------
    # Routed with biases, as GPT-OSS runs: the builder's negative gate bias is what
    # lets the check tell Swish from SiLU.
    _SWISH_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP
        pytest.param(
            2048,
            1024,
            4,
            256,
            2,
            384,
            {"bias": True, "clamp_limits": GPT_OSS_STYLE_CLAMP},
            marks=pytest.mark.fast,
            id="routed_1x32_bias_clamp",
        ),
        pytest.param(1024, 1024, 4, 256, 2, 512, {"bias": True}, id="routed_1x32_bias"),
        pytest.param(
            2880,
            1024,
            8,
            512,
            4,
            720,
            {"bias": True, "clamp_limits": GPT_OSS_CLAMP},
            marks=pytest.mark.xfail(reason=GPT_OSS_TP4_XFAIL_REASON, strict=True),
            id="routed_1x32_gptoss_tp4",
        ),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _SWISH_PARAMS,
    )
    def test_moe_mxfp8_fwd_swish(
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
            quant_scheme=QuantScheme._1x32,
            activation_type=ActFnType.Swish,
            **feature_kwargs,
        )

    # Routed forward with no phase configs: the kernel picks its _1x32 default, with the
    # default phase presets (spill/reload and scale packing on). quant_scheme=_1x32 only
    # sets the offline swizzle of the pre-quantized weights.
    @pytest.mark.parametrize(
        "feature_kwargs",
        [
            pytest.param({}, id="bf16"),
            pytest.param({"prequantize_weights": True}, id="pq1x32"),
        ],
    )
    def test_moe_mxfp8_fwd_routed_default_config(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        feature_kwargs: dict,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=1024,
            tokens=1024,
            expert=2,
            block_size=512,
            top_k=1,
            intermediate=512,
            quant_scheme=QuantScheme._1x32,
            omit_phase_configs=True,
            **feature_kwargs,
        )

    # ------------------------------------------------------------------
    # Test: pre-quantized weights loaded via the 1x32 PE-swizzle path.
    # ------------------------------------------------------------------
    # Same deployment story as the WRAPX pre-quantized test, but the weights are
    # pre-quantized with the 1x32 (contiguous-K) swizzle and the activation is loaded
    # with quant_scheme=_1x32, so both operands share the 1x32 K permutation. These are the
    # single_expert_dense (E=1) cells (routed ones: test_moe_mxfp8_fwd_routed_1x32). Non-512
    # dims work on both axes: down K (I_TP) via
    # the flexible-K loader, and gate/up H via the quantized K-slice boundary clamp (e.g.
    # H=768). All shapes keep H != I_TP.
    _PREQUANT_1X32_PARAMS = [
        # H,    T,    E, B,    TOPK, I_TP
        pytest.param(512, 1024, 1, 512, 1, 1024, {}, id="pq1x32_multi_ktile"),
        pytest.param(1024, 2048, 1, 512, 1, 512, {}, id="pq1x32_b512"),
        pytest.param(512, 1024, 1, 512, 1, 768, {}, id="pq1x32_itp768"),
        pytest.param(768, 1024, 1, 512, 1, 512, {}, id="pq1x32_h768"),
        pytest.param(1024, 1536, 1, 512, 1, 512, {}, id="pq1x32_N3_split"),
        # H / I_TP multiples of 32 but not of 128: the x4 K tails are 8-row aligned and the
        # dense scales stay [K // 32, F], so the per-half gate/up slices stay exact.
        pytest.param(672, 1024, 1, 512, 1, 160, {}, id="pq1x32_div32_h672_i160"),
        pytest.param(1056, 1024, 1, 512, 1, 416, {}, id="pq1x32_div32_h1056_i416"),
        pytest.param(672, 1024, 1, 512, 1, 96, {}, id="pq1x32_div32_h672_i96"),
        pytest.param(1056, 1536, 1, 512, 1, 160, {"spill_reload": True}, id="pq1x32_div32_N3_spill"),
        # Qwen3-235B per-expert shapes, TP1 (I_TP=1536) and TP2 (I_TP=768), N=2.
        pytest.param(4096, 4096, 1, 2048, 1, 1536, {}, id="pq1x32_qwen3_tp1"),
        pytest.param(4096, 4096, 1, 2048, 1, 768, {}, id="pq1x32_qwen3_tp2"),
    ]

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, feature_kwargs",
        _PREQUANT_1X32_PARAMS,
    )
    def test_moe_mxfp8_fwd_prequantized_1x32(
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
            single_expert_dense=True,
            prequantize_weights=True,
            use_scale_packing=True,
            quant_scheme=QuantScheme._1x32,
            **feature_kwargs,
        )

    @pytest.mark.cpu_timeout(600)
    def test_moe_mxfp8_fwd_qwen3_235b_8k_two_blocks_1x32_prequantized_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """Match the TP1 WrapX performance recipe with prequantized 1x32 weights."""
        test_manager.collector.set_kernel_params(
            {
                "model": "qwen3_235b",
                "tensor_parallel_degree": 1,
                "tokens": 8192,
                "block_size": 4096,
                "num_blocks": 2,
                "hidden": 4096,
                "intermediate": 1536,
                "quant_scheme": "1x32",
                "prequantize_weights": True,
                "scale_packing": True,
                "spill_reload": True,
                "save_gate_up_proj_act": False,
            }
        )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=4096,
            tokens=8192,
            expert=1,
            block_size=4096,
            top_k=1,
            intermediate=1536,
            single_expert_dense=True,
            prequantize_weights=True,
            use_scale_packing=True,
            spill_reload=True,
            quant_scheme=QuantScheme._1x32,
            save_gate_up_proj_act=False,
        )

    # ------------------------------------------------------------------
    # Test: pre-quantized auto-detect with the kernel's own defaults (no config)
    # ------------------------------------------------------------------
    # The minimal deployment call: pass the x4 weights + scales and omit config +
    # block_size entirely. Passing scales auto-selects the pre-quantized path, and the
    # default config (MXFP8MOEFwdConfig()) resolves to the single_expert_dense 1x32
    # PE-swizzle load with scale packing on -- so no weight TD / load-mode flag is needed.
    # The offline weights are 1x32-swizzled + packed to match that default.
    @pytest.mark.fast
    def test_moe_mxfp8_fwd_prequantized_defaults_omit_config(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=256,
            tokens=8192,
            expert=1,
            block_size=4096,
            top_k=1,
            intermediate=512,
            single_expert_dense=True,
            prequantize_weights=True,
            use_scale_packing=True,
            quant_scheme=QuantScheme._1x32,
            omit_config=True,
            omit_block_size=True,
        )

    # ------------------------------------------------------------------
    # Odd-N shapes: exercise the LNC2 split-tail load-balancing path.
    # ------------------------------------------------------------------
    # When N (block count) is odd under LNC2 SHARD_ON_BLOCK, the kernel splits
    # the last block along B across the two cores (core 0 -> [0:B/2], core 1 ->
    # [B/2:B]) instead of leaving one core idle. The split needs B/2 to stay
    # TILE_M(128)-aligned (B >= 256); for B=128 the split is skipped and the
    # plain round-robin still covers all N blocks (correctness fallback). These
    # shapes all yield odd N (verified via _n_blocks) so the tail path is hit
    # deterministically; the output and both checkpoints must still pass the
    # shared three-metric MXFP8 validator against the golden.
    _ODD_N_SHAPES = [
        # H,    T,     E, B,    TOPK, I_TP    -> N (odd)
        pytest.param(1024, 1024, 2, 512, 2, 512, id="B512_N5_split"),
        pytest.param(384, 1024, 4, 512, 1, 256, id="B512_N5_split_e4"),
        pytest.param(2048, 1024, 4, 256, 2, 1024, id="B256_N11_split"),
        pytest.param(1024, 1024, 2, 256, 2, 256, id="B256_N9_split"),
        # B=128: odd N but split skipped (B/2=64 not TILE_M-aligned) -> fallback.
        pytest.param(1024, 1024, 2, 128, 1, 256, id="B128_N9_no_split"),
        # One routed block, split across the cores.
        pytest.param(1024, 512, 1, 512, 1, 512, id="B512_N1_split"),
    ]

    @pytest_parametrize(PARAM_NAMES, _ODD_N_SHAPES, abbrevs=_ABBREVS)
    def test_moe_mxfp8_fwd_odd_n_split_tail(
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
        # Sanity-guard the fixture: these must be genuinely odd N or the test
        # would silently stop covering the split-tail path if a shape changes.
        assert self._n_blocks(tokens, top_k, expert, block_size) % 2 == 1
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

    # Checkpoint-store variants for the profiling comparison: measure the FFN math
    # alone (no checkpoint) against the token-major checkpoint store. Everything else
    # (single_expert_dense, scale_packing, spill_reload, fast_dma_transpose) is held
    # fixed so the only variable is the per-block checkpoint store work.
    #   - ckpt_none: skip the checkpoint -> apples-to-apples vs the bf16 baseline
    #     (which emits none); the kernel spends no time on the store/alloc.
    #   - ckpt_direct: save gate/up token-major -> one plain DMA per block.
    _QWEN3_CHECKPOINT_CONFIGS = [
        pytest.param({"save_gate_up_proj_act": False}, id="ckpt_none"),
        pytest.param({}, id="ckpt_direct"),
    ]

    # ------------------------------------------------------------------
    # Test: Qwen3-235B TP2/TP1 per-expert forward shapes
    # ------------------------------------------------------------------

    @pytest_parametrize(PARAM_NAMES, qwen3_235B_shapes, abbrevs=_ABBREVS)
    @pytest.mark.parametrize("checkpoint_kwargs", _QWEN3_CHECKPOINT_CONFIGS)
    def test_moe_mxfp8_fwd_qwen3_235B_shapes(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        checkpoint_kwargs: dict,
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
            single_expert_dense=True,
            use_scale_packing=True,
            spill_reload=True,
            # Load the unswizzled-BF16 operands via the fast direct-4D DGT path
            # (valid here because single_expert_dense carries no per-expert offset).
            fast_dma_transpose=True,
            **checkpoint_kwargs,
        )

    # ------------------------------------------------------------------
    # Test: Qwen3-235B TP1 shapes with the 1x32 PE-swizzle load mode
    # ------------------------------------------------------------------

    # Qwen3-235B TP1 (I_TP = 1536, H = 4096) deployment shapes: block_size in
    # {1024, 2048} with tokens = 2 * block_size gives N == 2 (both LNC2 cores busy).
    # block_size = 4096 is deferred until a separate large-block reshape limit is
    # confirmed clear on HW.
    qwen3_235B_tp1_1x32_shapes = [
        pytest.param(
            4096,
            2 * block_size,
            1,
            block_size,
            1,
            1536,
            id=f"tp1_B{block_size}_N2_1x32",
        )
        for block_size in (1024, 2048)
    ]

    @pytest_parametrize(PARAM_NAMES, qwen3_235B_tp1_1x32_shapes, abbrevs=_ABBREVS)
    def test_moe_mxfp8_fwd_qwen3_235B_1x32_pe_swizzle(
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
        # Deployment-shape analog of test_moe_mxfp8_fwd_qwen3_235B_shapes with the load
        # mode swapped: 1x32 PE swizzle instead of fast_dma_transpose (DGT). Same
        # single_expert_dense + scale-packing + spill_reload configuration otherwise.
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            single_expert_dense=True,
            use_scale_packing=True,
            spill_reload=True,
            quant_scheme=QuantScheme._1x32,
        )

    # ------------------------------------------------------------------
    # Test: Qwen3-235B shapes with cross-block weight reuse
    # ------------------------------------------------------------------

    # The qwen3_235B_shapes above are all N==2 (one block per LNC2 core), where reuse
    # cannot fire. These use tokens == 4 * block_size -> N==4 -> 2 blocks per core,
    # the smallest case that exercises reuse and the deployment shape (8192 tokens at
    # B=2048). Otherwise identical to the run above, so reuse on vs off is a clean A/B.
    _QWEN3_REUSE_SHAPES = [
        pytest.param(4096, 4 * block_size, 1, block_size, 1, intermediate, id=f"{tp}_B{block_size}_N4")
        for tp, intermediate in (("tp2", 768), ("tp1", 1536))
        for block_size in (1024, 2048)
    ]

    @pytest_parametrize(PARAM_NAMES, _QWEN3_REUSE_SHAPES, abbrevs=_ABBREVS)
    @pytest.mark.parametrize(
        "reuse_spilled_weights",
        [pytest.param(True, id="reuse1"), pytest.param(False, id="reuse0")],
    )
    def test_moe_mxfp8_fwd_qwen3_235B_reuse_spilled_weights(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        tokens: int,
        expert: int,
        block_size: int,
        top_k: int,
        intermediate: int,
        reuse_spilled_weights: bool,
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
            single_expert_dense=True,
            use_scale_packing=True,
            spill_reload=True,
            reuse_spilled_weights=reuse_spilled_weights,
            fast_dma_transpose=True,
            # Match the benchmark checkpoint policy: save the gate/up checkpoint in the
            # DIRECT layout (plain DMA, no PE transpose) so the FFN cost dominates the
            # measurement. Both are the defaults, so no override is needed.
        )

    # ------------------------------------------------------------------
    # Test: checkpoint enabled/disabled
    # ------------------------------------------------------------------

    _CHECKPOINT_CONFIGS = [
        pytest.param({}, id="direct"),
        pytest.param({"save_gate_up_proj_act": False}, marks=pytest.mark.fast, id="no_gate_up"),
    ]

    @pytest.mark.parametrize("checkpoint_kwargs", _CHECKPOINT_CONFIGS)
    def test_moe_mxfp8_fwd_checkpoint_config(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        checkpoint_kwargs: dict,
    ):
        # Small single_expert_dense shape; validates the token-major checkpoint and
        # save-off behavior. A disabled checkpoint is absent from kernel and golden.
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=128,
            tokens=1024,
            expert=1,
            block_size=512,
            top_k=1,
            intermediate=128,
            single_expert_dense=True,
            **checkpoint_kwargs,
        )

    # -----------------------------------------------------------------------------------
    # Test: blocking params sweep (TILES_IN_BLOCK_M/N/K from 1 to 8), spill_reload on/off
    # -----------------------------------------------------------------------------------

    @pytest_parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, tiles_m, tiles_n, tiles_k",
        BLOCKING_TEST_PARAMS,
        abbrevs={**_ABBREVS, "tiles_m": "tm", "tiles_n": "tn", "tiles_k": "tk"},
    )
    @pytest.mark.parametrize(
        # Exercise both spill on/off; the blocking sweep varies TILES_IN_BLOCK_K,
        # which is what spill_reload reuses across K-blocks.
        "spill_reload",
        [pytest.param(True, id="sr1"), pytest.param(False, id="sr0")],
    )
    def test_moe_mxfp8_fwd_validated_blocking(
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
        blocking = _compute_blocking_params(
            H=hidden,
            B=block_size,
            I_TP=intermediate,
            tiles_m=tiles_m,
            tiles_n=tiles_n,
            tiles_k=tiles_k,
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
            blocking_params=blocking,
            spill_reload=spill_reload,
            use_scale_packing=True,
        )

    # -----------------------------------------------------------------------------------
    # Test: cross-block weight reuse with explicit blocking (both reuse paths live)
    # -----------------------------------------------------------------------------------

    # reuse_spilled_weights requires single_expert_dense (E=1), which the E>1
    # BLOCKING_TEST_PARAMS cannot express, so these carry their own shapes. Explicit
    # blocking drives NUM_M_BLOCKS > 1, so the *in-block* weight reload fires on the
    # populating block while later blocks take the cross-block path -- the pairing
    # that could break the RHS load tile shape or bd, which auto-gen tiling never hits.
    # fmt: off
    _REUSE_BLOCKING_PARAMS = [
        # H,    T,    E, B,   TOPK, I_TP,  tm, tn, tk
        [1024, 2048, 1, 512, 1,    1024,   2,  2,  2],
        [2048, 2048, 1, 512, 1,    1024,   1,  1,  2],
        [1024, 2048, 1, 512, 1,    1024,   1,  1,  1],
        [4096, 2048, 1, 512, 1,    384,    2,  4,  4],
        [2048, 1024, 1, 256, 1,    1024,   4,  4,  8],
    ]
    # fmt: on

    @pytest_parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, tiles_m, tiles_n, tiles_k",
        _REUSE_BLOCKING_PARAMS,
        abbrevs={**_ABBREVS, "tiles_m": "tm", "tiles_n": "tn", "tiles_k": "tk"},
    )
    @pytest.mark.parametrize(
        # Reuse on vs off at identical blocking. The two must agree numerically:
        # reuse replays the exact bytes the spill wrote, so a delta is a real bug.
        "reuse_spilled_weights",
        [pytest.param(True, id="reuse1"), pytest.param(False, id="reuse0")],
    )
    def test_moe_mxfp8_fwd_reuse_spilled_weights_blocking(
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
        reuse_spilled_weights: bool,
    ):
        """Cross-block weight reuse under explicit multi-block blocking."""
        blocking = _compute_blocking_params(
            H=hidden,
            B=block_size,
            I_TP=intermediate,
            tiles_m=tiles_m,
            tiles_n=tiles_n,
            tiles_k=tiles_k,
        )
        # Sanity-guard the fixture: reuse only does something when this core owns
        # more than one block, so N // num_shards(2) must exceed 1.
        assert self._n_blocks(tokens, top_k, expert, block_size) // 2 > 1
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=hidden,
            tokens=tokens,
            expert=expert,
            block_size=block_size,
            top_k=top_k,
            intermediate=intermediate,
            blocking_params=blocking,
            single_expert_dense=True,
            spill_reload=True,
            reuse_spilled_weights=reuse_spilled_weights,
            use_scale_packing=True,
        )

    def test_moe_mxfp8_fwd_partial_final_k_block(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        """The final gate/up K block must consume only its two valid tiles."""
        blocking = _compute_blocking_params(
            H=5120,
            B=256,
            I_TP=2048,
            tiles_m=6,
            tiles_n=8,
            tiles_k=4,
        )
        self._run_test(
            test_manager=test_manager,
            platform_target=platform_target,
            hidden=5120,
            tokens=4096,
            expert=4,
            block_size=256,
            top_k=1,
            intermediate=2048,
            blocking_params=blocking,
            spill_reload=True,
            use_scale_packing=True,
            save_gate_up_proj_act=True,
        )

    # ------------------------------------------------------------------
    # Test: random sweep over all features and blocking params
    # ------------------------------------------------------------------

    # fmt: off
    _SWEEP_SHAPES = [
        # H,    T,    E,  B,    TOPK, I_TP
        [4096, 4096,  2, 128,  2, 128],
        [4096, 4096,  4, 128,  4, 128],
        [4096, 4096,  2, 128,  2, 256],
        [4096, 4096,  4, 128,  4, 256],
        [4096, 4096,  2, 128,  2, 384],
        [4096, 4096,  4, 128,  4, 384],
        [4096, 4096,  2, 128,  2, 640],
        [4096, 4096,  4, 128,  4, 640],
        [4096, 4096,  2, 128,  2, 768],
        [4096, 4096,  4, 128,  4, 768],
        [4096, 4096,  2, 128,  2, 1024],
        [4096, 4096,  4, 128,  4, 1024],
        [5120, 8192, 16,  512, 1, 256],
        [5120, 8192, 16,  256, 4, 1024],
        [5120, 8192, 128, 256, 1, 128],
        [6144, 4096, 16,  512, 4, 1024],
        [6144, 4096, 16,  512, 4, 128],
        [6144, 4096, 1,   512, 1, 128],
        [4096, 4096, 2,   512, 2, 384],
        [4096, 4096, 4,   512, 2, 384],
        # Affinity I test cases (from BF16 MoE BWD test_bwmm_bwd.py)
        [4096, 4096,  4, 128,  2, 384],
        [4096, 4096,  4, 256,  2, 384],
        [4096, 4096,  4, 128,  2, 1536],
        [4096, 4096,  4, 256,  2, 1536],
        [5120, 4096,  4, 128,  1, 2048],
        [5120, 4096,  4, 256,  1, 2048],
        [2048, 4096,  2, 128,  2, 768],
    ]
    # fmt: on

    _SWEEP_CONFIGS_PER_SHAPE = 3

    @pytest.mark.parametrize(
        "hidden, tokens, expert, block_size, top_k, intermediate, sweep_kwargs",
        _generate_sweep_params(_SWEEP_SHAPES, _SWEEP_CONFIGS_PER_SHAPE),
    )
    def test_moe_mxfp8_fwd_validated_sweep(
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
