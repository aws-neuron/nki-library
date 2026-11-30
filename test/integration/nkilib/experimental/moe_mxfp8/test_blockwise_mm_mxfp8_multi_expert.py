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

"""Integration tests for the MXFP8 MoE forward and backward over several experts' windows.

Each case packs several experts' rows back to back, as expert parallelism with
several local experts per rank receives them, and runs ``blockwise_mm_fwd_mxfp8`` /
``blockwise_mm_bwd_mxfp8`` with one ``token_offset`` entry per expert. The merged
outputs and the per-expert results are checked against the references, which run
each expert's window in turn.
"""

import functools
from types import SimpleNamespace
from typing import Any, final

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.experimental.matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8 import blockwise_mm_bwd_mxfp8
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8_torch import (
    blockwise_mm_bwd_mxfp8_torch_ref,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.config import MXFP8MOEBwdConfig
from nkilib_src.nkilib.experimental.moe_mxfp8.config_helpers import ExecutionMode
from nkilib_src.nkilib.experimental.moe_mxfp8.fwd.blockwise_mm_forward_mxfp8 import blockwise_mm_fwd_mxfp8
from nkilib_src.nkilib.experimental.moe_mxfp8.fwd.blockwise_mm_forward_mxfp8_torch import (
    _dynamic_checkpoint_extent,
    blockwise_mm_fwd_mxfp8_torch_ref,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.fwd.config import MXFP8MOEFwdConfig
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils._dyn_blocks import first_block_for_offset, resolve_blocks
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import QuantScheme

from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_bwd_test_utils import prequantize_moe_weights
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_fwd_test_utils import prequantize_moe_weights_fwd
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_validated_common import (
    make_moe_validated_comparator,
)
from test.utils import common_dataclasses
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

bfloat16 = nl.bfloat16

_HIDDEN = 512
_INTERMEDIATE = 256

# tokens, block_size, rows owned by each expert, trailing rows no expert owns, and the
# static prefix in blocks with each expert's row count passed as num_valid_tokens (the
# dynamic block loop runs the rest), or None for a static window per expert sized for
# the largest expert from any start row, ceil(rows / B) + 1.
_CASES = [
    # The second expert runs to the end of the buffer, so its window clamps to N - 7.
    pytest.param(4096, 512, (1500, 2596), 0, None, marks=pytest.mark.fast, id="e2_b512_to_end"),
    # Expert starts mid-block on both sides of the middle expert.
    pytest.param(4096, 512, (700, 1300, 1000), 1096, None, id="e3_b512_padding"),
    # An expert with no rows shares its start row with the next.
    pytest.param(4096, 512, (2048, 0, 2048), 0, None, id="e3_b512_empty_expert"),
    # Trailing padding past the last expert's window is owned by no one.
    pytest.param(4096, 512, (1024, 2048), 1024, None, id="e2_b512_padding_past_window"),
    pytest.param(16384, 4096, (5000, 6000), 5384, None, id="e2_b4096"),
    # Dynamic tails: the second expert starts mid-block and ends in a shortened block.
    pytest.param(4096, 512, (1500, 1300), 1296, 1, marks=pytest.mark.fast, id="e2_b512_dynamic"),
    # An empty expert runs only its static prefix.
    pytest.param(4096, 512, (2048, 0, 1000), 1048, 1, id="e3_b512_dynamic_empty_expert"),
    # The second expert ends at the buffer end.
    pytest.param(4096, 512, (1500, 2596), 0, 2, id="e2_b512_dynamic_to_end"),
    # The second expert starts in the last block, so its base clamps back for the prefix.
    pytest.param(4096, 512, (3800, 200), 96, 2, id="e2_b512_dynamic_clamped_base"),
    pytest.param(16384, 4096, (5000, 6000), 5384, 1, id="e2_b4096_dynamic"),
]
# Every case with BF16 1x32 weights, then the other weight paths and wider rows on the
# two fast windows: WRAPX, pre-quantized MXFP8 weights, and H = 4096 (several column
# tiles per row). The backward adds caller-owned *_grad_out buffers.
_VARIANTS = ("wrapx", "prequant", "prequant_wrapx", "h4096")
_FWD_CASES = (
    [pytest.param(*case.values, "bf16", marks=case.marks, id=case.id) for case in _CASES]
    + [
        pytest.param(4096, 512, (1500, 1300), 1296, 1, variant, id=f"e2_b512_dynamic_{variant}")
        for variant in _VARIANTS
    ]
    + [pytest.param(4096, 512, (1500, 2596), 0, None, "prequant", id="e2_b512_to_end_prequant")]
)
_BWD_CASES = _FWD_CASES + [pytest.param(4096, 512, (1500, 1300), 1296, 1, "grad_out", id="e2_b512_dynamic_grad_out")]


def _expert_layout(expert_rows, block_size, dynamic_static):
    """Expert start rows and the static blocks: the prefix of a dynamic call, else the
    window covering the largest expert."""
    offsets = np.concatenate([[0], np.cumsum(expert_rows[:-1])]).astype(np.int32)
    if dynamic_static is not None:
        return offsets, dynamic_static
    return offsets, -(-max(expert_rows) // block_size) + 1


def _hidden(variant):
    return 4096 if variant == "h4096" else _HIDDEN


def _phase_configs(variant, names):
    """WRAPX phase configs for a WRAPX variant, else the kernel's 1x32 defaults."""
    if not variant.endswith("wrapx"):
        return {}
    return {name: MatmulMxfp8KernelConfig(M=0, K=0, N=0, quant_scheme=QuantScheme.WRAPX) for name in names}


def _prequantize(inputs, variant, quantize, forward_natural):
    """Swap the kernel's [E, ...] BF16 weights (forward-natural, else standard) for MXFP8 x4
    data + scales from ``quantize(gate_up [E, H, 2, I_TP], down [E, I_TP, H], use_1x32)``;
    returns the standard-layout float32 weights the references take instead."""
    gate_up, down = inputs["gate_up_proj_weight"], inputs["down_proj_weight"]
    if forward_natural:  # [E, I_TP, 2, H] and [E, H, I_TP]
        gate_up, down = gate_up.transpose(0, 3, 2, 1), down.transpose(0, 2, 1)
    gate_up_data, gate_up_scales, down_data, down_scales = quantize(gate_up, down, not variant.endswith("wrapx"))
    inputs["gate_up_proj_weight"], inputs["down_proj_weight"] = (
        w.view(str(w.dtype).removesuffix("_x4")) for w in (gate_up_data, down_data)
    )
    inputs["gate_up_weight_scales"], inputs["down_weight_scales"] = gate_up_scales, down_scales
    return {
        name: torch.from_numpy(w.astype(np.float32))
        for name, w in (("gate_up_proj_weight", gate_up), ("down_proj_weight", down))
    }


def _build_inputs(tokens, block_size, expert_rows, num_static_block, offsets, dynamic, variant="bf16"):
    """Packed rows, per-expert affinities zero off each expert's rows, and forward-natural weights."""
    T, H, I_TP, E = tokens, _hidden(variant), _INTERMEDIATE, len(expert_rows)
    np.random.seed(42)
    affinities = np.zeros((E, T, 1), dtype=np.float32)
    for expert_idx, (start, rows) in enumerate(zip(offsets, expert_rows, strict=True)):
        affinities[expert_idx, start : start + rows] = np.random.uniform(0.1, 1.0, size=(rows, 1))
        # An owned row with a zero router score still gets its affinity gradient.
        if rows > 1:
            affinities[expert_idx, start + 1] = 0.0
    return {
        "hidden_states": np.random.random_sample((T, H)).astype(bfloat16),
        "expert_affinities_masked": affinities.astype(bfloat16),
        "gate_up_proj_weight": np.random.uniform(-0.1, 0.1, size=(E, I_TP, 2, H)).astype(bfloat16),
        "down_proj_weight": np.random.uniform(-0.1, 0.1, size=(E, H, I_TP)).astype(bfloat16),
        # Dense mode reads no block tables.
        "token_position_to_id": np.zeros((1,), dtype=np.int32),
        "block_to_expert": np.zeros((1, 1), dtype=np.int32),
        "block_size": block_size,
        "config": MXFP8MOEFwdConfig(
            execution_mode=ExecutionMode.DENSE_MOE,
            num_static_block=num_static_block,
            **_phase_configs(variant, ("gate_up_config", "down_config")),
        ),
        "num_valid_tokens": np.array(expert_rows, dtype=np.int32) if dynamic else None,
        "token_offset": offsets,
    }


def _owned_rows(tokens, expert_rows, offsets):
    """[E, T] mask of the rows each expert owns."""
    owned = np.zeros((len(expert_rows), tokens), dtype=bool)
    for expert_idx, (start, rows) in enumerate(zip(offsets, expert_rows, strict=True)):
        owned[expert_idx, start : start + rows] = True
    return owned


def _checkpoint_written(tokens, block_size, offsets, expert_rows, num_static_block, dynamic):
    """[E, N, 2, B, I_TP] mask of the checkpoint elements each expert's call writes: its
    static window, or its static prefix plus the dynamic blocks its rows reach, less the
    rows past a shortened last block."""
    num_blocks = tokens // block_size
    written = np.zeros((len(offsets), num_blocks, 2, block_size, _INTERMEDIATE), dtype=bool)
    for expert_idx, (start, rows) in enumerate(zip(offsets, expert_rows, strict=True)):
        start, shortened = int(start), None
        if dynamic:
            n_static = resolve_blocks(num_blocks, block_size, num_static_block, has_dynamic=True).n_static
            first_block = first_block_for_offset(start, block_size, num_blocks, n_static)
            produced, shortened = _dynamic_checkpoint_extent(
                tokens - first_block * block_size,
                block_size,
                start - first_block * block_size + rows,
                num_static_block,
            )
        else:
            produced = min(num_static_block, num_blocks)
            first_block = first_block_for_offset(start, block_size, num_blocks, produced)
        written[expert_idx, first_block : first_block + produced] = True
        if shortened is not None:
            written[expert_idx, first_block + produced - 1, :, shortened:] = False
    return written


def _compiler_args(platform_target):
    return common_dataclasses.CompilerArgs(logical_nc_config=2, platform_target=platform_target)


@pytest_test_metadata(name="MoE MXFP8 Blockwise MatMul Multi-Expert")
@pytest_marks(["moe_mxfp8", "moe", "mxfp8", "multi_expert"])
@pytest.mark.platforms(exclude=[common_dataclasses.Platforms.TRN1, common_dataclasses.Platforms.TRN2])
@final
class TestMoeMxfp8BlockwiseMatMulMultiExpert:
    """Forward and backward of several packed experts, one token_offset entry each, against the references."""

    @pytest.mark.parametrize("tokens, block_size, expert_rows, unowned_rows, dynamic_static, variant", _FWD_CASES)
    def test_moe_mxfp8_multi_expert_fwd(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        tokens: int,
        block_size: int,
        expert_rows: tuple,
        unowned_rows: int,
        dynamic_static: int,
        variant: str,
    ):
        assert sum(expert_rows) + unowned_rows == tokens
        E, N, I_TP = len(expert_rows), tokens // block_size, _INTERMEDIATE
        dynamic = dynamic_static is not None
        offsets, num_static_block = _expert_layout(expert_rows, block_size, dynamic_static)
        inputs = _build_inputs(tokens, block_size, expert_rows, num_static_block, offsets, dynamic, variant)
        ref_weights = _prequantize(inputs, variant, prequantize_moe_weights_fwd, True) if "prequant" in variant else {}

        @functools.wraps(blockwise_mm_fwd_mxfp8_torch_ref)
        def torch_ref(**kwargs):
            return blockwise_mm_fwd_mxfp8_torch_ref(**{**kwargs, **ref_weights})

        output_shapes = {
            "output_hidden_states": ((tokens, _hidden(variant)), bfloat16),
            "gate_up_proj_act_checkpoint_T": ((E, N, 2, block_size, I_TP), bfloat16),
        }
        # Checkpoint elements each expert's call does not write are undefined, and so
        # are output rows no expert owns.
        written = {
            "output_hidden_states": _owned_rows(tokens, expert_rows, offsets).any(axis=0),
            "gate_up_proj_act_checkpoint_T": _checkpoint_written(
                tokens, block_size, offsets, expert_rows, num_static_block, dynamic
            ),
        }
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=blockwise_mm_fwd_mxfp8,
            torch_ref=torch_ref_wrapper(torch_ref),
            kernel_input_generator=lambda _: inputs,
            output_tensor_descriptor=lambda _: {
                name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in output_shapes.items()
            },
        )
        framework.run_test(
            test_config=None,
            compiler_args=_compiler_args(platform_target),
            custom_comparator=make_moe_validated_comparator(output_shapes, written),
        )

    @pytest.mark.parametrize("tokens, block_size, expert_rows, unowned_rows, dynamic_static, variant", _BWD_CASES)
    def test_moe_mxfp8_multi_expert_bwd(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        tokens: int,
        block_size: int,
        expert_rows: tuple,
        unowned_rows: int,
        dynamic_static: int,
        variant: str,
    ):
        assert sum(expert_rows) + unowned_rows == tokens
        E, H, I_TP = len(expert_rows), _hidden(variant), _INTERMEDIATE
        dynamic = dynamic_static is not None
        offsets, num_static_block = _expert_layout(expert_rows, block_size, dynamic_static)
        inputs = _build_inputs(tokens, block_size, expert_rows, num_static_block, offsets, dynamic, variant)
        checkpoint = torch_ref_wrapper(blockwise_mm_fwd_mxfp8_torch_ref)(**inputs)["gate_up_proj_act_checkpoint_T"]
        # Backward-natural weights, the backward kernel's default layout.
        inputs["gate_up_proj_weight"] = np.ascontiguousarray(inputs["gate_up_proj_weight"].transpose(0, 3, 2, 1))
        inputs["down_proj_weight"] = np.ascontiguousarray(inputs["down_proj_weight"].transpose(0, 2, 1))
        rng = np.random.default_rng(42)
        inputs["output_hidden_states_grad"] = rng.uniform(-1.0, 1.0, size=(tokens, H)).astype(bfloat16)
        inputs["gate_up_proj_act_checkpoint_T"] = checkpoint.astype(bfloat16)
        inputs["config"] = MXFP8MOEBwdConfig(
            execution_mode=ExecutionMode.DENSE_MOE,
            num_static_block=num_static_block,
            **_phase_configs(variant, ("phase1_config", "phase2_config", "phase3_config", "phase4_config")),
        )
        ref_weights = {}
        if "prequant" in variant:
            ref_weights = _prequantize(
                inputs,
                variant,
                lambda gate_up, down, use_1x32: prequantize_moe_weights(
                    gate_up, down, QuantScheme._1x32 if use_1x32 else QuantScheme.WRAPX
                ),
                False,
            )

        @functools.wraps(blockwise_mm_bwd_mxfp8_torch_ref)
        def torch_ref(**kwargs):
            # The reference reads BF16-layout weights, not x4 data and its scales.
            kwargs.pop("gate_up_weight_scales", None)
            kwargs.pop("down_weight_scales", None)
            return blockwise_mm_bwd_mxfp8_torch_ref(**{**kwargs, **ref_weights})

        output_shapes = {
            "hidden_states_grad": ((tokens, H), bfloat16),
            "expert_affinities_masked_grad": ((E, tokens, 1), bfloat16),
            "gate_up_proj_weight_grad": ((E, H, 2, I_TP), bfloat16),
            "down_proj_weight_grad": ((E, I_TP, H), bfloat16),
        }
        if variant == "grad_out":
            # Caller-owned gradient buffers the kernel writes in place.
            for name, (shape, dtype) in output_shapes.items():
                inputs[f"{name}_out.must_alias_input"] = np.zeros(shape, dtype=dtype)
        # Gradients are defined only on the rows an expert owns.
        owned = _owned_rows(tokens, expert_rows, offsets)
        written = {"hidden_states_grad": owned.any(axis=0), "expert_affinities_masked_grad": owned}
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=blockwise_mm_bwd_mxfp8,
            torch_ref=torch_ref_wrapper(torch_ref),
            kernel_input_generator=lambda _: inputs,
            output_tensor_descriptor=lambda _: {
                name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in output_shapes.items()
            },
        )
        framework.run_test(
            test_config=None,
            compiler_args=_compiler_args(platform_target),
            custom_comparator=make_moe_validated_comparator(output_shapes, written),
        )


@pytest.mark.fast
@pytest.mark.parametrize("direction", ["fwd", "bwd"])
def test_moe_mxfp8_multi_expert_bias_rejected(direction):
    # Several experts' windows run DENSE_MOE, and bias is routed-only: the entry rejects
    # it before any device work, so dummy tensors exercise the check.
    def fake(shape, dtype=bfloat16):
        return SimpleNamespace(shape=shape, dtype=dtype)

    T, H, I_TP, E = 1024, _HIDDEN, _INTERMEDIATE, 2
    kwargs: dict[str, Any] = {
        "hidden_states": fake((T, H)),
        "expert_affinities_masked": fake((E, T, 1)),
        "gate_up_proj_weight": fake((E, I_TP, 2, H)),
        "down_proj_weight": fake((E, H, I_TP)),
        "token_position_to_id": fake((1,), nl.int32),
        "block_to_expert": fake((1, 1), nl.int32),
        "block_size": 512,
        "token_offset": fake((E,), nl.int32),
        "down_proj_bias": fake((E, H)),
    }
    if direction == "fwd":
        kernel = blockwise_mm_fwd_mxfp8
        kwargs.update(
            config=MXFP8MOEFwdConfig(execution_mode=ExecutionMode.DENSE_MOE, bias=True),
            gate_and_up_proj_bias=fake((E, 2, I_TP)),
        )
    else:
        kernel = blockwise_mm_bwd_mxfp8
        kwargs.update(
            config=MXFP8MOEBwdConfig(execution_mode=ExecutionMode.DENSE_MOE, bias=True),
            output_hidden_states_grad=fake((T, H)),
        )
    with pytest.raises(AssertionError, match="which has no bias"):
        kernel(**kwargs)
