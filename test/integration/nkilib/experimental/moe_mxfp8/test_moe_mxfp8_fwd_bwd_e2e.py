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

"""End-to-end coverage for the MXFP8 MoE forward/backward checkpoint contract."""

from typing import Any, Optional, final

import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.experimental.moe.bwd.moe_bwd_parameters import ActFnType, ClampLimits, SkipMode
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8 import (
    blockwise_mm_bwd_mxfp8,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8_torch import (
    blockwise_mm_bwd_mxfp8_torch_ref,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.bwd.config import MXFP8MOEBwdConfig
from nkilib_src.nkilib.experimental.moe_mxfp8.config_helpers import ExecutionMode
from nkilib_src.nkilib.experimental.moe_mxfp8.fwd.blockwise_mm_forward_mxfp8 import (
    blockwise_mm_fwd_mxfp8,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.fwd.blockwise_mm_forward_mxfp8_torch import (
    blockwise_mm_fwd_mxfp8_torch_ref,
)
from nkilib_src.nkilib.experimental.moe_mxfp8.fwd.config import MXFP8MOEFwdConfig
from nkilib_src.nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import (
    QuantScheme,
    TensorDescriptor,
    TensorOrientation,
)

from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_fwd_test_utils import (
    build_mxfp8_moe_fwd_inputs,
)
from test.integration.nkilib.experimental.moe_mxfp8.mxfp8_moe_validated_common import (
    GPT_OSS_STYLE_CLAMP,
    make_moe_validated_comparator,
)
from test.utils import common_dataclasses
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

bfloat16 = nl.bfloat16

TOKENS = 1024
HIDDEN = 256
INTERMEDIATE = 256
BLOCK_SIZE = 512
EXPERTS = 1

# Routed bias chain: bias is supported (and trained) on routed MoE only.
ROUTED_TOKENS = 512
ROUTED_EXPERTS = 2
ROUTED_TOP_K = 2
ROUTED_BLOCK_SIZE = 256


def moe_mxfp8_fwd_bwd_e2e(
    hidden_states: nl.NkiTensor,
    expert_affinities_masked: nl.NkiTensor,
    fwd_gate_up_proj_weight: nl.NkiTensor,
    fwd_down_proj_weight: nl.NkiTensor,
    bwd_gate_up_proj_weight: nl.NkiTensor,
    bwd_down_proj_weight: nl.NkiTensor,
    token_position_to_id: nl.NkiTensor,
    block_to_expert: nl.NkiTensor,
    output_hidden_states_grad: nl.NkiTensor,
    block_size: int = BLOCK_SIZE,
    fwd_config: Optional[MXFP8MOEFwdConfig] = None,
    bwd_config: Optional[MXFP8MOEBwdConfig] = None,
    gate_and_up_proj_bias: Any = None,
    down_proj_bias: Any = None,
) -> tuple:
    """Feed the forward-produced checkpoint directly into the backward kernel."""
    if fwd_config is None:
        output_hidden_states, gate_up_proj_act_checkpoint_T = blockwise_mm_fwd_mxfp8(
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=fwd_gate_up_proj_weight,
            down_proj_weight=fwd_down_proj_weight,
            token_position_to_id=token_position_to_id,
            block_to_expert=block_to_expert,
            block_size=block_size,
        )
    else:
        output_hidden_states, gate_up_proj_act_checkpoint_T = blockwise_mm_fwd_mxfp8(
            hidden_states=hidden_states,
            expert_affinities_masked=expert_affinities_masked,
            gate_up_proj_weight=fwd_gate_up_proj_weight,
            down_proj_weight=fwd_down_proj_weight,
            token_position_to_id=token_position_to_id,
            block_to_expert=block_to_expert,
            block_size=block_size,
            config=fwd_config,
            gate_and_up_proj_bias=gate_and_up_proj_bias,
            down_proj_bias=down_proj_bias,
        )
    # Forward shards the checkpoint across both NeuronCores. Ensure every
    # shared-HBM store is visible before either core starts consuming it.
    nisa.core_barrier(
        data=gate_up_proj_act_checkpoint_T,
        cores=(0, 1),
        name="mxfp8_fwd_bwd_checkpoint_handoff",
    )
    bwd_outputs = blockwise_mm_bwd_mxfp8(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=bwd_gate_up_proj_weight,
        down_proj_weight=bwd_down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        output_hidden_states_grad=output_hidden_states_grad,
        block_size=block_size,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        config=bwd_config,
        down_proj_bias=down_proj_bias,
    )
    return (output_hidden_states, gate_up_proj_act_checkpoint_T) + bwd_outputs


def moe_mxfp8_fwd_bwd_e2e_torch_ref(
    hidden_states,
    expert_affinities_masked,
    fwd_gate_up_proj_weight,
    fwd_down_proj_weight,
    bwd_gate_up_proj_weight,
    bwd_down_proj_weight,
    token_position_to_id,
    block_to_expert,
    output_hidden_states_grad,
    block_size: int = BLOCK_SIZE,
    fwd_config: Optional[MXFP8MOEFwdConfig] = None,
    bwd_config: Optional[MXFP8MOEBwdConfig] = None,
    gate_and_up_proj_bias: Any = None,
    down_proj_bias: Any = None,
) -> dict:
    """Chain the matching PyTorch references through the same checkpoint."""
    fwd_result = blockwise_mm_fwd_mxfp8_torch_ref(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=fwd_gate_up_proj_weight,
        down_proj_weight=fwd_down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        block_size=block_size,
        config=fwd_config,
        gate_and_up_proj_bias=gate_and_up_proj_bias,
        down_proj_bias=down_proj_bias,
    )
    checkpoint = fwd_result["gate_up_proj_act_checkpoint_T"]
    bwd_result = blockwise_mm_bwd_mxfp8_torch_ref(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        gate_up_proj_weight=bwd_gate_up_proj_weight,
        down_proj_weight=bwd_down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        output_hidden_states_grad=output_hidden_states_grad,
        block_size=block_size,
        gate_up_proj_act_checkpoint_T=checkpoint,
        config=bwd_config,
        down_proj_bias=down_proj_bias,
    )
    return {
        "output_hidden_states": fwd_result["output_hidden_states"],
        "gate_up_proj_act_checkpoint_T": checkpoint,
        **bwd_result,
    }


def moe_mxfp8_fwd_bwd_shared_weights(
    hidden_states: nl.NkiTensor,
    expert_affinities_masked: nl.NkiTensor,
    gate_up_proj_weight: nl.NkiTensor,
    down_proj_weight: nl.NkiTensor,
    token_position_to_id: nl.NkiTensor,
    block_to_expert: nl.NkiTensor,
    output_hidden_states_grad: nl.NkiTensor,
    block_size: int = BLOCK_SIZE,
    fwd_config: Optional[MXFP8MOEFwdConfig] = None,
    bwd_config: Optional[MXFP8MOEBwdConfig] = None,
) -> tuple:
    """Feed one physical BF16 weight copy unchanged to both passes."""
    return moe_mxfp8_fwd_bwd_e2e(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        fwd_gate_up_proj_weight=gate_up_proj_weight,
        fwd_down_proj_weight=down_proj_weight,
        bwd_gate_up_proj_weight=gate_up_proj_weight,
        bwd_down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        output_hidden_states_grad=output_hidden_states_grad,
        block_size=block_size,
        fwd_config=fwd_config,
        bwd_config=bwd_config,
    )


def moe_mxfp8_fwd_bwd_shared_weights_torch_ref(
    hidden_states,
    expert_affinities_masked,
    gate_up_proj_weight,
    down_proj_weight,
    token_position_to_id,
    block_to_expert,
    output_hidden_states_grad,
    block_size: int = BLOCK_SIZE,
    fwd_config: Optional[MXFP8MOEFwdConfig] = None,
    bwd_config: Optional[MXFP8MOEBwdConfig] = None,
) -> dict:
    """Reference for the shared physical-weight wrapper."""
    return moe_mxfp8_fwd_bwd_e2e_torch_ref(
        hidden_states=hidden_states,
        expert_affinities_masked=expert_affinities_masked,
        fwd_gate_up_proj_weight=gate_up_proj_weight,
        fwd_down_proj_weight=down_proj_weight,
        bwd_gate_up_proj_weight=gate_up_proj_weight,
        bwd_down_proj_weight=down_proj_weight,
        token_position_to_id=token_position_to_id,
        block_to_expert=block_to_expert,
        output_hidden_states_grad=output_hidden_states_grad,
        block_size=block_size,
        fwd_config=fwd_config,
        bwd_config=bwd_config,
    )


def build_e2e_inputs(hidden: int = HIDDEN, intermediate: int = INTERMEDIATE):
    """Build one dense layer with each pass receiving its natural BF16 weights."""
    fwd_inputs = build_mxfp8_moe_fwd_inputs(
        tokens=TOKENS,
        hidden=hidden,
        intermediate=intermediate,
        expert=EXPERTS,
        block_size=BLOCK_SIZE,
        top_k=1,
        single_expert_dense=True,
    )
    fwd_gate_up = fwd_inputs["gate_up_proj_weight"]
    fwd_down = fwd_inputs["down_proj_weight"]

    # The backward contracts over the opposite axes, so give it the natural
    # transpose of the same logical weights.
    bwd_gate_up = np.ascontiguousarray(fwd_gate_up.transpose(0, 3, 2, 1))
    bwd_down = np.ascontiguousarray(fwd_down.transpose(0, 2, 1))

    rng = np.random.default_rng(301974009)
    return {
        "hidden_states": fwd_inputs["hidden_states"],
        "expert_affinities_masked": fwd_inputs["expert_affinities_masked"],
        "fwd_gate_up_proj_weight": fwd_gate_up,
        "fwd_down_proj_weight": fwd_down,
        "bwd_gate_up_proj_weight": bwd_gate_up,
        "bwd_down_proj_weight": bwd_down,
        "token_position_to_id": fwd_inputs["token_position_to_id"],
        "block_to_expert": fwd_inputs["block_to_expert"],
        "output_hidden_states_grad": rng.uniform(-1.0, 1.0, size=(TOKENS, hidden)).astype(bfloat16),
        "block_size": BLOCK_SIZE,
        "fwd_config": None,
        "bwd_config": None,
    }


def build_routed_bias_e2e_inputs(activation_type=ActFnType.SiLU, clamp_limits=None):
    """Build one routed top-2 layer with gate/up and down biases for both passes."""
    fwd_inputs = build_mxfp8_moe_fwd_inputs(
        tokens=ROUTED_TOKENS,
        hidden=HIDDEN,
        intermediate=INTERMEDIATE,
        expert=ROUTED_EXPERTS,
        block_size=ROUTED_BLOCK_SIZE,
        top_k=ROUTED_TOP_K,
        bias=True,
        clamp_limits=clamp_limits,
        activation_type=activation_type,
    )
    bwd_config = MXFP8MOEBwdConfig(
        execution_mode=ExecutionMode.ROUTED_MOE,
        activation_type=activation_type,
        clamp_limits=clamp_limits if clamp_limits is not None else ClampLimits(),
        bias=True,
        accumulate_hidden_states_grad=True,
        fast_dma_transpose=False,
        skip_dma=SkipMode(True, False),
    )
    # Top-2 of 2 experts routes every token to both, so reverse expert 1's token order:
    # no two blocks then share token indices, and a block reading another's fails.
    token_position_to_id = fwd_inputs["token_position_to_id"].copy()
    expert_1_rows = np.repeat(fwd_inputs["block_to_expert"].reshape(-1) == 1, ROUTED_BLOCK_SIZE) & (
        token_position_to_id >= 0
    )
    token_position_to_id[expert_1_rows] = token_position_to_id[expert_1_rows][::-1]
    rng = np.random.default_rng(301974009)
    return {
        "hidden_states": fwd_inputs["hidden_states"],
        "expert_affinities_masked": fwd_inputs["expert_affinities_masked"],
        "fwd_gate_up_proj_weight": fwd_inputs["gate_up_proj_weight"],
        "fwd_down_proj_weight": fwd_inputs["down_proj_weight"],
        "bwd_gate_up_proj_weight": np.ascontiguousarray(fwd_inputs["gate_up_proj_weight"].transpose(0, 3, 2, 1)),
        "bwd_down_proj_weight": np.ascontiguousarray(fwd_inputs["down_proj_weight"].transpose(0, 2, 1)),
        "token_position_to_id": token_position_to_id,
        "block_to_expert": fwd_inputs["block_to_expert"],
        "output_hidden_states_grad": rng.uniform(-1.0, 1.0, size=(ROUTED_TOKENS, HIDDEN)).astype(bfloat16),
        "block_size": ROUTED_BLOCK_SIZE,
        "fwd_config": fwd_inputs["config"],
        "bwd_config": bwd_config,
        "gate_and_up_proj_bias": fwd_inputs["gate_and_up_proj_bias"],
        "down_proj_bias": fwd_inputs["down_proj_bias"],
    }


def build_shared_weight_e2e_inputs(
    weight_orientation: TensorOrientation,
    hidden: int = HIDDEN,
    intermediate: int = INTERMEDIATE,
    quant_scheme: QuantScheme = QuantScheme.WRAPX,
):
    """Build one physical weight layout consumed unchanged by both passes."""
    fwd_inputs = build_mxfp8_moe_fwd_inputs(
        tokens=TOKENS,
        hidden=hidden,
        intermediate=intermediate,
        expert=EXPERTS,
        block_size=BLOCK_SIZE,
        top_k=1,
        single_expert_dense=True,
        weights_k_by_f=weight_orientation == TensorOrientation.K_BY_F,
        quant_scheme=quant_scheme,
    )
    # A forward-natural physical copy is K-by-F for the backward matmuls. A
    # backward-natural copy is the backward's default F-by-K input.
    bwd_weight_td = (
        TensorDescriptor(orientation=TensorOrientation.K_BY_F, quant_scheme=QuantScheme._1x32)
        if weight_orientation == TensorOrientation.F_BY_K
        else None
    )
    bwd_config = MXFP8MOEBwdConfig(gate_up_weight_td=bwd_weight_td, down_weight_td=bwd_weight_td)

    rng = np.random.default_rng(301974009)
    return {
        "hidden_states": fwd_inputs["hidden_states"],
        "expert_affinities_masked": fwd_inputs["expert_affinities_masked"],
        "gate_up_proj_weight": fwd_inputs["gate_up_proj_weight"],
        "down_proj_weight": fwd_inputs["down_proj_weight"],
        "token_position_to_id": fwd_inputs["token_position_to_id"],
        "block_to_expert": fwd_inputs["block_to_expert"],
        "output_hidden_states_grad": rng.uniform(-1.0, 1.0, size=(TOKENS, hidden)).astype(bfloat16),
        "block_size": BLOCK_SIZE,
        "fwd_config": fwd_inputs["config"],
        "bwd_config": bwd_config,
    }


@pytest_test_metadata(name="MoE MXFP8 Blockwise MatMul FWD BWD E2E")
@pytest_marks(["moe_mxfp8", "moe", "blockwise_mm_fwd", "blockwise_mm_bwd", "mxfp8", "e2e"])
@pytest.mark.platforms(exclude=[common_dataclasses.Platforms.TRN1, common_dataclasses.Platforms.TRN2])
@final
class TestMoeMxfp8FwdBwdE2E:
    def _run_test(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        weight_orientation: Optional[TensorOrientation] = None,
        hidden: int = HIDDEN,
        intermediate: int = INTERMEDIATE,
        shared_quant_scheme: QuantScheme = QuantScheme.WRAPX,
        routed_bias: bool = False,
        activation_type: ActFnType = ActFnType.SiLU,
        clamp_limits: Optional[ClampLimits] = None,
    ):
        if routed_bias:
            kernel_inputs = build_routed_bias_e2e_inputs(activation_type, clamp_limits)
            kernel_entry = moe_mxfp8_fwd_bwd_e2e
            torch_ref = moe_mxfp8_fwd_bwd_e2e_torch_ref
        elif weight_orientation is None:
            kernel_inputs = build_e2e_inputs(hidden, intermediate)
            kernel_entry = moe_mxfp8_fwd_bwd_e2e
            torch_ref = moe_mxfp8_fwd_bwd_e2e_torch_ref
        else:
            kernel_inputs = build_shared_weight_e2e_inputs(
                weight_orientation, hidden, intermediate, shared_quant_scheme
            )
            kernel_entry = moe_mxfp8_fwd_bwd_shared_weights
            torch_ref = moe_mxfp8_fwd_bwd_shared_weights_torch_ref
        tokens = ROUTED_TOKENS if routed_bias else TOKENS
        experts = ROUTED_EXPERTS if routed_bias else EXPERTS
        block_size = kernel_inputs["block_size"]
        num_blocks = (
            kernel_inputs["token_position_to_id"].shape[0] // block_size if routed_bias else TOKENS // BLOCK_SIZE
        )
        checkpoint_shape = (num_blocks, 2, block_size, intermediate)
        output_shapes = {
            "output_hidden_states": ((tokens, hidden), bfloat16),
            "gate_up_proj_act_checkpoint_T": (checkpoint_shape, bfloat16),
            "hidden_states_grad": ((tokens, hidden), bfloat16),
            "expert_affinities_masked_grad": ((tokens * experts, 1), bfloat16),
            "gate_up_proj_weight_grad": ((experts, hidden, 2, intermediate), bfloat16),
            "down_proj_weight_grad": ((experts, intermediate, hidden), bfloat16),
        }
        if routed_bias:
            output_shapes["gate_and_up_proj_bias_grad"] = ((experts, 2, intermediate), bfloat16)
            output_shapes["down_proj_bias_grad"] = ((experts, hidden), bfloat16)

        def input_gen(_):
            return dict(kernel_inputs)

        def output_tensors(_):
            return {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in output_shapes.items()}

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=kernel_entry,
            torch_ref=torch_ref_wrapper(torch_ref),
            kernel_input_generator=input_gen,
            output_tensor_descriptor=output_tensors,
        )
        framework.run_test(
            test_config=None,
            compiler_args=common_dataclasses.CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            custom_comparator=make_moe_validated_comparator(output_shapes),
        )

    @pytest.mark.fast
    def test_default_checkpoint_chain(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
    ):
        self._run_test(test_manager, platform_target)

    @pytest.mark.fast
    @pytest.mark.parametrize(
        "weight_orientation",
        [
            pytest.param(TensorOrientation.F_BY_K, id="forward_natural"),
            pytest.param(TensorOrientation.K_BY_F, id="backward_natural"),
        ],
    )
    def test_shared_bf16_weight_copy(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        weight_orientation: TensorOrientation,
    ):
        self._run_test(test_manager, platform_target, weight_orientation)

    # Default (dense 1x32) configs with hidden / intermediate multiples of 32 but not
    # of 128; the backward's Phase 2 contracts 2 * intermediate (e.g. 320).
    @pytest.mark.parametrize(
        ("hidden", "intermediate"),
        [
            pytest.param(672, 160, marks=pytest.mark.fast, id="h672_i160"),
            pytest.param(1056, 416, id="h1056_i416"),
        ],
    )
    def test_default_checkpoint_chain_div32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        hidden: int,
        intermediate: int,
    ):
        self._run_test(test_manager, platform_target, hidden=hidden, intermediate=intermediate)

    @pytest.mark.parametrize(
        "weight_orientation",
        [
            pytest.param(TensorOrientation.F_BY_K, id="forward_natural"),
            pytest.param(TensorOrientation.K_BY_F, id="backward_natural"),
        ],
    )
    def test_shared_bf16_weight_copy_div32(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        weight_orientation: TensorOrientation,
    ):
        self._run_test(
            test_manager,
            platform_target,
            weight_orientation,
            hidden=672,
            intermediate=160,
            shared_quant_scheme=QuantScheme._1x32,
        )

    @pytest.mark.parametrize(
        "activation_type, clamp_limits",
        [
            pytest.param(ActFnType.SiLU, None, id="silu"),
            # GPT-OSS experts: Swish with the GPT-OSS clamp shape.
            pytest.param(ActFnType.Swish, GPT_OSS_STYLE_CLAMP, id="swish_clamp"),
        ],
    )
    def test_routed_bias_chain(
        self,
        test_manager: Orchestrator,
        platform_target: common_dataclasses.Platforms,
        activation_type: ActFnType,
        clamp_limits: Optional[ClampLimits],
    ):
        """The forward's biased checkpoint trains through the backward, incl. dY . b in dEA."""
        self._run_test(
            test_manager,
            platform_target,
            routed_bias=True,
            activation_type=activation_type,
            clamp_limits=clamp_limits,
        )
