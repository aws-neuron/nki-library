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

"""The dense two-level MoE's block-FP8 expert on one rank, against a NumPy reference.

``moe_expert.expert_lnc2`` is the whole compute of the MoE block: each LNC2 program holds one hidden half
of the rows, streams its experts' E4M3 payload, dequantizes each 128 x 128 block on chip and exchanges
the gate/up partials with the other program. The cases cover the routed pass (weighted by the rows'
affinities) at the CP8 point (3 gate/up chunks prefetched) and the CP4 pair's compacted tile (4 chunks,
runtime-loop weight DMAs), and the unweighted shared-expert sub-experts.

The two-level exchange around it (node and inter-node AllGather and ReduceScatter) spans two Trn2 nodes:
its replica groups are fixed to 64-rank nodes, so it is covered by the two-node compile targets only. The
compacted pass's row selection and scatter are tested on one rank in ``test_moe_block.py``.
"""

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_expert import (
    LOOP_WEIGHT_DMA,
    expert_lnc2,
    prefetch_expert_lnc2,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_expert_torch import (
    BLOCK,
    block_fp8_experts_ref,
)

from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

BF16 = ml_dtypes.bfloat16
_NON_TRN2 = [platform for platform in Platforms if platform != Platforms.TRN2]


@nki.jit
def _expert_lnc2_probe(
    rows: nl.NkiTensor,
    affinities: nl.NkiTensor,
    gate_up: nl.NkiTensor,
    gate_up_scale: nl.NkiTensor,
    down: nl.NkiTensor,
    down_scale: nl.NkiTensor,
    routed: bool,
    prefetch_chunks: int,
    loop_weight_dma: bool,
):
    """Each program feeds its hidden half of ``rows`` to ``expert_lnc2`` and publishes its output half."""
    pid = nl.program_id(0)
    m, hidden = rows.shape
    lane = hidden // 2
    experts = gate_up.shape[0]
    x = nl.ndarray((m, lane), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=rows[0:m, pid * lane : (pid + 1) * lane])
    weights = None
    if routed:
        weights = nl.ndarray((m, experts), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=weights, src=affinities[0:m, 0:experts])
    # The payloads cross the boundary as raw uint8 E4M3 bytes; the gigakernel views them as float8_e4m3.
    gate_up = gate_up.view(nl.float8_e4m3)
    down = down.view(nl.float8_e4m3)
    prefetched = (
        prefetch_expert_lnc2(gate_up, gate_up_scale, down_scale, chunks=prefetch_chunks) if prefetch_chunks else None
    )
    out_half = expert_lnc2(
        x,
        weights if routed else None,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        prefetched=prefetched,
        weight_dma=LOOP_WEIGHT_DMA if loop_weight_dma else None,
    )
    out = nl.ndarray((m, hidden), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[0:m, pid * lane : (pid + 1) * lane], src=out_half)
    return out


def _expert_ref(rows, affinities, gate_up, gate_up_scale, down, down_scale, routed, prefetch_chunks, loop_weight_dma):
    del prefetch_chunks, loop_weight_dma
    out = block_fp8_experts_ref(
        rows, gate_up, gate_up_scale, down, down_scale, affinities=affinities if routed else None
    )
    return {"out": out.astype(BF16)}


expert_ref = torch_ref_wrapper(_expert_ref)


CASES = [
    # rows, hidden, intermediate, experts, routed, prefetch_chunks, loop_weight_dma
    # No reduced-width routed case: H 2048 is not a GLM shape, and neuronx-cc 2.0.400704 stops on it with
    # NCC_IBIR297 (a TensorScalarPtr base-partition check) in the gate/up dequantization.
    pytest.param(32, 2048, 256, 2, False, 0, False, marks=pytest.mark.fast, id="small-shared"),
    pytest.param(128, 6144, 2048, 2, True, 3, False, marks=pytest.mark.fast, id="cp8-routed-prefetch3"),
    pytest.param(128, 6144, 2048, 2, True, 4, True, id="cp4-compact-routed-prefetch4-loop-dma"),
    pytest.param(128, 6144, 2048, 2, True, 0, False, id="cp8-routed-no-prefetch"),
    pytest.param(16, 6144, 256, 2, False, 0, False, id="shared-tp4"),
]


@pytest.mark.platforms(exclude=_NON_TRN2)
@pytest.mark.parametrize("rows, hidden, intermediate, experts, routed, prefetch_chunks, loop_weight_dma", CASES)
def test_block_fp8_expert_matches_numpy(
    test_manager: Orchestrator,
    platform_target: Platforms,
    rows: int,
    hidden: int,
    intermediate: int,
    experts: int,
    routed: bool,
    prefetch_chunks: int,
    loop_weight_dma: bool,
) -> None:
    rng = np.random.default_rng(42)

    def e4m3(shape) -> np.ndarray:
        return np.clip(rng.normal(scale=1.5, size=shape), -224, 224).astype(nl.float8_e4m3).view(np.uint8)

    def build(_config):
        affinities = rng.uniform(0.05, 0.5, size=(rows, experts)).astype(np.float32)
        affinities[rng.uniform(size=affinities.shape) < 0.5] = 0.0  # rows not routed to an expert
        return {
            "rows": np.asarray(rng.normal(scale=0.5, size=(rows, hidden)), BF16),
            "affinities": affinities,
            "gate_up": e4m3((experts, hidden, 2, intermediate)),
            "gate_up_scale": rng.uniform(0.002, 0.01, size=(experts, 2, intermediate // BLOCK, hidden // BLOCK)).astype(
                np.float32
            ),
            "down": e4m3((experts, intermediate, hidden)),
            "down_scale": rng.uniform(0.002, 0.01, size=(experts, hidden // BLOCK, intermediate // BLOCK)).astype(
                np.float32
            ),
            "routed": routed,
            "prefetch_chunks": prefetch_chunks,
            "loop_weight_dma": loop_weight_dma,
        }

    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_expert_lnc2_probe,
        torch_ref=expert_ref,
        kernel_input_generator=build,
        output_tensor_descriptor=lambda _ki: {"out": np.zeros((rows, hidden), dtype=BF16)},
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        rtol=3e-2,
        atol=2e-2,
        inference_args=InferenceArgs(enable_determinism_check=False, num_runs=1),
    )
