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

"""The dense two-level MoE torch reference against an independent whole-world computation, on CPU.

``glm53_moe_decode_layer_hierarchical_lnc2_torch_ref`` runs per rank over simulated process groups. This
checks its composition (row order through the gathers and ReduceScatters, which experts and which shared
quarter each rank applies, the affinity columns) against one global computation that dequantizes every
128 x 128 block in an explicit loop, so the scale layout is checked independently of the reference's
vectorized dequantization. No device is used.
"""

import ml_dtypes
import nki.language as nl
import numpy as np
from nki.collectives import ReplicaGroup
from nkilib.models.glm53_trn2.giga_kernel.core.router.router_topk_torch import router_topk_torch_ref
from nkilib.models.glm53_trn2.giga_kernel.core.utils.torch_ref_wrapper import torch_ref_wrapper
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_block_torch import (
    glm53_moe_decode_layer_hierarchical_lnc2_torch_ref,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_exchange import CHIP_RANKS

from test.utils.unit_test_collective_framework import SimDistRunner

BF16 = ml_dtypes.bfloat16
BLOCK = 128
WORLD = 8
T, H, E, I, I_SHARED, TOP_K = 2, 256, 16, 128, 128, 4
EXPERTS_LOCAL = E // WORLD
EPS, SCALING = 1e-5, 2.5


def _e4m3(rng, shape) -> np.ndarray:
    return np.clip(rng.normal(scale=1.5, size=shape), -224, 224).astype(nl.float8_e4m3).view(np.uint8)


def _block_weights(rng, experts: int, intermediate: int) -> dict:
    return {
        "gate_up": _e4m3(rng, (experts, H, 2, intermediate)),
        "gate_up_scale": rng.uniform(0.002, 0.01, size=(experts, 2, intermediate // BLOCK, H // BLOCK)).astype(
            np.float32
        ),
        "down": _e4m3(rng, (experts, intermediate, H)),
        "down_scale": rng.uniform(0.002, 0.01, size=(experts, H // BLOCK, intermediate // BLOCK)).astype(np.float32),
    }


def _dequant_loop(w: dict) -> tuple[np.ndarray, np.ndarray]:
    """Block by block: gate/up ``[E, H, 2, I]`` and down ``[E, I, H]``, rounded to bf16."""
    gate_up = w["gate_up"].view(nl.float8_e4m3).astype(np.float32)
    down = w["down"].view(nl.float8_e4m3).astype(np.float32)
    experts, hidden, _, inter = gate_up.shape
    for e in range(experts):
        for g in range(2):
            for ib in range(inter // BLOCK):
                for hb in range(hidden // BLOCK):
                    rows, cols = slice(hb * BLOCK, (hb + 1) * BLOCK), slice(ib * BLOCK, (ib + 1) * BLOCK)
                    gate_up[e, rows, g, cols] *= w["gate_up_scale"][e, g, ib, hb]
        for ib in range(inter // BLOCK):
            for hb in range(hidden // BLOCK):
                rows, cols = slice(ib * BLOCK, (ib + 1) * BLOCK), slice(hb * BLOCK, (hb + 1) * BLOCK)
                down[e, rows, cols] *= w["down_scale"][e, hb, ib]
    as_bf16 = lambda v: v.astype(BF16).astype(np.float32)  # noqa: E731
    return as_bf16(gate_up), as_bf16(down)


def _expert(x: np.ndarray, gate_up: np.ndarray, down: np.ndarray) -> np.ndarray:
    gate, up = x @ gate_up[:, 0, :], x @ gate_up[:, 1, :]
    return (gate / (1.0 + np.exp(-gate)) * up) @ down


def test_moe_torch_ref_matches_global_computation() -> None:
    rng = np.random.default_rng(42)
    x = np.asarray(rng.normal(scale=0.5, size=(WORLD * T, H)), BF16)
    gamma = np.asarray(rng.uniform(0.5, 1.5, size=(1, H)), BF16)
    router_weights = np.asarray(rng.normal(scale=0.05, size=(H, E)), BF16)
    router_bias = rng.normal(scale=0.01, size=(1, E)).astype(np.float32)
    routed = [_block_weights(rng, EXPERTS_LOCAL, I) for _ in range(WORLD)]
    shared = [_block_weights(rng, 1, I_SHARED) for _ in range(WORLD)]

    inputs = {
        rank: {
            "x_shard": x[rank * T : (rank + 1) * T],
            "gamma": gamma,
            "router_weights": router_weights,
            "router_bias": router_bias,
            "routed_gate_up_weights": routed[rank]["gate_up"],
            "routed_gate_up_weights_scale": routed[rank]["gate_up_scale"],
            "routed_down_weights": routed[rank]["down"],
            "routed_down_weights_scale": routed[rank]["down_scale"],
            "shared_gate_up_weights": shared[rank]["gate_up"],
            "shared_gate_up_weights_scale": shared[rank]["gate_up_scale"],
            "shared_down_weights": shared[rank]["down"],
            "shared_down_weights_scale": shared[rank]["down_scale"],
            "rank_id": np.array([[rank]], dtype=np.uint32),
            "world": WORLD,
            "top_k": TOP_K,
            "eps": EPS,
            "routed_scaling_factor": SCALING,
        }
        for rank in range(WORLD)
    }
    groups = [
        ReplicaGroup([list(range(WORLD))]),
        ReplicaGroup([list(range(start, start + CHIP_RANKS)) for start in range(0, WORLD, CHIP_RANKS)]),
    ]
    results = SimDistRunner(num_ranks=WORLD, replica_groups=groups).run(
        glm53_moe_decode_layer_hierarchical_lnc2_torch_ref, inputs
    )

    # The whole world at once.
    xf = x.astype(np.float32)
    normed = (xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + EPS) * gamma.astype(np.float32)).astype(BF16)
    affinities = torch_ref_wrapper(router_topk_torch_ref)(
        x=normed,
        w=router_weights,
        w_bias=router_bias,
        expert_affinities=np.zeros((WORLD * T, E), dtype=np.float32),
        expert_index=np.zeros((WORLD * T, TOP_K), dtype=np.int32),
        k=TOP_K,
        routed_scaling_factor=SCALING,
    )["expert_affinities"]
    affinities = np.asarray(affinities, np.float32).astype(BF16).astype(np.float32)
    assert np.all(np.count_nonzero(affinities, axis=1) == TOP_K)
    nf = normed.astype(np.float32)
    expected = np.zeros((WORLD * T, H), np.float32)
    for rank in range(WORLD):
        gate_up, down = _dequant_loop(routed[rank])
        for e in range(EXPERTS_LOCAL):
            column = rank * EXPERTS_LOCAL + e
            expected += affinities[:, column : column + 1] * _expert(nf, gate_up[e], down[e])
    for chip in range(WORLD // CHIP_RANKS):
        rows = slice(chip * CHIP_RANKS * T, (chip + 1) * CHIP_RANKS * T)
        for rank in range(chip * CHIP_RANKS, (chip + 1) * CHIP_RANKS):
            gate_up, down = _dequant_loop(shared[rank])
            expected[rows] += _expert(nf[rows], gate_up[0], down[0])

    for rank in range(WORLD):
        got = np.asarray(results[rank]["out"], np.float32)
        want = expected[rank * T : (rank + 1) * T]
        np.testing.assert_allclose(got, want, rtol=3e-2, atol=2e-2 * np.abs(want).max())
