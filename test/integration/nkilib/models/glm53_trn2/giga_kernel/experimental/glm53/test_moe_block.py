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

"""The dense two-level MoE's on-rank stages, on one LNC2 rank: router, affinity column, compacted pass.

The block's two-level exchange spans two Trn2 nodes, so these tests start from rows that are already
gathered: ``[R, H + E]``, every row's hidden values followed by its ``E`` routed affinities. They check

- the router (``moe_router``) against the GLM5.3 routing reference,
- the CP8 dense pass (``_dense_tile_lnc2``), whose program 0 reads this rank's affinity columns with
  a rank-dependent offset, against the block-FP8 expert reference,
- the CP4 pair's compacted pass (``_compacted_tiles_lnc2``) over 256 rows, with few routed rows (the
  second tile's loop runs zero trips and its rows are written as zeros) and with more than 128 (it runs
  once), against the same reference over every row.
"""

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib.models.glm53_trn2.giga_kernel.core.router.router_topk_torch import router_topk_torch_ref
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53 import moe_exchange as hx
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_block import (
    _compacted_tiles_lnc2,
    _dense_tile_lnc2,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_expert import (
    COMPACT_PREFETCH_CHUNKS,
    prefetch_expert_lnc2,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_expert_torch import (
    BLOCK,
    block_fp8_experts_ref,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.moe_router import (
    _glm53_router_topk_program0,
    load_router_weights_sbuf,
)

from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

BF16 = ml_dtypes.bfloat16
_NON_TRN2 = [platform for platform in Platforms if platform != Platforms.TRN2]
_LNC_CORES = (0, 1)
_P = 128
HIDDEN = 6144
INTERMEDIATE = 2048
EXPERTS = 256
LOCAL_EXPERTS = 2
TOP_K = 8
RANK = 5
"""This rank holds experts ``RANK * LOCAL_EXPERTS`` and the next."""


def _e4m3(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    return np.clip(rng.normal(scale=1.5, size=shape), -224, 224).astype(nl.float8_e4m3).view(np.uint8)


def _expert_weights(rng: np.random.Generator) -> dict:
    return {
        "gate_up": _e4m3(rng, (LOCAL_EXPERTS, HIDDEN, 2, INTERMEDIATE)),
        "gate_up_scale": rng.uniform(
            0.002, 0.01, size=(LOCAL_EXPERTS, 2, INTERMEDIATE // BLOCK, HIDDEN // BLOCK)
        ).astype(np.float32),
        "down": _e4m3(rng, (LOCAL_EXPERTS, INTERMEDIATE, HIDDEN)),
        "down_scale": rng.uniform(0.002, 0.01, size=(LOCAL_EXPERTS, HIDDEN // BLOCK, INTERMEDIATE // BLOCK)).astype(
            np.float32
        ),
    }


def _gathered_rows(rng: np.random.Generator, rows: int, routed_rows: int) -> np.ndarray:
    """``[rows, H + E]`` bf16: hidden values, then top-8 affinities; ``routed_rows`` random rows route to a local expert."""
    hidden = rng.normal(scale=0.5, size=(rows, HIDDEN))
    affinities = np.zeros((rows, EXPERTS), np.float32)
    local = RANK * LOCAL_EXPERTS + np.arange(LOCAL_EXPERTS)
    others = np.setdiff1d(np.arange(EXPERTS), local)
    routed = set(rng.choice(rows, size=routed_rows, replace=False).tolist())
    for row in range(rows):
        chosen = rng.choice(others, size=TOP_K, replace=False)
        if row in routed:
            n_local = 1 + row % LOCAL_EXPERTS  # one or both local experts
            chosen[:n_local] = local[:n_local]
        affinities[row, chosen] = rng.uniform(0.05, 0.5, size=TOP_K)
    return np.concatenate([hidden, affinities], axis=1).astype(BF16)


def _routed_ref(gathered, rank_id, gate_up, gate_up_scale, down, down_scale) -> dict:
    """Every gathered row through this rank's experts, weighted by its own affinity columns."""
    del rank_id
    rows = np.asarray(gathered, np.float32)
    columns = RANK * LOCAL_EXPERTS + np.arange(LOCAL_EXPERTS)
    affinities = rows[:, HIDDEN + columns]
    out = block_fp8_experts_ref(rows[:, :HIDDEN], gate_up, gate_up_scale, down, down_scale, affinities=affinities)
    return {"out": out.astype(BF16)}


routed_ref = torch_ref_wrapper(_routed_ref)


@nki.jit
def _dense_tile_probe(gathered, rank_id, gate_up, gate_up_scale, down, down_scale):
    """The CP8 dense pass over 128 gathered rows, as the MoE block issues it."""
    weights = (gate_up.view(nl.float8_e4m3), gate_up_scale, down.view(nl.float8_e4m3), down_scale)
    rows = gathered.shape[0]
    out = nl.ndarray((rows, HIDDEN), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    prefetched = prefetch_expert_lnc2(weights[0], gate_up_scale, down_scale)
    column = hx.rank_scalar(rank_id, 0, LOCAL_EXPERTS) if nl.program_id(0) == 0 else None
    _dense_tile_lnc2(gathered, weights, out, hidden=HIDDEN, prefetched=prefetched, column=column)
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


@nki.jit
def _compacted_pass_probe(gathered, rank_id, gate_up, gate_up_scale, down, down_scale):
    """The CP4 pair's compacted pass over 256 gathered rows, as the MoE block issues it."""
    weights = (gate_up.view(nl.float8_e4m3), gate_up_scale, down.view(nl.float8_e4m3), down_scale)
    rows = gathered.shape[0]
    out = nl.ndarray((rows, HIDDEN), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    prefetched = prefetch_expert_lnc2(weights[0], gate_up_scale, down_scale, chunks=COMPACT_PREFETCH_CHUNKS)
    _compacted_tiles_lnc2(gathered, rank_id, weights, out, HIDDEN, prefetched, trip_register=nisa.register_alloc())
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


def _run_routed(test_manager, platform_target, kernel, rows: int, routed_rows: int, seed: int) -> None:
    rng = np.random.default_rng(seed)

    def build(_config):
        return {
            "gathered": _gathered_rows(rng, rows, routed_rows),
            "rank_id": np.full((1, 1), RANK, dtype=np.uint32),
            **_expert_weights(rng),
        }

    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=kernel,
        torch_ref=routed_ref,
        kernel_input_generator=build,
        output_tensor_descriptor=lambda _ki: {"out": np.zeros((rows, HIDDEN), dtype=BF16)},
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        rtol=3e-2,
        atol=2e-2,
        inference_args=InferenceArgs(enable_determinism_check=False, num_runs=1),
    )


@pytest.mark.platforms(exclude=_NON_TRN2)
def test_dense_tile_reads_this_ranks_affinity_columns(test_manager: Orchestrator, platform_target: Platforms) -> None:
    _run_routed(test_manager, platform_target, _dense_tile_probe, rows=_P, routed_rows=24, seed=11)


@pytest.mark.platforms(exclude=_NON_TRN2)
@pytest.mark.parametrize(
    "routed_rows",
    [
        pytest.param(40, marks=pytest.mark.fast, id="one-tile"),
        pytest.param(180, id="second-tile-runs"),
    ],
)
def test_compacted_pass_matches_every_row(
    test_manager: Orchestrator, platform_target: Platforms, routed_rows: int
) -> None:
    _run_routed(test_manager, platform_target, _compacted_pass_probe, rows=2 * _P, routed_rows=routed_rows, seed=12)


# Router


ROUTER_TOKENS = 8
ROUTED_SCALING_FACTOR = 2.5


@nki.jit
def _router_probe(x, router_weights, router_bias):
    """Program 0 routes ``x`` [T, H], already normed, laid out as the residual tile the MoE block hands it."""
    T, H = x.shape
    E = router_weights.shape[1]
    h1 = H // _P
    out = nl.ndarray((T, E), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    if nl.program_id(0) == 0:
        tile = nl.ndarray((_P, T, h1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=x.ap(pattern=[[h1, _P], [H, T], [1, h1]], offset=0))
        affinities = _glm53_router_topk_program0(
            normed=tile,
            router_weights=router_weights,
            router_bias=router_bias,
            top_k=TOP_K,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
            router_weights_sbuf=load_router_weights_sbuf(router_weights),
        )
        nisa.dma_copy(dst=out, src=affinities)
    nisa.core_barrier(data=out, cores=_LNC_CORES)
    return out


def _router_ref(x, router_weights, router_bias) -> dict:
    result = router_topk_torch_ref(
        torch.as_tensor(np.asarray(x, np.float32)),
        torch.as_tensor(np.asarray(router_weights, np.float32)),
        torch.as_tensor(np.asarray(router_bias, np.float32)),
        None,
        None,
        TOP_K,
        ROUTED_SCALING_FACTOR,
    )
    return {"out": result["expert_affinities"].numpy().astype(BF16)}


def _router_inputs(seed: int) -> dict:
    """Router inputs whose top-8 is unambiguous: every row's 8th and 9th biased scores differ by >= 1e-3.

    The kernel keeps every expert tied at the 8th score, the reference exactly 8, so a near-tie that the
    two accumulation orders could flip is regenerated rather than compared.
    """
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        x = rng.normal(scale=1.0, size=(ROUTER_TOKENS, HIDDEN)).astype(BF16)
        w = rng.normal(scale=0.05, size=(HIDDEN, EXPERTS)).astype(BF16)
        bias = rng.uniform(-0.05, 0.05, size=(1, EXPERTS)).astype(np.float32)
        scores = 1.0 / (1.0 + np.exp(-(np.asarray(x, np.float32) @ np.asarray(w, np.float32)))) + bias
        ranked = np.sort(scores, axis=1)[:, ::-1]
        if np.all(ranked[:, TOP_K - 1] - ranked[:, TOP_K] >= 1e-3):
            return {"x": x, "router_weights": w, "router_bias": bias}
    raise RuntimeError("no router input without a near-tie at the top-8 boundary")


@pytest.mark.fast
@pytest.mark.platforms(exclude=_NON_TRN2)
def test_router_matches_glm53_routing(test_manager: Orchestrator, platform_target: Platforms) -> None:
    UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_router_probe,
        torch_ref=torch_ref_wrapper(_router_ref),
        kernel_input_generator=lambda _config: _router_inputs(seed=13),
        output_tensor_descriptor=lambda _ki: {"out": np.zeros((ROUTER_TOKENS, EXPERTS), dtype=BF16)},
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        rtol=2e-2,
        atol=2e-3,
        inference_args=InferenceArgs(enable_determinism_check=False, num_runs=1),
    )
