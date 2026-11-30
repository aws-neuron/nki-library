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

"""Host-side ABI tests, publication probes and the compile targets of the GLM5.3 decode gigakernel.

The compile targets build zero weights and caches at the frozen ABI's shapes: a compiled graph depends
only on those, so they need no checkpoint store. They are 128-rank (two Trn2 nodes) compile-only targets;
execution and equivalence run on two nodes outside this harness.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import ml_dtypes
import nki
import nki.language as nl
import numpy as np
import pytest
from nki.collectives import ReplicaGroup
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel import (
    glm53_decode_giga_kernel,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel_config import (
    DEFAULT_OUTPUT_NAMES,
    FIRST_DENSE_LAYERS,
    INDEX_SHARE_PERIOD,
    INDEX_SKIP_TOPK_OFFSET,
    MTP_GATING_OUTPUT_NAMES,
    MTP_OUTPUT_NAMES,
    NUM_MODEL_LAYERS,
    WORLD_RANKS,
    frozen_scalar_topology,
    is_dense_layer,
    layer_plan,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel_torch import (
    _finish_mlp_block,
    _view_e4m3_payload,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel_validation import (
    validate_exact_replica_groups,
    validate_frozen_scalar_topology,
    validate_frozen_window,
)
from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.residual_stream import _residual_add_lnc2

from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.inputs import (
    CONTEXT,
    HIDDEN,
    SPEC,
    RoundState,
    Topology,
    carry_inputs,
    forced_draft_inputs,
    giga_config,
    round_inputs,
    static_rank_inputs,
)
from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_glm53_decode_giga_kernel_utils import (
    Trn2Fp8GigaConfig,
    all_full_model_layers,
    build_trn2_fp8_giga_inputs,
    exact_replica_groups,
    expected_tensor_specs,
    indexer_owner_layers,
    layer_axis_indices,
)
from test.utils.common_dataclasses import CompilerArgs, PerRankGenerator, Platforms
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework
from test.utils.unit_test_framework import UnitTestFramework

_NON_TRN2 = list(set(Platforms) - {Platforms.TRN2})
_FROZEN_SCALAR_TOPOLOGY = frozen_scalar_topology(WORLD_RANKS)


@nki.jit
def _lnc2_residual_direct_hbm_probe(
    residual: nl.NkiTensor,
    delta: nl.NkiTensor,
) -> nl.NkiTensor:
    """Publish both nonzero hidden lanes through the production residual helper."""
    residual_out = nl.ndarray(
        (2, 6144),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name="lnc2_residual_direct_hbm_probe",
    )
    _residual_add_lnc2(
        out=residual_out,
        residual=residual,
        delta=delta,
    )
    return residual_out


def _lnc2_residual_direct_hbm_probe_ref(
    residual: np.ndarray,
    delta: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "residual_out": np.asarray(
            np.asarray(residual, dtype=np.float32) + np.asarray(delta, dtype=np.float32),
            dtype=ml_dtypes.bfloat16,
        ),
    }


def _lnc2_residual_direct_hbm_probe_inputs(
    _config=None,
) -> dict[str, np.ndarray]:
    residual = np.empty((2, 6144), dtype=ml_dtypes.bfloat16)
    delta = np.empty_like(residual)
    residual[0, :3072] = 1
    residual[0, 3072:] = 2
    residual[1, :3072] = 3
    residual[1, 3072:] = 4
    delta[0, :3072] = 8
    delta[0, 3072:] = 16
    delta[1, :3072] = 8
    delta[1, 3072:] = 16
    return {
        "residual": residual,
        "delta": delta,
    }


def _lnc2_residual_direct_hbm_probe_outputs(
    kernel_inputs: dict,
) -> dict[str, np.ndarray]:
    return {
        "residual_out": np.zeros_like(kernel_inputs["residual"]),
    }


@nki.jit
def _nested_layer_exit_probe(
    layer_entry: nl.NkiTensor,
    layer_delta: nl.NkiTensor,
    name: str,
) -> nl.NkiTensor:
    """Model a nested component publishing the next layer's entry residual."""
    layer_exit = nl.ndarray(
        (2, 6144),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name=name,
    )
    _residual_add_lnc2(
        out=layer_exit,
        residual=layer_entry,
        delta=layer_delta,
    )
    return layer_exit


@nki.jit
def _flattened_residual_common_probe(
    layer_entry: nl.NkiTensor,
    layer_delta: nl.NkiTensor,
    attention_out: nl.NkiTensor,
) -> nl.NkiTensor:
    """Exercise an outer residual add after nested component publication."""
    post_attention_residual = nl.ndarray(
        (2, 6144),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
        name="flattened_residual_common_probe",
    )
    nested_layer_exit = _nested_layer_exit_probe(layer_entry, layer_delta, "nested_layer_exit_probe")
    published_attention = _nested_layer_exit_probe(attention_out, attention_out, "published_attention_probe")
    _residual_add_lnc2(
        out=post_attention_residual,
        residual=nested_layer_exit,
        delta=published_attention,
    )
    return post_attention_residual


def _flattened_residual_common_probe_ref(
    layer_entry: np.ndarray,
    layer_delta: np.ndarray,
    attention_out: np.ndarray,
) -> dict[str, np.ndarray]:
    nested_layer_exit = np.asarray(
        np.asarray(layer_entry, dtype=np.float32) + np.asarray(layer_delta, dtype=np.float32),
        dtype=ml_dtypes.bfloat16,
    )
    attention_delta = np.asarray(
        np.asarray(attention_out, dtype=np.float32) + np.asarray(attention_out, dtype=np.float32),
        dtype=ml_dtypes.bfloat16,
    )
    post_attention_residual = np.asarray(
        np.asarray(nested_layer_exit, dtype=np.float32) + np.asarray(attention_delta, dtype=np.float32),
        dtype=ml_dtypes.bfloat16,
    )
    return {
        "post_attention_residual": post_attention_residual,
    }


def _flattened_residual_common_probe_inputs(
    _config=None,
) -> dict[str, np.ndarray]:
    columns = np.arange(6144, dtype=np.float32)[np.newaxis, :]
    rows = np.arange(2, dtype=np.float32)[:, np.newaxis]
    return {
        "layer_entry": np.asarray(
            rows + columns / 4096.0,
            dtype=ml_dtypes.bfloat16,
        ),
        "layer_delta": np.asarray(
            0.25 + rows / 8.0 - columns / 32768.0,
            dtype=ml_dtypes.bfloat16,
        ),
        "attention_out": np.asarray(
            2.0 + rows + columns / 2048.0,
            dtype=ml_dtypes.bfloat16,
        ),
    }


def _flattened_residual_common_probe_outputs(
    kernel_inputs: dict,
) -> dict[str, np.ndarray]:
    return {
        "post_attention_residual": np.zeros_like(kernel_inputs["layer_entry"]),
    }


def test_layer_plan_marks_index_share_layers() -> None:
    plan = layer_plan(3, layer_offset=2)

    assert plan == (
        (2, "dense", True, 0, 0, None),
        (3, "sparse", False, None, None, 0),
        (4, "sparse", False, None, None, 1),
    )


def test_frozen_layer_dispatch_is_dense_0_to_2_then_sparse_3_to_77() -> None:
    plan = layer_plan(NUM_MODEL_LAYERS)

    assert [entry[1] for entry in plan[:FIRST_DENSE_LAYERS]] == [
        "dense",
        "dense",
        "dense",
    ]
    assert all(entry[1] == "sparse" for entry in plan[FIRST_DENSE_LAYERS:])
    assert plan[0][0] == 0
    assert plan[-1][0] == 77
    assert is_dense_layer(0, layer_offset=2)
    assert not is_dense_layer(1, layer_offset=2)


def test_shipped_indexer_handoff_owners_are_exact() -> None:
    full = all_full_model_layers()
    owners = indexer_owner_layers()

    assert full == (0, 1, 2, *range(6, 78, 4))
    assert len(full) == 21
    assert owners[:10] == (0, 1, 2, 2, 2, 2, 6, 6, 6, 6)
    assert owners[74:78] == (74, 74, 74, 74)


def test_tensor_layer_axes_and_compact_indices_follow_layer_offset() -> None:
    cfg = Trn2Fp8GigaConfig(num_layers=5, layer_offset=2)

    assert cfg.model_layers == (2, 3, 4, 5, 6)
    assert cfg.dense_layers == (2,)
    assert cfg.full_layers == (2, 6)
    assert cfg.sparse_layers == (3, 4, 5, 6)
    assert layer_axis_indices(cfg) == (
        (0, 2, 0, 0, None),
        (1, 3, None, None, 0),
        (2, 4, None, None, 1),
        (3, 5, None, None, 2),
        (4, 6, 1, None, 3),
    )


def test_sparse_moe_stacks_skip_the_dense_layers() -> None:
    full_stack = expected_tensor_specs(Trn2Fp8GigaConfig(num_layers=NUM_MODEL_LAYERS, layer_offset=0))
    dense_only = expected_tensor_specs(Trn2Fp8GigaConfig(num_layers=FIRST_DENSE_LAYERS, layer_offset=0))

    assert full_stack["wq_a_all"][1][0] == NUM_MODEL_LAYERS
    for name in ("gamma_all", "router_weights_all", "router_bias_all", "routed_gate_up_weights_all"):
        assert full_stack[name][1][0] == NUM_MODEL_LAYERS - FIRST_DENSE_LAYERS
        assert dense_only[name][1][0] == 1


def test_fp8_boundary_specs_keep_uint8_payloads_and_block_scales() -> None:
    specs = expected_tensor_specs(
        Trn2Fp8GigaConfig(
            num_layers=1,
            layer_offset=3,
        )
    )

    assert specs["routed_gate_up_weights_all"] == (
        np.dtype(np.uint8),
        (1, 2, 6144, 2, 2048),
    )
    assert specs["routed_gate_up_weights_scale_all"] == (
        np.dtype(np.float32),
        (1, 2, 2, 16, 48),
    )
    assert specs["routed_down_weights_all"] == (
        np.dtype(np.uint8),
        (1, 2, 2048, 6144),
    )
    assert specs["routed_down_weights_scale_all"] == (
        np.dtype(np.float32),
        (1, 2, 48, 16),
    )
    assert specs["shared_gate_up_weights_all"] == (
        np.dtype(np.uint8),
        (1, 2, 6144, 2, 256),
    )
    assert specs["shared_gate_up_weights_scale_all"] == (
        np.dtype(np.float32),
        (1, 2, 2, 2, 48),
    )
    assert specs["shared_down_weights_all"] == (
        np.dtype(np.uint8),
        (1, 2, 256, 6144),
    )
    assert specs["shared_down_weights_scale_all"] == (
        np.dtype(np.float32),
        (1, 2, 48, 2),
    )


def test_fp8_payload_view_is_zero_copy_and_preserves_bytes() -> None:
    payload = np.arange(32, dtype=np.uint8).reshape(2, 4, 4)
    viewed = _view_e4m3_payload(payload)

    assert viewed.shape == payload.shape
    assert np.shares_memory(viewed, payload)
    np.testing.assert_array_equal(viewed.view(np.uint8), payload)


def test_dense_component_output_is_not_residual_added_twice() -> None:
    hidden = np.full(
        (2, 4),
        2.0,
        dtype=np.float32,
    ).astype(ml_dtypes.bfloat16)
    component_output = np.full(
        (2, 4),
        5.0,
        dtype=np.float32,
    ).astype(ml_dtypes.bfloat16)

    dense = _finish_mlp_block(
        hidden,
        component_output,
        is_dense=True,
        io_dtype=hidden.dtype,
    )
    sparse = _finish_mlp_block(
        hidden,
        component_output,
        is_dense=False,
        io_dtype=hidden.dtype,
    )

    np.testing.assert_array_equal(dense, component_output)
    np.testing.assert_array_equal(
        sparse.astype(np.float32),
        np.full((2, 4), 7.0, dtype=np.float32),
    )


def test_exact_frozen_topology_guards_accept_only_shipped_schedule() -> None:
    validate_frozen_scalar_topology(*_FROZEN_SCALAR_TOPOLOGY)
    validate_frozen_window(
        num_layers=NUM_MODEL_LAYERS,
        layer_offset=0,
        index_share_period=INDEX_SHARE_PERIOD,
        index_skip_topk_offset=INDEX_SKIP_TOPK_OFFSET,
        has_prev_indices=False,
    )
    validate_frozen_window(
        num_layers=1,
        layer_offset=3,
        index_share_period=INDEX_SHARE_PERIOD,
        index_skip_topk_offset=INDEX_SKIP_TOPK_OFFSET,
        has_prev_indices=True,
    )

    with pytest.raises(AssertionError, match="index_share_period"):
        validate_frozen_window(
            1,
            0,
            INDEX_SHARE_PERIOD + 1,
            INDEX_SKIP_TOPK_OFFSET,
            False,
        )
    with pytest.raises(AssertionError, match="prev_gather_indices"):
        validate_frozen_window(
            1,
            3,
            INDEX_SHARE_PERIOD,
            INDEX_SKIP_TOPK_OFFSET,
            False,
        )
    with pytest.raises(AssertionError, match="model layers"):
        validate_frozen_window(
            2,
            77,
            INDEX_SHARE_PERIOD,
            INDEX_SKIP_TOPK_OFFSET,
            True,
        )
    unsupported_cp = list(_FROZEN_SCALAR_TOPOLOGY)
    unsupported_cp[0] += 1
    with pytest.raises(AssertionError, match="does not run CP"):
        validate_frozen_scalar_topology(*unsupported_cp)
    wrong_heads = list(_FROZEN_SCALAR_TOPOLOGY)
    wrong_heads[4] += 1
    with pytest.raises(AssertionError, match="scalar topology"):
        validate_frozen_scalar_topology(*wrong_heads)


def test_exact_replica_group_guard_preserves_global_rank_ids() -> None:
    cfg = Trn2Fp8GigaConfig(1)
    groups = exact_replica_groups(cfg)
    validate_exact_replica_groups(
        groups["token"],
        groups["cp"],
        groups["key"],
        groups["oproj"],
        groups["tp"],
        ep_size=cfg.global_ranks,
    )

    rebased_node1 = ReplicaGroup([list(range(8)) for _ in range(16)])
    with pytest.raises(AssertionError, match="token groups must be contiguous blocks of 8 ranks"):
        validate_exact_replica_groups(
            rebased_node1,
            groups["cp"],
            groups["key"],
            groups["oproj"],
            groups["tp"],
            ep_size=cfg.global_ranks,
        )


@pytest.mark.platforms(exclude=_NON_TRN2)
@pytest.mark.skip_simulation
class TestGlm53DecodeGigaKernelTrn2Fp8Publication:
    """Focused LNC2 residual publication without the 128-rank stack."""

    @pytest.mark.fast
    def test_direct_hbm_residual_publishes_both_nonzero_lnc_halves(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ) -> None:
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_lnc2_residual_direct_hbm_probe,
            torch_ref=_lnc2_residual_direct_hbm_probe_ref,
            kernel_input_generator=_lnc2_residual_direct_hbm_probe_inputs,
            output_tensor_descriptor=(_lnc2_residual_direct_hbm_probe_outputs),
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            rtol=0,
            atol=0,
        )

    @pytest.mark.fast
    def test_flattened_residual_uses_common_hidden_sharded_publication(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
    ) -> None:
        UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_flattened_residual_common_probe,
            torch_ref=_flattened_residual_common_probe_ref,
            kernel_input_generator=_flattened_residual_common_probe_inputs,
            output_tensor_descriptor=(_flattened_residual_common_probe_outputs),
        ).run_test(
            test_config=None,
            compiler_args=CompilerArgs(
                logical_nc_config=2,
                platform_target=platform_target,
            ),
            rtol=0,
            atol=0,
        )


def _backend_options() -> list[str]:
    """The compiler's ``--internal-backend-options`` element for every gigakernel compile.

    The backend options must arrive as ONE argv element with the options space-separated inside it: the
    driver appends this element last and it overrides everything before it, so a second element silently
    discards the first.

    * ``--skip-pass=address_rotation_sb`` works around a compiler assert in the SBUF address rotation on
      every LNC2 full-stack compile; the DRAM and PSUM rotations still run.
    * ``--disable-cb-before-global-cc`` is a performance choice: it drops the CoreBarrier the compiler
      inserts before every global collective. At LNC2 that barrier only bounds buffer lifetimes and holds
      program 0 behind program 1; outputs are bit-identical without it.
    """
    options = ["--skip-pass=address_rotation_sb", "--disable-cb-before-global-cc"]
    return [f"--internal-backend-options={' '.join(options)}"]


def _compile_only_ref() -> Callable:
    def compile_only_ref(**_kwargs):
        raise AssertionError("a compile-only target must not execute the CPU reference")

    compile_only_ref.__signature__ = inspect.signature(glm53_decode_giga_kernel)  # ty: ignore[unresolved-attribute]
    return compile_only_ref


def _compile(
    test_manager: Orchestrator,
    platform_target: Platforms,
    per_rank_input_generator: PerRankGenerator,
    global_ranks: int,
    output_keys: list[str],
) -> None:
    """Compile the gigakernel at one launch point; zero weights and caches, values never run."""
    CollectiveUnitTestFramework(
        test_manager=test_manager,
        kernel_entry=glm53_decode_giga_kernel,
        torch_ref=_compile_only_ref(),
        per_rank_input_generator=per_rank_input_generator,
        collective_ranks=global_ranks,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(
            logical_nc_config=2,
            platform_target=platform_target,
            additional_cmd_args=_backend_options(),
        ),
        output_keys=output_keys,
        profile_only=True,
    )


def _compile_window(
    test_manager: Orchestrator,
    platform_target: Platforms,
    cfg: Trn2Fp8GigaConfig,
    indexer_key_limit: int = 0,
) -> None:
    """The plain step over a contiguous layer window: no MTP round."""

    def per_rank_input_generator(rank_id: int) -> dict:
        inputs = build_trn2_fp8_giga_inputs(cfg, rank_id, stack_dir=None)
        if indexer_key_limit:
            inputs["indexer_key_limit"] = indexer_key_limit
        return inputs

    _compile(
        test_manager,
        platform_target,
        per_rank_input_generator,
        cfg.global_ranks,
        list(DEFAULT_OUTPUT_NAMES) + [name for name, _, _ in cfg.kv_cache_stacks[1:]],
    )


def _compile_round(
    test_manager: Orchestrator,
    platform_target: Platforms,
    *,
    emit_mtp_logits: bool,
    nodes: int = 2,
    context: int = CONTEXT,
    indexer_key_limit: int = 0,
    forced_drafts: bool = False,
    cp_degree: int | None = None,
) -> None:
    """One MTP round: 7 drafts, the 78-layer verify, the greedy head and accept."""
    cfg = giga_config(nodes=nodes, context=context, cp_degree=cp_degree)
    topology = Topology(nodes=nodes, lnc2_cp_degree=cp_degree)
    # Any valid round compiles the same graph. The MTP rows and the carry cover the query group's
    # sequences, the attention's own rows its CP group's.
    states = [RoundState(previous_start=0, accepted=SPEC - 1)]
    query_seqs = topology.query_cp_groups
    query_states = [RoundState(previous_start=0, accepted=SPEC - 1)] * query_seqs

    def per_rank_input_generator(rank_id: int) -> dict:
        inputs = static_rank_inputs(rank_id, nodes=nodes, context=context, cp_degree=cp_degree)
        inputs.update(round_inputs(cfg.attention, rank_id, inputs["block_table"], states, query_states=query_states))
        inputs.update(
            carry_inputs(
                np.zeros((topology.node_rows, 1), np.int32),
                np.zeros((query_seqs * SPEC, HIDDEN), np.float32),
                [state.accepted for state in query_states],
            )
        )
        if forced_drafts:
            inputs.update(forced_draft_inputs(num_seqs=query_seqs))
        inputs["emit_mtp_logits"] = emit_mtp_logits
        inputs["indexer_key_limit"] = indexer_key_limit
        return inputs

    _compile(
        test_manager,
        platform_target,
        per_rank_input_generator,
        cfg.global_ranks,
        list(MTP_GATING_OUTPUT_NAMES if emit_mtp_logits else MTP_OUTPUT_NAMES),
    )


@pytest.mark.platforms(exclude=_NON_TRN2)
@pytest.mark.high_rank
@pytest.mark.skip_simulation
@pytest.mark.compile_only
class TestGlm53DecodeMtpRoundTrn2:
    """The served NEFFs: one MTP round over two nodes, as CP8 (16 users) and as the CP4 pair (32 users)."""

    @pytest.mark.parametrize("nodes", (2,))
    def test_full78_mtp_round_lnc2(self, test_manager: Orchestrator, platform_target: Platforms, nodes: int) -> None:
        """CP8 at a 128K context."""
        _compile_round(test_manager, platform_target, emit_mtp_logits=False, nodes=nodes)

    @pytest.mark.parametrize("forced_drafts", (False, True))
    @pytest.mark.parametrize("nodes", (2,))
    def test_full78_mtp_round_lnc2_1m(
        self, test_manager: Orchestrator, platform_target: Platforms, nodes: int, forced_drafts: bool
    ) -> None:
        """CP8 at 1M: the latent cache splits into stacks under the 4 GiB limit. ``forced_drafts`` adds the
        prefill chunks (``mtp_forced_drafts``), so a server needs no plain NEFF."""
        _compile_round(
            test_manager,
            platform_target,
            emit_mtp_logits=False,
            nodes=nodes,
            context=1048576,
            forced_drafts=forced_drafts,
        )

    @pytest.mark.parametrize("indexer_key_limit", (8192, 20480, 40960, 98304, 262144, 524288))
    @pytest.mark.parametrize("nodes", (2,))
    def test_full78_mtp_round_lnc2_1m_bucket(
        self, test_manager: Orchestrator, platform_target: Platforms, nodes: int, indexer_key_limit: int
    ) -> None:
        """The CP8 1M round for batches whose positions all stay below ``indexer_key_limit``.

        The indexer scores only that many keys per rank, which is exact for such a batch: a server runs the
        smallest bucket that covers it, and the full round otherwise.
        """
        _compile_round(
            test_manager,
            platform_target,
            emit_mtp_logits=False,
            nodes=nodes,
            context=1048576,
            indexer_key_limit=indexer_key_limit,
        )

    @pytest.mark.parametrize("forced_drafts", (False, True))
    @pytest.mark.parametrize("context", (CONTEXT, 524288, 1048576))
    def test_full78_mtp_round_lnc2_2node_cp4(
        self, test_manager: Orchestrator, platform_target: Platforms, context: int, forced_drafts: bool
    ) -> None:
        """The CP4 pair: 32 sequences, one per chip, two rows per rank, each chip pair sharing the query
        path. ``forced_drafts`` adds the prefill chunks, so a server needs no plain NEFF."""
        _compile_round(
            test_manager,
            platform_target,
            emit_mtp_logits=False,
            nodes=2,
            context=context,
            cp_degree=4,
            forced_drafts=forced_drafts,
        )

    @pytest.mark.parametrize("nodes", (2,))
    def test_full78_mtp_round_gating_lnc2(
        self, test_manager: Orchestrator, platform_target: Platforms, nodes: int
    ) -> None:
        """CP8 at 128K with the verify and draft logits as extra outputs, for equivalence."""
        _compile_round(test_manager, platform_target, emit_mtp_logits=True, nodes=nodes)


@pytest.mark.platforms(exclude=_NON_TRN2)
@pytest.mark.high_rank
@pytest.mark.skip_simulation
@pytest.mark.compile_only
class TestGlm53CompileTargets:
    """The plain step over layer windows, for teacher-forced equivalence against the checkpoint."""

    @pytest.mark.parametrize("layer_offset", (3, 6))
    def test_single_layer_production_cache_lnc2_2node(
        self, test_manager: Orchestrator, platform_target: Platforms, layer_offset: int
    ) -> None:
        """One sparse layer at CP8, 128K."""
        _compile_window(test_manager, platform_target, Trn2Fp8GigaConfig(num_layers=1, layer_offset=layer_offset))

    @pytest.mark.parametrize("context", (131072, 1048576))
    def test_full78_production_cache_lnc2_2node(
        self, test_manager: Orchestrator, platform_target: Platforms, context: int
    ) -> None:
        """All 78 layers at CP8."""
        _compile_window(
            test_manager, platform_target, Trn2Fp8GigaConfig(num_layers=78, layer_offset=0, context=context)
        )

    @pytest.mark.parametrize("num_layers, layer_offset", ((1, 0), (6, 0)))
    def test_window_production_cache_lnc2_2node_1m(
        self, test_manager: Orchestrator, platform_target: Platforms, num_layers: int, layer_offset: int
    ) -> None:
        """A 1- or 6-layer window at CP8, 1M."""
        _compile_window(
            test_manager,
            platform_target,
            Trn2Fp8GigaConfig(num_layers=num_layers, layer_offset=layer_offset, context=1048576),
        )

    @pytest.mark.parametrize("indexer_key_limit", (8192,))
    @pytest.mark.parametrize("num_layers, layer_offset", ((6, 0),))
    def test_window_production_cache_lnc2_2node_1m_bucket(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_layers: int,
        layer_offset: int,
        indexer_key_limit: int,
    ) -> None:
        """The CP8 window traced at a sequence bucket, as the bucket MTP rounds trace it."""
        _compile_window(
            test_manager,
            platform_target,
            Trn2Fp8GigaConfig(num_layers=num_layers, layer_offset=layer_offset, context=1048576),
            indexer_key_limit=indexer_key_limit,
        )

    @pytest.mark.parametrize("context", (131072, 1048576))
    def test_full78_production_cache_lnc2_2node_cp4(
        self, test_manager: Orchestrator, platform_target: Platforms, context: int
    ) -> None:
        """All 78 layers as the CP4 pair."""
        _compile_window(
            test_manager,
            platform_target,
            Trn2Fp8GigaConfig(num_layers=78, layer_offset=0, context=context, lnc2_cp_degree=4),
        )

    @pytest.mark.parametrize("num_layers, layer_offset", ((1, 0), (6, 0)))
    def test_window_production_cache_lnc2_2node_cp4_1m(
        self, test_manager: Orchestrator, platform_target: Platforms, num_layers: int, layer_offset: int
    ) -> None:
        """A 1- or 6-layer window as the CP4 pair, 1M."""
        _compile_window(
            test_manager,
            platform_target,
            Trn2Fp8GigaConfig(num_layers=num_layers, layer_offset=layer_offset, context=1048576, lnc2_cp_degree=4),
        )
