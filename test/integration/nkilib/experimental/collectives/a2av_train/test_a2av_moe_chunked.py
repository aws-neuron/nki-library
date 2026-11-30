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
"""EP8 hardware tests for the chunked MoE kernels ``a2av_moe_chunked_fwd`` and ``a2av_moe_chunked_bwd``.

Each test kernel runs the chunked path and a single round at dropless capacity (single-shot) in
one NEFF and returns their difference. The chunked results are checked against the torch
reference; the difference must be exactly zero for the forward output and the row gradient, and
for the weight gradients when one round suffices (more rounds regroup the fp32 sum). The backward
test kernel also runs the chunked forward: the backward's recomputed output must equal it exactly.

Every test also runs the write-only HBM buffer gate (``neff_overlap_gate``) on its compiled
kernel: it must have no shared-HBM buffer that is written and never read. The backward capacity
sweep exists because such a buffer once landed on the row gradient at one receive capacity only.
"""

import importlib
import inspect
import os
import shutil

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest
from nki.collectives import ReplicaGroup
from nkilib.experimental.collectives.a2av_train.a2av_moe_chunked import (
    a2av_moe_chunked_bwd,
    a2av_moe_chunked_fwd,
)
from nkilib.experimental.collectives.a2av_train.a2av_moe_chunked_tables import (
    build_a2av_moe_chunked_tables,
    water_fill_grants,
)
from nkilib.experimental.collectives.a2av_train.a2av_moe_chunked_torch import (
    a2av_moe_chunked_bwd_torch_ref,
    a2av_moe_chunked_fwd_torch_ref,
)

from test.integration.nkilib.experimental.collectives.a2av_train.neff_overlap_gate import (
    assert_no_write_only_buffers,
)
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework, SimDistRunner

_EP = 8
# The torch refs issue three collectives per round, so the R=4 cases need 12. SimDistRunner stops
# discovering collectives after MAX_COLLECTIVE_PASSES (10) and its final pass then waits forever
# for the missing ones; raise the cap for this module only.
_MAX_REF_COLLECTIVES = 16
_ROWS = 1024
# (hidden, intermediate, block size): small shapes for the case matrix, and Qwen3-235B-A22B.
_SMALL = (512, 256, 256)
_QWEN3_235B = (4096, 1536, 512)
_BF16 = ml_dtypes.bfloat16
_RUNTIME_ENV = {"NEURON_RT_EXPERIMENTAL_CC_CONTROL_FLOW_ENABLE": "1"}
_TABLES = (
    "round_send_counts",
    "round_source_indices",
    "round_send_lengths",
    "round_send_rank_counts",
    "round_recv_rank_counts",
    "round_combine_rows",
    "round_block_expert",
    "round_block_row_start",
    "round_block_valid_rows",
    "round_active_blocks",
)


@pytest.fixture(autouse=True)
def _ref_collective_cap(monkeypatch):
    """Let SimDistRunner discover all of the round loop's reference collectives."""
    monkeypatch.setattr(SimDistRunner, "MAX_COLLECTIVE_PASSES", _MAX_REF_COLLECTIVES)


def _routing(kind: str, num_local_experts: int, skew: float) -> np.ndarray:
    """[EP, N] global expert per routed row. ``skew``: the hot expert gets ``skew`` x its balanced rows."""
    num_experts = _EP * num_local_experts
    rng = np.random.RandomState(7)
    hot = num_experts // 2 + 1
    balanced = _ROWS * _EP // num_experts
    allowed = np.arange(num_experts)
    if kind == "zero_recv":
        allowed = allowed[allowed // num_local_experts != 3]
    others = allowed[allowed != hot] if skew > 1 else allowed
    hot_total = round(skew * balanced) if skew > 1 else 0
    weights = 1.0 + np.arange(_EP) / _EP
    # Uneven per-source hot rows, at most every row of a source, so water-filling splits sources.
    hot_rows = np.minimum(np.floor(hot_total * weights / weights.sum()).astype(np.int64), _ROWS)
    for _ in range(hot_total - int(hot_rows.sum())):
        hot_rows[np.argmin(np.where(hot_rows < _ROWS, hot_rows, np.iinfo(np.int64).max))] += 1
    ids = np.empty((_EP, _ROWS), dtype=np.int64)
    for source in range(_EP):
        base, extra = divmod(_ROWS - int(hot_rows[source]), len(others))
        rows_per_expert = np.full(len(others), base)
        rows_per_expert[np.roll(np.arange(len(others)), source)[:extra]] += 1
        ids[source] = rng.permutation(
            np.concatenate([np.full(int(hot_rows[source]), hot), np.repeat(others, rows_per_expert)])
        )
    return ids


def _counts(ids: np.ndarray, num_local_experts: int) -> np.ndarray:
    return np.stack(
        [np.bincount(row, minlength=_EP * num_local_experts).reshape(_EP, num_local_experts) for row in ids]
    )


def _plan(num_local_experts: int, block: int) -> dict:
    """Chunked sizes: each (destination, local expert) receives at most 2x its balanced rows per round.

    The receive capacity has one block of slack past the most rows a round can receive.
    """
    quota = 2 * _ROWS // num_local_experts
    return {
        "expert_quota": quota,
        "recv_capacity": num_local_experts * quota + block,
        "r_max": -(-_EP * _ROWS // quota),
    }


def _case_inputs(
    kind: str,
    num_local_experts: int,
    skew: float,
    backward: bool,
    recv_capacity: int | None = None,
    shape=_SMALL,
):
    """Per-rank input generator and the round count of the routing; ``shape`` is (H, I, B)."""
    hidden, intermediate, block = shape
    ids = _routing(kind, num_local_experts, skew)
    counts = _counts(ids, num_local_experts)
    plan = _plan(num_local_experts, block)
    if recv_capacity is not None:
        plan["recv_capacity"] = recv_capacity
    single = _EP * _ROWS
    replica_group = ReplicaGroup([list(range(_EP))])

    def create_inputs(rank_id: int) -> dict:
        rng = np.random.default_rng(1000 + rank_id)
        chunked = build_a2av_moe_chunked_tables(
            ids[rank_id],
            counts,
            rank_id,
            plan["expert_quota"],
            plan["recv_capacity"],
            block,
            plan["r_max"],
        )
        single_shot = build_a2av_moe_chunked_tables(ids[rank_id], counts, rank_id, single, single + block, block, 1)
        weights_rng = np.random.default_rng(5000 + rank_id)
        inputs = {
            "routed_input": rng.uniform(-0.25, 0.25, (_ROWS, hidden)).astype(_BF16),
            "gate_up_proj_weight": weights_rng.uniform(
                -0.05, 0.05, (num_local_experts, hidden, 2, intermediate)
            ).astype(_BF16),
            "down_proj_weight": weights_rng.uniform(-0.05, 0.05, (num_local_experts, intermediate, hidden)).astype(
                _BF16
            ),
            "replica_group": replica_group,
            "recv_capacity": plan["recv_capacity"],
            "single_shot_capacity": single + block,
            "block_size": block,
        }
        if backward:
            inputs["grad_combined"] = rng.uniform(-0.1, 0.1, (_ROWS, hidden)).astype(_BF16)
        for prefix, tables in (("", chunked), ("ss_", single_shot)):
            for name in ("num_rounds", *_TABLES):
                inputs[prefix + name] = tables[name]
        return inputs

    return create_inputs, len(water_fill_grants(counts, plan["expert_quota"]))


def _difference(a: nl.NkiTensor, b: nl.NkiTensor) -> nl.NkiTensor:
    """``a - b`` of two ``[R, W]`` tensors, rows split across the programs."""
    rows, width = a.shape
    num_programs = nl.num_programs(axes=0)
    program_id = nl.program_id(axis=0)
    out = nl.ndarray((rows, width), dtype=a.dtype, buffer=nl.shared_hbm)
    for tile_idx in nl.affine_range((rows + 127) // 128):
        if tile_idx % num_programs == program_id:
            start = tile_idx * 128
            end = min(start + 128, rows)
            a_sb = nl.ndarray((end - start, width), dtype=a.dtype, buffer=nl.sbuf)
            b_sb = nl.ndarray((end - start, width), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=a_sb, src=a[start:end, :])
            nisa.dma_copy(dst=b_sb, src=b[start:end, :])
            nisa.tensor_tensor(dst=a_sb, data1=a_sb, data2=b_sb, op=nl.subtract)
            nisa.dma_copy(dst=out[start:end, :], src=a_sb)
    nisa.core_barrier(out, (0, 1))
    return out


@nki.jit
def _fwd_chunked_and_single_shot(
    routed_input,
    gate_up_proj_weight,
    down_proj_weight,
    num_rounds,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_num_rounds,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
):
    """Chunked forward, and its exact difference from the single-shot forward."""
    chunked_tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
    }
    single_tables = {
        "round_send_counts": ss_round_send_counts,
        "round_source_indices": ss_round_source_indices,
        "round_send_lengths": ss_round_send_lengths,
        "round_send_rank_counts": ss_round_send_rank_counts,
        "round_recv_rank_counts": ss_round_recv_rank_counts,
        "round_combine_rows": ss_round_combine_rows,
        "round_block_expert": ss_round_block_expert,
        "round_block_row_start": ss_round_block_row_start,
        "round_block_valid_rows": ss_round_block_valid_rows,
        "round_active_blocks": ss_round_active_blocks,
    }
    chunked = a2av_moe_chunked_fwd.func(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        name_prefix="c_",
    )
    single = a2av_moe_chunked_fwd.func(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        ss_num_rounds,
        **single_tables,
        replica_group=replica_group,
        recv_capacity=single_shot_capacity,
        block_size=block_size,
        name_prefix="s_",
    )
    return chunked, _difference(single, chunked)


def _fwd_chunked_and_single_shot_torch_ref(
    routed_input,
    gate_up_proj_weight,
    down_proj_weight,
    num_rounds,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_num_rounds,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
):
    """Reference of the chunked forward; the expected difference is zero."""
    chunked_tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
    }
    output = a2av_moe_chunked_fwd_torch_ref(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
    )["output"]
    return {"output": output, "single_minus_chunked": np.zeros_like(output)}


@nki.jit
def _bwd_chunked_and_single_shot(
    routed_input,
    grad_combined,
    gate_up_proj_weight,
    down_proj_weight,
    num_rounds,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_num_rounds,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
):
    """Chunked backward, and the exact differences of single-shot and of the chunked forward from it."""
    chunked_tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
    }
    single_tables = {
        "round_send_counts": ss_round_send_counts,
        "round_source_indices": ss_round_source_indices,
        "round_send_lengths": ss_round_send_lengths,
        "round_send_rank_counts": ss_round_send_rank_counts,
        "round_recv_rank_counts": ss_round_recv_rank_counts,
        "round_combine_rows": ss_round_combine_rows,
        "round_block_expert": ss_round_block_expert,
        "round_block_row_start": ss_round_block_row_start,
        "round_block_valid_rows": ss_round_block_valid_rows,
        "round_active_blocks": ss_round_active_blocks,
    }
    common = (routed_input, grad_combined, gate_up_proj_weight, down_proj_weight)
    chunked = a2av_moe_chunked_bwd.func(
        *common,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        name_prefix="c_",
    )
    single = a2av_moe_chunked_bwd.func(
        *common,
        ss_num_rounds,
        **single_tables,
        replica_group=replica_group,
        recv_capacity=single_shot_capacity,
        block_size=block_size,
        name_prefix="s_",
    )
    forward = a2av_moe_chunked_fwd.func(
        routed_input,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
        name_prefix="f_",
    )
    nle, hidden, _, intermediate = gate_up_proj_weight.shape
    flat = ((nle * hidden, 2 * intermediate), (nle * intermediate, hidden))
    diffs = [_difference(single[0], chunked[0])]
    for k, shape in enumerate(flat):
        diffs.append(_difference(single[k + 1].reshape(shape), chunked[k + 1].reshape(shape)))
    diffs.append(_difference(single[3], chunked[3]))
    diffs.append(_difference(forward, chunked[3]))
    return (*chunked, *diffs)


def _bwd_chunked_and_single_shot_torch_ref(
    routed_input,
    grad_combined,
    gate_up_proj_weight,
    down_proj_weight,
    num_rounds,
    round_send_counts,
    round_source_indices,
    round_send_lengths,
    round_send_rank_counts,
    round_recv_rank_counts,
    round_combine_rows,
    round_block_expert,
    round_block_row_start,
    round_block_valid_rows,
    round_active_blocks,
    ss_num_rounds,
    ss_round_send_counts,
    ss_round_source_indices,
    ss_round_send_lengths,
    ss_round_send_rank_counts,
    ss_round_recv_rank_counts,
    ss_round_combine_rows,
    ss_round_block_expert,
    ss_round_block_row_start,
    ss_round_block_valid_rows,
    ss_round_active_blocks,
    replica_group,
    recv_capacity,
    single_shot_capacity,
    block_size,
):
    """Reference of the chunked backward; the expected differences are zero."""
    chunked_tables = {
        "round_send_counts": round_send_counts,
        "round_source_indices": round_source_indices,
        "round_send_lengths": round_send_lengths,
        "round_send_rank_counts": round_send_rank_counts,
        "round_recv_rank_counts": round_recv_rank_counts,
        "round_combine_rows": round_combine_rows,
        "round_block_expert": round_block_expert,
        "round_block_row_start": round_block_row_start,
        "round_block_valid_rows": round_block_valid_rows,
        "round_active_blocks": round_active_blocks,
    }
    grads = a2av_moe_chunked_bwd_torch_ref(
        routed_input,
        grad_combined,
        gate_up_proj_weight,
        down_proj_weight,
        num_rounds,
        **chunked_tables,
        replica_group=replica_group,
        recv_capacity=recv_capacity,
        block_size=block_size,
    )
    nle, hidden, _, intermediate = gate_up_proj_weight.shape
    return {
        **grads,
        "grad_routed_diff": np.zeros_like(grads["grad_routed"]),
        "gate_up_grad_diff": np.zeros((nle * hidden, 2 * intermediate), dtype=np.float32),
        "down_grad_diff": np.zeros((nle * intermediate, hidden), dtype=np.float32),
        "output_diff": np.zeros_like(grads["output"]),
        "forward_minus_output": np.zeros_like(grads["output"]),
    }


class _ScaledValidator(CustomValidator):
    """Pass when ``max |actual - expected| <= tolerance * max |reference|`` (tolerance 0: exact)."""

    expected: np.ndarray
    reference: np.ndarray
    tolerance: float
    label: str

    def validate(self, inference_output: np.ndarray) -> bool:
        actual = np.frombuffer(inference_output.tobytes(), dtype=self.expected.dtype).reshape(self.expected.shape)
        error = float(np.max(np.abs(actual.astype(np.float32) - self.expected.astype(np.float32)), initial=0.0))
        bound = self.tolerance * float(np.max(np.abs(self.reference.astype(np.float32)), initial=0.0))
        passed = bool(np.isfinite(error)) and error <= bound
        if not passed:
            self._print_with_log(f"{self.label}: max_abs_error={error} exceeds {bound}")
        return passed


def _validator(expected: np.ndarray, reference: np.ndarray, tolerance: float, label: str):
    attributes = {"expected": expected, "reference": reference, "tolerance": tolerance, "label": label}
    validator = type(f"{label}_validator", (_ScaledValidator,), attributes)
    return CustomValidatorWithOutputTensorData(validator=validator, output_ndarray=expected)


# Against the fp32 reference: the kernels compute in bf16 with fp32 accumulation.
_REFERENCE_TOLERANCE = 3e-2


def _fwd_comparator(rank_id: int, golden: dict) -> dict:
    del rank_id
    output = golden["output"]
    return {
        "output": _validator(output, output, _REFERENCE_TOLERANCE, "output"),
        "single_minus_chunked": _validator(golden["single_minus_chunked"], output, 0.0, "single_minus_chunked"),
    }


def _bwd_comparator(rounds: int):
    # One round adds the same fp32 per-expert gradients as single-shot; more rounds regroup them.
    weight_diff_tolerance = 0.0 if rounds == 1 else 1e-2

    def comparator(rank_id: int, golden: dict) -> dict:
        del rank_id
        # In the kernel's output order: the validation maps outputs to these keys by position.
        checks = {}
        for name in ("grad_routed", "gate_up_proj_weight_grad", "down_proj_weight_grad", "output"):
            checks[name] = _validator(golden[name], golden[name], _REFERENCE_TOLERANCE, name)
        for name, ref, tolerance in (
            ("grad_routed_diff", "grad_routed", 0.0),
            ("gate_up_grad_diff", "gate_up_proj_weight_grad", weight_diff_tolerance),
            ("down_grad_diff", "down_proj_weight_grad", weight_diff_tolerance),
            ("output_diff", "output", 0.0),
            ("forward_minus_output", "output", 0.0),
        ):
            checks[name] = _validator(golden[name], golden[ref], tolerance, name)
        return checks

    return comparator


def _check_placement(test_manager: Orchestrator) -> None:
    assert_no_write_only_buffers(test_manager.get_test_artifact_output_path())


def _source_line(module, text: str) -> int:
    """Line of ``module``'s source that contains ``text`` (source lines appear in ``module.mlir`` locations)."""
    lines = inspect.getsource(module).split("\n")
    return 1 + next(k for k, line in enumerate(lines) if text in line)


# The package re-exports the kernels under their module names, so load the modules themselves.
a2av_moe_chunked_module = importlib.import_module("nkilib.experimental.collectives.a2av_train.a2av_moe_chunked")
permute_a2av_module = importlib.import_module("nkilib.experimental.collectives.a2av_train.permute_a2av")

# The read of every unconsumed dispatch output (``_keep_live``), and the read of permute_a2av's
# NLE > 1 rendezvous buffer (``read_ready_gate``): removing either must make the gate fail.
_KEEP_LIVE_READ = (a2av_moe_chunked_module, "read = nisa.dma_copy(dst=sink", "c_x_packed_dispatch_meta_out")
_READY_GATE_READ = (permute_a2av_module, "gate_read_copy = nisa.dma_copy(", "c_x_dispatch_ready_gate_dst")


def _check_gate_catches_missing_reads(test_manager: Orchestrator, tmp_path, control) -> None:
    """Negative control on this test's own artifacts: without the given reads, the gate fails."""
    module, text, expected = control
    artifacts = test_manager.get_test_artifact_output_path()
    with open(os.path.join(artifacts, "artifacts", "module.mlir")) as f:
        lines = f.read().split("\n")
    marker = f'{os.path.basename(module.__file__)}":{_source_line(module, text)}:'
    kept = [line for line in lines if not ("nisa.dma_copy(" in line and marker in line)]
    assert len(kept) < len(lines), f"no read found at {marker}"
    out = tmp_path / f"control_{expected}"
    (out / "artifacts").mkdir(parents=True)
    (out / "artifacts" / "module.mlir").write_text("\n".join(kept))
    shutil.copy(os.path.join(artifacts, "file.neff"), out / "file.neff")
    # The gate must flag the buffer whose read was removed. Where it then locates the buffer
    # depends on the compiler: newer neuronx-cc releases do not name these buffers in
    # def.json, so the message ends "not located in def.json" instead of "at [...]".
    with pytest.raises(AssertionError, match=rf"{expected}: written and never read; (at |not located)"):
        assert_no_write_only_buffers(str(out))


def _run_fwd(test_manager: Orchestrator, platform_target: Platforms, create_inputs) -> None:
    CollectiveUnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_fwd_chunked_and_single_shot,
        torch_ref=_fwd_chunked_and_single_shot_torch_ref,
        per_rank_input_generator=create_inputs,
        collective_ranks=_EP,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        output_keys=["output", "single_minus_chunked"],
        inference_args=InferenceArgs(collective_ranks=_EP, env_vars=_RUNTIME_ENV),
        custom_comparator=_fwd_comparator,
    )
    _check_placement(test_manager)


def _run_bwd(test_manager: Orchestrator, platform_target: Platforms, create_inputs, rounds: int) -> None:
    CollectiveUnitTestFramework(
        test_manager=test_manager,
        kernel_entry=_bwd_chunked_and_single_shot,
        torch_ref=_bwd_chunked_and_single_shot_torch_ref,
        per_rank_input_generator=create_inputs,
        collective_ranks=_EP,
    ).run_test(
        test_config=None,
        compiler_args=CompilerArgs(logical_nc_config=2, platform_target=platform_target),
        output_keys=[
            "grad_routed",
            "gate_up_proj_weight_grad",
            "down_proj_weight_grad",
            "output",
            "grad_routed_diff",
            "gate_up_grad_diff",
            "down_grad_diff",
            "output_diff",
            "forward_minus_output",
        ],
        inference_args=InferenceArgs(collective_ranks=_EP, env_vars=_RUNTIME_ENV),
        custom_comparator=_bwd_comparator(rounds),
    )
    _check_placement(test_manager)


_CASES = (
    pytest.param("balanced", 1.0, 1, marks=pytest.mark.fast, id="balanced"),
    pytest.param("skew", 2.0, 1, id="skew2"),
    pytest.param("skew", 3.0, 2, marks=pytest.mark.fast, id="skew3"),
    pytest.param("skew", 8.0, 4, id="skew8"),
    pytest.param("zero_recv", 1.0, 1, id="zero_recv"),
)


@pytest_test_metadata(name="ChunkedA2avMoe")
@pytest_marks(["collectives", "ChunkedA2avMoe"])
@pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
@pytest.mark.high_rank
@pytest.mark.skip_simulation  # reads the compiled module.mlir, which simulation does not produce
class TestA2avMoeChunked:
    """Chunked dispatch -> packed BWMM -> combine against single-shot and the reference."""

    @pytest.mark.parametrize("num_local_experts", [1, 2])
    @pytest.mark.parametrize("routing, skew, expected_rounds", _CASES)
    def test_a2av_moe_chunked_fwd(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
        routing: str,
        skew: float,
        expected_rounds: int,
    ):
        """Forward: reference within tolerance, single-shot bitwise."""
        create_inputs, rounds = _case_inputs(routing, num_local_experts, skew, backward=False)
        assert rounds == expected_rounds
        _run_fwd(test_manager, platform_target, create_inputs)

    @pytest.mark.parametrize("num_local_experts", [1, 2])
    @pytest.mark.parametrize("routing, skew, expected_rounds", _CASES)
    def test_a2av_moe_chunked_bwd(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        num_local_experts: int,
        routing: str,
        skew: float,
        expected_rounds: int,
        tmp_path,
    ):
        """Backward: reference within tolerance; single-shot bitwise for dx and the recomputed output,
        and for dW at R == 1; the recomputed output bitwise equal to the forward's.

        With two local experts, also the gate's negative controls for both kinds of read.
        """
        create_inputs, rounds = _case_inputs(routing, num_local_experts, skew, backward=True)
        assert rounds == expected_rounds
        _run_bwd(test_manager, platform_target, create_inputs, rounds)
        if num_local_experts > 1:
            for control in (_KEEP_LIVE_READ, _READY_GATE_READ):
                _check_gate_catches_missing_reads(test_manager, tmp_path, control)

    @pytest.mark.parametrize("recv_capacity", [2048, 4096, 8192, 16384])
    def test_a2av_moe_chunked_bwd_capacity(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        recv_capacity: int,
        tmp_path,
    ):
        """Backward, one local expert, one round at receive capacities around the placement bug.

        Also the gate's negative control: with the keep-live reads removed from this kernel's
        ``module.mlir``, the gate must fail.
        """
        create_inputs, rounds = _case_inputs("balanced", 1, 1.0, backward=True, recv_capacity=recv_capacity)
        assert rounds == 1
        _run_bwd(test_manager, platform_target, create_inputs, rounds)
        _check_gate_catches_missing_reads(test_manager, tmp_path, _KEEP_LIVE_READ)

    @pytest.mark.parametrize("backward", [False, True], ids=["fwd", "bwd"])
    @pytest.mark.parametrize(
        "routing, skew, expected_rounds",
        [pytest.param("balanced", 1.0, 1, id="balanced"), pytest.param("skew", 3.0, 2, id="skew3")],
    )
    def test_a2av_moe_chunked_qwen3_235b_shapes(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        routing: str,
        skew: float,
        expected_rounds: int,
        backward: bool,
    ):
        """Qwen3-235B-A22B expert shapes (H=4096, I=1536, B=512), two local experts, R = 1 and 2."""
        create_inputs, rounds = _case_inputs(routing, 2, skew, backward=backward, shape=_QWEN3_235B)
        assert rounds == expected_rounds
        if backward:
            _run_bwd(test_manager, platform_target, create_inputs, rounds)
        else:
            _run_fwd(test_manager, platform_target, create_inputs)
