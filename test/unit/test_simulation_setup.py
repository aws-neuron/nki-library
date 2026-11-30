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
"""Unit tests for simulation_setup: the simulated platform target and the multi-rank adapter.

nki picks the simulated target from NEURON_PLATFORM_TARGET_OVERRIDE. The harness once set
NKI_NC_VERSION instead, which nki does not read, so every trn2 simulation silently ran the
trn3 code paths. The platform tests run real nki.simulate calls so a change in how nki selects
the target fails here rather than in coverage.

The multi-rank tests check what the adapter hands nki.multi_rank_simulate, through a stand-in
that records its arguments, and that the LNC degree takes effect, through the real simulator.
"""

import os
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import nki
import nki.debugger
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest

from test.utils.common_dataclasses import KernelArgs, PerRankLazyInputGenerator, Platforms
from test.utils.debugger_setup import run_debugger_inference
from test.utils.simulation_setup import (
    run_simulator_inference,
    simulate_kernel,
    simulate_multi_rank_kernel,
    simulated_platform_target,
)

_OVERRIDE = "NEURON_PLATFORM_TARGET_OVERRIDE"
_LNC = "NEURON_LOGICAL_NC_CONFIG"

# (nc_version, nc_sub_version) of each platform's compile target.
_EXPECTED_NC = {
    Platforms.TRN1: (2, 0),
    Platforms.TRN2: (3, 0),
    Platforms.TRN3_A0: (4, 0),
    Platforms.TRN3_PDS_A0: (4, 0),
    Platforms.TRN3: (4, 1),
    Platforms.TRN3_PDS: (4, 1),
}


@nki.jit
def _nc_version_kernel():
    """Return [nc_version, nc_sub_version] of the simulated target."""
    out = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.shared_hbm)
    versions = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=versions[:, 0:1], value=float(nisa.get_nc_version().value))
    nisa.memset(dst=versions[:, 1:2], value=float(nisa.get_nc_sub_version()))
    nisa.dma_copy(dst=out, src=versions)
    return out


def _as_nc(output) -> tuple[int, int]:
    nc_version, nc_sub_version = (int(v) for v in np.asarray(output).ravel())
    return nc_version, nc_sub_version


@pytest.fixture(autouse=True)
def _no_exported_override(monkeypatch):
    monkeypatch.delenv(_OVERRIDE, raising=False)


@pytest.mark.parametrize("platform", list(Platforms), ids=str)
def test_simulate_kernel_simulates_platform(platform):
    (output,) = simulate_kernel(_nc_version_kernel, {}, 1, platform_target=platform)

    assert _as_nc(output) == _EXPECTED_NC[platform]
    assert _OVERRIDE not in os.environ


def test_platform_overrides_exported_target_and_restores_it(monkeypatch):
    monkeypatch.setenv(_OVERRIDE, "trn3")

    (output,) = simulate_kernel(_nc_version_kernel, {}, 1, platform_target=Platforms.TRN2)

    assert _as_nc(output) == _EXPECTED_NC[Platforms.TRN2]
    assert os.environ[_OVERRIDE] == "trn3"


@pytest.mark.parametrize("platform", [Platforms.TRN2, Platforms.TRN3_A0], ids=str)
def test_run_simulator_inference_simulates_compiler_input_platform(platform):
    kernel_under_test = cast(
        KernelArgs,
        SimpleNamespace(
            kernel_func=_nc_version_kernel,
            kernel_input={},
            compiler_input=SimpleNamespace(platform_target=platform, logical_nc_config=1),
            inference_args=SimpleNamespace(collective_ranks=1),
            validation_args=SimpleNamespace(golden_output={"out": np.zeros((1, 2), dtype=np.float32)}),
        ),
    )

    outputs = run_simulator_inference(kernel_under_test)

    assert not outputs.is_multi_rank
    assert _as_nc(outputs.ranks[0]["out"]) == _EXPECTED_NC[platform]
    assert _OVERRIDE not in os.environ


def test_override_restored_when_block_raises():
    with pytest.raises(RuntimeError, match="kernel failed"):
        with simulated_platform_target(Platforms.TRN3_A0):
            assert os.environ[_OVERRIDE] == "trn3pre"
            raise RuntimeError("kernel failed")

    assert _OVERRIDE not in os.environ


def test_no_platform_leaves_environment_unchanged(monkeypatch):
    monkeypatch.setenv(_OVERRIDE, "trn2")

    with simulated_platform_target(None):
        assert os.environ[_OVERRIDE] == "trn2"

    assert os.environ[_OVERRIDE] == "trn2"


def test_debugger_mode_uses_compile_target(monkeypatch, tmp_path):
    targets_seen = []
    monkeypatch.setattr(
        nki.debugger, "debug_kernel", lambda *args, **kwargs: targets_seen.append(os.environ.get(_OVERRIDE))
    )

    run_debugger_inference(
        kernel_func=_nc_version_kernel,
        kernel_input={},
        dump_dir=os.path.join(str(tmp_path), "debug_output"),
        platform_target=Platforms.TRN3_A0,
    )

    assert targets_seen == ["trn3pre"]
    assert _OVERRIDE not in os.environ


@nki.jit
def _num_programs_kernel():
    """Return the number of programs (the LNC degree) the kernel runs with."""
    out = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    count = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=count, value=float(nl.num_programs()))
    nisa.dma_copy(dst=out, src=count)
    return out


@pytest.mark.parametrize("lnc_count", [1, 2])
def test_multi_rank_simulation_runs_the_lnc_degree(monkeypatch, lnc_count):
    # The test's LNC degree replaces an exported one for the call, through the real simulator.
    monkeypatch.setenv(_LNC, str(3 - lnc_count))

    results = simulate_multi_rank_kernel(
        _num_programs_kernel, {}, world_size=2, lnc_count=lnc_count, platform_target=Platforms.TRN2
    )

    assert [[int(np.asarray(output).item()) for output in outputs] for outputs in results] == [[lnc_count]] * 2
    assert os.environ[_LNC] == str(3 - lnc_count)


@dataclass
class _FakeNki:
    """Stands in for nki: records what ``multi_rank_simulate`` is given, and the LNC degree and simulated target set at
    the call, then raises ``failure`` if one is set, or returns ``results``."""

    results: list[Any] = field(default_factory=list)
    failure: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def multi_rank_simulate(self, kernel, *, world_size, per_rank_inputs):
        self.calls.append(
            {
                "kernel": kernel,
                "world_size": world_size,
                "per_rank_inputs": per_rank_inputs,
                "lnc": os.environ.get(_LNC),
                "platform_target": os.environ.get(_OVERRIDE),
            }
        )
        if self.failure is not None:
            raise self.failure
        return self.results


@pytest.fixture
def fake_nki(monkeypatch) -> _FakeNki:
    stand_in = _FakeNki()
    monkeypatch.setitem(sys.modules, "nki", stand_in)
    return stand_in


def _kernel(**kwargs):
    return kwargs


def _kernel_args(kernel_input, collective_ranks, golden_output, *, lnc=2, platform=Platforms.TRN2) -> KernelArgs:
    return cast(
        KernelArgs,
        SimpleNamespace(
            kernel_func=_kernel,
            kernel_input=kernel_input,
            compiler_input=SimpleNamespace(logical_nc_config=lnc, platform_target=platform),
            inference_args=SimpleNamespace(collective_ranks=collective_ranks),
            validation_args=SimpleNamespace(golden_output=golden_output),
        ),
    )


def test_multi_rank_simulation_passes_rank_inputs_in_rank_order(fake_nki, monkeypatch):
    monkeypatch.delenv(_LNC, raising=False)
    calls = []

    def generate(rank_id):
        calls.append(rank_id)
        return {"input": np.array([rank_id], dtype=np.float32), "scale": 2}

    fake_nki.results = [np.array([10]), (np.array([20]), np.array([30])), None, np.array([40])]

    results = simulate_multi_rank_kernel(
        _kernel, PerRankLazyInputGenerator(generate), world_size=4, lnc_count=2, platform_target=Platforms.TRN3_A0
    )

    assert calls == [0, 1, 2, 3]
    (call,) = fake_nki.calls
    assert call["kernel"] is _kernel
    assert call["world_size"] == 4
    assert call["lnc"] == "2"
    assert call["platform_target"] == "trn3pre"
    assert [args for args, _ in call["per_rank_inputs"]] == [()] * 4
    for rank_id, (_, kwargs) in enumerate(call["per_rank_inputs"]):
        assert list(kwargs) == ["input", "scale"]
        np.testing.assert_array_equal(kwargs["input"], np.array([rank_id], dtype=np.float32))
        assert kwargs["scale"] == 2
    assert [len(outputs) for outputs in results] == [1, 2, 0, 1]
    assert _LNC not in os.environ
    assert _OVERRIDE not in os.environ


def test_dict_input_gives_every_rank_the_arguments_with_its_own_aliased_arrays(fake_nki):
    # A dict is the same input set for every rank, as on hardware. The simulator writes each rank's result into the
    # array of a .must_alias_input parameter, so each rank gets its own; read-only arrays stay shared.
    shared = np.arange(4, dtype=np.float32)
    aliased = np.zeros(4, dtype=np.float32)
    fake_nki.results = [None, None, None]

    simulate_multi_rank_kernel(
        _kernel,
        {"x": shared, "out.must_alias_input": aliased},
        world_size=3,
        lnc_count=1,
        platform_target=Platforms.TRN2,
    )

    rank_inputs = [kwargs for _, kwargs in fake_nki.calls[0]["per_rank_inputs"]]
    assert all(list(kwargs) == ["x", "out"] for kwargs in rank_inputs)
    assert all(kwargs["x"] is shared for kwargs in rank_inputs)
    assert rank_inputs[0]["out"] is aliased
    for later in rank_inputs[1:]:
        assert not np.may_share_memory(later["out"], aliased)
        np.testing.assert_array_equal(later["out"], aliased)
    assert not np.may_share_memory(rank_inputs[1]["out"], rank_inputs[2]["out"])


def test_rank_inputs_sharing_an_aliased_array_get_their_own_copy(fake_nki):
    buffer = np.zeros((2, 4), dtype=np.float32)
    fake_nki.results = [None, None]

    # Views of one buffer share its memory; each later rank's view is copied.
    simulate_multi_rank_kernel(
        _kernel,
        PerRankLazyInputGenerator(lambda rank_id: {"out.must_alias_input": buffer[:, :]}),
        world_size=2,
        lnc_count=1,
        platform_target=Platforms.TRN2,
    )

    (_, rank0), (_, rank1) = fake_nki.calls[0]["per_rank_inputs"]
    assert np.may_share_memory(rank0["out"], buffer)
    assert not np.may_share_memory(rank1["out"], buffer)


def test_multi_rank_simulation_rejects_a_result_count_other_than_the_world_size(fake_nki):
    fake_nki.results = [np.array([1])]

    with pytest.raises(RuntimeError, match="returned 1 results for 2 ranks"):
        simulate_multi_rank_kernel(_kernel, {}, world_size=2, lnc_count=1, platform_target=Platforms.TRN2)


def test_multi_rank_simulation_restores_both_variables_and_resets_state_when_nki_raises(fake_nki, monkeypatch):
    monkeypatch.setenv(_OVERRIDE, "trn2")
    monkeypatch.setenv(_LNC, "1")
    resets = []
    monkeypatch.setattr("test.utils.simulation_setup._reset_kernel_global_state", lambda: resets.append(True))
    fake_nki.failure = RuntimeError("rank 1 failed")

    with pytest.raises(RuntimeError, match="rank 1 failed"):
        simulate_multi_rank_kernel(_kernel, {}, world_size=2, lnc_count=2, platform_target=Platforms.TRN3_A0)

    assert (fake_nki.calls[0]["lnc"], fake_nki.calls[0]["platform_target"]) == ("2", "trn3pre")
    assert (os.environ[_LNC], os.environ[_OVERRIDE]) == ("1", "trn2")
    assert resets == [True]


@dataclass
class _RecordingMultiRankSimulator:
    """Stands in for ``simulate_multi_rank_kernel``: records its arguments and returns ``results``."""

    results: list[list[Any]]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, kernel_func, kernel_input, world_size, lnc_count, platform_target):
        self.calls.append(
            {
                "kernel_func": kernel_func,
                "kernel_input": kernel_input,
                "world_size": world_size,
                "lnc_count": lnc_count,
                "platform_target": platform_target,
            }
        )
        return self.results


def test_run_simulator_inference_returns_rank_ordered_named_outputs(monkeypatch):
    generator = PerRankLazyInputGenerator(lambda rank_id: {"input": np.array([rank_id], dtype=np.float32)})
    golden = {"first": np.zeros(1, dtype=np.float32), "second": np.zeros(1, dtype=np.float32)}
    kernel_args = _kernel_args(generator, collective_ranks=4, golden_output=golden, lnc=2, platform=Platforms.TRN3_A0)
    simulator = _RecordingMultiRankSimulator([[np.array([2 * r]), np.array([2 * r + 1])] for r in range(4)])
    monkeypatch.setattr("test.utils.simulation_setup.simulate_multi_rank_kernel", simulator)

    outputs = run_simulator_inference(kernel_args)

    assert simulator.calls == [
        {
            "kernel_func": _kernel,
            "kernel_input": generator,
            "world_size": 4,
            "lnc_count": 2,
            "platform_target": Platforms.TRN3_A0,
        }
    ]
    assert outputs.is_multi_rank
    assert [list(rank_outputs) for rank_outputs in outputs.ranks] == [["first", "second"]] * 4
    np.testing.assert_array_equal(outputs.ranks[0]["first"], np.array([0]))
    np.testing.assert_array_equal(outputs.ranks[3]["second"], np.array([7]))


def test_run_simulator_inference_names_the_rank_returning_too_few_outputs(monkeypatch):
    kernel_args = _kernel_args({}, collective_ranks=2, golden_output={"out": np.zeros(1, dtype=np.float32)})
    monkeypatch.setattr(
        "test.utils.simulation_setup.simulate_multi_rank_kernel",
        _RecordingMultiRankSimulator([[np.array([1])], []]),
    )

    with pytest.raises(RuntimeError, match=r"^Rank 1 kernel returned 0 outputs but expected 1\."):
        run_simulator_inference(kernel_args)


def test_run_simulator_inference_preserves_single_rank_path(monkeypatch):
    kernel_args = _kernel_args(
        {"input": np.array([1], dtype=np.float32)},
        collective_ranks=1,
        golden_output={"out": np.zeros(1, dtype=np.float32)},
    )
    monkeypatch.setattr(
        "test.utils.simulation_setup.simulate_kernel",
        lambda *args, **kwargs: [np.array([7], dtype=np.float32)],
    )
    monkeypatch.setattr(
        "test.utils.simulation_setup.simulate_multi_rank_kernel",
        lambda *args, **kwargs: pytest.fail("multi-rank simulator should not run"),
    )

    outputs = run_simulator_inference(kernel_args)

    assert outputs.ranks == [{"out": outputs.ranks[0]["out"]}]
    assert not outputs.is_multi_rank
    np.testing.assert_array_equal(outputs.ranks[0]["out"], np.array([7], dtype=np.float32))
