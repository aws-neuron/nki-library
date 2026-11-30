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
"""Unit tests for pytest_plugin session trace-mode resolution.

Regression coverage for a trace-mode reporting mismatch. resolve_session_trace_mode is the
single source of truth for both the executed trace mode (session_trace_mode fixture) and the
one reported to SQS/dashboards (SessionContext), so any remote host pool must resolve to
CompileAndInfer or hardware runs get mislabeled compile_only and undercounted:
  * ``--target-host`` (static host list) and ``--target-host-file`` (``--shared-fleet``'s
    static-file form), and
  * a plugin-provisioned fleet, which carries NO CLI flag -- it is signalled only by the
    HostProvisioningResult the provisioning plug-in returns to the controller (stashed on
    config; workers rebuild it from workerinput). This is the production pipeline path, so a
    drift here mislabels real pipeline hardware runs.
resolve_session_trace_mode projects remote-vs-local off resolve_host_provisioning_mode, which
reads that result from config, so these tests set it there (see _config).
"""

import json
import os
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
from _pytest.config.argparsing import Parser
from _pytest.stash import Stash

from test.unit.fetched_weights_fakes import record_file_loads
from test.utils import metadata_loader, simulation_setup
from test.utils.common_dataclasses import HostProvisioningResult, JunitProperty, TraceMode
from test.utils.host_communication import CommandResult, ParamikoCommunication
from test.utils.pytest_plugin import (
    _MATH_THREAD_ENV_VARS,
    KEEP_FAST_PROPERTY,
    SIMULATION_MARKER_PROPERTY,
    _limit_worker_math_threads,
    add_junit_property,
    apply_host_provisioning_result,
    check_fetched_weights_file_option,
    get_pytest_mark_names,
    make_host_manager,
    pytest_addoption,
    record_keep_fast,
    record_simulation_marker,
    resolve_session_trace_mode,
    trace_mode,
)
from test.utils.simulation_setup import apply_xfail_simulation
from test.utils.simulation_xfails import SIMULATION_XFAIL_REASON


@pytest.mark.parametrize("args", [[], ["--nki-compilation-mode", "tracer"]])
def test_nki_compilation_mode_uses_tracer(args):
    cli = Parser(_ispytest=True)
    pytest_addoption(cli)

    assert cli.parse(args).nki_compilation_mode == "tracer"


def test_nki_compilation_mode_rejects_removed_frontend():
    cli = Parser(_ispytest=True)
    pytest_addoption(cli)

    with pytest.raises(pytest.UsageError, match="invalid choice"):
        cli.parse(["--nki-compilation-mode", "parser"])


def test_a_fetched_weights_file_named_on_the_command_line_is_checked_by_the_controller_and_not_by_a_worker(tmp_path):
    options = {"fetched_weights_file": str(tmp_path / "absent.json")}
    controller = cast(pytest.Config, SimpleNamespace(getoption=options.get))
    worker = cast(pytest.Config, SimpleNamespace(getoption=options.get, workerinput={}))

    with pytest.raises(pytest.UsageError, match="does not exist"):
        check_fetched_weights_file_option(controller)
    check_fetched_weights_file_option(worker)


def _flags(**overrides):
    """Return a get_feature_flag side effect that resolves flag values by key."""

    def _side_effect(config, key, *args, **kwargs):
        return overrides.get(key)

    return _side_effect


def _config(*, plugin_provisioned=False):
    """A config with a real (empty) config.stash — resolve_session_trace_mode /
    resolve_host_provisioning_mode read and cache there — and a provisioning plug-in's result
    decomposed onto it as the controller does (apply_host_provisioning_result). Non-plug-in
    leaves the mode to lazy CLI derivation; plugin_provisioned=True pins it to
    PLUGIN_PROVISIONED (the pipeline/fleet path)."""
    config = SimpleNamespace(stash=Stash())
    apply_host_provisioning_result(config, HostProvisioningResult(plugin_provisioned=plugin_provisioned))
    return config


class _MarkerNode:
    """Stands in for a collected test: reports a preset list of resolved markers."""

    def __init__(self, markers: list[pytest.Mark]) -> None:
        self._markers = markers

    def iter_markers(self, name: str | None = None) -> Iterator[pytest.Mark]:
        return (marker for marker in self._markers if name is None or marker.name == name)


class _CollectedItem:
    """Stands in for a collected test: resolves and records markers like a pytest Item."""

    def __init__(self, markers: list[pytest.Mark], nodeid: str = "") -> None:
        self._markers = list(markers)
        self.nodeid = nodeid
        self.added: list[pytest.Mark] = []
        self.user_properties: list[tuple[str, object]] = []

    def get_closest_marker(self, name: str) -> pytest.Mark | None:
        for marker in reversed(self._markers):
            if marker.name == name:
                return marker
        return None

    def add_marker(self, marker) -> None:
        mark = getattr(marker, "mark", marker)
        self._markers.append(mark)
        self.added.append(mark)


class TestApplyXfailSimulation:
    """apply_xfail_simulation translates the xfail_simulation marker into a
    non-strict xfail, and only for tagged tests (it is called in simulation mode only)."""

    def test_marks_tagged_item_with_its_reason(self):
        item = _CollectedItem([pytest.mark.xfail_simulation(reason="sim numerical gap").mark])
        apply_xfail_simulation([item])
        xfails = [m for m in item.added if m.name == "xfail"]
        assert len(xfails) == 1
        assert xfails[0].kwargs["reason"] == "sim numerical gap"
        assert xfails[0].kwargs["strict"] is False

    def test_defaults_reason_when_marker_has_none(self):
        item = _CollectedItem([pytest.mark.xfail_simulation.mark])
        apply_xfail_simulation([item])
        xfails = [m for m in item.added if m.name == "xfail"]
        assert len(xfails) == 1 and xfails[0].kwargs["reason"]

    def test_ignores_untagged_item(self):
        item = _CollectedItem([pytest.mark.fast.mark], nodeid="test/x.py::test_ok")
        apply_xfail_simulation([item])
        assert item.added == []

    @pytest.fixture
    def listed_nodeid(self, monkeypatch):
        """A nodeid in a stand-in SIMULATION_XFAIL_NODEIDS, which may otherwise be empty."""
        nodeid = "integration/x.py::test_listed"
        monkeypatch.setattr(simulation_setup, "SIMULATION_XFAIL_NODEIDS", frozenset({nodeid}))
        return nodeid

    def test_marks_item_listed_in_nodeid_registry(self, listed_nodeid):
        item = _CollectedItem([], nodeid=listed_nodeid)
        apply_xfail_simulation([item])
        xfails = [m for m in item.added if m.name == "xfail"]
        assert len(xfails) == 1
        assert xfails[0].kwargs["reason"] == SIMULATION_XFAIL_REASON
        assert xfails[0].kwargs["strict"] is False

    def test_inline_marker_takes_precedence_over_registry(self, listed_nodeid):
        item = _CollectedItem([pytest.mark.xfail_simulation(reason="inline reason").mark], nodeid=listed_nodeid)
        apply_xfail_simulation([item])
        xfails = [m for m in item.added if m.name == "xfail"]
        assert len(xfails) == 1 and xfails[0].kwargs["reason"] == "inline reason"


def _junit_properties(item: _CollectedItem) -> list[JunitProperty]:
    """The properties recorded on ``item``, read back from pytest's (name, value) pairs."""
    return [JunitProperty(name, str(value)) for name, value in item.user_properties]


def test_add_junit_property_appends_the_pair_pytest_reports():
    item = _CollectedItem([])
    add_junit_property(item, JunitProperty("compile_signature", '{"lnc":1}'))
    [entry] = item.user_properties
    name, value = entry
    assert name == "compile_signature"
    assert value == '{"lnc":1}'


class TestRecordKeepFast:
    """record_keep_fast carries a keep_fast test's reason to the junit report and
    rejects a keep_fast marker without one, which collection already rejects for test functions."""

    def test_records_reason_as_property(self):
        item = _CollectedItem([pytest.mark.fast.mark, pytest.mark.keep_fast(reason="production config").mark])
        record_keep_fast([item])
        assert _junit_properties(item) == [JunitProperty(KEEP_FAST_PROPERTY, "production config")]

    def test_ignores_unmarked_item(self):
        item = _CollectedItem([pytest.mark.fast.mark], nodeid="test/x.py::test_ok")
        record_keep_fast([item])
        assert item.user_properties == []

    @pytest.mark.parametrize("mark", [pytest.mark.keep_fast, pytest.mark.keep_fast(reason="")])
    def test_rejects_marker_without_reason(self, mark):
        item = _CollectedItem([getattr(mark, "mark", mark)], nodeid="test/x.py::test_kept")
        with pytest.raises(pytest.UsageError, match="test/x.py::test_kept: keep_fast needs a reason"):
            record_keep_fast([item])

    @pytest.mark.parametrize(
        "mark", ["@pytest.mark.keep_fast", '@pytest.mark.keep_fast(reason="")'], ids=["no_reason", "empty_reason"]
    )
    def test_collection_rejects_marker_without_reason(self, pytester, mark):
        pytester.makepyfile(f"import pytest\n\n\n@pytest.mark.fast\n{mark}\ndef test_kept():\n    pass\n")
        result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "--collect-only", "-q")
        assert result.ret == pytest.ExitCode.INTERRUPTED
        assert '::test_kept: keep_fast needs a reason, e.g. keep_fast(reason="...")' in result.stdout.str()


class TestRecordSimulationMarker:
    """record_simulation_marker marks a test that carries the simulation marker in its junit report."""

    def test_marks_a_simulation_marked_test(self):
        item = _CollectedItem([pytest.mark.fast.mark, pytest.mark.simulation.mark])
        record_simulation_marker([item])
        assert _junit_properties(item) == [JunitProperty(SIMULATION_MARKER_PROPERTY, "true")]

    @pytest.mark.parametrize("mark", [pytest.mark.trace_only, pytest.mark.keep_fast(reason="production config")])
    def test_ignores_a_test_without_it(self, mark):
        item = _CollectedItem([pytest.mark.fast.mark, getattr(mark, "mark", mark)])
        record_simulation_marker([item])
        assert item.user_properties == []


def test_get_pytest_mark_names_returns_sorted_unique_names():
    node = _MarkerNode(
        [
            pytest.mark.slow.mark,
            pytest.mark.platforms(exclude=["trn1"]).mark,
            pytest.mark.fast.mark,
            pytest.mark.slow("duplicate").mark,
        ]
    )

    assert get_pytest_mark_names(node) == ["fast", "platforms", "slow"]


class TestResolveSessionTraceMode:
    """resolve_session_trace_mode is the single source of truth for both the
    execution path (session_trace_mode fixture) and session-level reporting."""

    def test_target_host_file_implies_compile_and_infer(self):
        """--shared-fleet sets target_host_file; with no --test-mode it must be
        CompileAndInfer, else the reported trace mode is mislabeled compile_only."""
        with patch(
            "test.utils.pytest_plugin.get_feature_flag",
            side_effect=_flags(target_host_file="/tmp/shared_fleet.json"),
        ):
            assert resolve_session_trace_mode(_config()) == TraceMode.CompileAndInfer

    def test_target_host_implies_compile_and_infer(self):
        """A single --target-host run also resolves to CompileAndInfer."""
        with patch(
            "test.utils.pytest_plugin.get_feature_flag",
            side_effect=_flags(target_host="host-1"),
        ):
            assert resolve_session_trace_mode(_config()) == TraceMode.CompileAndInfer

    def test_plugin_provisioned_implies_compile_and_infer(self):
        """A plugin-provisioned fleet carries no CLI flag -- only the provisioning result. With
        no --test-mode it must still resolve to CompileAndInfer (this is the pipeline path), else
        real pipeline hardware runs are reported as compile_only. Regression guard: the earlier
        fixture-only handling of this case drifted from resolve_session_trace_mode, which
        reported compile_only for exactly this run."""
        with patch("test.utils.pytest_plugin.get_feature_flag", side_effect=_flags()):
            assert resolve_session_trace_mode(_config(plugin_provisioned=True)) == TraceMode.CompileAndInfer

    def test_explicit_test_mode_takes_precedence(self):
        """An explicit --test-mode wins over the host flags."""
        with patch(
            "test.utils.pytest_plugin.get_feature_flag",
            side_effect=_flags(test_mode="compile-only", target_host_file="/tmp/f.json"),
        ):
            assert resolve_session_trace_mode(_config()) == TraceMode.create("compile-only")

    def test_explicit_test_mode_takes_precedence_over_plugin_provisioned(self):
        """--test-mode wins even over the plugin-provisioned result."""
        with patch(
            "test.utils.pytest_plugin.get_feature_flag",
            side_effect=_flags(test_mode="simulation"),
        ):
            assert resolve_session_trace_mode(_config(plugin_provisioned=True)) == TraceMode.create("simulation")

    def test_defaults_to_compile_only_without_hosts_or_devices(self):
        """No host flags, no plugin signal, and no local Neuron devices -> CompileOnly."""
        with (
            patch("test.utils.pytest_plugin.get_feature_flag", side_effect=_flags()),
            patch("test.utils.pytest_plugin.detect_local_neuron_devices", return_value=False),
        ):
            assert resolve_session_trace_mode(_config()) == TraceMode.CompileOnly

    def test_single_compile_separation_not_requested_by_default(self):
        """With no single compile separation request, trace mode resolution is unaffected."""
        with (
            patch("test.utils.pytest_plugin.get_feature_flag", side_effect=_flags()),
            patch("test.utils.pytest_plugin._single_compile_separation_requested", return_value=False),
            patch("test.utils.pytest_plugin.detect_local_neuron_devices", return_value=False),
        ):
            assert resolve_session_trace_mode(_config()) == TraceMode.CompileOnly


_CLI_MODES = ["compile-only", "compile-and-infer", "simulation", "trace-only", "debugger"]
_ALL_MARKS = [m for m in TraceMode if m != TraceMode.CompileAndInferAndSeparate]


class _FixtureRequest:
    """Minimal request exposing the node's marker lookup and the config read by the trace_mode fixture."""

    def __init__(self, marks: list[TraceMode], config=None) -> None:
        self.node = _CollectedItem([pytest.Mark(m.value, (), {}, _ispytest=True) for m in marks])
        self.config = config


def _call_trace_mode(request: _FixtureRequest, session_mode: TraceMode) -> TraceMode:
    return trace_mode._get_wrapped_function()(request, session_mode)


class TestTraceModeFixturePrecedence:
    """An explicit --test-mode is authoritative over per-test TraceMode markers; markers only
    override an inferred (non-explicit) default."""

    @pytest.mark.parametrize("cli", _CLI_MODES)
    @pytest.mark.parametrize(
        "marks",
        [[m] for m in _ALL_MARKS]
        + [[TraceMode.CompileOnly, TraceMode.Simulator], [TraceMode.Simulator, TraceMode.TraceOnly]],
        ids=lambda marks: "+".join(m.value for m in marks),
    )
    def test_explicit_cli_wins_over_markers(self, cli, marks):
        with patch("test.utils.pytest_plugin.get_feature_flag", side_effect=_flags(test_mode=cli)):
            config = _config()
            session_mode = resolve_session_trace_mode(config)
            assert _call_trace_mode(_FixtureRequest(marks, config), session_mode) == TraceMode.create(cli)

    @pytest.mark.parametrize("mark", _ALL_MARKS)
    def test_marker_overrides_inferred_default_without_cli(self, mark):
        with (
            patch("test.utils.pytest_plugin.get_feature_flag", side_effect=_flags()),
            patch("test.utils.pytest_plugin.detect_local_neuron_devices", return_value=False),
        ):
            config = _config()
            session_mode = resolve_session_trace_mode(config)
            assert _call_trace_mode(_FixtureRequest([mark], config), session_mode) == mark

    def test_no_marker_returns_session_mode(self):
        with patch("test.utils.pytest_plugin.get_feature_flag", side_effect=_flags(test_mode="simulation")):
            config = _config()
            assert (
                _call_trace_mode(_FixtureRequest([], config), resolve_session_trace_mode(config)) == TraceMode.Simulator
            )

    def test_explicit_cli_conflicts_with_separation(self):
        with (
            patch("test.utils.pytest_plugin.get_feature_flag", side_effect=_flags(test_mode="compile-only")),
            patch("test.utils.pytest_plugin._single_compile_separation_requested", return_value=True),
            pytest.raises(pytest.UsageError),
        ):
            resolve_session_trace_mode(_config())


pytest_plugins = ["pytester"]

_CONFTEST = """
import pytest
@pytest.fixture
def test_manager(trace_mode):
    # Stand-in for the expensive orchestrator: exposes the mode the real one would receive.
    return trace_mode
"""

_TEST_FILE = """
import pytest
from test.utils.common_dataclasses import TraceMode

@pytest.mark.simulation
def test_sim_marked(test_manager):
    assert test_manager == EXPECTED_MODE

@pytest.mark.compile_only
def test_compile_marked(test_manager):
    assert test_manager == EXPECTED_MODE

@pytest.mark.trace_only
def test_trace_marked(test_manager):
    assert test_manager == EXPECTED_MODE

def test_unmarked(test_manager):
    assert test_manager == EXPECTED_MODE

@pytest.mark.simulation
@pytest.mark.compile_only
def test_multi_mode(test_manager):
    assert test_manager == EXPECTED_MODE

@pytest.mark.simulation
@pytest.mark.skip_simulation
def test_known_incompatible(test_manager):
    raise AssertionError("Known incompatible simulation should remain skipped")

@pytest.mark.simulation
@pytest.mark.slow_simulation
def test_slow_simulation(test_manager):
    raise AssertionError("Slow simulation should remain skipped")

@pytest.mark.compile_only
class TestClassMarker:
    def test_class_mode(self, test_manager):
        assert test_manager == EXPECTED_MODE
"""

_NO_MODE_TEST_FILE = """
import pytest
from test.utils.common_dataclasses import TraceMode

@pytest.mark.simulation
def test_sim_marked(test_manager):
    assert test_manager == TraceMode.Simulator

@pytest.mark.compile_only
def test_compile_marked(test_manager):
    assert test_manager == TraceMode.CompileOnly

@pytest.mark.trace_only
def test_trace_marked(test_manager):
    assert test_manager == TraceMode.TraceOnly

def test_unmarked(test_manager):
    assert test_manager == TraceMode.CompileOnly
"""


class TestExplicitModeCollectionPolicy:
    """Mode markers constrain eligibility; explicit CLI mode controls selected tests."""

    def _run(self, pytester, cli_mode, expected_mode, *extra):
        pytester.makeconftest(_CONFTEST)
        pytester.makepyfile(_TEST_FILE.replace("EXPECTED_MODE", expected_mode))
        return pytester.runpytest_inprocess("-p", "no:cacheprovider", "-rs", "--test-mode", cli_mode, *extra)

    def test_compile_only_deselects_simulation_and_trace_only(self, pytester):
        result = self._run(pytester, "compile-only", "TraceMode.CompileOnly")
        result.assert_outcomes(passed=4, deselected=4)

    def test_simulation_deselects_other_modes_and_retains_known_skips(self, pytester, monkeypatch):
        monkeypatch.delenv("NKILIB_SIMULATION_RUN_ALL", raising=False)
        result = self._run(pytester, "simulation", "TraceMode.Simulator")
        result.assert_outcomes(passed=3, skipped=2, deselected=3)
        assert "Known simulator incompatibility" in result.stdout.str()
        assert "Skipping slow simulation test" in result.stdout.str()

    def test_trace_only_deselects_other_modes(self, pytester):
        result = self._run(pytester, "trace-only", "TraceMode.TraceOnly")
        result.assert_outcomes(passed=2, deselected=6)

    def test_collect_only_excludes_incompatible_mode_nodes(self, pytester):
        result = self._run(pytester, "compile-only", "TraceMode.CompileOnly", "--collect-only", "-q")
        output = result.stdout.str()
        assert "::test_sim_marked" not in output
        assert "::test_trace_marked" not in output
        assert "::test_unmarked" in output
        assert "::test_multi_mode" in output
        assert "::test_class_mode" in output
        assert "4/8 tests collected" in output

    def test_without_test_mode_nothing_is_deselected_and_markers_choose_the_mode(self, pytester):
        # The neuron tools path holds no neuron-ls, so the inferred default is CompileOnly.
        pytester.makeconftest(_CONFTEST)
        pytester.makepyfile(_NO_MODE_TEST_FILE)
        no_tools = str(pytester.path / "no-neuron-tools")
        result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "--neuron-tools-bin-path", no_tools)
        result.assert_outcomes(passed=4, deselected=0)


_FAST_CASES_TEST_FILE = """
import pytest
from test.utils.common_dataclasses import Platforms


@pytest.mark.fast(cases=[{"x": 2}])
@pytest.mark.parametrize("x", [1, 2, 3])
def test_function_mark(x):
    pass


@pytest.mark.parametrize("x", [1, 2])
@pytest.mark.parametrize(
    "y",
    [
        pytest.param("a", marks=pytest.mark.fast(cases=[{"x": 1}])),
        pytest.param("b", marks=pytest.mark.fast),
        "c",
    ],
)
def test_param_mark(x, y):
    pass


@pytest.mark.fast(cases=[{"platform_target": Platforms.TRN3_A0, "x": 1}, {"x": 2}])
@pytest.mark.parametrize("x", [1, 2, 3])
def test_platform_case(platform_target, x):
    pass
"""

_FAST_CASES_SELECTED = {
    "test_function_mark[2]",
    "test_param_mark[a-1]",
    "test_param_mark[b-1]",
    "test_param_mark[b-2]",
    "test_platform_case[trn3_a0-1]",
    "test_platform_case[trn2-2]",
    "test_platform_case[trn3_a0-2]",
}


_KEEP_FAST_CASES_TEST_FILE = """
import pytest


@pytest.mark.fast
@pytest.mark.keep_fast(reason="first", cases=[{"x": 1}])
@pytest.mark.keep_fast(reason="second", cases=[{"x": 2}])
@pytest.mark.parametrize("x", [1, 2, 3])
def test_kept(x):
    pass
"""


class TestFastCases:
    """fast(cases=...) and keep_fast(cases=...) apply only to the tests whose parameters match a case."""

    @staticmethod
    def _collect(pytester, source, markexpr, platforms="trn2,trn3_a0", select=None):
        path = pytester.makepyfile(source)
        target = [f"{path.name}::{select}"] if select else []
        result = pytester.runpytest_inprocess(
            "-p", "no:cacheprovider", "--collect-only", "-q", "--platform-target", platforms, "-m", markexpr, *target
        )
        names = {line.split("::")[-1] for line in result.stdout.lines if "::" in line}
        return result, names

    def test_fast_selects_only_matching_cases(self, pytester):
        result, names = self._collect(pytester, _FAST_CASES_TEST_FILE, "fast")
        assert result.ret == pytest.ExitCode.OK
        assert names == _FAST_CASES_SELECTED

    def test_not_fast_selects_the_rest(self, pytester):
        _, names = self._collect(pytester, _FAST_CASES_TEST_FILE, "not fast")
        assert len(names) == 15 - len(_FAST_CASES_SELECTED)
        assert not names & _FAST_CASES_SELECTED

    @pytest.mark.parametrize(
        "source, message",
        [
            pytest.param(
                '@pytest.mark.fast(cases=[{"nope": 1}])\n@pytest.mark.parametrize("x", [1])\ndef test_x(x): pass',
                "names parameters the test does not have: ['nope']",
                id="unknown_parameter",
            ),
            pytest.param(
                '@pytest.mark.fast(cases=[])\n@pytest.mark.parametrize("x", [1])\ndef test_x(x): pass',
                "needs a non-empty list of non-empty dicts",
                id="empty_cases",
            ),
            pytest.param(
                '@pytest.mark.fast\n@pytest.mark.fast(cases=[{"x": 1}])\n'
                '@pytest.mark.parametrize("x", [1, 2])\ndef test_x(x): pass',
                "has no effect next to a plain fast mark",
                id="plain_fast_too",
            ),
            pytest.param(
                '@pytest.mark.fast(cases=[{"x": 1}])\nclass TestX:\n'
                '    @pytest.mark.parametrize("x", [1, 2])\n    def test_x(self, x): pass',
                "goes on a test function or parametrize entry",
                id="class_mark",
            ),
            pytest.param(
                'pytestmark = pytest.mark.fast(cases=[{"x": 1}])\n\n\n'
                '@pytest.mark.parametrize("x", [1, 2])\ndef test_x(x): pass',
                "goes on a test function or parametrize entry",
                id="module_mark",
            ),
            pytest.param(
                '@pytest.mark.fast(cases=[{"x": 1}])\nclass TestX:\n'
                '    @pytest.mark.fast(cases=[{"x": 1}])\n'
                '    @pytest.mark.parametrize("x", [1, 2])\n    def test_x(self, x): pass',
                "goes on a test function or parametrize entry",
                id="class_mark_equal_to_method_mark",
            ),
            pytest.param(
                '@pytest.mark.fast(cases=[{"x": 1}, {"x": 9}])\n@pytest.mark.parametrize("x", [1, 2])\ndef test_x(x): pass',
                "case {'x': 9} matches none of the tests it marks",
                id="value_matches_nothing",
            ),
            pytest.param(
                'import numpy as np\n\n\n@pytest.mark.fast(cases=[{"dtype": "float16"}])\n'
                '@pytest.mark.parametrize("dtype", [np.float16, np.float32])\ndef test_x(dtype): pass',
                "case {'dtype': 'float16'} matches none of the tests it marks",
                id="value_of_another_type",
            ),
            pytest.param(
                '@pytest.mark.fast(cases=[{"platform_target": "trn3a0"}])\ndef test_x(platform_target): pass',
                "names an unknown platform: 'trn3a0'",
                id="unknown_platform",
            ),
            pytest.param(
                '@pytest.mark.fast\n@pytest.mark.keep_fast(reason="r", cases=[{"x": 9}])\n'
                '@pytest.mark.parametrize("x", [1, 2])\ndef test_x(x): pass',
                "keep_fast(cases=...) case {'x': 9} matches none of the tests it marks",
                id="keep_fast_value_matches_nothing",
            ),
        ],
    )
    def test_rejects_misuse(self, pytester, source, message):
        result, _ = self._collect(pytester, "import pytest\n\n" + source + "\n", "fast")
        assert result.ret == pytest.ExitCode.INTERRUPTED
        assert message in result.stdout.str()

    def test_misuse_is_reported_under_xdist(self, pytester):
        pytester.makepyfile(
            'import pytest\n\n\n@pytest.mark.fast(cases=[{"x": 9}])\n'
            '@pytest.mark.parametrize("x", [1, 2])\ndef test_x(x):\n    pass\n'
        )
        result = pytester.runpytest_subprocess("-n", "2", "-p", "no:cacheprovider")
        # xdist reports a collection error as an error and fails the run without stopping it.
        assert result.ret == pytest.ExitCode.TESTS_FAILED
        result.assert_outcomes(errors=1)
        assert "::test_x: fast(cases=...) case {'x': 9} matches none of the tests it marks" in result.stdout.str()

    def test_keep_fast_cases_select_only_matching_tests(self, pytester):
        _, names = self._collect(pytester, _KEEP_FAST_CASES_TEST_FILE, "keep_fast")
        assert names == {"test_kept[1]", "test_kept[2]"}

    def test_keep_fast_cases_record_each_reason_on_its_own_tests(self, pytester):
        pytester.makepyfile(_KEEP_FAST_CASES_TEST_FILE)
        result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "--junit-xml=junit.xml")
        result.assert_outcomes(passed=3)
        root = ET.parse(pytester.path / "junit.xml").getroot()
        reasons = {
            case.get("name"): [p.get("value") for p in case.iter("property") if p.get("name") == KEEP_FAST_PROPERTY]
            for case in root.iter("testcase")
        }
        assert reasons == {"test_kept[1]": ["first"], "test_kept[2]": ["second"], "test_kept[3]": []}

    def test_case_for_a_platform_the_run_does_not_collect_is_accepted(self, pytester):
        result, names = self._collect(pytester, _FAST_CASES_TEST_FILE, "fast", platforms="trn2")
        assert result.ret == pytest.ExitCode.OK
        assert names == {
            "test_function_mark[2]",
            "test_param_mark[a-1]",
            "test_param_mark[b-1]",
            "test_param_mark[b-2]",
            "test_platform_case[trn2-2]",
        }

    def test_cases_are_checked_against_the_whole_parametrization(self, pytester):
        # Selecting one node id leaves only x=1 collected; the x=2 case still matches the parametrization.
        result, names = self._collect(pytester, _FAST_CASES_TEST_FILE, "fast", select="test_function_mark[1]")
        assert result.ret == pytest.ExitCode.NO_TESTS_COLLECTED
        assert not names


# One lnc2 device with two logical cores (4 physical cores), as a legacy neuron-ls lists it.
_NEURON_LS_JSON = json.dumps(
    [
        {
            "neuron_device": 0,
            "bdf": "0000:00:1e.0",
            "cpu_affinity": "0-3",
            "numa_node": 0,
            "connected_to": None,
            "nc_count": 2,
            "logical_neuroncore_config": 2,
            "memory_size": 34359738368,
            "neuroncore_ids": [0, 1],
            "neuron_processes": [],
            "instance_type": "trn2.48xlarge",
        }
    ]
)


def _static_hosts_config(output_directory: str, *target_hosts: str):
    """A config for a run given ``--target-host`` hosts: getoption answers the flags named here and
    leaves every other one unset, with a real stash for the run-mode helpers to cache in."""
    flags = {
        "target_host": list(target_hosts),
        "output_directory": output_directory,
        "neuron_tools_bin_path": "/opt/aws/neuron/bin",
        "transport": "paramiko",
    }
    config = MagicMock()
    config.getoption.side_effect = lambda key, *args, **kwargs: flags.get(key)
    config.stash = Stash()
    return config


class TestStaticHostBootstrap:
    """make_host_manager seeds the host-state file from ``--target-host``. A host named by an IP
    literal is addressable by peers at that address; any other name may be a controller-local
    alias, so it gets none. The startup capacity probe never reports an address, so recording its
    result keeps the seeded one."""

    def test_only_an_ip_literal_target_gets_a_collective_address(self, tmp_path):
        # Only the remote shell is faked: every host's neuron-ls lists one 4-core device.
        neuron_ls = CommandResult(command="neuron-ls", return_code=0, stdout=_NEURON_LS_JSON, stderr="")
        with patch.object(ParamikoCommunication, "run", return_value=neuron_ls):
            manager = make_host_manager(_static_hosts_config(str(tmp_path), "10.0.0.5", "trn2-alias"))

        state = manager.state_store.read()
        assert state is not None
        hosts = [rec.resolved for rec in state.hosts]
        recorded = {host.ssh_host: (host.num_physical_cores, host.collective_address) for host in hosts}
        assert recorded == {"10.0.0.5": (4, "10.0.0.5"), "trn2-alias": (4, None)}


@pytest.fixture
def no_math_thread_env(monkeypatch):
    """Clear the math library thread settings, and the xdist worker variables of this run's own
    worker; monkeypatch restores them afterwards."""
    for var in (*_MATH_THREAD_ENV_VARS, "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)


def _xdist_config(numprocesses, maxprocesses=None, worker=False):
    """A config whose xdist options are resolved, as they are by pytest_configure."""
    config = SimpleNamespace(option=SimpleNamespace(numprocesses=numprocesses, maxprocesses=maxprocesses))
    if worker:
        config.workerinput = {"workerid": "gw0"}
    return config


class TestLimitWorkerMathThreads:
    """The xdist controller gives its workers single-threaded math libraries before it starts them."""

    def test_several_workers_get_one_thread_each(self, no_math_thread_env):
        _limit_worker_math_threads(_xdist_config(4))
        assert {var: os.environ.get(var) for var in _MATH_THREAD_ENV_VARS} == dict.fromkeys(_MATH_THREAD_ENV_VARS, "1")

    @pytest.mark.parametrize(
        "config",
        [_xdist_config(None), _xdist_config(0), _xdist_config(192, maxprocesses=1), _xdist_config(4, worker=True)],
        ids=["serial", "no-workers", "capped-to-one-worker", "worker-process"],
    )
    def test_other_runs_keep_the_library_defaults(self, no_math_thread_env, config):
        _limit_worker_math_threads(config)
        assert not any(var in os.environ for var in _MATH_THREAD_ENV_VARS)

    def test_the_callers_sizes_win(self, no_math_thread_env, monkeypatch):
        monkeypatch.setenv("OMP_NUM_THREADS", "2")
        _limit_worker_math_threads(_xdist_config(4))
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"

    def test_workers_start_with_them(self, no_math_thread_env, monkeypatch, pytester):
        # Each worker records the environment it was started with, before any import could read it.
        out = pytester.mkdir("start-env")
        monkeypatch.setenv("MATH_THREAD_OUT", str(out))
        pytester.makepyfile(
            """
            import os
            import pytest

            @pytest.mark.parametrize("case", range(4))
            def test_record_start_env(case):
                with open("/proc/self/environ") as f:
                    start = dict(item.split("=", 1) for item in f.read().split("\\0") if "=" in item)
                names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
                with open(os.path.join(os.environ["MATH_THREAD_OUT"], os.environ["PYTEST_XDIST_WORKER"]), "w") as f:
                    f.write(" ".join(f"{name}={start.get(name)}" for name in names))
            """
        )
        result = pytester.runpytest_subprocess("-n", "2", "-p", "no:cacheprovider")
        result.assert_outcomes(passed=4)
        expected = " ".join(f"{var}=1" for var in _MATH_THREAD_ENV_VARS)
        recorded = {path.name: path.read_text() for path in out.iterdir()}
        assert recorded and set(recorded.values()) == {expected}


_FETCH_WEIGHT_TEST_FILE = """
from test.utils.fetched_weights import fetch_weight

@fetch_weight(id="0123456789abcdef")
def test_stored(test_manager):
    pass

def test_plain(test_manager):
    pass
"""


class TestFetchedWeightMarksAtCollection:
    """Fetched-weight marks are applied to the tests the session selected, not to every collected test."""

    @pytest.mark.parametrize(
        ("args", "outcomes", "reads"),
        [
            pytest.param(["-k", "test_plain"], {"passed": 1, "deselected": 1}, 0, id="marked-test-deselected"),
            pytest.param([], {"passed": 1, "errors": 1}, 1, id="marked-test-selected"),
        ],
    )
    def test_the_default_file_is_read_only_when_a_selected_test_carries_the_mark(
        self, pytester, monkeypatch, args, outcomes, reads
    ):
        pytester.makeconftest(_CONFTEST)
        pytester.makepyfile(_FETCH_WEIGHT_TEST_FILE)
        # The file lists no store, so a marked test that the session keeps fails when it is set up.
        metadata = pytester.makefile(".json", metadata=json.dumps({"remote_root": "/data/weights", "weights": {}}))
        monkeypatch.setattr(metadata_loader, "default_fetched_weights_file", lambda: metadata)
        loaded = record_file_loads(monkeypatch)

        result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "--test-mode", "compile-only", *args)

        result.assert_outcomes(**outcomes)
        assert loaded == [metadata] * reads

    def test_the_default_file_is_not_looked_up_when_no_selected_test_carries_the_mark(self, pytester, monkeypatch):
        pytester.makeconftest(_CONFTEST)
        pytester.makepyfile(_FETCH_WEIGHT_TEST_FILE)

        def lookup_that_fails() -> None:
            raise AssertionError("the installed metadata file was looked up")

        monkeypatch.setattr(metadata_loader, "default_fetched_weights_file", lookup_that_fails)

        result = pytester.runpytest_inprocess(
            "-p", "no:cacheprovider", "--test-mode", "compile-only", "-k", "test_plain"
        )

        result.assert_outcomes(passed=1, deselected=1)

    def test_marks_given_through_the_parametrize_helpers_bind(self, pytester, tmp_path):
        pytester.makeconftest(_CONFTEST)
        pytester.makepyfile(
            """
            import pytest

            from test.utils.fetched_weights import fetch_weight
            from test.utils.pytest_parametrize import pytest_parametrize, tag_params

            STORED = fetch_weight(id="0123456789abcdef")


            @pytest_parametrize("n", [pytest.param(1, marks=STORED), 2])
            def test_pytest_parametrize(n, test_manager):
                pass


            @pytest.mark.parametrize("tag, n", tag_params("t", [pytest.param(1, marks=STORED), (2,)]))
            def test_tag_params(tag, n, test_manager):
                pass
            """
        )
        # The file lists no store: a parameter set that carries the mark fails when it is set up, and one that does not
        # carry it passes.
        metadata = tmp_path / "fetched_weights.json"
        metadata.write_text(json.dumps({"remote_root": "/data/weights", "weights": {}}))

        result = pytester.runpytest_inprocess(
            "-p", "no:cacheprovider", "--test-mode", "compile-only", f"--fetched-weights-file={metadata}", "-rE"
        )

        result.assert_outcomes(passed=2, errors=2)
        errored = [line.split()[1].split("::")[1] for line in result.outlines if line.startswith("ERROR ")]
        assert errored == ["test_pytest_parametrize[n-1]", "test_tag_params[t-1]"]

    def test_the_fetch_weight_marker_is_registered(self, pytester):
        result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "--markers")

        result.stdout.fnmatch_lines(["@pytest.mark.fetch_weight(id): *"])
