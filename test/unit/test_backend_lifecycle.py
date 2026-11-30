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
"""The stages ``Orchestrator.execute`` runs every test through, whatever kind of test its backend is.

Each test executes a request on a real orchestrator, of a session in a given trace mode and with given options, whose
backend factory makes, for that request, a backend that notes each call made to it, with its arguments, and whose
collector notes each call made to it. It pins, in full and in order, the stages of the test: the backend's admission,
the output directory and the start of the test, the backend's plan, its compiler, the compile under the compilation
timer, what the compile returned, the inputs dumped under the input-dump timer, the inference on them, the collection
of its results and their check, the test's dimensions, the parse of its artifacts under the artifact-parse timer, -1 for
each phase metric the test did not record and the backend's finish with the status. Each timer measures its own stage
only, on a clock that the stages advance. It pins which stages each trace mode runs, and which check: the separation
pass, the debugger or the validation. It pins the breakpoints of the debugger mode, which the backend and its compiler
note at each call, however the test ends; a debugger replay, which deletes nothing; the removal of the dumped inputs
under ``--force-local-cleanup``, which the backend notes at each call, once the results are collected and checked,
whichever of those raises; and, for each way a test can fail, including while it ends, what is recorded and what is
raised. The test's output directory starts empty of what an earlier run left in it, unless the session replays debugger
runs. The backend is made first, from the request and the context the session lends the test; a test whose backend
cannot be made records nothing, and a debugger-mode test whose output directory cannot be made leaves breakpoints as
they were. The orchestrator's module loads no module of kernel tests, and the kernel backend's module does not load the
orchestrator's.
"""

import logging
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from test.unit.fake_clock import FakeClock
from test.unit.fetched_weights_fakes import orchestrator_config
from test.unit.test_it_kernel_lifecycle import (
    _PHASE_METRICS,
    _SECONDS,
    _Event,
    _files_under,
    _RecordingCollector,
    _root_messages,
)
from test.utils.backend import TestContext
from test.utils.common_dataclasses import INF_ARTIFACT_DIR_NAME, JunitProperty, Platforms, TraceMode
from test.utils.compilation import CompileContext, ModeSupport, compilation_failure_message
from test.utils.exceptions import CompilationException, InferenceException, TestStatus, ValidationException
from test.utils.feature_flag_helper import construct_test_output_directory_name
from test.utils.host_management import HostManager
from test.utils.host_runner import HostJob
from test.utils.metrics_collector import MetricName
from test.utils.negative_test_helpers import assert_negative_test_case
from test.utils.test_orchestrator import Orchestrator

_REPO_ROOT = Path(__file__).resolve().parents[2]

# The exceptions that fail a phase of a test, each recorded with its own status.
_PHASE_FAILURES = [CompilationException, InferenceException, ValidationException]

# The directory the inference of every backend here collects its results to.
_RESULT_DIR = "/collected/results"

# A note of the breakpoint hook: the call made at the time, and the value PYTHONBREAKPOINT had; None when it was unset.
_BreakpointNote = tuple[str, str | None]


@dataclass
class _Durations:
    """How long each call to the fakes of a test takes on ``clock``: ``seconds`` maps a call to the seconds it advances
    the clock by, and any other call takes none."""

    clock: FakeClock = field(default_factory=FakeClock)
    seconds: dict[str, float] = field(default_factory=dict)

    def spend(self, call: str) -> None:
        """Advance the clock by the seconds ``call`` takes."""
        self.clock.advance(self.seconds.get(call, 0.0))


class _Request:
    """The backend's request, which its compiler compiles; equal only to itself."""


class _Artifact:
    """What the compiler compiles the request to; equal only to itself."""


class _Inputs:
    """What the backend dumps the inputs of its request to, which its inference is given; equal only to itself."""


@dataclass
class _Compiler:
    """A compiler that notes each compile in ``events``, and PYTHONBREAKPOINT at the time in ``breakpoints``, takes the
    time ``durations`` gives the compile, then returns ``outcome``, or raises it when it is an exception."""

    events: list[_Event]
    breakpoints: list[_BreakpointNote]
    outcome: _Artifact | BaseException
    durations: _Durations = field(default_factory=_Durations)

    @staticmethod
    def supports(mode: TraceMode) -> ModeSupport:
        return ModeSupport.RUN

    def compile(self, request: _Request, ctx: CompileContext) -> _Artifact:
        self.events.append(("compile", request, ctx))
        self.breakpoints.append(("compile", os.environ.get("PYTHONBREAKPOINT")))
        self.durations.spend("compile")
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


@dataclass
class _Backend:
    """A backend that notes each call made to it in ``events``, with its arguments, takes the time ``durations`` gives
    the call, then raises the exception that ``failures`` maps the call to, if any. Each call also notes
    PYTHONBREAKPOINT at the time in ``breakpoints``, and, once the backend is lent a context, the input files
    (``inp-*.bin``) of the test's output directory in ``inputs_present``.

    Its compiler is ``made_compiler``. It dumps its inputs to ``inputs``, writing the files ``dumped`` into the test's
    output directory, and its inference collects its results to ``_RESULT_DIR``. Its test is named ``fake_test`` and
    runs at a logical NeuronCore configuration of 4. ``context`` is the context the session lends the test, which the
    factory sets."""

    events: list[_Event]
    made_compiler: _Compiler | None
    failures: dict[str, BaseException] = field(default_factory=dict)
    breakpoints: list[_BreakpointNote] = field(default_factory=list)
    requested: _Request = field(default_factory=_Request)
    inputs: _Inputs = field(default_factory=_Inputs)
    dumped: tuple[str, ...] = ()
    context: TestContext | None = None
    inputs_present: list[tuple[str, list[str]]] = field(default_factory=list)
    durations: _Durations = field(default_factory=_Durations)

    @property
    def name(self) -> str:
        return "fake_test"

    @property
    def logical_nc_config(self) -> int:
        return 4

    @property
    def request(self) -> _Request:
        return self.requested

    def admit(self) -> None:
        self._called("admit")

    def plan(self) -> None:
        self._called("plan")

    def compiler(self) -> _Compiler | None:
        self._called("compiler")
        return self.made_compiler

    def compiled(self, artifact: _Artifact | None) -> None:
        self._called("compiled", artifact)

    def dump_inputs(self) -> _Inputs:
        self._called("dump_inputs")
        for name in self.dumped:
            (self._output_directory() / name).write_bytes(b"dumped")
        return self.inputs

    def infer(self, inputs: _Inputs) -> str:
        self._called("infer", inputs)
        return _RESULT_DIR

    def collect(self, result_dir: str | None) -> None:
        self._called("collect", result_dir)

    def separate(self, inputs: _Inputs) -> None:
        self._called("separate", inputs)

    def debug(self, result_dir: str | None) -> None:
        self._called("debug", result_dir)

    def validate(self, result_dir: str | None) -> None:
        self._called("validate", result_dir)

    def parse_artifacts(self) -> None:
        self._called("parse_artifacts")

    def finish(self, status: TestStatus) -> None:
        self._called("finish", status)

    def _output_directory(self) -> Path:
        assert self.context is not None, "the factory lends the backend the context of the test"
        return Path(self.context.output_directory)

    def _called(self, hook: str, *arguments: object) -> None:
        self.events.append((hook, *arguments))
        self.breakpoints.append((hook, os.environ.get("PYTHONBREAKPOINT")))
        if self.context is not None:
            present = sorted(path.name for path in self._output_directory().glob("inp-*.bin"))
            self.inputs_present.append((hook, present))
        self.durations.spend(hook)
        failure = self.failures.get(hook)
        if failure is not None:
            raise failure


@dataclass
class _Factory:
    """A backend factory that makes for each request the backend registered for it in ``backends``, lent the context of
    the test, or raises ``failure`` when it is set."""

    backends: dict[_Request, _Backend] = field(default_factory=dict)
    failure: BaseException | None = None

    def __call__(self, context: TestContext, request: _Request) -> _Backend:
        if self.failure is not None:
            raise self.failure
        backend = self.backends[request]
        backend.context = context
        return backend


@dataclass
class _Harness:
    """Real orchestrators writing under ``base_dir``, whose backend factory is ``factory``, and the events their
    collector notes, which the backends of a test and their compilers note too, as they note PYTHONBREAKPOINT in
    ``breakpoints`` and take the time ``durations`` gives each of their calls."""

    base_dir: Path
    events: list[_Event]
    collector: _RecordingCollector
    factory: _Factory
    breakpoints: list[_BreakpointNote]
    durations: _Durations = field(default_factory=_Durations)

    def orchestrator(self, trace_mode: TraceMode = TraceMode.CompileAndInfer, **options: Any) -> Orchestrator[_Request]:
        """A real orchestrator of a session in ``trace_mode`` whose command line sets ``options``."""
        return Orchestrator(
            orchestrator_config(self.base_dir, **options),
            trace_mode,
            cast(HostManager, MagicMock()),
            self.collector,
            self.factory,
        )

    def execute(self, backend: _Backend, trace_mode: TraceMode = TraceMode.CompileAndInfer, **options: Any) -> None:
        """Execute the request of ``backend``, for which the factory makes ``backend``, in a session in ``trace_mode``
        whose command line sets ``options``."""
        self.factory.backends[backend.request] = backend
        self.orchestrator(trace_mode, **options).execute(backend.request)

    @property
    def artifact_dir(self) -> Path:
        """The directory the test executed by the current test writes to."""
        return self.base_dir / construct_test_output_directory_name()

    def backend(self, compiles_to: _Artifact | BaseException | None, **failures: BaseException) -> _Backend:
        """A backend whose compiler compiles to ``compiles_to``, or which makes no compiler when that is None, and whose
        hooks named in ``failures`` raise."""
        made_compiler = (
            None if compiles_to is None else _Compiler(self.events, self.breakpoints, compiles_to, self.durations)
        )
        return _Backend(self.events, made_compiler, failures, self.breakpoints, durations=self.durations)

    def started(self) -> list[_Event]:
        """What a test that is admitted notes through its plan."""
        return [("admit",), ("set_output_dir", str(self.artifact_dir)), ("start_test",), ("plan",)]

    def compiling(self, backend: _Backend, trace_mode: TraceMode = TraceMode.CompileAndInfer) -> list[_Event]:
        """What a test in ``trace_mode`` notes from making its compiler through the end of the compile of its
        request."""
        context = CompileContext(trace_mode, str(self.artifact_dir), self.collector)
        return [
            ("compiler",),
            ("compile", backend.request, context),
            ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        ]

    def checked(
        self, backend: _Backend, artifact: _Artifact, trace_mode: TraceMode = TraceMode.CompileAndInfer
    ) -> list[_Event]:
        """What a test in ``trace_mode``, a trace mode that runs its request, whose request compiles to ``artifact``
        notes from its admission through the check of its results: the separation pass on its inputs, the debugger or
        the validation."""
        check: _Event = {
            TraceMode.CompileAndInferAndSeparate: ("separate", backend.inputs),
            TraceMode.Debugger: ("debug", _RESULT_DIR),
        }.get(trace_mode, ("validate", _RESULT_DIR))
        return [
            *self.started(),
            *self.compiling(backend, trace_mode),
            ("compiled", artifact),
            *_inferred(backend),
            ("collect", _RESULT_DIR),
            check,
        ]


def _dimensions(status: TestStatus, successful: str) -> _Event:
    """The recording of the dimensions of a test with ``status``."""
    return (
        "add_dimension",
        {"KernelAPI": "fake_test", "LNCCores": "4", "Status": status.value, "IsSuccessful": successful},
    )


def _inferred(backend: _Backend) -> list[_Event]:
    """What a test notes from dumping the inputs of its request, under the input-dump timer, through its inference on
    them."""
    return [("dump_inputs",), ("record_timer", MetricName.INPUT_DUMP_TIME, _SECONDS), ("infer", backend.inputs)]


def _through(events: list[_Event], call: str) -> list[_Event]:
    """``events`` up to and including the first call to ``call``."""
    return events[: [event[0] for event in events].index(call) + 1]


def _parsed() -> list[_Event]:
    """The parse of a test's artifacts by its backend, under the artifact-parse timer."""
    return [("parse_artifacts",), ("record_timer", MetricName.ARTIFACT_PARSE_TIME, _SECONDS)]


def _missing_phases(*recorded: str) -> list[_Event]:
    """-1 for each phase metric but those ``recorded`` and the artifact parse, which every test that ends records, and
    for the hardware accuracy, which no backend here records."""
    done = {*recorded, MetricName.ARTIFACT_PARSE_TIME}
    return [
        *[("record_metric", name, -1.0, "Seconds") for name in _PHASE_METRICS if name not in done],
        ("record_metric", MetricName.ACCURACY_HW, -1.0, "None"),
    ]


def _ended(status: TestStatus, successful: str, *recorded: str) -> list[_Event]:
    """What a test that ends with ``status`` notes last, ``recorded`` naming the phase metrics it recorded before: its
    dimensions, the parse of its artifacts, -1 for each other phase metric and for the hardware accuracy, and the
    backend's finish."""
    return [_dimensions(status, successful), *_parsed(), *_missing_phases(*recorded), ("finish", status)]


def _left_by_an_earlier_run(harness: _Harness, name: str = "earlier.txt") -> Path:
    """A file, at ``name`` in the test's output directory, that an earlier run of the test left there."""
    earlier = harness.artifact_dir / name
    earlier.parent.mkdir(parents=True, exist_ok=True)
    earlier.write_text("left by an earlier run")
    return earlier


@pytest.fixture
def harness(tmp_path: Path) -> _Harness:
    events: list[_Event] = []
    return _Harness(tmp_path, events, _RecordingCollector(events), _Factory(), [])


# --- The backend of a test ---


def test_a_test_runs_on_the_backend_made_first_from_its_request_and_the_context_the_session_lends_it(tmp_path):
    events: list[_Event] = []
    collector = _RecordingCollector(events)
    hosts = MagicMock()
    host_manager = cast(HostManager, hosts)
    properties: list[JunitProperty] = []
    backend = _Backend(events, made_compiler=None)
    made: list[tuple[TestContext, _Request, bool]] = []

    def factory(context: TestContext, request: _Request) -> _Backend:
        events.append(("factory",))
        made.append((context, request, os.path.exists(context.output_directory)))
        return backend

    # Every option the context carries differs from its default.
    orchestrator = Orchestrator(
        orchestrator_config(tmp_path, skip_remote_cleanup=True, force_local_cleanup=True),
        TraceMode.Simulator,
        host_manager,
        collector,
        factory,
        record_property=properties.append,
    )

    orchestrator.execute(backend.request)

    ((context, request, directory_existed),) = made
    assert request is backend.request
    test_directory_name = construct_test_output_directory_name()
    assert context.test_directory_name == test_directory_name
    assert context.output_directory == str(tmp_path / test_directory_name)
    assert not directory_existed, "the test's output directory is named before it is made"
    assert context.trace_mode is TraceMode.Simulator
    assert context.collector is collector
    assert context.record_property == properties.append
    assert context.host_manager is host_manager
    assert (context.skip_remote_cleanup, context.force_local_cleanup) == (True, True)
    # The backend is made before anything else, and the test runs in the directory its context names.
    assert events[:3] == [("factory",), ("admit",), ("set_output_dir", context.output_directory)]
    # The test's host runner asks the session's hosts for a host, with the session's collector; none is offered.
    job = cast(HostJob[None, None], SimpleNamespace(platform_target=Platforms.TRN2, collective_ranks=1, lnc_config=2))
    assert context.hosts.run(job) is None
    hosts.get_host_assignment_with_retry.assert_called_once_with(
        platform_target=Platforms.TRN2, collector=collector, collective_ranks=1, lnc_config=2
    )


def _run_import_probe(probe: str) -> None:
    """Run the Python source ``probe`` in a new interpreter, from the repository's root, and check that it prints OK."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(_REPO_ROOT), *(p for p in sys.path if p)])}

    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(probe)],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        env=env,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


def test_importing_the_orchestrator_loads_no_module_of_kernel_tests():
    _run_import_probe(
        """
        import sys

        import test.utils.test_orchestrator

        loaded = sorted(name for name in sys.modules if name.startswith("test.utils.kernel_"))
        assert not loaded, f"importing the orchestrator loaded {loaded}"
        print("OK")
        """
    )


def test_importing_the_kernel_backend_does_not_load_the_orchestrator():
    _run_import_probe(
        """
        import sys

        import test.utils.kernel_backend

        loaded = sorted(name for name in sys.modules if name.rpartition(".")[2] == "test_orchestrator")
        assert not loaded, f"importing the kernel backend loaded {loaded}"
        print("OK")
        """
    )


# --- The stages each trace mode runs ---


@pytest.mark.parametrize("trace_mode", [TraceMode.CompileAndInfer, TraceMode.Simulator], ids=lambda mode: mode.value)
def test_a_test_that_runs_its_request_validates_its_results_once_every_earlier_stage_has_run(
    harness, monkeypatch, trace_mode
):
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    # The timers read a clock that only the stages advance, each by its own power of two seconds, so that a timer that
    # also measured any other stage would measure another time.
    monkeypatch.setattr(sys.modules[harness.collector.timer.__module__], "time", harness.durations.clock)
    seconds = {
        "compile": 1.0,
        "dump_inputs": 2.0,
        "infer": 4.0,
        "collect": 8.0,
        "validate": 16.0,
        "parse_artifacts": 32.0,
    }
    harness.durations.seconds.update(seconds)
    artifact = _Artifact()
    backend = harness.backend(artifact)

    harness.execute(backend, trace_mode)

    assert harness.events == [
        ("admit",),
        ("set_output_dir", str(harness.artifact_dir)),
        ("start_test",),
        ("plan",),
        ("compiler",),
        ("compile", backend.request, CompileContext(trace_mode, str(harness.artifact_dir), harness.collector)),
        ("record_timer", MetricName.COMPILATION_TIME, seconds["compile"]),
        ("compiled", artifact),
        ("dump_inputs",),
        ("record_timer", MetricName.INPUT_DUMP_TIME, seconds["dump_inputs"]),
        ("infer", backend.inputs),
        ("collect", _RESULT_DIR),
        ("validate", _RESULT_DIR),
        _dimensions(TestStatus.SUCCESS, "true"),
        ("parse_artifacts",),
        ("record_timer", MetricName.ARTIFACT_PARSE_TIME, seconds["parse_artifacts"]),
        *_missing_phases(MetricName.INPUT_DUMP_TIME),
        ("finish", TestStatus.SUCCESS),
    ]
    (compile_event,) = [event for event in harness.events if event[0] == "compile"]
    # A collector equals any collector with the same contents, so the equality above does not tell it from a copy.
    assert compile_event[2].collector is harness.collector
    # Only the debugger mode turns breakpoints off.
    assert {hook for _call, hook in harness.breakpoints} == {"sentinel.hook"}


def test_a_test_with_no_compiler_gives_its_backend_no_artifact_and_records_no_compilation_time(harness):
    backend = harness.backend(None)

    harness.execute(backend)

    assert harness.events == [
        *harness.started(),
        ("compiler",),
        ("compiled", None),
        *_inferred(backend),
        ("collect", _RESULT_DIR),
        ("validate", _RESULT_DIR),
        *_ended(TestStatus.SUCCESS, "true", MetricName.INPUT_DUMP_TIME),
    ]


@pytest.mark.parametrize("trace_mode", [TraceMode.TraceOnly, TraceMode.CompileOnly], ids=lambda mode: mode.value)
def test_a_trace_only_or_compile_only_test_stops_once_its_backend_has_what_the_compile_returned(harness, trace_mode):
    artifact = _Artifact()
    backend = harness.backend(artifact)

    harness.execute(backend, trace_mode)

    assert harness.events == [
        *harness.started(),
        *harness.compiling(backend, trace_mode),
        ("compiled", artifact),
        *_ended(TestStatus.SUCCESS, "true"),
    ]


def test_a_separating_test_runs_the_separation_pass_on_its_inputs_instead_of_validating_its_results(harness):
    artifact = _Artifact()
    backend = harness.backend(artifact)

    harness.execute(backend, TraceMode.CompileAndInferAndSeparate)

    assert harness.events == [
        *harness.started(),
        *harness.compiling(backend, TraceMode.CompileAndInferAndSeparate),
        ("compiled", artifact),
        *_inferred(backend),
        ("collect", _RESULT_DIR),
        ("separate", backend.inputs),
        *_ended(TestStatus.SUCCESS, "true", MetricName.INPUT_DUMP_TIME),
    ]


# --- The debugger mode ---


def _set_breakpoint_hook(monkeypatch: pytest.MonkeyPatch, hook: str | None) -> None:
    """Start the test with PYTHONBREAKPOINT set to ``hook``, or unset when that is None."""
    if hook is None:
        monkeypatch.delenv("PYTHONBREAKPOINT", raising=False)
    else:
        monkeypatch.setenv("PYTHONBREAKPOINT", hook)


_SESSION_BREAKPOINT_HOOKS = pytest.mark.parametrize(
    "session_hook", ["sentinel.hook", None], ids=["hook_set", "hook_unset"]
)


@_SESSION_BREAKPOINT_HOOKS
def test_a_debugger_test_turns_breakpoints_off_from_its_plan_until_it_debugs_its_results(
    harness, monkeypatch, session_hook
):
    _set_breakpoint_hook(monkeypatch, session_hook)
    artifact = _Artifact()
    backend = harness.backend(artifact)

    harness.execute(backend, TraceMode.Debugger)

    assert harness.events == [
        *harness.started(),
        *harness.compiling(backend, TraceMode.Debugger),
        ("compiled", artifact),
        *_inferred(backend),
        ("collect", _RESULT_DIR),
        ("debug", _RESULT_DIR),
        *_ended(TestStatus.SUCCESS, "true", MetricName.INPUT_DUMP_TIME),
    ]
    # "0" makes breakpoint() do nothing. Breakpoints are back as the session set them when the results are debugged.
    assert harness.breakpoints == [
        ("admit", session_hook),
        *[(call, "0") for call in ("plan", "compiler", "compile", "compiled", "dump_inputs", "infer", "collect")],
        ("debug", session_hook),
        ("parse_artifacts", session_hook),
        ("finish", session_hook),
    ]
    assert os.environ.get("PYTHONBREAKPOINT") == session_hook


@pytest.mark.parametrize(
    ("hook", "failure", "status"),
    [
        pytest.param(
            "infer", InferenceException("the inference failed"), TestStatus.INFERENCE_FAILURE, id="inference_failure"
        ),
        # As pytest's timeout raises it into a test that runs too long: no failure of a phase.
        pytest.param(
            "collect",
            pytest.fail.Exception("Timeout (>900.0s) from pytest-timeout."),
            TestStatus.TEST_EXECUTION_FAILURE,
            id="timeout",
        ),
    ],
)
def test_a_debugger_test_that_fails_before_it_debugs_its_results_turns_breakpoints_back_on_as_it_ends(
    harness, monkeypatch, hook, failure, status
):
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    artifact = _Artifact()
    backend = harness.backend(artifact, **{hook: failure})

    with pytest.raises(type(failure)) as raised:
        harness.execute(backend, TraceMode.Debugger)

    assert raised.value is failure
    debugged = harness.checked(backend, artifact, TraceMode.Debugger)
    assert harness.events == [*_through(debugged, hook), *_ended(status, "false", MetricName.INPUT_DUMP_TIME)]
    # Breakpoints are off through the call that raises.
    off = ("plan", "compiler", "compile", "compiled", "dump_inputs", "infer", "collect")
    assert harness.breakpoints == [
        ("admit", "sentinel.hook"),
        *[(call, "0") for call in off[: off.index(hook) + 1]],
        ("parse_artifacts", "sentinel.hook"),
        ("finish", "sentinel.hook"),
    ]
    assert os.environ["PYTHONBREAKPOINT"] == "sentinel.hook"


class _InterruptedCollector(_RecordingCollector):
    """A recording collector whose first recording of dimensions is interrupted: it raises ``interrupt`` instead."""

    def __init__(self, events: list[_Event], interrupt: KeyboardInterrupt) -> None:
        super().__init__(events)
        self._interrupt: KeyboardInterrupt | None = interrupt

    def add_dimension(self, dimensions: dict[str, str]) -> None:
        interrupt, self._interrupt = self._interrupt, None
        if interrupt is not None:
            raise interrupt
        super().add_dimension(dimensions)


@_SESSION_BREAKPOINT_HOOKS
def test_an_interrupt_while_a_debugger_test_records_its_status_does_not_leave_breakpoints_off(
    harness, monkeypatch, session_hook
):
    _set_breakpoint_hook(monkeypatch, session_hook)
    interrupt = KeyboardInterrupt()
    harness.collector = _InterruptedCollector(harness.events, interrupt)
    backend = harness.backend(_Artifact(), infer=InferenceException("the inference failed"))

    with pytest.raises(KeyboardInterrupt) as raised:
        harness.execute(backend, TraceMode.Debugger)

    assert raised.value is interrupt
    # Breakpoints were off when the inference failed, and are back as the session set them although the recording of
    # the test's status was interrupted.
    assert ("infer", "0") in harness.breakpoints
    assert os.environ.get("PYTHONBREAKPOINT") == session_hook


def test_a_debugger_replay_debugs_the_results_an_earlier_run_collected_and_runs_no_other_stage(
    harness, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    earlier = _left_by_an_earlier_run(harness, f"{INF_ARTIFACT_DIR_NAME}/out")
    # An input the earlier run dumped, which --force-local-cleanup would remove once a test checks its results.
    _left_by_an_earlier_run(harness, "inp-x-000.bin")
    backend = harness.backend(_Artifact())

    harness.execute(backend, TraceMode.Debugger, debugger_replay=True, force_local_cleanup=True)

    result_dir = str(harness.artifact_dir / INF_ARTIFACT_DIR_NAME)
    assert harness.events == [
        ("admit",),
        ("set_output_dir", str(harness.artifact_dir)),
        ("start_test",),
        ("debug", result_dir),
        *_ended(TestStatus.SUCCESS, "true"),
    ]
    assert _root_messages(caplog) == [("INFO", f"Debugger replay: reusing artifacts from {result_dir}")]
    # A replay compiles and runs nothing, so breakpoints stay as the session set them.
    assert harness.breakpoints == [(call, "sentinel.hook") for call in ("admit", "debug", "parse_artifacts", "finish")]
    assert os.environ["PYTHONBREAKPOINT"] == "sentinel.hook"
    # What the earlier run left is kept, its input included.
    assert backend.inputs_present == [
        (call, ["inp-x-000.bin"]) for call in ("admit", "debug", "parse_artifacts", "finish")
    ]
    assert _files_under(harness.artifact_dir) == [f"{INF_ARTIFACT_DIR_NAME}/out", "inp-x-000.bin"]
    assert earlier.read_text() == "left by an earlier run"


def test_a_debugger_replay_without_the_results_of_an_earlier_run_fails_its_inference(harness, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    backend = harness.backend(_Artifact())

    with pytest.raises(InferenceException) as raised:
        harness.execute(backend, TraceMode.Debugger, debugger_replay=True)

    assert str(raised.value) == (
        f"--debugger-replay requires existing inference artifacts at {harness.artifact_dir / INF_ARTIFACT_DIR_NAME} "
        "from a previous debugger run"
    )
    assert harness.events == [
        ("admit",),
        ("set_output_dir", str(harness.artifact_dir)),
        ("start_test",),
        *_ended(TestStatus.INFERENCE_FAILURE, "false"),
    ]
    assert _root_messages(caplog) == []
    assert harness.breakpoints == [(call, "sentinel.hook") for call in ("admit", "parse_artifacts", "finish")]
    assert os.environ["PYTHONBREAKPOINT"] == "sentinel.hook"


# --- What an earlier run of the test left in its output directory ---


def test_a_test_starts_in_an_output_directory_emptied_of_what_an_earlier_run_left(harness):
    _left_by_an_earlier_run(harness)

    harness.execute(harness.backend(_Artifact()))

    assert list(harness.artifact_dir.iterdir()) == []


def test_a_session_that_replays_debugger_runs_keeps_what_an_earlier_run_left_whatever_the_trace_mode(harness):
    earlier = _left_by_an_earlier_run(harness)

    harness.execute(harness.backend(_Artifact()), TraceMode.CompileAndInfer, debugger_replay=True)

    assert list(harness.artifact_dir.iterdir()) == [earlier]
    assert earlier.read_text() == "left by an earlier run"
    # The test ran in that directory, through the stages of its trace mode: only a debugger-mode test replays.
    assert harness.events[:4] == harness.started()


# --- The dumped inputs under --force-local-cleanup ---

# The input files the backend of a test of the local cleanup dumps its inputs to, and a file it writes that is no input.
_DUMPED_INPUTS = ["inp-w-000.bin", "inp-x-000.bin"]
_NOT_AN_INPUT = "file.neff"


def _inputs_present_through(last_call: str, *, left: list[str], check: str = "validate") -> list[tuple[str, list[str]]]:
    """The input files the backend of a test whose results ``check`` checks finds in the test's output directory at
    each call: none before its inputs are dumped, the dumped inputs from its inference through ``last_call``, and
    ``left`` as the test ends."""
    with_inputs = ("infer", "collect", check)
    return [
        *[(call, []) for call in ("admit", "plan", "compiler", "compiled", "dump_inputs")],
        *[(call, _DUMPED_INPUTS) for call in with_inputs[: with_inputs.index(last_call) + 1]],
        *[(call, left) for call in ("parse_artifacts", "finish")],
    ]


@pytest.mark.parametrize(
    ("force_local_cleanup", "left"),
    [pytest.param(True, [], id="force_local_cleanup"), pytest.param(False, _DUMPED_INPUTS, id="no_local_cleanup")],
)
def test_the_dumped_inputs_are_removed_once_the_results_are_checked_under_force_local_cleanup(
    harness, force_local_cleanup, left
):
    artifact = _Artifact()
    backend = harness.backend(artifact)
    backend.dumped = (*_DUMPED_INPUTS, _NOT_AN_INPUT)

    harness.execute(backend, force_local_cleanup=force_local_cleanup)

    assert harness.events == [
        *harness.checked(backend, artifact),
        *_ended(TestStatus.SUCCESS, "true", MetricName.INPUT_DUMP_TIME),
    ]
    assert backend.inputs_present == _inputs_present_through("validate", left=left)
    assert _files_under(harness.artifact_dir) == sorted([_NOT_AN_INPUT, *left])


@pytest.mark.parametrize(
    ("trace_mode", "hook", "failure_type", "status"),
    [
        pytest.param(
            TraceMode.CompileAndInfer, "collect", RuntimeError, TestStatus.TEST_EXECUTION_FAILURE, id="collect"
        ),
        pytest.param(
            TraceMode.CompileAndInfer, "validate", ValidationException, TestStatus.VALIDATION_FAILURE, id="validate"
        ),
        pytest.param(
            TraceMode.CompileAndInferAndSeparate,
            "separate",
            RuntimeError,
            TestStatus.TEST_EXECUTION_FAILURE,
            id="separate",
        ),
        pytest.param(TraceMode.Debugger, "debug", InferenceException, TestStatus.INFERENCE_FAILURE, id="debug"),
    ],
)
def test_force_local_cleanup_removes_the_dumped_inputs_when_collecting_or_checking_the_results_raises(
    harness, monkeypatch, trace_mode, hook, failure_type, status
):
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    artifact = _Artifact()
    failure = failure_type(f"{hook} failed")
    backend = harness.backend(artifact, **{hook: failure})
    backend.dumped = (*_DUMPED_INPUTS, _NOT_AN_INPUT)

    with pytest.raises(failure_type) as raised:
        harness.execute(backend, trace_mode, force_local_cleanup=True)

    assert raised.value is failure
    checked = harness.checked(backend, artifact, trace_mode)
    # What the test notes through the call that raises.
    assert harness.events == [*_through(checked, hook), *_ended(status, "false", MetricName.INPUT_DUMP_TIME)]
    # The check of the test's trace mode is the last call of a test that checks its results.
    check = checked[-1][0]
    assert backend.inputs_present == _inputs_present_through(hook, left=[], check=check)
    assert _files_under(harness.artifact_dir) == [_NOT_AN_INPUT]
    # Breakpoints are as the session set them once the test has ended, in the debugger mode too.
    assert os.environ["PYTHONBREAKPOINT"] == "sentinel.hook"


def test_force_local_cleanup_keeps_the_dumped_inputs_when_the_inference_fails(harness):
    artifact = _Artifact()
    failure = InferenceException("the inference failed")
    backend = harness.backend(artifact, infer=failure)
    backend.dumped = (*_DUMPED_INPUTS, _NOT_AN_INPUT)

    with pytest.raises(InferenceException) as raised:
        harness.execute(backend, force_local_cleanup=True)

    assert raised.value is failure
    assert harness.events == [
        *harness.started(),
        *harness.compiling(backend),
        ("compiled", artifact),
        *_inferred(backend),
        *_ended(TestStatus.INFERENCE_FAILURE, "false", MetricName.INPUT_DUMP_TIME),
    ]
    assert backend.inputs_present == _inputs_present_through("infer", left=_DUMPED_INPUTS)
    assert _files_under(harness.artifact_dir) == sorted([_NOT_AN_INPUT, *_DUMPED_INPUTS])


# --- Failures of a phase are recorded with their status and raised ---


class TestPhaseFailure:
    """The check of the results raises each kind of phase failure; the plan and the compiler, whose failures are
    recorded the same way, raise one kind each."""

    def test_of_the_plan_skips_the_compiler_and_every_later_stage(self, harness):
        failure = InferenceException("the plan failed")

        with pytest.raises(InferenceException) as raised:
            harness.execute(harness.backend(_Artifact(), plan=failure))

        assert raised.value is failure
        assert harness.events == [*harness.started(), *_ended(TestStatus.INFERENCE_FAILURE, "false")]

    def test_of_the_compiler_skips_the_compile_and_every_later_stage(self, harness):
        failure = CompilationException("making the compiler failed")

        with pytest.raises(CompilationException) as raised:
            harness.execute(harness.backend(_Artifact(), compiler=failure))

        assert raised.value is failure
        assert harness.events == [*harness.started(), ("compiler",), *_ended(TestStatus.COMPILATION_FAILURE, "false")]

    @pytest.mark.parametrize("failure_type", _PHASE_FAILURES, ids=lambda failure_type: failure_type.__name__)
    def test_of_the_check(self, harness, failure_type):
        artifact = _Artifact()
        failure = failure_type("the check failed")
        backend = harness.backend(artifact, validate=failure)

        with pytest.raises(failure_type) as raised:
            harness.execute(backend)

        assert raised.value is failure
        assert harness.events == [
            *harness.checked(backend, artifact),
            *_ended(failure_type.status, "false", MetricName.INPUT_DUMP_TIME),
        ]


def test_a_failing_compile_is_raised_as_a_compilation_failure_and_nothing_runs(harness):
    error = RuntimeError("the compiler failed")
    backend = harness.backend(error)

    with pytest.raises(CompilationException) as raised:
        harness.execute(backend)

    assert str(raised.value) == compilation_failure_message(error)
    assert raised.value.__cause__ is error
    assert harness.events == [
        *harness.started(),
        *harness.compiling(backend),
        *_ended(TestStatus.COMPILATION_FAILURE, "false"),
    ]


def test_a_failing_compile_of_a_negative_test_is_an_expected_failure_raised_to_the_negative_test(harness):
    error = RuntimeError("[NCC_INKI016] Kernel validation exception: the tile does not fit")
    backend = harness.backend(error)
    raised: list[BaseException] = []

    # The negative test expects the failure, which the orchestrator raises to it.
    with assert_negative_test_case(True):
        try:
            harness.execute(backend)
        except CompilationException as e:
            raised.append(e)
            raise

    assert [failure.__cause__ for failure in raised] == [error]
    assert harness.events == [
        *harness.started(),
        *harness.compiling(backend),
        *_ended(TestStatus.EXPECTED_FAILURE, "false"),
    ]


# --- Other errors are recorded as failures of the test's execution and raised as they are ---


@pytest.mark.parametrize(
    ("hook", "error"),
    [
        pytest.param("plan", RuntimeError("the plan failed"), id="plan"),
        pytest.param("compiler", ModuleNotFoundError("no compiler"), id="compiler"),
        pytest.param("dump_inputs", OSError("no space left on the device"), id="dump_inputs"),
        pytest.param("infer", KeyboardInterrupt(), id="infer-interrupted"),
    ],
)
def test_an_error_outside_the_phases_is_raised_as_a_test_execution_failure(harness, hook, error):
    artifact = _Artifact()
    backend = harness.backend(artifact, **{hook: error})
    compiled = [*harness.compiling(backend), ("compiled", artifact)]
    # What the test notes after its plan, through the call that raises; a dump that raises is timed too.
    reached = {
        "plan": [],
        "compiler": [("compiler",)],
        "dump_inputs": [*compiled, ("dump_inputs",), ("record_timer", MetricName.INPUT_DUMP_TIME, _SECONDS)],
        "infer": [*compiled, *_inferred(backend)],
    }[hook]
    recorded = [MetricName.INPUT_DUMP_TIME] if hook in ("dump_inputs", "infer") else []

    with pytest.raises(type(error)) as raised:
        harness.execute(backend)

    assert raised.value is error
    assert harness.events == [
        *harness.started(),
        *reached,
        *_ended(TestStatus.TEST_EXECUTION_FAILURE, "false", *recorded),
    ]


@pytest.mark.parametrize(
    "end",
    [
        pytest.param(lambda: pytest.skip("not on this platform"), id="skip"),
        pytest.param(lambda: pytest.xfail("known failure"), id="xfail"),
    ],
)
def test_a_test_that_skips_or_xfails_itself_is_not_a_test_execution_failure(harness, end):
    # pytest ends such a test without failing it, so its status stays a successful one.
    try:
        end()
    except BaseException as outcome:
        error = outcome
    artifact = _Artifact()
    backend = harness.backend(artifact, validate=error)

    with pytest.raises(type(error)) as raised:
        harness.execute(backend)

    assert raised.value is error
    assert harness.events == [
        *harness.checked(backend, artifact),
        *_ended(TestStatus.SUCCESS, "true", MetricName.INPUT_DUMP_TIME),
    ]


def test_an_interrupted_compile_is_a_test_execution_failure_rather_than_a_compilation_failure(harness):
    # The compile raises an error of the compiler as a compilation failure, but an interrupt as it is.
    interrupt = KeyboardInterrupt()
    backend = harness.backend(interrupt)

    with pytest.raises(KeyboardInterrupt) as raised:
        harness.execute(backend)

    assert raised.value is interrupt
    assert harness.events == [
        *harness.started(),
        *harness.compiling(backend),
        *_ended(TestStatus.TEST_EXECUTION_FAILURE, "false"),
    ]


def test_an_error_outside_the_phases_of_a_negative_test_is_a_test_execution_failure(harness):
    # A negative test expects a phase to fail, not a compiler that cannot be made.
    error = ModuleNotFoundError("no compiler")
    raised: list[BaseException] = []

    # The orchestrator raises the error to the negative test, which rejects it: it is not a kernel validation failure.
    with pytest.raises(AssertionError):
        with assert_negative_test_case(True):
            try:
                harness.execute(harness.backend(_Artifact(), compiler=error))
            except ModuleNotFoundError as e:
                raised.append(e)
                raise

    assert raised == [error]
    assert harness.events == [
        *harness.started(),
        ("compiler",),
        *_ended(TestStatus.TEST_EXECUTION_FAILURE, "false"),
    ]


# --- Errors while the test ends ---


def test_an_error_of_the_artifact_parse_fails_a_passing_test_whose_backend_still_finishes(harness):
    # As pytest's timeout raises it into a test that runs too long; the -1 fills after the parse are skipped.
    artifact = _Artifact()
    timeout = pytest.fail.Exception("Timeout (>900.0s) from pytest-timeout.")
    backend = harness.backend(artifact, parse_artifacts=timeout)

    with pytest.raises(pytest.fail.Exception) as raised:
        harness.execute(backend)

    assert raised.value is timeout
    assert harness.events == [
        *harness.checked(backend, artifact),
        _dimensions(TestStatus.SUCCESS, "true"),
        *_parsed(),
        _dimensions(TestStatus.TEST_EXECUTION_FAILURE, "false"),
        ("finish", TestStatus.TEST_EXECUTION_FAILURE),
    ]


def test_an_error_of_the_artifact_parse_keeps_the_failure_of_a_phase(harness):
    artifact = _Artifact()
    failure = ValidationException("the outputs do not match")
    error = RuntimeError("the artifacts could not be parsed")
    backend = harness.backend(artifact, validate=failure, parse_artifacts=error)

    with pytest.raises(RuntimeError) as raised:
        harness.execute(backend)

    # The error of the parse is raised in place of the failure, as Python raises an error of a finally block.
    assert raised.value is error
    assert raised.value.__context__ is failure
    assert harness.events == [
        *harness.checked(backend, artifact),
        _dimensions(TestStatus.VALIDATION_FAILURE, "false"),
        *_parsed(),
        ("finish", TestStatus.VALIDATION_FAILURE),
    ]


def test_an_error_of_the_finish_fails_a_passing_test(harness):
    artifact = _Artifact()
    error = RuntimeError("the profile could not be uploaded")
    backend = harness.backend(artifact, finish=error)

    with pytest.raises(RuntimeError) as raised:
        harness.execute(backend)

    assert raised.value is error
    assert harness.events == [
        *harness.checked(backend, artifact),
        *_ended(TestStatus.SUCCESS, "true", MetricName.INPUT_DUMP_TIME),
        _dimensions(TestStatus.TEST_EXECUTION_FAILURE, "false"),
    ]


def test_a_skip_raised_by_the_artifact_parse_keeps_the_test_successful(harness):
    skip = pytest.skip.Exception("nothing to parse on this platform")
    artifact = _Artifact()
    backend = harness.backend(artifact, parse_artifacts=skip)

    with pytest.raises(pytest.skip.Exception) as raised:
        harness.execute(backend)

    assert raised.value is skip
    assert harness.events == [
        *harness.checked(backend, artifact),
        _dimensions(TestStatus.SUCCESS, "true"),
        *_parsed(),
        ("finish", TestStatus.SUCCESS),
    ]


# --- A test that does not start ---


def test_a_test_whose_backend_cannot_be_made_records_nothing_and_has_no_output_directory(harness):
    # Even a failure of a phase raised here is not recorded: the test has not started.
    failure = InferenceException("no backend runs this request")
    harness.factory.failure = failure

    with pytest.raises(InferenceException) as raised:
        harness.orchestrator().execute(_Request())

    assert raised.value is failure
    assert harness.events == []
    assert list(harness.base_dir.iterdir()) == []


def test_a_test_the_backend_does_not_admit_records_nothing_and_has_no_output_directory(harness):
    # Even a failure of a phase raised here is not recorded: the test has not started.
    failure = InferenceException("the test cannot run here")

    with pytest.raises(InferenceException) as raised:
        harness.execute(harness.backend(_Artifact(), admit=failure))

    assert raised.value is failure
    assert harness.events == [("admit",)]
    assert list(harness.base_dir.iterdir()) == []


def test_a_debugger_test_that_fails_before_it_starts_leaves_breakpoints_as_they_were(harness, monkeypatch):
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    # A file where the session's output directory should be, so that the test's output directory cannot be made in it.
    harness.base_dir = harness.base_dir / "output"
    harness.base_dir.write_text("not a directory")

    with pytest.raises(NotADirectoryError):
        harness.execute(harness.backend(_Artifact()), TraceMode.Debugger)

    # The end of the test, which turns breakpoints back on, runs only for a test that started, so they go off only once
    # it has.
    assert harness.events == [("admit",)]
    assert harness.breakpoints == [("admit", "sentinel.hook")]
    assert os.environ["PYTHONBREAKPOINT"] == "sentinel.hook"
