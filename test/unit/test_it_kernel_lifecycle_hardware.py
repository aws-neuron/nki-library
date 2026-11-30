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
"""The lifecycle of a kernel test as the test framework drives it, in the trace modes that run the kernel on a host.

Each test runs a kernel test through ``UnitTestFramework.run_test`` on an orchestrator made by ``make_test_manager``, as
the ``test_manager`` fixture makes it, in the compile-and-infer, debugger or compile-and-infer-and-separate mode. It
pins, in full and in order, what the lifecycle does where it meets the rest of the harness: its calls to the metrics
collector, the junit properties it reports, what it asks of the host manager and of the host it is given, the inference
request and the capture command that host receives, the messages of the root logger, the files the test leaves, the
environment, its calls to the debugger, to the separation pass, to the profile upload and to the performance analysis,
and what the test raises. The tracer, the host manager, the host and the debugger stand in for the real ones, and the
optional modules of the separation pass, the profile upload and the performance analysis are replaced by modules of
stand-ins. The collector is a real one that notes each call before making it.
"""

import contextlib
import importlib
import logging
import os
import sys
import types
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from test.unit.fetched_weights_fakes import isolate_session, orchestrator_config
from test.unit.test_it_kernel_lifecycle import (
    _SECONDS,
    _Event,
    _files_under,
    _parse_and_fill,
    _RecordingCollector,
    _root_messages,
    _running,
)
from test.utils.bir_neff_cache import CachedCompiledKernel
from test.utils.common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    NEFF_NAME,
    CompilerArgs,
    InferenceArgs,
    JunitProperty,
    KernelArgs,
    NKICompilationMode,
    Platforms,
    SeparationPassMode,
    TraceMode,
)
from test.utils.compilation import NkiKernelCompiler
from test.utils.core_lock.manager import LeaseBudget
from test.utils.exceptions import InferenceException, ValidationException
from test.utils.feature_flag_helper import construct_test_output_directory_name
from test.utils.fetched_weights import clear_manifest_cache
from test.utils.hold_budget import HoldBudget, HoldBudgetSource
from test.utils.host_management import HostManager
from test.utils.inference_execution import CaptureArtifactSet, InferenceExecutionRequest, MemberLaunchPlan
from test.utils.metrics_collector import IMetricsCollector, MetricName
from test.utils.profiler_utils import (
    NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB,
    NEURON_RT_INSTR_FETCH_ON_H2D,
    CaptureTimeout,
)
from test.utils.pytest_plugin import make_test_manager
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework

# The kernel compiler imports the tracer from its own package, which the pytest plugin loads under its installed name.
# The debugger and the optional modules are imported from the same package.
_PACKAGE = sys.modules[NkiKernelCompiler.__module__].__package__
_TRACER_MODULE = f"{_PACKAGE}.kernel_tracer"
_DEBUGGER_MODULE = f"{_PACKAGE}.debugger_setup"
_SEPARATION_PASS_MODULE = f"{_PACKAGE}.single_compile_separation_private"
_PROFILE_UPLOAD_MODULE = f"{_PACKAGE}.explorer_upload_private"
_PERF_ANALYSIS_MODULE = f"{_PACKAGE}.perf_analysis_private"

_PERF_SIM_FLAG = "--internal-backend-options=--enable-perf-sim"
_PROFILE_URL = "https://profiles.example/increment_and_double"


class _Same:
    """Equal only to the object it is made with."""

    def __init__(self, value: object) -> None:
        self._value = value

    def __eq__(self, other: object) -> bool:
        return other is self._value

    def __repr__(self) -> str:
        return f"<the same {type(self._value).__name__}>"


# --- The kernel ---

# The input of every test, which nothing may change.
_X = np.arange(6, dtype=np.float32).reshape(2, 3)
_X.setflags(write=False)

# The compiled kernel writes its output 1, x_out, in place over its input x, so it names that output x.
_ALIASES = {1: "x"}
# What the capture saves: each output, under the name the compiled kernel gives it.
_SAVED = {"out": _X + 1, "x": 2 * _X}
# The same, with each element of out one less than its golden, whose largest value is 6.
_SAVED_WITH_WRONG_OUT = {"out": _X, "x": 2 * _X}
# The accuracy of that out: the largest difference less the absolute tolerance, relative to the largest golden value.
_WRONG_OUT_ACCURACY = (1.0 - 1e-08) / 6.0

# The compile configuration of the kernel: a float32 input x and float32 outputs, on the two cores of a TRN2 logical
# core.
_COVERAGE_ITEM = JunitProperty(
    "coverage_item",
    '{"input_dtypes":{"x":"float32"},"kernel":"increment_and_double","lnc":2,'
    '"output_dtypes":{"out":"float32","x_out":"float32"}}',
)


def increment_and_double(x):
    """The kernel of every test: ``out`` is ``x`` plus one, and ``x_out``, written in place over ``x``, is twice ``x``.
    Nothing runs it: the tracer and the host stand in."""
    return x + 1, 2 * x


def increment_and_double_reference(x):
    return {"out": x + 1, "x_out": 2 * x}


def increment_and_double_inputs(test_config):
    return {"x": _X}


def increment_and_double_outputs(kernel_input):
    return {"out": np.zeros((2, 3), np.float32), "x_out": np.zeros((2, 3), np.float32)}


def _framework(orchestrator: Orchestrator) -> UnitTestFramework:
    return UnitTestFramework(
        orchestrator,
        increment_and_double,
        increment_and_double_inputs,
        increment_and_double_reference,
        increment_and_double_outputs,
    )


def _trn2(**compiler_args: Any) -> CompilerArgs:
    return CompilerArgs(platform_target=Platforms.TRN2, **compiler_args)


# --- What the host is asked to run ---

# The launch plan under which the host renders the capture of the request's one member.
_LAUNCH_PLAN = MemberLaunchPlan(
    member_index=0,
    host_id="trn2-host",
    global_rank_range=range(1),
    logical_core_ids=(0,),
    lnc_config=2,
    root_address="localhost",
    root_endpoint="localhost:61234",
    topology_mode=None,
    remote_working_dir="/remote/attempt",
    attempt_id="attempt",
    capture_timeout=CaptureTimeout(duration_seconds=55, kill_after_seconds=3),
    lease=LeaseBudget(hold_seconds=60, remote_expiry_epoch=None, local_deadline_monotonic=60.0),
    reset_cores=True,
)

# The capture rendered under the launch plan's deadline, its output written to its log and printed from there.
_CAPTURE = (
    "( ( (trap '' INT HUP; TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; time { timeout --kill-after=3 55 "
    "neuron-explorer capture --save-output --neff file.neff --num-exec=1 --profile-nth-exec=1 --save-nth-output=1 "
    'x inp-x-000.bin & __pg=$!; wait "$__pg"; __rc=$?; kill -KILL -- "-$__pg" 2>/dev/null; }; '
    'case "$__rc" in 97) __rc=96 ;; 255) __rc=254 ;; esac; exit "$__rc") ) > log-infer.txt 2>&1; __rc=$?; '
    'cat log-infer.txt; exit "$__rc" )'
)
# The capture of a run whose trace is separated, with DMA notifications on and execution errors ignored.
_SEPARATION_CAPTURE = (
    "( ( export NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1 && (trap '' INT HUP; "
    "TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; time { timeout --kill-after=3 55 "
    "neuron-explorer capture --save-output --neff file.neff --ignore-exec-errors --num-exec=1 --profile-nth-exec=1 "
    '--save-nth-output=1 x inp-x-000.bin & __pg=$!; wait "$__pg"; __rc=$?; kill -KILL -- "-$__pg" 2>/dev/null; }; '
    'case "$__rc" in 97) __rc=96 ;; 255) __rc=254 ;; esac; exit "$__rc") ) > log-infer.txt 2>&1; __rc=$?; '
    'cat log-infer.txt; exit "$__rc" )'
)
_SHOW_SESSION = (
    "(echo '===== SHOW-SESSION RUN 0 (profile.ntff) =====' && TIMEFORMAT='NEURON_PROFILE_SHOW_TIME_RUN_0: %R'; "
    "time neuron-explorer show-session -s profile.ntff --show-errors -j > show_session_0.json)"
)
# The Parquet export of the profile, of which only the Summary table is copied out for the download.
_SUMMARY_PARQUET = (
    "(TIMEFORMAT='PROFILE_PARQUET_GENERATION_TIME_RUN_0: %R'; time neuron-explorer view -n file.neff -s profile.ntff "
    "--output-format=parquet --output-file=profiler_db_full --ingest-only && mkdir -p profiler_db && find -L "
    "profiler_db_full -maxdepth 1 -regextype posix-extended -type f -regex '.*/Summary(_[0-9]+)?[.]parquet' "
    "-exec cp -t profiler_db -- {} +)"
)
# The Parquet export of the profile that a performance analysis or a separation run downloads whole.
_FULL_PARQUET = (
    "(TIMEFORMAT='PROFILE_PARQUET_GENERATION_TIME_RUN_0: %R'; time neuron-explorer view -n file.neff "
    "-s profile.ntff --output-format=parquet --output-file=profiler_db --ingest-only)"
)
# The processing of the profile once the cores are released, its output appended to the capture's log.
_POST_LOCK = f"( {_SHOW_SESSION} && {_SUMMARY_PARQUET} ) 2>&1 | tee -a log-infer.txt"
_FULL_PARQUET_POST_LOCK = f"( {_SHOW_SESSION} && {_FULL_PARQUET} ) 2>&1 | tee -a log-infer.txt"

# What the capture prints when it saves both outputs.
_CAPTURE_OUTPUT = 'saved output "out" as "out"\nsaved output "x_out" as "x"\n'
# The files collected after a capture that printed _CAPTURE_OUTPUT.
_COLLECTED = ["out", "x", "profile.ntff", "log-infer.txt", "profiler_db", "show_session_0.json", "debug_output"]

# The files of the test's directory when its host is prepared: the NEFF and the dumped input.
_UPLOADED = ["file.neff", "inp-x-000.bin"]


def _request(
    artifact_dir: Path,
    *,
    env_vars: dict[str, str] | None = None,
    post_lock_command: str = _POST_LOCK,
    collected: list[str] = _COLLECTED,
) -> dict[str, Any]:
    """The inference request of the test, as ``_summary`` lists it: the default 60 s hold budget and one member
    running the one rank, from the test's directory."""
    return {
        "collective_ranks": 1,
        "lnc_config": 2,
        "hold_budget": HoldBudget(60, HoldBudgetSource.DEFAULT, None),
        "skip_core_reset": False,
        "env_vars": env_vars or {},
        "target_directory": str(artifact_dir),
        "members": [
            {
                "member_index": 0,
                "global_rank_offset": 0,
                "workers": 1,
                "profiled": True,
                "kernel_input_args": "x inp-x-000.bin",
                "post_lock_command": post_lock_command,
                "files_to_copy": collected,
                # Both outputs, under the names the compiled kernel gives them, and the profile.
                "required_capture_artifacts": CaptureArtifactSet(frozenset({"out", "x", "profile.ntff"})),
            }
        ],
    }


def _summary(request: InferenceExecutionRequest) -> dict[str, Any]:
    """``request`` as plain values, the files each member collects selected for a capture that printed
    ``_CAPTURE_OUTPUT``."""
    return {
        "collective_ranks": request.collective_ranks,
        "lnc_config": request.lnc_config,
        "hold_budget": request.hold_budget,
        "skip_core_reset": request.skip_core_reset,
        "env_vars": dict(request.env_vars),
        "target_directory": request.target_directory,
        "members": [
            {
                "member_index": member.member_index,
                "global_rank_offset": member.global_rank_offset,
                "workers": member.workers,
                "profiled": member.profiled,
                "kernel_input_args": member.kernel_input_args,
                "post_lock_command": member.post_lock_command,
                "files_to_copy": member.files_to_copy(_CAPTURE_OUTPUT),
                "required_capture_artifacts": member.required_capture_artifacts,
            }
            for member in request.members
        ],
    }


# --- The performance analysis ---

# The perf-sim traces of the two cores of a TRN2 logical core, which a compilation with perf-sim on writes.
_PERF_SIM_TRACES = {
    "artifacts/perf_sim_at_end_trace.nc00_sg00.sg0000.Block1.json": "{}",
    "artifacts/perf_sim_at_end_trace.nc01_sg00.sg0000.Block1.json": "{}",
}
# The analysis of each subgraph's trace: its compute and its DMA durations, in nanoseconds.
_ANALYSES = {
    "sg00": "Duration excluding overlap (profiled): 2000\nDMA duration (profiled): 700\n",
    "sg01": "Duration excluding overlap (profiled): 3000\nDMA duration (profiled): 500\n",
}


# --- Stand-ins ---


@dataclass(frozen=True)
class _Trace:
    """One call to the tracer: its arguments besides the kernel arguments, and what the compiler arguments and the
    environment held at the time."""

    arguments: dict[str, Any]
    enable_device_dump: bool
    additional_cmd_args: list[str]
    breakpoint_hook: str | None


@dataclass
class _Tracer:
    """Stands in for the tracer. Each call is noted in ``events`` and ``calls``, writes the NEFF and ``files`` (path
    relative to the output directory: content) and returns the compiled kernel, whose output 1 is aliased to x."""

    events: list[_Event]
    calls: list[_Trace] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)

    def trace_kernel(self, *, kernel_under_test: KernelArgs, **arguments: Any) -> CachedCompiledKernel:
        compiler_input = kernel_under_test.compiler_input
        self.calls.append(
            _Trace(
                arguments=arguments,
                enable_device_dump=compiler_input.enable_device_dump,
                additional_cmd_args=list(compiler_input.additional_cmd_args),
                breakpoint_hook=os.environ.get("PYTHONBREAKPOINT"),
            )
        )
        self.events.append(("trace_kernel",))
        output_directory = Path(arguments["output_directory"])
        (output_directory / NEFF_NAME).write_bytes(b"stand-in NEFF")
        for relative_path, content in self.files.items():
            (output_directory / relative_path).parent.mkdir(parents=True, exist_ok=True)
            (output_directory / relative_path).write_text(content)
        return CachedCompiledKernel(
            neff_path=str(output_directory / NEFF_NAME),
            mlir_time=1.25,
            neuronx_cc_time=3.5,
            input_output_aliases=dict(_ALIASES),
        )


@dataclass
class _Host:
    """A host of 8 NeuronCores that notes in ``events`` what it is asked to do.

    Its inference keeps the request and the capture of the request's member rendered under ``_LAUNCH_PLAN``, then
    raises ``outcome`` when that is an exception. Otherwise it collects ``outcome``, outputs by the names the compiled
    kernel gives them, into the inference artifact directory of the request's target directory, as a host collects a
    capture's outputs, and returns that directory.
    """

    events: list[_Event]
    outcome: dict[str, np.ndarray] | BaseException = field(default_factory=lambda: dict(_SAVED))
    requests: list[InferenceExecutionRequest] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)

    @property
    def hosts(self) -> tuple["_Host", ...]:
        return (self,)

    def get_host_id(self) -> str:
        return "trn2-host"

    def get_neuron_device_info(self) -> list[SimpleNamespace]:
        self.events.append(("get_neuron_device_info",))
        return [SimpleNamespace(nc_count=8)]

    def soft_join_queue(self, **arguments: Any) -> None:
        self.events.append(("soft_join_queue", arguments))

    @contextlib.contextmanager
    def prepare_host(self, **arguments: Any) -> Iterator[None]:
        """Note the arguments and the files of the target directory, which the host would be sent, and the end of the
        preparation."""
        self.events.append(("prepare_host", arguments, _files_under(Path(arguments["target_directory"]))))
        try:
            yield
        finally:
            self.events.append(("prepare_host ended",))

    def execute_inference(
        self,
        request: InferenceExecutionRequest,
        render_member: Callable[[MemberLaunchPlan], str],
        collector: IMetricsCollector,
    ) -> str:
        self.events.append(("execute_inference", collector))
        self.requests.append(request)
        self.commands.append(render_member(_LAUNCH_PLAN))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        collected = Path(request.target_directory, INF_ARTIFACT_DIR_NAME)
        collected.mkdir(parents=True, exist_ok=True)
        for name, value in self.outcome.items():
            (collected / name).write_bytes(value.tobytes())
        return str(collected)


@dataclass
class _HostManager:
    """Offers one attempt, on ``host``, and notes each request for a host in ``events``."""

    host: _Host
    events: list[_Event]

    def get_host_assignment_with_retry(
        self, **request: Any
    ) -> Generator[contextlib.AbstractContextManager[_Host], None, None]:
        self.events.append(("get_host_assignment_with_retry", request))
        return self._attempts()

    def _attempts(self) -> Generator[contextlib.AbstractContextManager[_Host], None, None]:
        yield contextlib.nullcontext(self.host)


@dataclass(frozen=True)
class _DebuggerRun:
    """One run of the debugger: what it was given, and what the environment held at the time."""

    kernel_func: Callable[..., Any]
    kernel_input: dict[str, Any]
    dump_dir: str
    options: dict[str, Any]
    breakpoint_hook: str | None


@dataclass
class _Harness:
    """What a test runs on: the events that the collector, the junit properties, the tracer, the host manager, the
    host, the debugger and the stand-ins of the optional modules note, in order."""

    base_dir: Path
    events: list[_Event]
    collector: _RecordingCollector
    tracer: _Tracer
    host: _Host
    host_manager: _HostManager
    debugger_runs: list[_DebuggerRun] = field(default_factory=list)

    def orchestrator(
        self, trace_mode: TraceMode, *, perf_analysis_enabled: bool = False, **options: Any
    ) -> Orchestrator:
        """An orchestrator made as the ``test_manager`` fixture makes it, for a session with ``options``, writing under
        ``base_dir`` and running on the host manager."""
        return make_test_manager(
            orchestrator_config(self.base_dir, **options),
            trace_mode,
            cast(HostManager, self.host_manager),
            self.collector,
            perf_analysis_enabled=perf_analysis_enabled,
            record_property=self.record_property,
        )

    def record_property(self, junit_property: JunitProperty) -> None:
        self.events.append(("record_property", junit_property))

    @property
    def artifact_dir(self) -> Path:
        """The directory a kernel test run by the current test writes to."""
        return self.base_dir / construct_test_output_directory_name()

    def run_debugger_inference(
        self, kernel_func: Callable[..., Any], kernel_input: dict[str, Any], dump_dir: str, **options: Any
    ) -> None:
        self.events.append(("run_debugger_inference",))
        self.debugger_runs.append(
            _DebuggerRun(kernel_func, kernel_input, dump_dir, options, os.environ.get("PYTHONBREAKPOINT"))
        )

    def run_single_compile_separation_pass(self, *_arguments: object, **_keywords: object) -> None:
        """Note the inputs in the test's directory and the collected files, without reading the arguments."""
        self.events.append(
            (
                "run_single_compile_separation_pass",
                sorted(path.name for path in self.artifact_dir.glob("inp-*")),
                _files_under(self.artifact_dir / INF_ARTIFACT_DIR_NAME),
            )
        )

    def upload_profile_to_explorer(self, artifact_dir: str) -> str:
        self.events.append(("upload_profile_to_explorer", artifact_dir))
        return _PROFILE_URL

    def analyze_trace(self, **arguments: Any) -> None:
        """Note the arguments and write the analysis of the subgraph."""
        self.events.append(("analyze_trace", arguments))
        Path(arguments["base_dir"], arguments["output_filename"]).write_text(_ANALYSES[arguments["subgraph"]])


@pytest.fixture(autouse=True)
def _isolated_session(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """No cached manifest, no option set by the environment, no breakpoint hook, none of the runtime settings the
    controller passes on to the host, and the root logger captured from INFO."""
    isolate_session(monkeypatch)
    for name in (
        "NKILIB_ENABLE_SEPARATION_ANALYSIS",
        "PYTHONBREAKPOINT",
        NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB,
        NEURON_RT_INSTR_FETCH_ON_H2D,
    ):
        monkeypatch.delenv(name, raising=False)
    caplog.set_level(logging.INFO)
    yield
    clear_manifest_cache()


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Harness:
    events: list[_Event] = []
    host = _Host(events)
    harness = _Harness(
        base_dir=tmp_path,
        events=events,
        collector=_RecordingCollector(events),
        tracer=_Tracer(events),
        host=host,
        host_manager=_HostManager(host, events),
    )
    monkeypatch.setattr(importlib.import_module(_TRACER_MODULE), "trace_kernel", harness.tracer.trace_kernel)
    monkeypatch.setattr(
        importlib.import_module(_DEBUGGER_MODULE), "run_debugger_inference", harness.run_debugger_inference
    )
    for module_name, name, stand_in in (
        (_SEPARATION_PASS_MODULE, "run_single_compile_separation_pass", harness.run_single_compile_separation_pass),
        (_PROFILE_UPLOAD_MODULE, "upload_profile_to_explorer", harness.upload_profile_to_explorer),
        (_PERF_ANALYSIS_MODULE, "analyze_trace", harness.analyze_trace),
    ):
        module = types.ModuleType(module_name)
        # Item assignment, because the type checker rejects attributes that ModuleType does not declare.
        module.__dict__[name] = stand_in
        monkeypatch.setitem(sys.modules, module_name, module)
    return harness


def _without_module(monkeypatch: pytest.MonkeyPatch, module_name: str) -> None:
    """Make importing ``module_name`` fail, as importing a module that is not installed does."""
    monkeypatch.setitem(cast(dict[str, types.ModuleType | None], sys.modules), module_name, None)


# --- Expected sequences ---


def _compiled(artifact_dir: Path) -> list[_Event]:
    """What a test notes from its start through its compilation, its hold budget resolved before it compiles."""
    return [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _COVERAGE_ITEM),
        ("record_metric", MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS, 60, "Seconds"),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        ("record_timer", MetricName.MLIR_TO_BIR_TIME, 1.25),
        ("record_timer", MetricName.BIR_TO_NEFF_TIME, 3.5),
    ]


def _inferred(
    artifact_dir: Path,
    collector: IMetricsCollector,
    *,
    uploaded: list[str] = _UPLOADED,
    force_local_cleanup: bool = False,
) -> list[_Event]:
    """What a test notes from dumping its inputs through its inference on the one host it is offered, which is prepared
    with the files ``uploaded``."""
    same_collector = _Same(collector)
    return [
        ("record_timer", MetricName.INPUT_DUMP_TIME, _SECONDS),
        (
            "get_host_assignment_with_retry",
            {"platform_target": Platforms.TRN2, "collector": same_collector, "collective_ranks": 1, "lnc_config": 2},
        ),
        ("get_neuron_device_info",),
        ("record_timer", MetricName.HOST_ARCH_VALIDATION_TIME, _SECONDS),
        (
            "soft_join_queue",
            {"collector": same_collector, "collective_ranks": 1, "lnc_config": 2, "hold_budget_seconds": 60},
        ),
        (
            "prepare_host",
            {
                "target_directory": str(artifact_dir),
                "skip_remote_cleanup": None,
                "collector": same_collector,
                "force_local_cleanup": force_local_cleanup,
            },
            uploaded,
        ),
        ("execute_inference", same_collector),
        ("prepare_host ended",),
        ("record_timer", MetricName.INFERENCE_TIME_TOTAL, _SECONDS),
    ]


def _validated(out_accuracy: float) -> list[_Event]:
    """What a test notes while it validates its outputs, out with ``out_accuracy`` and x_out exact."""
    return [
        ("record_timer", MetricName.GOLDEN_COMPUTATION_TIME, _SECONDS),
        ("record_timer", MetricName.GOLDEN_ACQUISITION_TIME, _SECONDS),
        ("record_timer", MetricName.VALIDATION_OUTPUT_LOAD_TIME, _SECONDS),
        ("record_metric", MetricName.ACCURACY_HW, out_accuracy, "None"),
        ("record_metric", MetricName.ACCURACY_HW, 0.0, "None"),
        ("record_timer", MetricName.VALIDATION_COMPARE_TIME, _SECONDS),
        ("record_timer", MetricName.VALIDATION_TIME, _SECONDS),
    ]


def _ended(artifact_dir: Path, before: list[_Event], status: str, successful: str) -> list[_Event]:
    """``before``, then the status of the test, the parse of its artifacts and -1 for each phase metric that
    ``before`` does not record."""
    recorded = [event[1] for event in before if event[0] in ("record_timer", "record_metric")]
    return [
        *before,
        (
            "add_dimension",
            {"KernelAPI": "increment_and_double", "LNCCores": "2", "Status": status, "IsSuccessful": successful},
        ),
        *_parse_and_fill(artifact_dir, *recorded),
    ]


def _uploaded_profile(artifact_dir: Path) -> list[_Event]:
    """The upload of the test's profile and the dimension naming where it is."""
    return [
        ("upload_profile_to_explorer", str(artifact_dir)),
        ("add_dimension", {MetricName.EXPLORER_PROFILE_URL: _PROFILE_URL}),
    ]


def _trace_arguments(mode: TraceMode, artifact_dir: Path, collector: IMetricsCollector) -> dict[str, Any]:
    """The arguments the tracer is given, besides the kernel arguments, to compile the kernel in ``mode``."""
    return {
        "mode": mode,
        "output_directory": str(artifact_dir),
        "output_names": ["out", "x_out"],
        "frontendMode": NKICompilationMode.tracer,
        "compile_mode": None,
        "neuronx_cc_cache_path": None,
        "collector": _Same(collector),
    }


_HOLD_BUDGET_MESSAGE = ("INFO", "Hardware-hold budget 60s (source: default, maximum 3600s)")
_RENAMED_MESSAGE = ("INFO", "Renamed output x -> x_out")


def _messages_through_inference(artifact_dir: Path) -> list[tuple[str, str]]:
    """The messages of a test from its hold budget through the start of its inference."""
    return [
        _HOLD_BUDGET_MESSAGE,
        _running("Running compilation", artifact_dir),
        _running("Dumping kernel arguments", artifact_dir),
        _running("Running inference", artifact_dir),
    ]


# The files a test that validated its outputs leaves.
_VALIDATED_FILES = [
    "file.neff",
    "infer_result/log-validate.txt",
    "infer_result/out",
    "infer_result/x_out",
    "inp-x-000.bin",
]


# --- Compile and infer ---


def test_compile_and_infer_success(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer)
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    collector = harness.collector
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, collector), *_validated(0.0)],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
    ]
    assert [_summary(request) for request in harness.host.requests] == [_request(artifact_dir)]
    assert harness.host.commands == [_CAPTURE]
    (trace,) = harness.tracer.calls
    assert trace.arguments == _trace_arguments(TraceMode.CompileAndInfer, artifact_dir, collector)
    assert (trace.enable_device_dump, trace.additional_cmd_args, trace.breakpoint_hook) == (False, [], None)
    assert _files_under(artifact_dir) == _VALIDATED_FILES
    assert (artifact_dir / "inp-x-000.bin").read_bytes() == _X.tobytes()
    # The output saved under the name of the input it is written over is renamed to its own, which validation reads.
    assert (artifact_dir / "infer_result" / "x_out").read_bytes() == (2 * _X).tobytes()
    assert dict(os.environ) == environment


def test_inference_failure(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer)
    failure = RuntimeError("the capture failed")
    harness.host.outcome = failure
    environment = dict(os.environ)

    with pytest.raises(InferenceException) as raised:
        _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector)],
        "INFERENCE_FAILURE",
        "false",
    )
    # What the host raised is raised as an inference failure that it caused.
    assert type(raised.value) is InferenceException
    assert str(raised.value) == "the capture failed"
    assert raised.value.__cause__ is failure
    assert _root_messages(caplog) == _messages_through_inference(artifact_dir)
    assert [_summary(request) for request in harness.host.requests] == [_request(artifact_dir)]
    assert harness.host.commands == [_CAPTURE]
    assert _files_under(artifact_dir) == _UPLOADED
    assert dict(os.environ) == environment


def test_validation_failure(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer)
    harness.host.outcome = dict(_SAVED_WITH_WRONG_OUT)
    environment = dict(os.environ)

    with pytest.raises(ValidationException) as raised:
        _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector), *_validated(_WRONG_OUT_ACCURACY)],
        "VALIDATION_FAILURE",
        "false",
    )
    assert str(raised.value) == "Validation failed for ['out']"
    assert isinstance(raised.value.__cause__, AssertionError)
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
    ]
    assert [_summary(request) for request in harness.host.requests] == [_request(artifact_dir)]
    assert harness.host.commands == [_CAPTURE]
    assert _files_under(artifact_dir) == [
        "file.neff",
        "infer_result/golden-out.bin",
        "infer_result/log-validate.txt",
        "infer_result/out",
        "infer_result/x_out",
        "inp-x-000.bin",
    ]
    assert dict(os.environ) == environment


# --- Local cleanup ---


def test_force_local_cleanup_frees_the_inputs_once_the_outputs_are_validated(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, force_local_cleanup=True)
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [
            *_compiled(artifact_dir),
            *_inferred(artifact_dir, harness.collector, force_local_cleanup=True),
            *_validated(0.0),
        ],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
    ]
    assert _files_under(artifact_dir) == [
        "file.neff",
        "infer_result/log-validate.txt",
        "infer_result/out",
        "infer_result/x_out",
    ]
    assert dict(os.environ) == environment


def test_force_local_cleanup_frees_the_inputs_when_validation_fails(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, force_local_cleanup=True)
    harness.host.outcome = dict(_SAVED_WITH_WRONG_OUT)
    environment = dict(os.environ)

    with pytest.raises(ValidationException):
        _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [
            *_compiled(artifact_dir),
            *_inferred(artifact_dir, harness.collector, force_local_cleanup=True),
            *_validated(_WRONG_OUT_ACCURACY),
        ],
        "VALIDATION_FAILURE",
        "false",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
    ]
    assert _files_under(artifact_dir) == [
        "file.neff",
        "infer_result/golden-out.bin",
        "infer_result/log-validate.txt",
        "infer_result/out",
        "infer_result/x_out",
    ]
    assert dict(os.environ) == environment


def test_force_local_cleanup_keeps_the_inputs_when_inference_fails(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, force_local_cleanup=True)
    harness.host.outcome = RuntimeError("the capture failed")
    environment = dict(os.environ)

    with pytest.raises(InferenceException):
        _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector, force_local_cleanup=True)],
        "INFERENCE_FAILURE",
        "false",
    )
    assert _root_messages(caplog) == _messages_through_inference(artifact_dir)
    assert _files_under(artifact_dir) == _UPLOADED
    assert dict(os.environ) == environment


# --- Debugger ---


@pytest.mark.parametrize("breakpoint_hook", ["sentinel.hook", None], ids=["hook_set", "hook_unset"])
def test_debugger_runs_nki_debug_on_the_device_dumps_instead_of_validating(
    harness, caplog, monkeypatch, breakpoint_hook
):
    if breakpoint_hook is not None:
        monkeypatch.setenv("PYTHONBREAKPOINT", breakpoint_hook)
    orchestrator = harness.orchestrator(TraceMode.Debugger, debugger_core_id=1, debugger_interactive=True)
    compiler_args = _trn2()
    environment = dict(os.environ)

    _framework(orchestrator).run_test(
        None, compiler_args, rtol=0.25, atol=0.5, inference_args=InferenceArgs(enable_determinism_check=False)
    )

    artifact_dir = harness.artifact_dir
    dump_dir = artifact_dir / "infer_result" / "debug_output"
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector), ("run_debugger_inference",)],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        ("INFO", f"Running nki.debug for {dump_dir}"),
    ]
    (trace,) = harness.tracer.calls
    assert trace.arguments == _trace_arguments(TraceMode.Debugger, artifact_dir, harness.collector)
    # The kernel compiles with device dumps on and breakpoints off.
    assert (trace.enable_device_dump, trace.breakpoint_hook) == (True, "0")
    assert compiler_args.enable_device_dump is True
    (run,) = harness.debugger_runs
    assert run.kernel_func is increment_and_double
    assert list(run.kernel_input) == ["x"]
    assert run.kernel_input["x"] is _X
    assert run.dump_dir == str(dump_dir)
    assert run.options == {
        "core_id": 1,
        "interactive": True,
        "rtol": 0.25,
        "atol": 0.5,
        "lnc": 2,
        "platform_target": Platforms.TRN2,
    }
    # Breakpoints are back as they were once the kernel has run, before nki.debug.
    assert run.breakpoint_hook == breakpoint_hook
    assert [_summary(request) for request in harness.host.requests] == [_request(artifact_dir)]
    assert harness.host.commands == [_CAPTURE]
    assert _files_under(artifact_dir) == ["file.neff", "infer_result/out", "infer_result/x_out", "inp-x-000.bin"]
    assert dict(os.environ) == environment


def test_debugger_replay_runs_nki_debug_on_the_artifacts_of_an_earlier_run(harness, caplog, monkeypatch):
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    orchestrator = harness.orchestrator(TraceMode.Debugger, debugger_replay=True)
    artifact_dir = harness.artifact_dir
    dump_dir = artifact_dir / "infer_result" / "debug_output"
    dump_dir.mkdir(parents=True)
    (dump_dir / "dump.npy").write_bytes(b"device dump")
    (artifact_dir / "left_by_an_earlier_run.txt").write_text("kept")
    compiler_args = _trn2()
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, compiler_args, inference_args=InferenceArgs(enable_determinism_check=False))

    # Nothing is compiled, reported as a compile configuration, held, dumped or run on a host.
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("run_debugger_inference",),
        (
            "add_dimension",
            {"KernelAPI": "increment_and_double", "LNCCores": "2", "Status": "SUCCESS", "IsSuccessful": "true"},
        ),
        *_parse_and_fill(artifact_dir),
    ]
    assert _root_messages(caplog) == [
        ("INFO", f"Debugger replay: reusing artifacts from {artifact_dir / 'infer_result'}"),
        ("INFO", f"Running nki.debug for {dump_dir}"),
    ]
    (run,) = harness.debugger_runs
    assert run.kernel_func is increment_and_double
    assert list(run.kernel_input) == ["x"]
    assert run.kernel_input["x"] is _X
    assert run.dump_dir == str(dump_dir)
    assert run.options == {
        "core_id": 0,
        "interactive": False,
        "rtol": 1e-05,
        "atol": 1e-08,
        "lnc": 2,
        "platform_target": Platforms.TRN2,
    }
    # A replay traces and compiles nothing, so nki.debug runs with breakpoints as the session set them.
    assert run.breakpoint_hook == "sentinel.hook"
    assert compiler_args.enable_device_dump is True
    assert harness.tracer.calls == []
    assert harness.host.requests == []
    # The directory of the earlier run is kept as it was.
    assert _files_under(artifact_dir) == ["infer_result/debug_output/dump.npy", "left_by_an_earlier_run.txt"]
    assert dict(os.environ) == environment


def test_debugger_replay_without_artifacts_fails_its_inference(harness, caplog, monkeypatch):
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    orchestrator = harness.orchestrator(TraceMode.Debugger, debugger_replay=True)
    environment = dict(os.environ)

    with pytest.raises(InferenceException) as raised:
        _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        (
            "add_dimension",
            {
                "KernelAPI": "increment_and_double",
                "LNCCores": "2",
                "Status": "INFERENCE_FAILURE",
                "IsSuccessful": "false",
            },
        ),
        *_parse_and_fill(artifact_dir),
    ]
    assert str(raised.value) == (
        f"--debugger-replay requires existing inference artifacts at {artifact_dir / 'infer_result'} "
        "from a previous debugger run"
    )
    assert _root_messages(caplog) == []
    assert harness.debugger_runs == []
    assert harness.tracer.calls == []
    assert _files_under(artifact_dir) == []
    # A replay leaves breakpoints as the session set them.
    assert dict(os.environ) == environment


# --- Compile, infer and separate ---


def test_separate_mode_runs_the_separation_pass_once_the_outputs_are_renamed(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInferAndSeparate, force_local_cleanup=True)
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    collector = harness.collector
    assert harness.events == _ended(
        artifact_dir,
        [
            *_compiled(artifact_dir),
            *_inferred(artifact_dir, collector, force_local_cleanup=True),
            # The pass finds the inputs and the renamed outputs.
            ("run_single_compile_separation_pass", ["inp-x-000.bin"], ["out", "x_out"]),
        ],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        ("INFO", "Skipping output validation in compile-and-infer-and-separate mode"),
    ]
    assert [_summary(request) for request in harness.host.requests] == [
        _request(
            artifact_dir,
            env_vars={"NEURON_RT_ENABLE_DGE_NOTIFICATIONS": "1"},
            post_lock_command=_FULL_PARQUET_POST_LOCK,
        )
    ]
    assert harness.host.commands == [_SEPARATION_CAPTURE]
    (trace,) = harness.tracer.calls
    assert trace.arguments == _trace_arguments(TraceMode.CompileAndInferAndSeparate, artifact_dir, collector)
    # The inputs are freed once the pass has run.
    assert _files_under(artifact_dir) == ["file.neff", "infer_result/out", "infer_result/x_out"]
    assert dict(os.environ) == environment


def test_separate_mode_without_the_separation_pass_validates_nothing(harness, caplog, monkeypatch):
    _without_module(monkeypatch, _SEPARATION_PASS_MODULE)
    orchestrator = harness.orchestrator(TraceMode.CompileAndInferAndSeparate, force_local_cleanup=True)
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector, force_local_cleanup=True)],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        ("WARNING", "single_compile_separation_private not available, skipping single compile separation pass"),
    ]
    assert harness.host.commands == [_SEPARATION_CAPTURE]
    assert _files_under(artifact_dir) == ["file.neff", "infer_result/out", "infer_result/x_out"]
    assert dict(os.environ) == environment


# --- Profile upload ---


def test_upload_always_uploads_the_profile_once_the_missing_phases_are_recorded(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, upload_profile_to_explorer="always")
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        *_ended(
            artifact_dir,
            [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector), *_validated(0.0)],
            "SUCCESS",
            "true",
        ),
        *_uploaded_profile(artifact_dir),
    ]
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
    ]
    assert _files_under(artifact_dir) == _VALIDATED_FILES
    assert dict(os.environ) == environment


def test_upload_on_fail_only_uploads_nothing_for_a_passing_test(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, upload_profile_to_explorer="on-fail-only")
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector), *_validated(0.0)],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
    ]
    assert dict(os.environ) == environment


def test_upload_on_fail_only_uploads_the_profile_of_a_failed_validation(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, upload_profile_to_explorer="on-fail-only")
    harness.host.outcome = dict(_SAVED_WITH_WRONG_OUT)
    environment = dict(os.environ)

    with pytest.raises(ValidationException):
        _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        *_ended(
            artifact_dir,
            [
                *_compiled(artifact_dir),
                *_inferred(artifact_dir, harness.collector),
                *_validated(_WRONG_OUT_ACCURACY),
            ],
            "VALIDATION_FAILURE",
            "false",
        ),
        *_uploaded_profile(artifact_dir),
    ]
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
    ]
    assert dict(os.environ) == environment


def test_upload_on_fail_only_uploads_the_profile_after_an_interrupt_on_the_host(harness, caplog):
    # An interrupt fails the test's execution: the test records it as such, uploads its profile and raises it.
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, upload_profile_to_explorer="on-fail-only")
    interrupt = KeyboardInterrupt()
    harness.host.outcome = interrupt
    environment = dict(os.environ)

    with pytest.raises(KeyboardInterrupt) as raised:
        _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        *_ended(
            artifact_dir,
            [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector)],
            "TEST_EXECUTION_FAILURE",
            "false",
        ),
        *_uploaded_profile(artifact_dir),
    ]
    assert raised.value is interrupt
    assert _root_messages(caplog) == _messages_through_inference(artifact_dir)
    assert _files_under(artifact_dir) == _UPLOADED
    assert dict(os.environ) == environment


def test_upload_without_the_upload_module_warns(harness, caplog, monkeypatch):
    _without_module(monkeypatch, _PROFILE_UPLOAD_MODULE)
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, upload_profile_to_explorer="always")
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, _trn2(), inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    assert harness.events == _ended(
        artifact_dir,
        [*_compiled(artifact_dir), *_inferred(artifact_dir, harness.collector), *_validated(0.0)],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        _running("Running validation", artifact_dir),
        ("WARNING", "explorer_upload_private not available, skipping explorer upload"),
    ]
    assert dict(os.environ) == environment


# --- Performance analysis ---


def test_perf_analysis_of_a_separation_pass_records_the_separated_times_and_validates_nothing(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileAndInfer, perf_analysis_enabled=True)
    harness.tracer.files = dict(_PERF_SIM_TRACES)
    compiler_args = _trn2(separation_pass_mode=SeparationPassMode.DEFAULT)
    environment = dict(os.environ)

    _framework(orchestrator).run_test(None, compiler_args, inference_args=InferenceArgs(enable_determinism_check=False))

    artifact_dir = harness.artifact_dir
    collector = harness.collector

    def analysis(core: str, subgraph: str) -> _Event:
        """The analysis of the trace of ``core``, as ``subgraph``."""
        return (
            "analyze_trace",
            {
                "input_file": artifact_dir / "artifacts" / f"perf_sim_at_end_trace.{core}_sg00.sg0000.Block1.json",
                "profiled_file": artifact_dir / "infer_result" / "profiler_db",
                "subgraph": subgraph,
                "base_dir": artifact_dir,
                "output_filename": f"analysis_{core}.log",
                "target_instance_family": "trn2",
            },
        )

    assert harness.events == _ended(
        artifact_dir,
        [
            *_compiled(artifact_dir),
            *_inferred(artifact_dir, collector, uploaded=[*_PERF_SIM_TRACES, *_UPLOADED]),
            analysis("nc00", "sg00"),
            analysis("nc01", "sg01"),
            # The longest compute and DMA durations of the two cores, in seconds.
            ("record_metric", MetricName.SEPARATED_COMPUTE_TIME, 3000 / 1e9, "Seconds"),
            ("record_metric", MetricName.SEPARATED_MEMORY_TIME, 700 / 1e9, "Seconds"),
        ],
        "SUCCESS",
        "true",
    )
    assert _root_messages(caplog) == [
        *_messages_through_inference(artifact_dir),
        _RENAMED_MESSAGE,
        ("INFO", "Running performance analysis"),
        ("INFO", "Skipping output validation because separation_pass_mode is enabled"),
    ]
    assert [_summary(request) for request in harness.host.requests] == [
        _request(
            artifact_dir,
            env_vars={"NEURON_RT_ENABLE_DGE_NOTIFICATIONS": "1"},
            post_lock_command=_FULL_PARQUET_POST_LOCK,
        )
    ]
    assert harness.host.commands == [_SEPARATION_CAPTURE]
    (trace,) = harness.tracer.calls
    assert trace.arguments == _trace_arguments(TraceMode.CompileAndInfer, artifact_dir, collector)
    assert trace.additional_cmd_args == [_PERF_SIM_FLAG]
    assert _files_under(artifact_dir) == [
        "analysis_nc00.log",
        "analysis_nc01.log",
        *_PERF_SIM_TRACES,
        "file.neff",
        "infer_result/out",
        "infer_result/x_out",
        "inp-x-000.bin",
    ]
    assert dict(os.environ) == environment
