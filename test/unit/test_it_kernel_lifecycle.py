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
"""The lifecycle of a kernel test as the test frameworks drive it, in the trace modes that need no host.

Each test runs a kernel test through ``UnitTestFramework.run_test`` or ``CollectiveUnitTestFramework.run_test`` on an
orchestrator made by ``make_test_manager``, as the ``test_manager`` fixture makes it. It pins, in full and in order,
what the lifecycle does where it meets the rest of the harness: its calls to the metrics collector, the junit properties
it reports, the messages of the root logger, the files the test leaves, the arguments the tracer and the simulator are
given, the environment, and what the test raises. Only the tracer and the simulator stand in for the real ones. The
collector is a real one that notes each call before making it.
"""

import importlib
import logging
import math
import os
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest

from test.unit.fetched_weights_fakes import isolate_session, orchestrator_config
from test.utils.bir_neff_cache import CachedCompiledKernel
from test.utils.common_dataclasses import (
    CompilerArgs,
    InferenceArgs,
    JunitProperty,
    KernelArgs,
    NKICompilationMode,
    PerRankLazyInputGenerator,
    Platforms,
    TraceMode,
)
from test.utils.compilation import NkiKernelCompiler, compilation_failure_message
from test.utils.exceptions import CompilationException, ValidationException
from test.utils.feature_flag_helper import construct_test_output_directory_name
from test.utils.fetched_weights import clear_manifest_cache
from test.utils.host_management import HostManager
from test.utils.metrics_collector import MetricName, MetricsCollector
from test.utils.pytest_plugin import make_test_manager
from test.utils.simulation_setup import SimulatorOutputs
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework
from test.utils.unit_test_framework import UnitTestFramework

# One call the lifecycle makes to the collector, the junit properties, the tracer or the simulator: its name, then its
# arguments.
_Event = tuple[Any, ...]

# The kernel compiler imports the tracer from its own package, which the pytest plugin loads under its installed name.
# The simulator is looked up in the same package.
_PACKAGE = sys.modules[NkiKernelCompiler.__module__].__package__
_TRACER_MODULE = f"{_PACKAGE}.kernel_tracer"
_SIMULATOR_MODULE = f"{_PACKAGE}.simulation_setup"

_PERF_SIM_FLAG = "--internal-backend-options=--enable-perf-sim"

# The metrics of the phases a test may run, in the order a test records -1 for each one it did not record.
_PHASE_METRICS = (
    MetricName.HOST_LOCK_TIME,
    MetricName.FILE_TRANSFER_UPLOAD_TIME,
    MetricName.FILE_TRANSFER_DOWNLOAD_TIME,
    MetricName.INFERENCE_TIME_TOTAL,
    MetricName.PROFILE_PARQUET_GENERATION_TIME,
    MetricName.NEURON_PROFILE_CAPTURE_TIME,
    MetricName.NEURON_PROFILE_SHOW_TIME,
    MetricName.CORE_ALLOCATION_TIME,
    MetricName.CORE_LOCK_HOLD_TIME,
    MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS,
    MetricName.CAPTURE_LEASE_HEADROOM_TIME,
    MetricName.GROUP_LAUNCH_TIME,
    MetricName.GROUP_CAPTURE_TIME,
    MetricName.INFERENCE_TIME,
    MetricName.VALIDATION_TIME,
    MetricName.SIMULATION_TIME,
    MetricName.HOST_ARCH_VALIDATION_TIME,
    MetricName.FRONTEND_TRACE_TIME,
    MetricName.MLIR_TO_BIR_TIME,
    MetricName.BIR_TO_NEFF_TIME,
    MetricName.INPUT_DUMP_TIME,
    MetricName.ARTIFACT_PARSE_TIME,
    MetricName.DETERMINISM_CHECK_TIME,
    MetricName.VALIDATION_OUTPUT_LOAD_TIME,
    MetricName.VALIDATION_COMPARE_TIME,
    MetricName.GOLDEN_ACQUISITION_TIME,
    MetricName.GOLDEN_COMPUTATION_TIME,
    MetricName.FETCHED_WEIGHT_MANIFEST_TIME,
    MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME,
)


class _Seconds:
    """Equal to any time a timer measures: a finite float. A wall-clock timer may measure a negative time if the clock
    is set back."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, float) and math.isfinite(other)

    def __repr__(self) -> str:
        return "<seconds>"


_SECONDS = _Seconds()


def _parse_and_fill(artifact_dir: Path, *recorded: str) -> list[_Event]:
    """What a test records after its status: the parse of ``artifact_dir``, which holds no NEFF information, inference
    log, show-session file or profile, under its timer; then -1 for each phase metric and for the hardware accuracy
    that the test did not record, ``recorded`` naming those it did. With no profile, the parse records the inference
    time as -1 unless the test recorded one."""
    done = {*recorded, MetricName.ARTIFACT_PARSE_TIME}
    accuracy = [] if MetricName.ACCURACY_HW in done else [("record_metric", MetricName.ACCURACY_HW, -1.0, "None")]
    inference_time = (
        [] if MetricName.INFERENCE_TIME in done else [("record_metric", MetricName.INFERENCE_TIME, -1.0, "Seconds")]
    )
    done.add(MetricName.INFERENCE_TIME)
    return [
        ("parse_artifacts", str(artifact_dir), "infer_result", "trn2"),
        ("record_metric", MetricName.TPB_COUNT, -1.0, "Count"),
        ("record_metric", MetricName.TPB_SG_CYCLES_SUM, -1.0, "Count"),
        *inference_time,
        ("record_metric", MetricName.MBU_ESTIMATED_PERCENT, -1.0, "Percent"),
        ("record_metric", MetricName.PROFILER_MFU, -1.0, "Percent"),
        ("record_metric", MetricName.ACTIVE_INFERENCE_TIME, -1.0, "Seconds"),
        ("record_timer", MetricName.ARTIFACT_PARSE_TIME, _SECONDS),
        *[("record_metric", name, -1.0, "Seconds") for name in _PHASE_METRICS if name not in done],
        *accuracy,
    ]


class _RecordingCollector(MetricsCollector):
    """A metrics collector that appends each call made to it to ``events``, then makes it."""

    def __init__(self, events: list[_Event]) -> None:
        super().__init__()
        self.events = events

    def set_output_dir(self, output_dir: str) -> None:
        self.events.append(("set_output_dir", output_dir))
        super().set_output_dir(output_dir)

    def start_test(self) -> None:
        self.events.append(("start_test",))
        super().start_test()

    def record_timer(self, name: str, duration_seconds: float) -> None:
        self.events.append(("record_timer", name, duration_seconds))
        super().record_timer(name, duration_seconds)

    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        self.events.append(("record_metric", name, value, unit))
        super().record_metric(name, value, unit)

    def add_dimension(self, dimensions: dict[str, str]) -> None:
        self.events.append(("add_dimension", dict(dimensions)))
        super().add_dimension(dimensions)

    def parse_artifacts(self, artifact_dir: str, inference_artifact_dir: str, target: str) -> None:
        self.events.append(("parse_artifacts", artifact_dir, inference_artifact_dir, target))
        super().parse_artifacts(artifact_dir, inference_artifact_dir, target)


@dataclass(frozen=True)
class _Trace:
    """One call to the tracer: the kernel arguments and the other arguments it was given, and what the kernel arguments
    and the environment held at the time."""

    kernel: KernelArgs
    arguments: dict[str, Any]
    enable_debugging: bool
    enable_device_dump: bool
    additional_cmd_args: list[str]
    kernel_collector: object
    breakpoint_hook: str | None


@dataclass
class _Tracer:
    """Stands in for the tracer: each call is noted in ``events`` and ``calls``, then returns ``outcome``, or raises it
    when it is an exception."""

    events: list[_Event]
    calls: list[_Trace] = field(default_factory=list)
    outcome: CachedCompiledKernel | Exception | None = None

    def trace_kernel(self, *, kernel_under_test: KernelArgs, **arguments: Any) -> CachedCompiledKernel | None:
        compiler_input = kernel_under_test.compiler_input
        self.calls.append(
            _Trace(
                kernel=kernel_under_test,
                arguments=arguments,
                enable_debugging=compiler_input.enable_debugging,
                enable_device_dump=compiler_input.enable_device_dump,
                additional_cmd_args=list(compiler_input.additional_cmd_args),
                kernel_collector=kernel_under_test.collector,
                breakpoint_hook=os.environ.get("PYTHONBREAKPOINT"),
            )
        )
        self.events.append(("trace_kernel",))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@dataclass
class _Simulator:
    """Stands in for the simulator: each run is noted in ``events`` and ``runs``, with the collector its kernel
    arguments held, and returns ``outputs``."""

    events: list[_Event]
    runs: list[tuple[KernelArgs, object]] = field(default_factory=list)
    outputs: dict[str, np.ndarray] = field(default_factory=dict)

    def run_simulator_inference(self, kernel_under_test: KernelArgs) -> SimulatorOutputs:
        self.runs.append((kernel_under_test, kernel_under_test.collector))
        self.events.append(("run_simulator_inference",))
        return SimulatorOutputs([self.outputs])


@dataclass
class _Harness:
    """What a test runs on: the events that the collector, the junit properties, the tracer and the simulator note, in
    order, and the host manager, which no test here uses."""

    base_dir: Path
    events: list[_Event]
    collector: _RecordingCollector
    tracer: _Tracer
    simulator: _Simulator
    host_manager: MagicMock

    def orchestrator(
        self, trace_mode: TraceMode, *, perf_analysis_enabled: bool = False, **options: Any
    ) -> Orchestrator:
        """An orchestrator made as the ``test_manager`` fixture makes it, for a session with ``options``, writing under
        ``base_dir``."""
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


@pytest.fixture(autouse=True)
def _isolated_session(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """No cached manifest, no option set by the environment (``NKILIB_ENABLE_SEPARATION_ANALYSIS`` would turn on a
    separation pass in every ``CompilerArgs``), and the root logger captured from INFO."""
    isolate_session(monkeypatch)
    monkeypatch.delenv("NKILIB_ENABLE_SEPARATION_ANALYSIS", raising=False)
    caplog.set_level(logging.INFO)
    yield
    clear_manifest_cache()


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Harness:
    events: list[_Event] = []
    tracer = _Tracer(events)
    simulator = _Simulator(events)
    monkeypatch.setattr(importlib.import_module(_TRACER_MODULE), "trace_kernel", tracer.trace_kernel)
    monkeypatch.setattr(
        importlib.import_module(_SIMULATOR_MODULE), "run_simulator_inference", simulator.run_simulator_inference
    )
    return _Harness(
        base_dir=tmp_path,
        events=events,
        collector=_RecordingCollector(events),
        tracer=tracer,
        simulator=simulator,
        host_manager=MagicMock(name="host_manager"),
    )


def _root_messages(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    """The level and message of each record of the root logger, in order."""
    return [(record.levelname, record.getMessage()) for record in caplog.records if record.name == "root"]


def _files_under(directory: Path) -> list[str]:
    """The files under ``directory``, relative to it, in name order."""
    return sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file())


def _running(phase: str, artifact_dir: Path) -> tuple[str, str]:
    """The message that starts a phase, naming the artifact directory."""
    return ("INFO", f"{phase} for self.fs_config.artifacts_output_directory_path={str(artifact_dir)!r}")


# --- The single-core kernel ---

# The input of every single-core test, which nothing may change.
_X = np.arange(6, dtype=np.float32).reshape(2, 3)
_X.setflags(write=False)

# The compile configuration of the single-core kernel: a float32 input x and a float32 output out, on the two cores of
# a TRN2 logical core.
_INCREMENT_COVERAGE_ITEM = JunitProperty(
    "coverage_item", '{"input_dtypes":{"x":"float32"},"kernel":"increment","lnc":2,"output_dtypes":{"out":"float32"}}'
)


def _compiled() -> CachedCompiledKernel:
    """What the tracer returns when it compiles a kernel."""
    return CachedCompiledKernel(neff_path="file.neff", mlir_time=1.25, neuronx_cc_time=3.5)


def increment(x):
    """The kernel of the single-core tests. Nothing runs it: the tracer and the simulator stand in."""
    return x + 1


def increment_reference(x):
    return {"out": x + 1}


def increment_inputs(test_config):
    return {"x": _X}


def increment_outputs(kernel_input):
    return {"out": np.zeros((2, 3), np.float32)}


def _increment_framework(orchestrator: Orchestrator) -> UnitTestFramework:
    return UnitTestFramework(orchestrator, increment, increment_inputs, increment_reference, increment_outputs)


def _trn2() -> CompilerArgs:
    return CompilerArgs(platform_target=Platforms.TRN2)


# --- The collective kernel ---


def gather(x):
    """The kernel of the collective tests, which nothing runs."""
    return x


def failing_reference(x):
    """The reference of the collective kernel, which fails. A compile-only test does not run it."""
    raise ValueError("the reference failed")


def gather_inputs(*, rank_id: int) -> dict[str, Any]:
    return {"x": np.full((2, 3), rank_id, np.float32)}


def _gather_framework(orchestrator: Orchestrator) -> CollectiveUnitTestFramework:
    return CollectiveUnitTestFramework(orchestrator, gather, failing_reference, gather_inputs, collective_ranks=2)


def _trn2_lnc1() -> CompilerArgs:
    return CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=1)


# --- Compile-only and trace-only ---


def test_compile_only_success(harness, caplog, monkeypatch):
    monkeypatch.setenv("PYTHONBREAKPOINT", "sentinel.hook")
    orchestrator = harness.orchestrator(TraceMode.CompileOnly)
    harness.tracer.outcome = _compiled()
    artifact_dir = harness.artifact_dir
    artifact_dir.mkdir()
    (artifact_dir / "left_by_an_earlier_run.txt").write_text("stale")
    compiler_args = _trn2()
    environment = dict(os.environ)

    _increment_framework(orchestrator).run_test(None, compiler_args)

    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        ("record_timer", MetricName.MLIR_TO_BIR_TIME, 1.25),
        ("record_timer", MetricName.BIR_TO_NEFF_TIME, 3.5),
        ("add_dimension", {"KernelAPI": "increment", "LNCCores": "2", "Status": "SUCCESS", "IsSuccessful": "true"}),
        *_parse_and_fill(artifact_dir, MetricName.MLIR_TO_BIR_TIME, MetricName.BIR_TO_NEFF_TIME),
    ]
    assert _root_messages(caplog) == [_running("Running compilation", artifact_dir)]
    (trace,) = harness.tracer.calls
    assert trace.arguments == {
        "mode": TraceMode.CompileOnly,
        "output_directory": str(artifact_dir),
        "output_names": ["out"],
        "frontendMode": NKICompilationMode.tracer,
        "compile_mode": None,
        "neuronx_cc_cache_path": None,
        "collector": harness.collector,
    }
    assert trace.arguments["collector"] is harness.collector
    assert trace.kernel.kernel_func is increment
    assert trace.kernel.compiler_input is compiler_args
    assert isinstance(trace.kernel.kernel_input, dict)
    assert list(trace.kernel.kernel_input) == ["x"]
    assert trace.kernel.kernel_input["x"] is _X
    assert trace.kernel.inference_args == InferenceArgs()
    assert (trace.enable_debugging, trace.enable_device_dump, trace.additional_cmd_args) == (False, False, [])
    assert trace.kernel_collector is harness.collector
    assert trace.breakpoint_hook == "sentinel.hook"
    assert dict(os.environ) == environment
    # The file an earlier run left is removed before the test starts.
    assert _files_under(artifact_dir) == []
    assert harness.simulator.runs == []
    assert harness.host_manager.mock_calls == []


def test_trace_only_success_records_no_bir_or_neff_compile_times(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.TraceOnly)
    harness.tracer.outcome = None
    environment = dict(os.environ)

    UnitTestFramework(orchestrator, increment, increment_inputs, trace_only=True).run_test(None, _trn2())

    artifact_dir = harness.artifact_dir
    # A trace-only framework names only the outputs aliased to inputs, and this kernel has none.
    coverage_item = JunitProperty(
        "coverage_item", '{"input_dtypes":{"x":"float32"},"kernel":"increment","lnc":2,"output_dtypes":{}}'
    )
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", coverage_item),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        ("add_dimension", {"KernelAPI": "increment", "LNCCores": "2", "Status": "SUCCESS", "IsSuccessful": "true"}),
        *_parse_and_fill(artifact_dir),
    ]
    assert _root_messages(caplog) == [_running("Running compilation", artifact_dir)]
    (trace,) = harness.tracer.calls
    assert trace.arguments == {
        "mode": TraceMode.TraceOnly,
        "output_directory": str(artifact_dir),
        "output_names": [],
        "frontendMode": NKICompilationMode.tracer,
        "compile_mode": None,
        "neuronx_cc_cache_path": None,
        "collector": harness.collector,
    }
    assert dict(os.environ) == environment
    assert _files_under(artifact_dir) == []
    assert harness.simulator.runs == []
    assert harness.host_manager.mock_calls == []


# --- What the kernel backend adds to the kernel arguments ---


def test_session_options_add_compiler_flags_debugging_and_the_collector(harness, caplog):
    orchestrator = harness.orchestrator(
        TraceMode.CompileOnly, perf_analysis_enabled=True, debug_kernels=True, neuronx_cc_jobs="4"
    )
    harness.tracer.outcome = _compiled()
    compiler_args = _trn2()
    environment = dict(os.environ)

    _increment_framework(orchestrator).run_test(None, compiler_args)

    artifact_dir = harness.artifact_dir
    (trace,) = harness.tracer.calls
    assert trace.enable_debugging is True
    assert trace.additional_cmd_args == [_PERF_SIM_FLAG, "--jobs=4"]
    # The flags are added to the compiler arguments the test passed.
    assert compiler_args.additional_cmd_args == [_PERF_SIM_FLAG, "--jobs=4"]
    assert trace.kernel_collector is harness.collector
    assert _root_messages(caplog) == [
        ("INFO", "neuronx-cc jobs capped to 4"),
        _running("Running compilation", artifact_dir),
    ]
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        ("record_timer", MetricName.MLIR_TO_BIR_TIME, 1.25),
        ("record_timer", MetricName.BIR_TO_NEFF_TIME, 3.5),
        ("add_dimension", {"KernelAPI": "increment", "LNCCores": "2", "Status": "SUCCESS", "IsSuccessful": "true"}),
        *_parse_and_fill(artifact_dir, MetricName.MLIR_TO_BIR_TIME, MetricName.BIR_TO_NEFF_TIME),
    ]
    assert dict(os.environ) == environment
    assert harness.host_manager.mock_calls == []


def test_flags_the_test_passes_are_kept_once_and_debugging_follows_the_session(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileOnly, perf_analysis_enabled=True, neuronx_cc_jobs="4")
    harness.tracer.outcome = _compiled()
    compiler_args = CompilerArgs(
        platform_target=Platforms.TRN2, enable_debugging=True, additional_cmd_args=["--jobs=2", _PERF_SIM_FLAG]
    )
    environment = dict(os.environ)

    _increment_framework(orchestrator).run_test(None, compiler_args)

    artifact_dir = harness.artifact_dir
    (trace,) = harness.tracer.calls
    assert trace.enable_debugging is False
    assert trace.additional_cmd_args == ["--jobs=2", _PERF_SIM_FLAG]
    assert compiler_args.additional_cmd_args == ["--jobs=2", _PERF_SIM_FLAG]
    assert trace.kernel_collector is harness.collector
    assert _root_messages(caplog) == [_running("Running compilation", artifact_dir)]
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        ("record_timer", MetricName.MLIR_TO_BIR_TIME, 1.25),
        ("record_timer", MetricName.BIR_TO_NEFF_TIME, 3.5),
        ("add_dimension", {"KernelAPI": "increment", "LNCCores": "2", "Status": "SUCCESS", "IsSuccessful": "true"}),
        *_parse_and_fill(artifact_dir, MetricName.MLIR_TO_BIR_TIME, MetricName.BIR_TO_NEFF_TIME),
    ]
    assert dict(os.environ) == environment
    assert harness.host_manager.mock_calls == []


# --- Simulator ---

# The metrics a simulated test records from dumping its inputs through validating its outputs.
_SIMULATED_AND_VALIDATED = (
    MetricName.INPUT_DUMP_TIME,
    MetricName.SIMULATION_TIME,
    MetricName.GOLDEN_COMPUTATION_TIME,
    MetricName.GOLDEN_ACQUISITION_TIME,
    MetricName.VALIDATION_OUTPUT_LOAD_TIME,
    MetricName.ACCURACY_HW,
    MetricName.VALIDATION_COMPARE_TIME,
    MetricName.VALIDATION_TIME,
)


def test_simulator_success(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.Simulator)
    harness.simulator.outputs = {"out": _X + 1}
    environment = dict(os.environ)

    _increment_framework(orchestrator).run_test(None, _trn2())

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        ("record_timer", MetricName.INPUT_DUMP_TIME, _SECONDS),
        ("run_simulator_inference",),
        ("record_timer", MetricName.SIMULATION_TIME, _SECONDS),
        ("record_timer", MetricName.GOLDEN_COMPUTATION_TIME, _SECONDS),
        ("record_timer", MetricName.GOLDEN_ACQUISITION_TIME, _SECONDS),
        ("record_timer", MetricName.VALIDATION_OUTPUT_LOAD_TIME, _SECONDS),
        ("record_metric", MetricName.ACCURACY_HW, 0.0, "None"),
        ("record_timer", MetricName.VALIDATION_COMPARE_TIME, _SECONDS),
        ("record_timer", MetricName.VALIDATION_TIME, _SECONDS),
        ("add_dimension", {"KernelAPI": "increment", "LNCCores": "2", "Status": "SUCCESS", "IsSuccessful": "true"}),
        *_parse_and_fill(artifact_dir, *_SIMULATED_AND_VALIDATED),
    ]
    assert _root_messages(caplog) == [
        ("INFO", "Skipping compilation in simulator mode"),
        _running("Dumping kernel arguments", artifact_dir),
        _running("Running inference", artifact_dir),
        _running("Running validation", artifact_dir),
        ("WARNING", "Skipping determinism check; simulation does not produce multiple outputs."),
    ]
    assert harness.tracer.calls == []
    ((kernel, kernel_collector),) = harness.simulator.runs
    assert kernel.kernel_func is increment
    assert isinstance(kernel.kernel_input, dict)
    assert list(kernel.kernel_input) == ["x"]
    assert kernel.kernel_input["x"] is _X
    assert kernel_collector is harness.collector
    assert _files_under(artifact_dir) == ["infer_result/log-validate.txt", "infer_result/out.bin", "inp-x-000.bin"]
    assert (artifact_dir / "inp-x-000.bin").read_bytes() == _X.tobytes()
    assert (artifact_dir / "infer_result" / "out.bin").read_bytes() == (_X + 1).tobytes()
    assert dict(os.environ) == environment
    assert harness.host_manager.mock_calls == []


def test_simulator_validation_failure(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.Simulator)
    # Each output is one less than its golden, whose largest value is 6.
    harness.simulator.outputs = {"out": _X}
    environment = dict(os.environ)

    with pytest.raises(ValidationException) as raised:
        _increment_framework(orchestrator).run_test(None, _trn2())

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        ("record_timer", MetricName.INPUT_DUMP_TIME, _SECONDS),
        ("run_simulator_inference",),
        ("record_timer", MetricName.SIMULATION_TIME, _SECONDS),
        ("record_timer", MetricName.GOLDEN_COMPUTATION_TIME, _SECONDS),
        ("record_timer", MetricName.GOLDEN_ACQUISITION_TIME, _SECONDS),
        ("record_timer", MetricName.VALIDATION_OUTPUT_LOAD_TIME, _SECONDS),
        # The largest difference less the absolute tolerance, relative to the largest golden value.
        ("record_metric", MetricName.ACCURACY_HW, (1.0 - 1e-08) / 6.0, "None"),
        ("record_timer", MetricName.VALIDATION_COMPARE_TIME, _SECONDS),
        ("record_timer", MetricName.VALIDATION_TIME, _SECONDS),
        (
            "add_dimension",
            {"KernelAPI": "increment", "LNCCores": "2", "Status": "VALIDATION_FAILURE", "IsSuccessful": "false"},
        ),
        *_parse_and_fill(artifact_dir, *_SIMULATED_AND_VALIDATED),
    ]
    assert _root_messages(caplog) == [
        ("INFO", "Skipping compilation in simulator mode"),
        _running("Dumping kernel arguments", artifact_dir),
        _running("Running inference", artifact_dir),
        _running("Running validation", artifact_dir),
        ("WARNING", "Skipping determinism check; simulation does not produce multiple outputs."),
    ]
    assert str(raised.value) == "Validation failed for ['out']"
    assert isinstance(raised.value.__cause__, AssertionError)
    assert _files_under(artifact_dir) == [
        "infer_result/golden-out.bin",
        "infer_result/log-validate.txt",
        "infer_result/out.bin",
        "inp-x-000.bin",
    ]
    assert (artifact_dir / "infer_result" / "out.bin").read_bytes() == _X.tobytes()
    assert dict(os.environ) == environment
    assert harness.host_manager.mock_calls == []


# --- Compilation failures ---


def test_compile_failure(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileOnly)
    failure = RuntimeError("the tracer failed")
    harness.tracer.outcome = failure
    environment = dict(os.environ)

    with pytest.raises(CompilationException) as raised:
        _increment_framework(orchestrator).run_test(None, _trn2())

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        (
            "add_dimension",
            {"KernelAPI": "increment", "LNCCores": "2", "Status": "COMPILATION_FAILURE", "IsSuccessful": "false"},
        ),
        *_parse_and_fill(artifact_dir),
    ]
    message = str(raised.value)
    assert message == compilation_failure_message(failure)
    assert (
        message.partition("\nFull traceback:\n")[0]
        == "Compilation failed with exception: RuntimeError: the tracer failed\n"
    )
    assert raised.value.__cause__ is failure
    assert _root_messages(caplog) == [_running("Running compilation", artifact_dir), ("ERROR", message)]
    assert dict(os.environ) == environment
    assert _files_under(artifact_dir) == []
    assert harness.host_manager.mock_calls == []


def test_compile_failure_of_a_negative_test_is_expected_and_not_raised(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileOnly)
    failure = RuntimeError("[NCC_INKI016] Kernel validation exception: the tile does not fit")
    harness.tracer.outcome = failure
    environment = dict(os.environ)

    _increment_framework(orchestrator).run_test(None, _trn2(), is_negative_test=True)

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        (
            "add_dimension",
            {"KernelAPI": "increment", "LNCCores": "2", "Status": "EXPECTED_FAILURE", "IsSuccessful": "false"},
        ),
        *_parse_and_fill(artifact_dir),
    ]
    assert _root_messages(caplog) == [
        _running("Running compilation", artifact_dir),
        ("ERROR", compilation_failure_message(failure)),
    ]
    assert dict(os.environ) == environment
    assert _files_under(artifact_dir) == []
    assert harness.host_manager.mock_calls == []


# --- Errors outside the phases are recorded as failures of the test's execution and raised as they are ---


def test_reference_failing_while_the_outputs_are_named(harness, caplog):
    # Naming the outputs of a per-rank golden generates it, before the compile configuration is reported.
    orchestrator = harness.orchestrator(TraceMode.Simulator)
    environment = dict(os.environ)

    with pytest.raises(RuntimeError) as raised:
        _gather_framework(orchestrator).run_test(None, _trn2_lnc1(), output_keys=["out"])

    artifact_dir = harness.artifact_dir
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_timer", MetricName.GOLDEN_COMPUTATION_TIME, _SECONDS),
        (
            "add_dimension",
            {"KernelAPI": "gather", "LNCCores": "1", "Status": "TEST_EXECUTION_FAILURE", "IsSuccessful": "false"},
        ),
        *_parse_and_fill(artifact_dir, MetricName.GOLDEN_COMPUTATION_TIME),
    ]
    # The reference runs in a child process, whose traceback the error carries.
    assert type(raised.value) is RuntimeError
    lines = str(raised.value).splitlines()
    assert lines[:2] == ["SimDistRunner pass 0 probe failed:", "Traceback (most recent call last):"]
    assert lines[-1] == "ValueError: the reference failed"
    assert _root_messages(caplog) == []
    assert harness.tracer.calls == []
    assert harness.simulator.runs == []
    assert dict(os.environ) == environment
    assert _files_under(artifact_dir) == []
    assert harness.host_manager.mock_calls == []


def test_unimportable_tracer(harness, caplog, monkeypatch):
    orchestrator = harness.orchestrator(TraceMode.CompileOnly)
    monkeypatch.setitem(cast(dict[str, types.ModuleType | None], sys.modules), _TRACER_MODULE, None)
    environment = dict(os.environ)

    with pytest.raises(ModuleNotFoundError) as raised:
        _increment_framework(orchestrator).run_test(None, _trn2())

    artifact_dir = harness.artifact_dir
    # The tracer is imported before the compilation is timed or announced.
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", _INCREMENT_COVERAGE_ITEM),
        (
            "add_dimension",
            {"KernelAPI": "increment", "LNCCores": "2", "Status": "TEST_EXECUTION_FAILURE", "IsSuccessful": "false"},
        ),
        *_parse_and_fill(artifact_dir),
    ]
    assert type(raised.value) is ModuleNotFoundError
    assert str(raised.value) == f"import of {_TRACER_MODULE} halted; None in sys.modules"
    assert _root_messages(caplog) == []
    assert harness.tracer.calls == []
    assert dict(os.environ) == environment
    assert _files_under(artifact_dir) == []
    assert harness.host_manager.mock_calls == []


# --- Collective ---


def test_collective_compile_only_success(harness, caplog):
    orchestrator = harness.orchestrator(TraceMode.CompileOnly)
    harness.tracer.outcome = _compiled()
    environment = dict(os.environ)

    _gather_framework(orchestrator).run_test(None, _trn2_lnc1(), output_keys=["out"])

    artifact_dir = harness.artifact_dir
    # A compile-only collective test passes no validation arguments, so its compiler is given no outputs.
    coverage_item = JunitProperty(
        "coverage_item", '{"input_dtypes":{"x":"float32"},"kernel":"gather","lnc":1,"output_dtypes":{}}'
    )
    assert harness.events == [
        ("set_output_dir", str(artifact_dir)),
        ("start_test",),
        ("record_property", coverage_item),
        ("trace_kernel",),
        ("record_timer", MetricName.COMPILATION_TIME, _SECONDS),
        ("record_timer", MetricName.MLIR_TO_BIR_TIME, 1.25),
        ("record_timer", MetricName.BIR_TO_NEFF_TIME, 3.5),
        ("add_dimension", {"KernelAPI": "gather", "LNCCores": "1", "Status": "SUCCESS", "IsSuccessful": "true"}),
        *_parse_and_fill(artifact_dir, MetricName.MLIR_TO_BIR_TIME, MetricName.BIR_TO_NEFF_TIME),
    ]
    assert _root_messages(caplog) == [_running("Running compilation", artifact_dir)]
    (trace,) = harness.tracer.calls
    assert trace.arguments == {
        "mode": TraceMode.CompileOnly,
        "output_directory": str(artifact_dir),
        "output_names": None,
        "frontendMode": NKICompilationMode.tracer,
        "compile_mode": None,
        "neuronx_cc_cache_path": None,
        "collector": harness.collector,
    }
    assert trace.kernel.kernel_func is gather
    assert isinstance(trace.kernel.kernel_input, PerRankLazyInputGenerator)
    assert trace.kernel.inference_args == InferenceArgs(collective_ranks=2)
    assert trace.kernel.validation_args is None
    assert trace.kernel_collector is harness.collector
    assert dict(os.environ) == environment
    assert _files_under(artifact_dir) == []
    assert harness.host_manager.mock_calls == []
