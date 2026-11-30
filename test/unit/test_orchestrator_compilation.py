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
"""The compilation step of an orchestrated test: what it hands the tracer, what it records and how it fails.

The step compiles a test in every trace mode the kernel compiler runs, which is every mode but the simulator's; a
simulator test does not load the tracer. The kernel compiler traces the kernel, naming its outputs as the test's golden
lists them, with the frontend and compile mode the test pins or else the session's, after writing the inputs and goldens
a birsim run reads for a test that opts in. The step times the compilation and reports a failure as a
CompilationException; a tracer that cannot be imported fails the test with its ImportError, before anything is written
or timed.

Each test executes a kernel test on a real orchestrator, with only the tracer standing in. A test of what the compile
is handed replaces the kernel backend's stages after the compile with stand-ins, the first of which, ``compiled``,
records what the compile returned.
"""

import importlib
import logging
import sys
import types
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from _pytest.config import Config

from test.unit.fetched_weights_fakes import datapoints
from test.unit.kernel_backend_fakes import make_kernel_options
from test.unit.test_compilation import _files_under, _RecordingCollector
from test.utils.bir_neff_cache import CompiledKernel
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    KernelArgs,
    LazyGoldenGenerator,
    NKICompilationMode,
    PerRankLazyGoldenGenerator,
    Platforms,
    TraceMode,
    ValidationArgs,
)
from test.utils.compilation import ModeSupport
from test.utils.exceptions import CompilationException
from test.utils.host_management import HostManager
from test.utils.kernel_backend import KernelBackend, kernel_backend_factory
from test.utils.metrics_collector import IMetricsCollector, MetricName, MetricsCollector
from test.utils.test_orchestrator import Orchestrator

# The kernel compiler the kernel backend compiles with, which imports the tracer, relative to its own package, when it
# is made.
_KERNEL_COMPILER = sys.modules[KernelBackend.__module__].NkiKernelCompiler
_TRACER_MODULE = f"{_KERNEL_COMPILER.__module__.rpartition('.')[0]}.kernel_tracer"


class _Frontend(Enum):
    """Stand-ins for NKICompilationMode members: with a single member, it cannot tell where a frontend came from."""

    PER_TEST = "per-test"
    SESSION = "session"


_PER_TEST_FRONTEND = cast(NKICompilationMode, _Frontend.PER_TEST)
_SESSION_FRONTEND = cast(NKICompilationMode, _Frontend.SESSION)


@dataclass
class _Compilation:
    """The calls a compilation makes to the tracer: the keyword arguments of each, and the files the output directory
    held at the time.

    The tracer compiles nothing and returns None.
    """

    traces: list[dict[str, Any]] = field(default_factory=list)
    files_at_trace: list[list[str]] = field(default_factory=list)

    def trace_kernel(self, **kwargs: Any) -> None:
        self.traces.append(kwargs)
        self.files_at_trace.append(_files_under(kwargs["output_directory"]))


@pytest.fixture
def compilation(monkeypatch: pytest.MonkeyPatch) -> _Compilation:
    """The calls each compilation of the test makes to the tracer, which is a recording stand-in."""
    recorded = _Compilation()
    monkeypatch.setattr(importlib.import_module(_TRACER_MODULE), "trace_kernel", recorded.trace_kernel)
    return recorded


def _kernel_func(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which no test here compiles."""


def _kernel(
    kernel_input: dict[str, Any] | None = None, validation_args: ValidationArgs | None = None, **compiler_args: Any
) -> KernelArgs:
    """A TRN2 kernel with the given inputs and validation, whose compiler arguments are ``compiler_args``."""
    return KernelArgs(
        kernel_func=_kernel_func,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, **compiler_args),
        kernel_input=kernel_input,
        validation_args=validation_args,
    )


def _input() -> dict[str, Any]:
    """The input of a kernel, which a birsim dump writes for each of the two cores a TRN2 kernel runs on by default."""
    return {"x": np.zeros((2, 3), np.float32)}


# The files a birsim dump writes for ``_input()``, relative to the test's artifact directory.
_BIRSIM_INPUT_FILES = ["artifacts/nc00/sg00/value_x.npy", "artifacts/nc01/sg00/value_x.npy"]


class _AcceptAll(CustomValidator):
    def validate(self, inference_output: np.ndarray) -> bool:
        return True


def _orchestrator(
    tmp_path: Path,
    *,
    trace_mode: TraceMode = TraceMode.CompileOnly,
    nki_compilation_mode: NKICompilationMode = NKICompilationMode.tracer,
    compile_mode: str | None = None,
    neuronx_cc_cache_path: str | None = None,
    collector: IMetricsCollector | None = None,
) -> Orchestrator[KernelArgs]:
    """An orchestrator of kernel tests with the given session options, writing under tmp_path."""
    options = make_kernel_options(
        nki_compilation_mode=nki_compilation_mode,
        compile_mode=compile_mode,
        neuronx_cc_cache_path=neuronx_cc_cache_path,
    )
    flags = {"neuron_tools_bin_path": ""}
    with (
        patch(
            "test.utils.test_orchestrator.feature_flag_helper.get_feature_flag",
            side_effect=lambda _config, key, default_value=None: flags.get(key, default_value),
        ),
        patch(
            "test.utils.test_orchestrator.feature_flag_helper.resolve_base_output_directory",
            return_value=str(tmp_path),
        ),
    ):
        return Orchestrator(
            config=cast(Config, MagicMock()),
            trace_mode=trace_mode,
            host_manager=cast(HostManager, None),
            collector=collector if collector is not None else _RecordingCollector(),
            backend_factory=kernel_backend_factory(options),
        )


def _execute_through_the_compile(
    orchestrator: Orchestrator[KernelArgs], kernel: KernelArgs
) -> list[CompiledKernel | None]:
    """Execute a test of ``kernel`` on ``orchestrator`` with the kernel backend's stages after the compile replaced:
    ``compiled`` by a recorder and the others by stand-ins that do nothing, so that nothing runs after the compile;
    return what ``compiled`` was given, once per call."""
    given: list[CompiledKernel | None] = []
    with patch.multiple(
        KernelBackend,
        compiled=MagicMock(side_effect=given.append),
        dump_inputs=MagicMock(return_value={}),
        infer=MagicMock(return_value=None),
        collect=MagicMock(),
        separate=MagicMock(),
        debug=MagicMock(),
        validate=MagicMock(),
    ):
        orchestrator.execute(kernel)
    return given


def _replace_tracer_module(monkeypatch: pytest.MonkeyPatch, replacement: types.ModuleType | None) -> None:
    """Make the tracer module the kernel compiler imports ``replacement``; None makes importing it fail."""
    monkeypatch.setitem(cast(dict[str, types.ModuleType | None], sys.modules), _TRACER_MODULE, replacement)


def _unusable_tracer_module() -> types.ModuleType:
    """A tracer module that fails the test when a name is imported from it. Special attributes behave as on any
    module."""
    module = types.ModuleType(_TRACER_MODULE)

    def reject(name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(f"{name!r} was imported from the tracer module")

    vars(module)["__getattr__"] = reject
    return module


class TestSimulatorMode:
    def test_runs_without_compiling_or_recording_a_compilation(self, tmp_path, compilation, caplog):
        caplog.set_level(logging.INFO)
        collector = _RecordingCollector()
        orchestrator = _orchestrator(tmp_path, trace_mode=TraceMode.Simulator, collector=collector)
        # A birsim dump is requested as well; it would write the input.
        given = _execute_through_the_compile(orchestrator, _kernel(_input(), enable_birsim=True))

        assert given == [None]
        assert compilation.traces == []
        assert _files_under(tmp_path) == []
        assert collector.values(MetricName.COMPILATION_TIME) == []
        assert ("root", logging.INFO, "Skipping compilation in simulator mode") in caplog.record_tuples

    def test_does_not_import_the_tracer(self, tmp_path, compilation, monkeypatch):
        _replace_tracer_module(monkeypatch, _unusable_tracer_module())
        orchestrator = _orchestrator(tmp_path, trace_mode=TraceMode.Simulator)

        given = _execute_through_the_compile(orchestrator, _kernel())

        assert given == [None]
        assert compilation.traces == []


class TestKernelCompilerModes:
    @pytest.mark.parametrize(
        ("trace_mode", "support", "traces"),
        [
            pytest.param(TraceMode.CompileOnly, ModeSupport.SKIP, 0, id="a mode it skips is not compiled"),
            pytest.param(TraceMode.Simulator, ModeSupport.RUN, 1, id="a mode it runs is compiled"),
        ],
    )
    def test_the_step_compiles_as_the_kernel_compiler_supports_the_mode(
        self, tmp_path, compilation, monkeypatch, trace_mode, support, traces
    ):
        asked: list[TraceMode] = []

        def supports(mode: TraceMode) -> ModeSupport:
            asked.append(mode)
            return support

        monkeypatch.setattr(_KERNEL_COMPILER, "supports", staticmethod(supports))
        orchestrator = _orchestrator(tmp_path, trace_mode=trace_mode)

        _execute_through_the_compile(orchestrator, _kernel())

        assert asked == [trace_mode]
        assert len(compilation.traces) == traces


class TestTraceKernelCall:
    @pytest.mark.parametrize(
        ("per_test", "session", "expected"),
        [
            pytest.param(_PER_TEST_FRONTEND, _SESSION_FRONTEND, _PER_TEST_FRONTEND, id="pinned by the test"),
            pytest.param(None, _SESSION_FRONTEND, _SESSION_FRONTEND, id="session value"),
        ],
    )
    def test_frontend_pinned_by_the_test_wins_else_the_session_value(
        self, tmp_path, compilation, per_test, session, expected
    ):
        orchestrator = _orchestrator(tmp_path, nki_compilation_mode=session)

        _execute_through_the_compile(orchestrator, _kernel(nki_compilation_mode=per_test))

        (call,) = compilation.traces
        assert call["frontendMode"] is expected

    @pytest.mark.parametrize(
        ("per_test", "session", "expected"),
        [
            pytest.param("enable-alloc=linear", "enable-alloc=legacy", "enable-alloc=linear", id="pinned by the test"),
            pytest.param(None, "enable-alloc=legacy", "enable-alloc=legacy", id="session value"),
        ],
    )
    def test_compile_mode_pinned_by_the_test_wins_else_the_session_value(
        self, tmp_path, compilation, per_test, session, expected
    ):
        orchestrator = _orchestrator(tmp_path, compile_mode=session)

        _execute_through_the_compile(orchestrator, _kernel(compile_mode=per_test))

        (call,) = compilation.traces
        assert call["compile_mode"] == expected


class TestBirsimDump:
    @pytest.mark.parametrize(
        "compiler_args",
        [
            pytest.param({"enable_birsim": True}, id="framework flag"),
            pytest.param({"additional_cmd_args": ["--enable-birsim"]}, id="bare compiler flag"),
            pytest.param({"additional_cmd_args": ["--enable-birsim=1"]}, id="compiler flag =1"),
            pytest.param({"additional_cmd_args": ["--enable-birsim=TRUE"]}, id="compiler flag =TRUE"),
            pytest.param({"additional_cmd_args": ["--enable-birsim-at-end=true"]}, id="timing variant"),
            pytest.param({"additional_cmd_args": ["--enable-checker-after=x"]}, id="checker flag"),
        ],
    )
    def test_runs_before_the_trace_when_the_test_opts_in(self, tmp_path, compilation, compiler_args):
        orchestrator = _orchestrator(tmp_path)

        _execute_through_the_compile(orchestrator, _kernel(_input(), **compiler_args))

        assert compilation.files_at_trace == [_BIRSIM_INPUT_FILES]

    @pytest.mark.parametrize(
        "compiler_args",
        [
            pytest.param({"additional_cmd_args": ["--enable-birsim=false"]}, id="compiler flag =false"),
            pytest.param({"additional_cmd_args": ["--enable-birsim=0"]}, id="compiler flag =0"),
            pytest.param({}, id="no flag"),
        ],
    )
    def test_is_skipped_without_an_opt_in(self, tmp_path, compilation, compiler_args):
        orchestrator = _orchestrator(tmp_path)

        _execute_through_the_compile(orchestrator, _kernel(_input(), **compiler_args))

        assert compilation.files_at_trace == [[]]
        assert _files_under(tmp_path) == []


class TestFailure:
    def test_failing_birsim_dump_is_wrapped_and_skips_the_trace(self, tmp_path, compilation):
        # Birsim reads the values of a golden, which a custom validator does not hold.
        validated = CustomValidatorWithOutputTensorData(validator=_AcceptAll, output_ndarray=np.zeros(2, np.float32))
        kernel = _kernel(validation_args=ValidationArgs(golden_output={"out": validated}), enable_birsim=True)
        collector = _RecordingCollector()
        orchestrator = _orchestrator(tmp_path, collector=collector)

        with pytest.raises(CompilationException) as raised:
            orchestrator.execute(kernel)

        assert str(raised.value).startswith(
            "Compilation failed with exception: AssertionError: Birsim does not support custom validator as golden "
            "output! "
        )
        assert isinstance(raised.value.__cause__, AssertionError)
        assert compilation.traces == []
        assert len(collector.values(MetricName.COMPILATION_TIME)) == 1

    def test_unimportable_tracer_raises_the_import_error_unwrapped(self, tmp_path, compilation, monkeypatch):
        _replace_tracer_module(monkeypatch, None)
        collector = _RecordingCollector()
        orchestrator = _orchestrator(tmp_path, collector=collector)

        # A birsim dump is requested as well; it would write the input if it ran before the import.
        with pytest.raises(ImportError):
            orchestrator.execute(_kernel(_input(), enable_birsim=True))

        assert compilation.traces == []
        assert _files_under(tmp_path) == []
        assert collector.values(MetricName.COMPILATION_TIME) == []


class TestExecuteCompilesThroughTheKernelCompiler:
    """A compile-only ``execute`` of a test that asks for birsim, with only the tracer standing in."""

    def test_writes_the_birsim_files_then_traces_with_the_session_options(self, tmp_path, compilation):
        collector = MetricsCollector()
        orchestrator = _orchestrator(
            tmp_path,
            nki_compilation_mode=_SESSION_FRONTEND,
            compile_mode="enable-alloc=legacy",
            neuronx_cc_cache_path="s3://bucket/neff-cache",
            collector=collector,
        )
        golden = LazyGoldenGenerator(
            output_ndarray={"out": np.zeros((2, 3), np.float16)},
            lazy_golden_generator=lambda: {"out": np.ones((2, 3), np.float32)},
        )
        kernel = _kernel(_input(), ValidationArgs(golden_output=golden), enable_birsim=True)

        orchestrator.execute(kernel)

        (call,) = compilation.traces
        assert call["kernel_under_test"] is kernel
        assert call["mode"] is TraceMode.CompileOnly
        assert call["output_directory"] == orchestrator.get_test_artifact_output_path()
        assert call["output_names"] == ["out"]
        assert call["frontendMode"] is _SESSION_FRONTEND
        assert call["compile_mode"] == "enable-alloc=legacy"
        assert call["neuronx_cc_cache_path"] == "s3://bucket/neff-cache"
        assert call["collector"] is collector
        assert compilation.files_at_trace == [
            [f"artifacts/{core}/sg00/{name}" for core in ("nc00", "nc01") for name in ("value_out.npy", "value_x.npy")]
        ]
        assert len(datapoints(collector, MetricName.COMPILATION_TIME)) == 1
        assert collector.dimensions["Status"] == "SUCCESS"

    def test_a_per_rank_golden_names_the_outputs_once_before_the_compiler_is_made(
        self, tmp_path, compilation, monkeypatch
    ):
        """Naming the outputs of a per-rank golden generates the golden of rank 0. That happens once, before the compiler,
        which loads the tracer, is made, and so outside the compile; the tracer is given the names it gave."""
        events: list[str] = []
        make = _KERNEL_COMPILER.__init__

        def noting_make(compiler: Any, *args: Any, **kwargs: Any) -> None:
            events.append("compiler made")
            make(compiler, *args, **kwargs)

        monkeypatch.setattr(_KERNEL_COMPILER, "__init__", noting_make)

        def golden(*, rank_id: int) -> dict[str, Any]:
            events.append(f"golden of rank {rank_id}")
            return {"y": np.zeros(2, np.float32), "stats": np.zeros(1, np.float32)}

        per_rank_golden = PerRankLazyGoldenGenerator(golden, output_keys=["y", "stats"])
        orchestrator = _orchestrator(tmp_path)

        orchestrator.execute(_kernel(validation_args=ValidationArgs(golden_output=per_rank_golden)))

        assert events == ["golden of rank 0", "compiler made"]
        (call,) = compilation.traces
        assert call["output_names"] == ["y", "stats"]
