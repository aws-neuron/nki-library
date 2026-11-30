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
"""The compile interface: a compiler turns one kind of request into an artifact, and every compilation runs under the
same timer and failure report.

``timed_compile`` records the compilation time and reports a failure as a CompilationException, whichever compiler ran.
``NkiKernelCompiler`` compiles the kernel under test with the tracer, which it imports when it is made, in every trace
mode but the simulator's, and names the kernel's outputs as the test's golden lists them. Before it traces a test that
asks for birsim, it writes the inputs and goldens birsim reads. What the tracer is handed and when a kernel test
compiles are pinned through the orchestrator, in ``test_orchestrator_compilation``.
"""

import importlib
import logging
import os
import pickle
import subprocess
import sys
import textwrap
import types
from dataclasses import FrozenInstanceError, dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from test.unit.fake_clock import FakeClock
from test.utils import metrics_collector as metrics_collector_module
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    NKICompilationMode,
    PerRankLazyGoldenGenerator,
    PerRankLazyInputGenerator,
    Platforms,
    TraceMode,
    ValidationArgs,
)
from test.utils.compilation import (
    CompileContext,
    Compiler,
    CompileSettings,
    ModeSupport,
    NkiKernelCompiler,
    compilation_failure_message,
    timed_compile,
)
from test.utils.exceptions import CompilationException
from test.utils.metrics_collector import IMetricsCollector, MetricName, NoopMetricsCollector

_REPO_ROOT = Path(__file__).resolve().parents[2]

# The kernel compiler imports the tracer, relative to its own package, when it is made.
_TRACER_MODULE = f"{NkiKernelCompiler.__module__.rpartition('.')[0]}.kernel_tracer"

# The session options every kernel compiler here is made with: the tracer frontend, the tracer's default flow and no NEFF
# cache.
_SETTINGS = CompileSettings(NKICompilationMode.tracer, None, None)


class _RecordingCollector(NoopMetricsCollector):
    """Keeps every timer and metric recorded, in order, and reports a metric as recorded once it has a value."""

    def __init__(self) -> None:
        self.recorded: list[tuple[str, float]] = []

    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        self.recorded.append((name, value))

    def record_timer(self, name: str, duration_seconds: float) -> None:
        self.recorded.append((name, duration_seconds))

    def has_metric(self, name: str) -> bool:
        return bool(self.values(name))

    def values(self, name: str) -> list[float]:
        """Every value recorded for ``name``, in the order recorded."""
        return [value for recorded, value in self.recorded if recorded == name]

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.recorded]


def _files_under(directory: str | Path) -> list[str]:
    """The path of each file under ``directory``, relative to it, in sorted order; none when it does not exist."""
    root = Path(directory)
    if not root.is_dir():
        return []
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


@dataclass
class _Tracer:
    """Stands in for the tracer's ``trace_kernel``, recording the keyword arguments of each call and the files that the
    output directory then held.

    It compiles nothing and returns None, or raises ``failure`` when that is set.
    """

    traces: list[dict[str, Any]] = field(default_factory=list)
    files_at_trace: list[list[str]] = field(default_factory=list)
    failure: Exception | None = None

    def trace_kernel(self, **kwargs: Any) -> None:
        self.traces.append(kwargs)
        self.files_at_trace.append(_files_under(kwargs["output_directory"]))
        if self.failure is not None:
            raise self.failure


@pytest.fixture
def tracer(monkeypatch: pytest.MonkeyPatch) -> _Tracer:
    """The tracer that every kernel compiler made during the test traces with."""
    stand_in = _Tracer()
    monkeypatch.setattr(importlib.import_module(_TRACER_MODULE), "trace_kernel", stand_in.trace_kernel)
    return stand_in


@dataclass
class _LengthCompiler:
    """A ``Compiler[str, int]`` whose artifact is the length of its request.

    It advances ``clock`` by ``seconds`` first, when given one, and then raises ``failure`` when that is set.
    """

    failure: Exception | None = None
    clock: FakeClock | None = None
    seconds: float = 0.0
    calls: list[tuple[str, CompileContext]] = field(default_factory=list)

    @staticmethod
    def supports(mode: TraceMode) -> ModeSupport:
        return ModeSupport.RUN

    def compile(self, request: str, ctx: CompileContext) -> int:
        self.calls.append((request, ctx))
        if self.clock is not None:
            self.clock.advance(self.seconds)
        if self.failure is not None:
            raise self.failure
        return len(request)


def _context(
    collector: IMetricsCollector, *, trace_mode: TraceMode = TraceMode.CompileOnly, output_dir: str = "/artifacts"
) -> CompileContext:
    """A compile context over ``collector``."""
    return CompileContext(trace_mode, output_dir, collector)


def _kernel_func(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which no test here compiles."""


def _kernel(
    kernel_input: dict[str, Any] | PerRankLazyInputGenerator | None = None,
    validation_args: ValidationArgs | None = None,
    **compiler_args: Any,
) -> KernelArgs:
    """A TRN2 kernel with the given inputs and validation, whose compiler arguments are ``compiler_args``."""
    return KernelArgs(
        kernel_func=_kernel_func,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, **compiler_args),
        kernel_input=kernel_input,
        validation_args=validation_args,
    )


def _raised(failure: Exception) -> Exception:
    """``failure`` after it was raised and caught, so that it carries a traceback."""
    try:
        raise failure
    except Exception as caught:
        return caught


class TestCompilationFailureMessage:
    def test_names_the_exception_type_and_message(self):
        assert compilation_failure_message(RuntimeError("boom")) == (
            "Compilation failed with exception: RuntimeError: boom\n\nFull traceback:\n"
        )

    def test_ends_with_the_traceback_the_exception_carries(self):
        summary, marker, traceback_text = compilation_failure_message(_raised(RuntimeError("boom"))).partition(
            "\nFull traceback:\n"
        )

        assert summary == "Compilation failed with exception: RuntimeError: boom\n"
        assert marker
        assert ", in _raised\n" in traceback_text
        assert "raise failure" in traceback_text

    @pytest.mark.parametrize(
        ("stdout", "stderr", "stdout_section", "stderr_section"),
        [
            pytest.param("out", "err", "\nStdout:\nout\n", "\nStderr:\nerr\n", id="both"),
            pytest.param("out", "", "\nStdout:\nout\n", "\nStderr: (empty)\n", id="stdout only"),
            pytest.param("", "err", "\nStdout: (empty)\n", "\nStderr:\nerr\n", id="stderr only"),
            pytest.param(None, None, "\nStdout: (empty)\n", "\nStderr: (empty)\n", id="neither"),
        ],
    )
    def test_a_failed_subprocess_adds_its_return_code_and_output(self, stdout, stderr, stdout_section, stderr_section):
        failure = subprocess.CalledProcessError(3, ["neuronx-cc", "compile"], output=stdout, stderr=stderr)

        assert compilation_failure_message(failure) == (
            f"Compilation failed with exception: CalledProcessError: {failure}\n"
            f"\nReturn code: 3\n{stdout_section}{stderr_section}"
            "\nFull traceback:\n"
        )


class TestTimedCompile:
    def test_returns_what_the_compiler_compiles_from_the_request(self):
        compiler: Compiler[str, int] = _LengthCompiler()
        context = _context(_RecordingCollector())

        assert timed_compile(compiler, "four", context) == 4

    def test_hands_the_compiler_the_request_and_the_context_unchanged(self):
        compiler = _LengthCompiler()
        request = "four"
        context = _context(_RecordingCollector())

        timed_compile(compiler, request, context)

        ((received_request, received_context),) = compiler.calls
        assert received_request is request
        assert received_context is context

    def test_records_the_compilation_time_once(self):
        collector = _RecordingCollector()

        timed_compile(_LengthCompiler(), "four", _context(collector))

        assert collector.names == [MetricName.COMPILATION_TIME]

    def test_the_compilation_time_is_the_time_of_the_compilation(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(metrics_collector_module, "time", clock)
        collector = _RecordingCollector()

        timed_compile(_LengthCompiler(clock=clock, seconds=3.0), "four", _context(collector))

        assert collector.values(MetricName.COMPILATION_TIME) == [3.0]

    def test_records_the_compilation_time_once_when_the_compiler_fails(self):
        collector = _RecordingCollector()

        with pytest.raises(CompilationException):
            timed_compile(_LengthCompiler(failure=RuntimeError("boom")), "four", _context(collector))

        assert collector.names == [MetricName.COMPILATION_TIME]

    def test_reports_a_failure_as_a_compilation_exception_caused_by_it(self, caplog):
        failure = RuntimeError("boom")

        with caplog.at_level(logging.ERROR), pytest.raises(CompilationException) as raised:
            timed_compile(_LengthCompiler(failure=failure), "four", _context(_RecordingCollector()))

        message = str(raised.value)
        assert message == compilation_failure_message(failure)
        assert message.startswith("Compilation failed with exception: RuntimeError: boom\n\nFull traceback:\n")
        assert ", in compile\n" in message
        assert raised.value.__cause__ is failure
        assert message in caplog.text


class TestImmutability:
    def test_settings_cannot_be_changed(self):
        settings = CompileSettings(NKICompilationMode.tracer, None, None)

        with pytest.raises(FrozenInstanceError):
            settings.compile_mode = "enable-alloc=linear"  # ty: ignore[invalid-assignment]

    def test_context_cannot_be_changed(self):
        context = _context(_RecordingCollector())

        with pytest.raises(FrozenInstanceError):
            context.output_dir = "/elsewhere"  # ty: ignore[invalid-assignment]


class TestNkiKernelCompilerSupports:
    def test_skips_the_simulator_mode(self):
        assert NkiKernelCompiler.supports(TraceMode.Simulator) is ModeSupport.SKIP

    @pytest.mark.parametrize(
        "mode", [mode for mode in TraceMode if mode is not TraceMode.Simulator], ids=lambda mode: mode.value
    )
    def test_runs_in_every_other_trace_mode(self, mode):
        assert NkiKernelCompiler.supports(mode) is ModeSupport.RUN


class TestNkiKernelCompilerTracer:
    def test_is_imported_when_the_compiler_is_made(self, monkeypatch):
        monkeypatch.setitem(cast(dict[str, types.ModuleType | None], sys.modules), _TRACER_MODULE, None)

        with pytest.raises(ImportError):
            NkiKernelCompiler(_SETTINGS)


class TestNkiKernelCompilerResult:
    def test_returns_none_without_phase_times_when_the_tracer_compiles_nothing(self, tracer):
        collector = _RecordingCollector()

        result = NkiKernelCompiler(_SETTINGS).compile(_kernel(), _context(collector))

        assert result is None
        assert collector.recorded == []

    def test_a_tracer_failure_propagates_as_raised_and_untimed(self, tracer):
        failure = RuntimeError("boom")
        tracer.failure = failure
        collector = _RecordingCollector()

        with pytest.raises(RuntimeError) as raised:
            NkiKernelCompiler(_SETTINGS).compile(_kernel(), _context(collector))

        assert raised.value is failure
        assert collector.recorded == []


class _AcceptAll(CustomValidator):
    def validate(self, inference_output: np.ndarray) -> bool:
        return True


# A golden entry that checks an output with a validator rather than holding its values.
_VALIDATED = CustomValidatorWithOutputTensorData(validator=_AcceptAll, output_ndarray=np.zeros(2, np.float32))


def _generated_golden(golden: dict[str, Any], output_ndarray: dict[str, np.ndarray]) -> ValidationArgs:
    """Validation against ``golden``, which a generator gives, of a kernel whose outputs are ``output_ndarray``."""
    return ValidationArgs(
        golden_output=LazyGoldenGenerator(output_ndarray=output_ndarray, lazy_golden_generator=lambda: golden)
    )


def _compile(kernel: KernelArgs, output_dir: Path) -> None:
    """Compile ``kernel`` with its artifacts written to ``output_dir``."""
    NkiKernelCompiler(_SETTINGS).compile(kernel, _context(_RecordingCollector(), output_dir=str(output_dir)))


class TestNkiKernelCompilerOutputNames:
    @pytest.mark.parametrize(
        ("validation_args", "output_names"),
        [
            pytest.param(lambda: None, None, id="no validation"),
            pytest.param(
                lambda: _generated_golden({}, {"x_out": np.zeros(2, np.float32), "out": np.zeros(2, np.float32)}),
                ["x_out", "out"],
                id="generated golden",
            ),
            pytest.param(lambda: ValidationArgs(golden_output={"out": _VALIDATED}), ["out"], id="validators"),
            pytest.param(
                lambda: ValidationArgs(
                    golden_output=PerRankLazyGoldenGenerator(
                        generator=lambda *, rank_id: {"y": np.zeros(2, np.float32), "stats": np.zeros(1, np.float32)},
                        output_keys=["y", "stats"],
                    )
                ),
                ["y", "stats"],
                id="per-rank golden",
            ),
        ],
    )
    def test_the_tracer_is_given_the_names_of_the_outputs_in_the_order_the_golden_lists_them(
        self, tracer, validation_args, output_names
    ):
        NkiKernelCompiler(_SETTINGS).compile(
            _kernel(validation_args=validation_args()), _context(_RecordingCollector())
        )

        (call,) = tracer.traces
        assert call["output_names"] == output_names


class TestBirsimDump:
    """What the compiler writes under ``<output directory>/artifacts`` for a test that asks for birsim, before it
    traces."""

    @pytest.mark.parametrize(
        ("logical_nc_config", "cores"),
        [pytest.param(1, ["nc00"], id="one core"), pytest.param(2, ["nc00", "nc01"], id="two cores")],
    )
    def test_writes_the_inputs_and_goldens_for_each_core_before_the_trace(
        self, tmp_path, tracer, logical_nc_config, cores
    ):
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        out = np.ones((2, 3), dtype=np.float32)
        validation_args = _generated_golden({"out": out}, {"out": np.zeros((2, 3), np.float32)})
        kernel = _kernel({"x": x, "G": 8}, validation_args, enable_birsim=True, logical_nc_config=logical_nc_config)

        _compile(kernel, tmp_path)

        files = [
            f"artifacts/{core}/sg00/{name}" for core in cores for name in ("value_G", "value_out.npy", "value_x.npy")
        ]
        assert tracer.files_at_trace == [files]
        assert _files_under(tmp_path) == files
        for core in cores:
            directory = tmp_path / "artifacts" / core / "sg00"
            np.testing.assert_array_equal(np.load(directory / "value_x.npy"), x, strict=True)
            np.testing.assert_array_equal(np.load(directory / "value_out.npy"), out, strict=True)
            with open(directory / "value_G", "rb") as f:
                assert pickle.load(f) == 8

    def test_per_rank_inputs_are_those_of_rank_0(self, tmp_path, tracer):
        generated: list[int] = []

        def inputs(*, rank_id: int) -> dict[str, Any]:
            generated.append(rank_id)
            return {"x": np.full(2, 10 + rank_id, dtype=np.int32)}

        kernel = _kernel(PerRankLazyInputGenerator(generator=inputs), enable_birsim=True, logical_nc_config=2)
        kernel.inference_args = InferenceArgs(collective_ranks=2)

        _compile(kernel, tmp_path)

        assert generated == [0]
        assert _files_under(tmp_path) == ["artifacts/nc00/sg00/value_x.npy", "artifacts/nc01/sg00/value_x.npy"]
        for core in ("nc00", "nc01"):
            written = np.load(tmp_path / "artifacts" / core / "sg00" / "value_x.npy")
            np.testing.assert_array_equal(written, np.full(2, 10, dtype=np.int32), strict=True)

    def test_a_golden_is_written_in_the_dtype_of_the_output_it_checks(self, tmp_path, tracer):
        golden = {"out": np.array([0.5, 1.5], np.float32), "unlisted": np.array([2.5], np.float32)}
        validation_args = _generated_golden(golden, {"out": np.zeros(2, np.float16)})

        _compile(_kernel(validation_args=validation_args, enable_birsim=True, logical_nc_config=1), tmp_path)

        directory = tmp_path / "artifacts" / "nc00" / "sg00"
        np.testing.assert_array_equal(
            np.load(directory / "value_out.npy"), np.array([0.5, 1.5], np.float16), strict=True
        )
        # A golden that names no output of the kernel is written as generated.
        np.testing.assert_array_equal(np.load(directory / "value_unlisted.npy"), golden["unlisted"], strict=True)
        # The golden that the outputs are validated against keeps its dtype.
        assert golden["out"].dtype == np.float32

    @pytest.mark.parametrize(
        ("golden", "files"),
        [
            pytest.param(
                {"out": np.ones(2, np.float32), "checked": _VALIDATED},
                ["artifacts/nc00/sg00/value_out.npy", "artifacts/nc00/sg00/value_x.npy"],
                id="beside an array",
            ),
            pytest.param({"checked": _VALIDATED}, ["artifacts/nc00/sg00/value_x.npy"], id="alone"),
        ],
    )
    def test_a_golden_entry_that_is_not_an_array_is_left_out(self, tmp_path, tracer, golden, files):
        validation_args = _generated_golden(
            golden, {"out": np.zeros(2, np.float32), "checked": np.zeros(2, np.float32)}
        )

        _compile(
            _kernel({"x": np.zeros(2, np.float32)}, validation_args, enable_birsim=True, logical_nc_config=1), tmp_path
        )

        assert _files_under(tmp_path) == files

    @pytest.mark.parametrize(
        "golden_output",
        [
            pytest.param(lambda: {"out": _VALIDATED}, id="custom validators"),
            pytest.param(
                lambda: LazyGoldenGenerator(output_ndarray={"out": np.zeros(2, np.float32)}), id="no generator"
            ),
            pytest.param(
                lambda: PerRankLazyGoldenGenerator(
                    generator=lambda *, rank_id: {"out": np.zeros(2, np.float32)}, output_keys=["out"]
                ),
                id="per-rank golden",
            ),
        ],
    )
    def test_a_golden_other_than_a_generated_one_raises_before_the_trace(self, tmp_path, tracer, golden_output):
        kernel = _kernel(
            validation_args=ValidationArgs(golden_output=golden_output()), enable_birsim=True, logical_nc_config=1
        )

        with pytest.raises(AssertionError, match="^Birsim does not support custom validator as golden output! "):
            _compile(kernel, tmp_path)

        assert tracer.traces == []


_IMPORT_PROBE = textwrap.dedent(
    """
    import sys

    import test.utils.compilation

    loaded = sorted(name for name in sys.modules if name == "nki" or name.startswith("nki."))
    assert not loaded, f"importing the module loaded {loaded[:5]}"
    assert "test.utils.kernel_tracer" not in sys.modules, "importing the module loaded the tracer"
    print("OK")
    """
)


def test_importing_the_module_loads_neither_nki_nor_the_tracer():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(_REPO_ROOT), *(p for p in sys.path if p)])}

    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE], capture_output=True, text=True, cwd=_REPO_ROOT, env=env, timeout=120
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"
