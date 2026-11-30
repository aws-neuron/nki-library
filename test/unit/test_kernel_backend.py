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
"""Unit tests that call ``KernelBackend``'s members on their own, for branches of the profile upload, the simulator and
``nki.debug`` that the lifecycle tests, ``test_it_kernel_lifecycle`` and ``test_it_kernel_lifecycle_hardware``, do not
reach: an upload that names no profile, a test whose profile was uploaded before it ends, a simulation that returns no
outputs, returns each rank's outputs or fails, and ``nki.debug`` without inference artifacts or without validation
arguments; and for a hardware inference or an upload given an artifact directory other than the test's output
directory, as the separation pass gives its own.

Each test calls a member of the backend of a kernel test made with the session's options and a stand-in for the context
the lifecycle lends the test, and looks at what the member returns, records on the context's collector, logs to the
root logger, writes or raises. The profile upload, the simulator, the host and ``nki.debug`` are replaced by stand-ins.
"""

import contextlib
import importlib
import logging
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest

from test.unit.kernel_backend_fakes import make_kernel_options, make_test_context
from test.unit.test_it_kernel_lifecycle import _files_under, _root_messages
from test.unit.test_orchestrator_inference_request import _ExecutionHost, _HostManager
from test.utils.common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    Platforms,
    UploadProfileMode,
)
from test.utils.exceptions import InferenceException, TestStatus
from test.utils.host_management import HostManager
from test.utils.inference_execution import RANK_OUTPUT_DIRECTORY_PREFIX, rank_output_directory
from test.utils.kernel_backend import KernelBackend
from test.utils.metrics_collector import IMetricsCollector, MetricName, MetricsCollector
from test.utils.simulation_setup import SimulatorOutputs

# The backend imports the modules of the profile upload, the simulator and nki.debug from its own package when it uses
# them, which the pytest plugin loads under its installed name.
_PACKAGE = sys.modules[KernelBackend.__module__].__package__
_PROFILE_UPLOAD_MODULE = f"{_PACKAGE}.explorer_upload_private"
_SIMULATOR_MODULE = f"{_PACKAGE}.simulation_setup"
_DEBUGGER_MODULE = f"{_PACKAGE}.debugger_setup"
_PROFILE_URL = "https://profiles.example/copy"


def copy(x):
    """The kernel under test, which nothing runs."""
    return x


@dataclass
class _Session:
    """The backend of a kernel test, and the collector of its context."""

    backend: KernelBackend
    collector: MetricsCollector


@pytest.fixture
def session(tmp_path: Path) -> _Session:
    return _session(tmp_path)


def _kernel_args() -> KernelArgs:
    """The arguments of a test of ``copy`` on TRN2, without inputs."""
    return KernelArgs(kernel_func=copy, compiler_input=CompilerArgs(platform_target=Platforms.TRN2))


def _session(tmp_path: Path, **options: Any) -> _Session:
    """The backend of a kernel test writing to ``tmp_path/test``, in a compile-and-infer session with ``options``."""
    collector = MetricsCollector()
    context = make_test_context(tmp_path / "test", collector=collector)
    return _Session(KernelBackend(context, _kernel_args(), make_kernel_options(**options)), collector)


# --- The upload of the test's profile ---


@dataclass
class _ProfileUpload:
    """Stands in for the module of the profile upload: notes each directory it is asked to upload, and names the
    uploaded profile with ``url``."""

    url: str | None = _PROFILE_URL
    uploaded: list[str] = field(default_factory=list)

    def upload_profile_to_explorer(self, artifact_dir: str) -> str | None:
        self.uploaded.append(artifact_dir)
        return self.url


@pytest.fixture
def profile_upload(monkeypatch: pytest.MonkeyPatch) -> _ProfileUpload:
    stand_in = _ProfileUpload()
    module = ModuleType(_PROFILE_UPLOAD_MODULE)
    # Item assignment, because the type checker rejects attributes that ModuleType does not declare.
    module.__dict__["upload_profile_to_explorer"] = stand_in.upload_profile_to_explorer
    monkeypatch.setitem(sys.modules, _PROFILE_UPLOAD_MODULE, module)
    return stand_in


def test_upload_that_names_no_profile_records_no_dimension(session, profile_upload, tmp_path, caplog):
    profile_upload.url = None

    session.backend._upload_profile_to_explorer()

    assert profile_upload.uploaded == [str(tmp_path / "test")]
    assert session.collector.dimensions == {}
    assert _root_messages(caplog) == []


def test_upload_given_another_artifact_directory_uploads_that_directory(session, profile_upload, tmp_path, caplog):
    separated = str(tmp_path / "test_l0_separated")

    session.backend._upload_profile_to_explorer(artifacts_dir=separated)

    assert profile_upload.uploaded == [separated]
    assert session.collector.dimensions == {MetricName.EXPLORER_PROFILE_URL: _PROFILE_URL}
    assert _root_messages(caplog) == []


def test_a_test_whose_profile_was_uploaded_uploads_none_when_it_ends(tmp_path, profile_upload, caplog):
    # Without the mark, a test that ends in a session that always uploads profiles uploads its own.
    session = _session(tmp_path, upload_profile_to_explorer=UploadProfileMode.ALWAYS)

    session.backend.mark_profile_uploaded()
    session.backend.finish(TestStatus.SUCCESS)

    assert profile_upload.uploaded == []
    assert session.collector.dimensions == {}
    assert _root_messages(caplog) == []


# --- The simulator ---


@dataclass
class _Simulator:
    """Stands in for the simulator: notes the kernel arguments of each run, then raises ``failure`` if one is set, or
    returns ``outputs``."""

    outputs: SimulatorOutputs = field(default_factory=lambda: SimulatorOutputs([{}]))
    failure: Exception | None = None
    runs: list[KernelArgs] = field(default_factory=list)

    def run_simulator_inference(self, kernel_under_test: KernelArgs) -> SimulatorOutputs:
        self.runs.append(kernel_under_test)
        if self.failure is not None:
            raise self.failure
        return self.outputs


@pytest.fixture
def simulator(monkeypatch: pytest.MonkeyPatch) -> _Simulator:
    stand_in = _Simulator()
    monkeypatch.setattr(
        importlib.import_module(_SIMULATOR_MODULE), "run_simulator_inference", stand_in.run_simulator_inference
    )
    return stand_in


def test_simulation_without_outputs_dumps_nothing(session, simulator, tmp_path):
    artifact_dir = tmp_path / "test"

    assert session.backend._run_simulator_inference(str(artifact_dir)) is None

    (run,) = simulator.runs
    assert run is session.backend.request
    assert session.collector.has_metric(MetricName.SIMULATION_TIME)
    assert not artifact_dir.exists()


def test_multi_rank_simulation_without_outputs_dumps_nothing(session, simulator, tmp_path):
    # A multi-rank kernel with no outputs skips validation, as a single-rank one does.
    simulator.outputs = SimulatorOutputs([{}, {}])
    artifact_dir = tmp_path / "test"

    assert session.backend._run_simulator_inference(str(artifact_dir)) is None

    assert not artifact_dir.exists()


def test_multi_rank_simulation_dumps_outputs_in_rank_directories(session, simulator, tmp_path):
    simulator.outputs = SimulatorOutputs(
        [{"out": np.array([1], dtype=np.int32)}, {"out": np.array([2], dtype=np.int32)}]
    )

    output_path = session.backend._run_simulator_inference(str(tmp_path))

    assert output_path == str(tmp_path / INF_ARTIFACT_DIR_NAME)
    for rank_id, expected in enumerate([1, 2]):
        rank_file = tmp_path / INF_ARTIFACT_DIR_NAME / rank_output_directory(rank_id) / "out.bin"
        assert np.fromfile(rank_file, dtype=np.int32).tolist() == [expected]


def test_single_rank_simulation_dumps_outputs_at_the_top(session, simulator, tmp_path):
    simulator.outputs = SimulatorOutputs([{"out": np.array([3], dtype=np.int32)}])

    output_path = session.backend._run_simulator_inference(str(tmp_path))

    assert output_path == str(tmp_path / INF_ARTIFACT_DIR_NAME)
    assert np.fromfile(tmp_path / INF_ARTIFACT_DIR_NAME / "out.bin", dtype=np.int32).tolist() == [3]
    assert not list((tmp_path / INF_ARTIFACT_DIR_NAME).glob(f"{RANK_OUTPUT_DIRECTORY_PREFIX}*"))


def test_simulation_failure_fails_the_inference(session, simulator, tmp_path):
    failure = RuntimeError("the simulator failed")
    simulator.failure = failure

    with pytest.raises(InferenceException) as raised:
        session.backend._run_simulator_inference(str(tmp_path / "test"))

    assert str(raised.value) == "the simulator failed"
    assert raised.value.__cause__ is failure
    assert session.collector.has_metric(MetricName.SIMULATION_TIME)


# --- A hardware inference from another artifact directory ---


def _running_inference(artifact_dir: Path) -> tuple[str, str]:
    """The message that starts an inference from ``artifact_dir``."""
    return ("INFO", f"Running inference for self.fs_config.artifacts_output_directory_path={str(artifact_dir)!r}")


class _HostNotingPreparation(_ExecutionHost):
    """An execution host that also notes the directory it is prepared from, whose files it is sent."""

    def __init__(self, artifact_dir: str) -> None:
        super().__init__(artifact_dir)
        self.prepared_from: list[str] = []

    @contextlib.contextmanager
    def prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
    ) -> Iterator[None]:
        self.prepared_from.append(target_directory)
        yield


def test_a_hardware_inference_given_another_artifact_directory_stages_sends_and_collects_from_there(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    test_directory = tmp_path / "test"
    separated = tmp_path / "test_l0_separated"
    test_directory.mkdir()
    separated.mkdir()
    ucode_lib = tmp_path / "libucode.so"
    ucode_lib.write_bytes(b"ucode")
    extra_file = tmp_path / "extra.so"
    extra_file.write_bytes(b"extra")
    host = _HostNotingPreparation(str(tmp_path / "collected"))
    context = make_test_context(test_directory, host_manager=cast(HostManager, _HostManager(host)))
    kernel_args = KernelArgs(
        kernel_func=copy,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2),
        inference_args=InferenceArgs(extra_artifact_files=[str(extra_file)]),
    )
    backend = KernelBackend(context, kernel_args, make_kernel_options(ucode_lib_path=str(ucode_lib)))

    assert backend.infer({}, artifacts_dir=str(separated)) == host.artifact_dir

    # The files the inference stages are sent from the given directory, and the outputs are collected under it.
    assert _files_under(separated) == ["extra.so", "libucode.so"]
    assert (separated / ucode_lib.name).read_bytes() == b"ucode"
    assert host.prepared_from == [str(separated)]
    ((request, _render_member),) = host.inferences
    assert request.target_directory == str(separated)
    assert _files_under(test_directory) == []
    assert _root_messages(caplog) == [
        _running_inference(separated),
        ("INFO", "Hardware-hold budget 60s (source: default, maximum 3600s)"),
        ("INFO", f"Staged uCode lib for upload: {separated / ucode_lib.name}"),
        ("INFO", f"Staged extra artifact for upload: {separated / extra_file.name}"),
    ]


# --- nki.debug ---


@dataclass(frozen=True)
class _DebuggerRun:
    """One run of nki.debug: the kernel, its inputs and the directory of the device dumps it was given, and its other
    arguments."""

    kernel_func: Callable[..., Any]
    kernel_input: dict[str, Any]
    dump_dir: str
    options: dict[str, Any]


@pytest.fixture
def debugger_runs(monkeypatch: pytest.MonkeyPatch) -> list[_DebuggerRun]:
    """The runs of the stand-in for nki.debug, in order."""
    runs: list[_DebuggerRun] = []

    def run_debugger_inference(
        kernel_func: Callable[..., Any], kernel_input: dict[str, Any], dump_dir: str, **options: Any
    ) -> None:
        runs.append(_DebuggerRun(kernel_func, kernel_input, dump_dir, options))

    monkeypatch.setattr(importlib.import_module(_DEBUGGER_MODULE), "run_debugger_inference", run_debugger_inference)
    return runs


def test_debugger_without_inference_artifacts_fails_the_inference(session, debugger_runs, caplog):
    with pytest.raises(InferenceException) as raised:
        session.backend.debug(None)

    assert str(raised.value) == "Debugger mode requires inference artifacts but none were produced"
    assert debugger_runs == []
    assert _root_messages(caplog) == []


def test_debugger_compares_a_kernel_without_validation_arguments_at_the_default_tolerances(
    session, debugger_runs, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    artifact_path = tmp_path / "test" / "infer_result"

    session.backend.debug(str(artifact_path))

    dump_dir = str(artifact_path / "debug_output")
    assert debugger_runs == [
        _DebuggerRun(
            copy,
            {},
            dump_dir,
            {
                "core_id": 0,
                "interactive": False,
                "rtol": 1e-2,
                "atol": 1e-1,
                "lnc": 2,
                "platform_target": Platforms.TRN2,
            },
        )
    ]
    assert _root_messages(caplog) == [("INFO", f"Running nki.debug for {dump_dir}")]
