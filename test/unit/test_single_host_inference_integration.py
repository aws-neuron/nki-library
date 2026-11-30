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
"""A single-host hardware test from its hold budget to its validation, through the host manager and the host it runs on.

``Orchestrator._run_inference`` resolves the test's hardware-hold budget, claims a host from the host-state store,
checks the host's architecture, joins its core queue, uploads the test's artifacts and hands the host one inference
request. The host locks cores for that budget, renders the capture under the longest deadline that fits in the lease,
submits it once and waits for its result through that deadline, the kill grace and delivery time. The capture counts as
completed when it reports success or, when its result was lost, when every artifact it is declared to write is found.
Its cores are released, or left locked until their lease expires when the capture may still be running, before its
profile is processed and its artifacts are collected; the test's validation then reads what was collected.

The orchestrator, host manager, host-state store, ``SshHost`` and its paramiko transport, ``ProfilerCommands``, the lock
helper (on a temp locks.json) and the output validator run for real. Only the remote side stands in: each host's SSH
connection is a local shell over the host's stand-in filesystem in which the capture is scripted rather than run, the
lock helper is reached over a channel that dies with its connection, file transfer copies files locally, and the clock
is fake. A second, idle host stands by in the fleet, so a request that ran its capture again would run it there.
"""

import contextlib
import glob
import json
import logging
import os
import re
import shlex
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import fabric2
import numpy as np
from invoke import Result
from invoke.exceptions import CommandTimedOut
from paramiko import SSHException

import test.unit.test_host_communication as thc
import test.unit.test_host_management as thm
from test.utils.bir_neff_cache import CachedCompiledKernel
from test.utils.common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    Platforms,
    TargetHost,
    TraceMode,
    ValidationArgs,
)
from test.utils.exceptions import InferenceException, RemoteExecutionException, ValidationException
from test.utils.hold_budget import MAX_HOLD_BUDGET_SECONDS, HoldBudget, HoldBudgetSource
from test.utils.host_io import HostDirectory, UploadSelection
from test.utils.host_management import COLLECTION_ATTEMPTS, HostManager, SshHost
from test.utils.inference_execution import CompletionBasis, ExecutionFailed, ExecutionPhase, MemberOutcomeKind
from test.utils.metrics_collector import IMetricsCollector, MetricName
from test.utils.profiler_utils import CLEANUP_MARGIN_SECONDS, KILL_GRACE_SECONDS, RESPONSE_DELIVERY_ALLOWANCE_SECONDS
from test.utils.scripts import remote_lock_scripts
from test.utils.test_orchestrator import FilesystemArgs, Orchestrator

_SERVING_HOST = "trn2-a"
_STANDBY_HOST = "trn2-b"
# Core counts the host-state store routes by: the serving host has the most to spare, so it is claimed first.
_ROUTING_CORES = {_SERVING_HOST: 128, _STANDBY_HOST: 64}
# Physical cores each host's lock helper manages.
_HOST_CORES = 8
# The test's declared hardware-hold budget.
_HOLD_BUDGET_SECONDS = 45
# The capture's deadline is the longest that fits in the hold budget with its kill grace and cleanup margin; it is cut
# on its host as it starts to the time left before its lock's expiry.
_CAPTURE_SECONDS = _HOLD_BUDGET_SECONDS - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS
# The controller waits for the capture's result through its remote cutoff, the deadline plus the kill grace, and then
# for the result to arrive.
_CONTROLLER_WAIT_SECONDS = _CAPTURE_SECONDS + KILL_GRACE_SECONDS + RESPONSE_DELIVERY_ALLOWANCE_SECONDS

_INPUT = np.arange(8, dtype=np.float32)
# The kernel's one output, `out`, doubles its input.
_EXPECTED = 2 * _INPUT
_TRACE = "profile.ntff"
_LOG = "log-infer.txt"
# The file post-lock profile processing derives from the trace.
_SESSION = "show_session_0.json"
# What a capture that saved its output prints, as its log keeps it.
_CAPTURE_LOG = 'capture output\nsaved output "out" as "out"\n'
# What a capture whose kernel failed prints.
_FAILED_CAPTURE_LOG = "capture output\nERROR: the kernel failed\n"
# What profile processing prints when it cannot read the trace.
_CONVERSION_ERROR = "cannot read the trace"
# neuron-ls of a host with one device of 4 logical cores at LNC 2: the 8 physical cores its lock helper manages.
_NEURON_LS_REPORT = json.dumps(
    [
        {
            "neuron_device": 0,
            "bdf": "00:1e.0",
            "cpu_affinity": "0-3",
            "numa_node": "0",
            "connected_to": None,
            "nc_count": 4,
            "memory_size": 34359738368,
            "neuroncore_ids": [0, 1, 2, 3],
            "neuron_processes": [],
            "instance_type": "trn2.48xlarge",
        }
    ]
)


def _crlf(text: str) -> str:
    """``text`` as the PTY the connection runs commands on delivers it."""
    return text.replace("\n", "\r\n")


def _capture_files(
    out: bytes = _EXPECTED.tobytes(), *, trace: bool = True, log: str = _CAPTURE_LOG
) -> dict[str, bytes]:
    """What a capture leaves in its working directory: its output ``out``, its trace unless ``trace`` is False, and
    ``log``, its output as it was written into its log."""
    files = {"out": out, _LOG: log.encode()}
    if trace:
        files[_TRACE] = b"stand-in trace"
    return files


def _stand_in_tools(directory: Path, *, profile_processing_fails: bool) -> Path:
    """The Neuron tools every host has, in ``directory``: a neuron-ls reporting ``_NEURON_LS_REPORT``, and a
    neuron-explorer that only processes profiles and, with ``profile_processing_fails``, cannot read the trace. Captures
    never reach it: the host's shell scripts them. Returns ``directory``."""
    show_session = (
        f"echo {shlex.quote(_CONVERSION_ERROR)} >&2; exit 3"
        if profile_processing_fails
        else "echo '{\"session\": \"stand-in\"}'"
    )
    tools = {
        "neuron-ls": f"cat <<'EOF'\n{_NEURON_LS_REPORT}\nEOF\n",
        "neuron-explorer": (
            'case "$1" in\n'
            f"  show-session) {show_session} ;;\n"
            "  view) echo '{\"summary\": \"stand-in\"}' ;;\n"
            '  *) echo "neuron-explorer stand-in cannot run: $*" >&2; exit 2 ;;\n'
            "esac\n"
        ),
    }
    directory.mkdir()
    for name, body in tools.items():
        tool = directory / name
        tool.write_text(f"#!/bin/bash\n{body}")
        tool.chmod(0o755)
    return directory


class _ExecutionHostShell(thm._InferenceHost):
    """An execution host's shell as its SSH connection reaches it.

    Commands run in a local shell over the host's stand-in filesystem, except for two. The capture plays as
    ``_ScriptedCaptureHost`` scripts it, leaving ``capture_files`` (relative path: content) in the directory its command
    changes into, as a capture writes into the directory it runs in. Creating a virtual environment only lays down the
    activation script the other commands source. Post-lock profile processing is stamped on the timeline as it arrives.
    """

    def __init__(
        self, root: Path, timeline: thm._Timeline, *, capture_files: Mapping[str, bytes], **script: Any
    ) -> None:
        super().__init__(root / "shell", timeline, **script)
        self._capture_files = dict(capture_files)
        # Files in the capture's working directory when it arrived, before it wrote anything.
        self.prepared_at_capture: set[str] = set()

    @property
    def presence_checks(self) -> list[thc._SentCommand]:
        """Capture-artifact presence checks the host received."""
        return [sent for sent in self.commands if thm._is_presence_check(sent.command)]

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if thm._CAPTURE_INVOCATION in command:
            working_dir = re.search(r"; cd (\S+) && ", command)
            assert working_dir is not None, f"the capture does not say where it runs: {command}"
            self.prepared_at_capture = thm._files_under(Path(working_dir.group(1)))
            thc._write_files(Path(working_dir.group(1)), self._capture_files)
        elif (venv := re.fullmatch(r"python3 -m venv (\S+)", command)) is not None:
            command = f"mkdir -p {venv.group(1)}/bin && : > {venv.group(1)}/bin/activate"
        elif " show-session " in command:
            self._timeline.stamp("post_lock")
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


class _AttemptTransfer(thm._ArtifactTransfer):
    """File transfer between the controller and the directory ``prepare_host`` creates for an attempt on a host's
    stand-in filesystem.

    The first ``directory`` request names the attempt directory and every later one must name it too. An upload copies
    the local directory there, less the excluded paths, as the archive of it would carry them, and cleanup removes it,
    stamping the timeline, or with ``cleanup_failure`` raises that error instead and leaves it. Downloads behave as
    ``_ArtifactTransfer``'s do.
    """

    def __init__(
        self,
        root: Path,
        shell: _ExecutionHostShell,
        timeline: thm._Timeline,
        locks_json: str,
        *,
        failures: Sequence[BaseException] = (),
        cleanup_failure: BaseException | None = None,
    ) -> None:
        super().__init__(root, shell, timeline, locks_json, failures=failures)
        self.attempt_dir: str | None = None
        self._cleanup_failure = cleanup_failure

    def directory(self, path: str, collector: IMetricsCollector) -> HostDirectory:
        if self.attempt_dir is None:
            self.attempt_dir = path
        assert path == self.attempt_dir, f"transfer from {path}, not the attempt directory {self.attempt_dir}"
        self.target_path = path
        return self

    def upload(
        self,
        local_path: str,
        force_local_cleanup: bool = False,
        excluded_paths: list[str] | None = None,
        *,
        selection: UploadSelection | None = None,
    ) -> None:
        assert selection is None, "a single-host attempt uploads its whole artifact directory"
        shutil.copytree(local_path, self.target_path, ignore=shutil.ignore_patterns(*(excluded_paths or [])))

    def cleanup(self) -> None:
        self._timeline.stamp("cleanup")
        if self._cleanup_failure is not None:
            raise self._cleanup_failure
        shutil.rmtree(self.target_path)


@dataclass(frozen=True)
class _FleetHost:
    """One host of the fleet: the ``SshHost`` the host manager serves it as, and the stand-ins it is reached through,
    which stamp one timeline."""

    host: SshHost
    shell: _ExecutionHostShell
    helper: thm._LockHelperOverConnection
    transfer: _AttemptTransfer
    timeline: thm._Timeline
    locks_json: str
    # The core locks in force when the capture arrived (core: lock expiry); empty until it does.
    locks_at_capture: dict[str, int] = field(default_factory=dict)

    @contextlib.contextmanager
    def wired(self) -> Iterator[None]:
        """Reach the host's lock helper and file transfer through their stand-ins."""
        with (
            patch.object(self.host, "_get_remote_executor", return_value=self.helper),
            patch.object(self.host._comm, "directory", self.transfer.directory),
        ):
            yield

    def core_locks(self) -> dict[str, int]:
        """The core locks in the host's locks.json now."""
        return thm._core_locks(self.locks_json)

    def helper_events(self) -> list[dict]:
        """The lock helper's event log, oldest first."""
        events: list[dict] = []
        for name in sorted(glob.glob(os.path.join(os.path.dirname(self.locks_json), "events-*.log"))):
            with open(name) as f:
                events.extend(json.loads(line) for line in f if line.strip())
        return events


def _fleet_host(
    root: Path,
    alias: str,
    tools: Path,
    *,
    capture_files: Mapping[str, bytes],
    transfer_failures: Sequence[BaseException] = (),
    cleanup_failure: BaseException | None = None,
    **script: Any,
) -> _FleetHost:
    """Host ``alias``, with its stand-in filesystem under ``root``, ``_HOST_CORES`` free cores and ``tools`` installed.
    Its capture leaves ``capture_files`` and plays as ``script`` scripts it (see ``_ScriptedCaptureHost``), by default
    reporting it saved its output after 5 s; its first downloads raise ``transfer_failures``, and removing its attempt
    directory raises ``cleanup_failure``, if any."""
    root.mkdir()
    locks_json = str(root / "locks.json")
    Path(locks_json).write_text(json.dumps({"version": 3, "physical_neuron_cores_lock_timeout": {}}))
    timeline = thm._Timeline()
    script.setdefault("reports", _crlf(_CAPTURE_LOG))
    shell = _ExecutionHostShell(root, timeline, capture_files=capture_files, **script)
    helper = thm._LockHelperOverConnection(
        thm._HelperExecutor(str(remote_lock_scripts.__file__), str(root / "atomic_lock"), locks_json), shell, timeline
    )
    transfer = _AttemptTransfer(
        root, shell, timeline, locks_json, failures=transfer_failures, cleanup_failure=cleanup_failure
    )
    host = thm._make_ssh_host(root, total_physical_cores=_HOST_CORES, ssh_alias=alias)
    host._comm = thc._paramiko_comm_on(shell, alias=alias)
    # The host's tools, and the directory under which it prepares each attempt, are on its stand-in filesystem.
    host.neuron_ls_path = str(tools / "neuron-ls")
    host.remote_base_path = str(root / "attempts")
    fleet_host = _FleetHost(host, shell, helper, transfer, timeline, locks_json)
    shell.on_capture = lambda: fleet_host.locks_at_capture.update(fleet_host.core_locks())
    return fleet_host


@dataclass(frozen=True)
class _Fleet:
    """The hosts a test can be served by, the host manager serving them from the host-state store, and their tools."""

    manager: HostManager
    serving: _FleetHost
    standby: _FleetHost
    tools: Path

    @contextlib.contextmanager
    def wired(self) -> Iterator[None]:
        """Reach both hosts through their stand-ins, with the hosts, their lock helpers and the controller on one fake
        clock without poll jitter."""
        with thm._on_fake_time(thm._FakeClock(start=thm._REALISTIC_EPOCH)), self.serving.wired(), self.standby.wired():
            yield

    def availability(self) -> dict[str, bool]:
        """Whether each host is available, as the host-state store records it."""
        state = self.manager.state_store.read()
        assert state is not None
        return {row.resolved.ssh_host: row.available for row in state.hosts}


def _fleet(
    tmp_path: Path,
    *,
    capture_files: Mapping[str, bytes] | None = None,
    transfer_failures: Sequence[BaseException] = (),
    cleanup_failure: BaseException | None = None,
    profile_processing_fails: bool = False,
    **script: Any,
) -> _Fleet:
    """The serving host, whose capture leaves ``capture_files`` (by default every file it writes, with the right output)
    and plays as ``script`` scripts it, and the standby host, both with the stand-in tools, under the host manager.
    Removing the serving host's attempt directory raises ``cleanup_failure``, if any."""
    tools = _stand_in_tools(tmp_path / "neuron_tools", profile_processing_fails=profile_processing_fails)
    serving = _fleet_host(
        tmp_path / _SERVING_HOST,
        _SERVING_HOST,
        tools,
        capture_files=_capture_files() if capture_files is None else capture_files,
        transfer_failures=transfer_failures,
        cleanup_failure=cleanup_failure,
        **script,
    )
    standby = _fleet_host(tmp_path / _STANDBY_HOST, _STANDBY_HOST, tools, capture_files=_capture_files())
    state_dir = tmp_path / "host_state"
    state_dir.mkdir()
    targets = [TargetHost(ssh_host=alias, host_type=Platforms.TRN2) for alias in _ROUTING_CORES]
    manager = HostManager(
        state_store=thm._initialized_store(str(state_dir), targets, dict(_ROUTING_CORES)),
        neuron_installation_path=str(tools),
        ssh_config_path=str(tmp_path / "ssh_config"),
        testrun_uid="test-run",
        needs_local_host=False,
    )
    manager.target_hosts = {_SERVING_HOST: serving.host, _STANDBY_HOST: standby.host}
    return _Fleet(manager, serving, standby, tools)


def _kernel_function(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which inference never calls."""


def _kernel(collector: IMetricsCollector) -> KernelArgs:
    """A kernel doubling its input ``x`` into its output ``out``, with a golden to validate ``out`` against and the
    declared hold budget, bound to ``collector`` as the orchestrator binds the kernels it executes."""
    golden = LazyGoldenGenerator(
        output_ndarray={"out": np.zeros_like(_EXPECTED)}, lazy_golden_generator=lambda: {"out": _EXPECTED}
    )
    return KernelArgs(
        kernel_func=_kernel_function,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=2),
        kernel_input={"x": _INPUT},
        validation_args=ValidationArgs(golden_output=golden),
        inference_args=InferenceArgs(hold_budget_seconds=_HOLD_BUDGET_SECONDS),
        collector=collector,
    )


def _orchestrator(fleet: _Fleet, test_dir: Path, collector: IMetricsCollector) -> Orchestrator:
    """A compile-and-infer orchestrator with the default options, whose kernel was just compiled into ``test_dir``, the
    test's local artifact directory; it runs inference on ``fleet``."""
    orchestrator = object.__new__(Orchestrator)
    orchestrator.trace_mode = TraceMode.CompileAndInfer
    orchestrator.collector = collector
    orchestrator.fs_config = FilesystemArgs(
        base_output_directory_path=str(test_dir.parent),
        host_manager=fleet.manager,
        skip_remote_cleanup=False,
        artifacts_output_directory_path=str(test_dir),
    )
    orchestrator.hw_profile_enabled = True
    orchestrator.perf_analysis_enabled = False
    orchestrator.enable_kernel_debugging = False
    orchestrator.enable_dge_notifs = False
    orchestrator.enable_validation_histograms = False
    orchestrator.skip_core_reset = False
    orchestrator.ucode_lib_path = None
    orchestrator.profiler_binary_path = str(fleet.tools / "neuron-explorer")
    orchestrator.explorer_binary_path = str(fleet.tools / "neuron-explorer")
    (test_dir / "file.neff").write_bytes(b"stand-in NEFF")
    orchestrator._compiled_kernel = CachedCompiledKernel(neff_path=str(test_dir / "file.neff"))
    return orchestrator


@dataclass(frozen=True)
class _HardwareTestRun:
    """One hardware test of the kernel on the fleet, past its compilation: what inference returned or raised, what was
    collected, and what validation raised."""

    artifact_dir: str | None  # what inference returned; None when it raised
    inference_error: InferenceException | None
    validation_error: ValidationException | None  # None also when validation did not run
    collected: dict[str, bytes]  # files in the local inference artifact directory once inference ended, with content
    fleet: _Fleet
    collector: thm._RecordingCollector
    test_dir: Path


def _run_hardware_test(tmp_path: Path, fleet: _Fleet) -> _HardwareTestRun:
    """Run the hardware test of the kernel on ``fleet`` as the orchestrator does once the kernel is compiled: dump its
    inputs, run inference, rename its outputs and, when inference returned, validate them."""
    collector = thm._RecordingCollector("test_double")
    test_dir = tmp_path / "test_double"
    test_dir.mkdir()
    orchestrator = _orchestrator(fleet, test_dir, collector)
    kernel = _kernel(collector)
    artifact_dir: str | None = None
    inference_error: InferenceException | None = None
    validation_error: ValidationException | None = None
    with fleet.wired():
        input_files = orchestrator.__dump_kernel_inputs__(str(test_dir), kernel)
        try:
            artifact_dir = orchestrator._run_inference(kernel, input_files)
        except InferenceException as e:
            inference_error = e
        collected_dir = test_dir / INF_ARTIFACT_DIR_NAME
        collected = {name: (collected_dir / name).read_bytes() for name in thm._files_under(collected_dir)}
        if artifact_dir is not None:
            orchestrator._rename_neff_outputs_to_python_names(
                artifact_dir, orchestrator._kernel_output_names(kernel), kernel.inference_args
            )
            try:
                orchestrator._run_validation(kernel, artifact_dir)
            except ValidationException as e:
                validation_error = e
    return _HardwareTestRun(artifact_dir, inference_error, validation_error, collected, fleet, collector, test_dir)


def _metric_values(collector: thm._RecordingCollector, name: str) -> list[float]:
    """Values recorded under ``name``, in order."""
    return [value for metric, value, _unit in collector.metrics if metric == name]


def _counts(recovered: list[float], failed_members: list[float], unconfirmed: list[float]) -> dict[str, list[float]]:
    """The capture-phase counts ``thm._phase_counts`` reads: recovered captures, failed members, unconfirmed stops."""
    return {
        MetricName.ARTIFACT_PRESENCE_RECOVERY_COUNT: recovered,
        MetricName.MEMBER_CAPTURE_FAILURE_COUNT: failed_members,
        MetricName.UNCONFIRMED_STOP_COUNT: unconfirmed,
    }


def _physical_cores_running(command: str) -> set[str]:
    """Physical cores, as locks.json names them, behind the logical cores made visible to the capture in ``command``:
    two per logical core at LNC 2."""
    visible = re.search(r'export NEURON_RT_VISIBLE_CORES="([\d,]+)"', command)
    assert visible is not None, f"the capture is given no cores: {command}"
    return {str(2 * int(core) + half) for core in visible.group(1).split(",") for half in range(2)}


def _execution_failure(run: _HardwareTestRun) -> ExecutionFailed:
    """The attempt's failure that inference raised."""
    assert isinstance(run.inference_error, ExecutionFailed), f"inference raised {run.inference_error!r}"
    return run.inference_error


def test_capture_holds_the_declared_budget_and_its_cores_are_released_before_its_artifacts_are_handled(
    tmp_path, caplog
) -> None:
    """Contract: the capture is waited for through its remote cutoff plus delivery time. The test's 45 s budget, shorter
    than the 60 s default, is the lock committed on the cores; the capture is rendered under the longest deadline that
    fits in that budget, cut on its host as it starts to the time left before that lock's expiry. It is submitted
    once, on the cores locked, in the directory prepared with the test's NEFF and input and nothing else. Once it
    reports success its cores are released before its profile is processed and its artifacts are downloaded, the attempt
    directory is removed only after the download, and validation passes on the output collected."""
    with caplog.at_level(logging.INFO):
        run = _run_hardware_test(tmp_path, _fleet(tmp_path))

    assert (run.inference_error, run.validation_error) == (None, None)
    assert run.artifact_dir == str(run.test_dir / INF_ARTIFACT_DIR_NAME)
    assert "Hardware-hold budget 45s (source: test, maximum 3600s)" in caplog.text
    assert _metric_values(run.collector, MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [_HOLD_BUDGET_SECONDS]

    serving = run.fleet.serving
    (capture,) = serving.shell.captures
    assert run.fleet.standby.shell.commands == []
    (commit,) = [event for event in serving.helper_events() if event["event"] == "COMMIT"]
    lock_expiry = commit["ts"] + _HOLD_BUDGET_SECONDS
    assert set(serving.locks_at_capture.values()) == {lock_expiry}
    assert _physical_cores_running(capture.command) == set(serving.locks_at_capture)
    assert thm._capture_deadline(capture.command) == (KILL_GRACE_SECONDS, _CAPTURE_SECONDS)
    assert thm._capture_lock_expiry(capture.command) == lock_expiry
    assert capture.timeout == _CONTROLLER_WAIT_SECONDS
    assert serving.shell.prepared_at_capture == {"file.neff", "inp-x-000.bin", ".venv/bin/activate"}

    (released,) = serving.timeline.ticks("release")
    (post_lock,) = serving.timeline.ticks("post_lock")
    (download,) = serving.timeline.ticks("download")
    (cleanup,) = serving.timeline.ticks("cleanup")
    assert released < post_lock < download < cleanup
    assert serving.transfer.locks_at_start == [{}]
    assert serving.core_locks() == {}

    assert set(run.collected) == {"out", _TRACE, _LOG, _SESSION}
    assert run.collected["out"] == _EXPECTED.tobytes()
    assert serving.transfer.attempt_dir is not None
    assert not os.path.exists(serving.transfer.attempt_dir)
    assert thm._phase_counts(run.collector) == _counts(recovered=[0], failed_members=[0], unconfirmed=[])
    assert thm._release_failures(run.collector) == []
    assert _metric_values(run.collector, MetricName.REMOTE_CLEANUP_FAILED_COUNT) == []


def test_lost_result_with_every_declared_artifact_present_completes_and_validation_fails_on_its_partly_written_output(
    tmp_path,
) -> None:
    """The connection drops before the capture's result arrives, but the capture had written its output and its trace,
    neither of which was in its directory before it ran. That presence completes the capture without its exit status:
    it is not submitted again, and its cores are released (the lock helper's channel died with the connection, so over a
    fresh one) before its profile is processed and its artifacts are downloaded, the declared artifacts being collected
    in place of the outputs the lost result would have reported. Presence vouches for nothing more: validation, which
    runs once all that is done, fails on the output's unwritten second half."""
    half = _EXPECTED.nbytes // 2
    partly_written = _EXPECTED.tobytes()[:half] + bytes(half)
    run = _run_hardware_test(
        tmp_path,
        _fleet(tmp_path, capture_files=_capture_files(out=partly_written), ends=SSHException("Socket is closed")),
    )

    assert run.inference_error is None
    assert run.artifact_dir == str(run.test_dir / INF_ARTIFACT_DIR_NAME)
    assert isinstance(run.validation_error, ValidationException)
    assert "Validation failed for ['out']" in str(run.validation_error)

    serving = run.fleet.serving
    (capture,) = serving.shell.captures
    assert run.fleet.standby.shell.commands == []
    assert not serving.shell.prepared_at_capture & {"out", _TRACE}
    assert serving.shell.presence_checks
    assert all(check.sent_at > capture.sent_at for check in serving.shell.presence_checks)
    assert thm._phase_counts(run.collector) == _counts(recovered=[1], failed_members=[0], unconfirmed=[])

    (released,) = serving.timeline.ticks("release")
    (post_lock,) = serving.timeline.ticks("post_lock")
    (download,) = serving.timeline.ticks("download")
    assert released < post_lock < download
    assert serving.helper.failed == ["release"]
    assert serving.locks_at_capture != {}
    assert serving.transfer.locks_at_start == [{}]
    (requested,) = serving.transfer.requests
    assert {"out", _TRACE} <= set(requested or ())
    assert set(run.collected) == {"out", _TRACE, _LOG, _SESSION}
    assert run.collected["out"] == partly_written


def test_expired_wait_with_a_declared_artifact_missing_fails_the_test_and_leaves_the_cores_locked_until_they_expire(
    tmp_path, caplog
) -> None:
    """No result arrives within the controller wait, which lasts through the capture's remote cutoff plus delivery time,
    and the capture left its output but not its trace. A missing declared artifact fails the test: the capture is not
    submitted again, on this host or the standby, and since it may still be running its cores are not released. They
    stay locked in locks.json under the committed lease, through the download of the capture's diagnostics, for the
    lease to expire on its own; that unconfirmed stop is logged as an operational error and counted. Nothing is
    processed after the lock, and no host is marked unavailable."""
    wait_expired = CommandTimedOut(Result(command="capture"), timeout=_CONTROLLER_WAIT_SECONDS)
    with caplog.at_level(logging.ERROR):
        run = _run_hardware_test(
            tmp_path,
            _fleet(tmp_path, capture_files=_capture_files(trace=False), ends=wait_expired, takes_seconds=None),
        )

    outcome = _execution_failure(run).outcome
    assert (outcome.phase, outcome.basis) == (ExecutionPhase.RECOVERY, CompletionBasis.FAILED)
    assert [member.kind for member in outcome.member_outcomes] == [MemberOutcomeKind.CONTROLLER_WAIT_EXPIRED]
    assert outcome.primary_cause is not None and _TRACE in outcome.primary_cause

    serving = run.fleet.serving
    (capture,) = serving.shell.captures
    assert run.fleet.standby.shell.commands == []
    assert capture.timeout == _CONTROLLER_WAIT_SECONDS
    first_check = serving.shell.presence_checks[0]
    assert first_check.sent_at - capture.sent_at == _CONTROLLER_WAIT_SECONDS

    (commit,) = [event for event in serving.helper_events() if event["event"] == "COMMIT"]
    assert set(serving.locks_at_capture.values()) == {commit["ts"] + _HOLD_BUDGET_SECONDS}
    assert serving.transfer.locks_at_start == [serving.locks_at_capture]
    assert serving.core_locks() == serving.locks_at_capture
    assert "RELEASE" not in [event["event"] for event in serving.helper_events()]
    assert thm._phase_counts(run.collector) == _counts(recovered=[0], failed_members=[1], unconfirmed=[1])
    assert f"[{_SERVING_HOST}] Capture outcome unconfirmed; leaving cores" in caplog.text

    assert serving.timeline.ticks("post_lock") == []
    (download,) = serving.timeline.ticks("download")
    (cleanup,) = serving.timeline.ticks("cleanup")
    assert download < cleanup
    assert set(run.collected) == {"out", _LOG}
    assert run.fleet.availability() == {_SERVING_HOST: True, _STANDBY_HOST: True}


def test_reported_capture_failure_fails_the_test_without_checking_its_artifacts_and_releases_its_cores(
    tmp_path,
) -> None:
    """A capture that exits 1 failed, although it left every artifact it is declared to write: the artifacts are never
    checked, the capture is not submitted again, and its cores are released before its trace and log are collected
    for diagnosis. Nothing is processed after the lock, and no host is marked unavailable."""
    run = _run_hardware_test(
        tmp_path,
        _fleet(
            tmp_path, capture_files=_capture_files(log=_FAILED_CAPTURE_LOG), ends=1, reports=_crlf(_FAILED_CAPTURE_LOG)
        ),
    )

    outcome = _execution_failure(run).outcome
    assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
    assert [(member.kind, member.exit_code) for member in outcome.member_outcomes] == [
        (MemberOutcomeKind.REMOTE_FAILURE, 1)
    ]

    serving = run.fleet.serving
    assert len(serving.shell.captures) == 1
    assert run.fleet.standby.shell.commands == []
    assert serving.shell.presence_checks == []
    assert thm._phase_counts(run.collector) == _counts(recovered=[0], failed_members=[1], unconfirmed=[])

    (released,) = serving.timeline.ticks("release")
    (download,) = serving.timeline.ticks("download")
    (cleanup,) = serving.timeline.ticks("cleanup")
    assert released < download < cleanup
    assert serving.locks_at_capture != {}
    assert serving.transfer.locks_at_start == [{}]
    assert serving.timeline.ticks("post_lock") == []
    assert set(run.collected) == {_TRACE, _LOG}
    # Its diagnostics were collected, so no failed collection is noted on the capture's failure.
    assert getattr(_execution_failure(run), "__notes__", []) == []
    assert run.fleet.availability() == {_SERVING_HOST: True, _STANDBY_HOST: True}


def test_a_capture_its_remote_deadline_stopped_fails_naming_its_hold_budget_and_how_to_lengthen_it(tmp_path) -> None:
    """The capture outlives the longest deadline that fits in the test's 45 s budget, and its host's `timeout` stops it
    with TERM: exit 124 half a second past its planned duration. That is a reported failure, named as the remote
    deadline's with the capture's limit, and the failure says the capture reached the limit of the budget the test
    declared, so it may need more time or have hung, and how much longer a budget may be. Its artifacts are never
    checked, the capture is not submitted again, and its cores are released before its diagnostics are collected; no
    host is marked unavailable."""
    run = _run_hardware_test(tmp_path, _fleet(tmp_path, ends=124, takes_seconds=_CAPTURE_SECONDS + 0.5))

    failure = _execution_failure(run)
    first, hint, *_ = str(failure).splitlines()
    assert first == (
        f"inference failed in phase capture (completion basis failed): member 0 ({_SERVING_HOST}) capture was stopped "
        f"at its remote deadline (exit 124; capture limit {_CAPTURE_SECONDS}s)"
    )
    assert hint.startswith("Hold budget: ")
    assert f"its {_HOLD_BUDGET_SECONDS}s hardware-hold budget" in hint
    assert "was declared by the test (InferenceArgs.hold_budget_seconds)" in hint
    assert f"up to the {MAX_HOLD_BUDGET_SECONDS}s maximum" in hint
    assert failure.outcome.hold_budget == HoldBudget(_HOLD_BUDGET_SECONDS, HoldBudgetSource.TEST, _HOLD_BUDGET_SECONDS)

    serving = run.fleet.serving
    assert len(serving.shell.captures) == 1
    assert run.fleet.standby.shell.commands == []
    assert serving.shell.presence_checks == []
    (released,) = serving.timeline.ticks("release")
    (download,) = serving.timeline.ticks("download")
    assert released < download
    assert serving.transfer.locks_at_start == [{}]
    assert run.fleet.availability() == {_SERVING_HOST: True, _STANDBY_HOST: True}


def test_download_that_fails_twice_is_retried_and_the_test_passes_without_another_capture(tmp_path) -> None:
    """Contract: a download whose transfer failed is attempted again, after a reconnect and with the cores already
    released, and the attempt that succeeds collects the artifacts the test validates. The capture is not submitted
    again."""
    resets = [OSError("Connection reset by peer"), OSError("Connection reset by peer")]
    run = _run_hardware_test(tmp_path, _fleet(tmp_path, transfer_failures=resets))

    assert (run.inference_error, run.validation_error) == (None, None)
    serving = run.fleet.serving
    assert len(serving.shell.captures) == 1
    assert run.fleet.standby.shell.commands == []
    assert serving.transfer.locks_at_start == [{}] * 3
    # One reconnect after each failed download.
    assert len(serving.shell.opened_at) == 2
    assert run.collected["out"] == _EXPECTED.tobytes()


def test_download_that_keeps_failing_fails_the_test_without_running_the_capture_again(tmp_path) -> None:
    """Collection gives up after ``COLLECTION_ATTEMPTS`` failed downloads, each started with the cores already released,
    and the test fails in phase ARTIFACT_COLLECTION. A failed transfer after the capture ran is not a host failure: the
    capture is not submitted again, on this host or the standby, and no host is marked unavailable."""
    resets = [OSError(f"Connection reset by peer ({attempt})") for attempt in range(1, COLLECTION_ATTEMPTS + 1)]
    run = _run_hardware_test(tmp_path, _fleet(tmp_path, transfer_failures=resets))

    failure = _execution_failure(run)
    assert (failure.outcome.phase, failure.outcome.basis) == (
        ExecutionPhase.ARTIFACT_COLLECTION,
        CompletionBasis.REPORTED_SUCCESS,
    )
    assert failure.__cause__ is resets[-1]

    serving = run.fleet.serving
    assert len(serving.shell.captures) == 1
    assert run.fleet.standby.shell.commands == []
    assert serving.transfer.locks_at_start == [{}] * COLLECTION_ATTEMPTS
    assert run.collected == {}
    assert run.fleet.availability() == {_SERVING_HOST: True, _STANDBY_HOST: True}
    assert run.fleet.manager.get_failed_host_count() == 0


def test_a_failed_removal_of_the_attempt_directory_after_success_neither_fails_the_test_nor_reruns_the_capture(
    tmp_path, caplog
) -> None:
    """The capture succeeded and its artifacts were collected, but the connection is lost while the attempt directory is
    removed. The attempt had completed, so that failure is logged and counted and the directory is left on the host,
    rather than taken for a failure of the host: the test passes on the output collected, the capture is not submitted
    again, on this host or the standby, and no host is marked unavailable."""
    with caplog.at_level(logging.WARNING):
        run = _run_hardware_test(tmp_path, _fleet(tmp_path, cleanup_failure=SSHException("Socket is closed")))

    assert (run.inference_error, run.validation_error) == (None, None)
    assert run.collected["out"] == _EXPECTED.tobytes()
    serving = run.fleet.serving
    assert len(serving.shell.captures) == 1
    assert run.fleet.standby.shell.commands == []
    (download,) = serving.timeline.ticks("download")
    (cleanup,) = serving.timeline.ticks("cleanup")
    assert download < cleanup
    attempt_dir = serving.transfer.attempt_dir
    assert attempt_dir is not None and os.path.isdir(attempt_dir)
    assert f"[{_SERVING_HOST}] Removing {attempt_dir} after the attempt completed failed" in caplog.text
    assert _metric_values(run.collector, MetricName.REMOTE_CLEANUP_FAILED_COUNT) == [1]
    assert run.fleet.availability() == {_SERVING_HOST: True, _STANDBY_HOST: True}
    assert run.fleet.manager.get_failed_host_count() == 0


def test_profile_processing_failure_fails_the_test_once_the_output_is_collected(tmp_path) -> None:
    """The capture succeeded, but processing its trace once its cores were released fails, and that fails the test.
    Collection still runs first: the output the capture saved is collected intact, with its trace and its log, to which
    the processing appended why it failed. The capture is not submitted again."""
    run = _run_hardware_test(tmp_path, _fleet(tmp_path, profile_processing_fails=True))

    failure = _execution_failure(run)
    assert (failure.outcome.phase, failure.outcome.basis) == (
        ExecutionPhase.POST_LOCK,
        CompletionBasis.REPORTED_SUCCESS,
    )
    assert isinstance(failure.__cause__, RemoteExecutionException)

    serving = run.fleet.serving
    assert len(serving.shell.captures) == 1
    assert run.fleet.standby.shell.commands == []
    (released,) = serving.timeline.ticks("release")
    (post_lock,) = serving.timeline.ticks("post_lock")
    (download,) = serving.timeline.ticks("download")
    assert released < post_lock < download
    assert serving.transfer.locks_at_start == [{}]
    assert set(run.collected) == {"out", _TRACE, _LOG, _SESSION}
    assert run.collected["out"] == _EXPECTED.tobytes()
    assert _CONVERSION_ERROR in run.collected[_LOG].decode()
