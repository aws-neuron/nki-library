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
"""A multi-node hardware test from its hold budget to its validation, through the host manager and a four-host
deployment.

The test's world of 256 ranks at LNC2 takes every physical core of four 128-core trn2 hosts, so it runs on a whole
multi-node deployment. ``Orchestrator._run_inference`` resolves the test's hardware-hold budget, claims a deployment from
the host-state store, checks each host's architecture, joins every host's core queue, sends each host only the inputs of
the ranks it runs and hands the group one inference request. Every host locks its cores for that budget. Once all of
them are committed, each host's capture is rendered as its part of the world under one deadline that fits in the lease
that ends first, and every capture is submitted once, all of them before any result is awaited. The capture counts as
completed when every host reports success or, when results were lost and no host reported a failure, when every
artifact each of those hosts is declared to write is found on it. Every host's cores are released, or left locked until
their lease expires while its capture may still be running, before the profiled host processes its profile and each
host's artifacts are downloaded into a staging directory of its own and merged; validation then compares every rank.
A failure on any host fails the whole test once every host's artifacts that can be collected were, and no capture is
ever submitted again.

The orchestrator, host manager, host-state store, group target, each host's ``SshHost`` and paramiko transport,
``ProfilerCommands``, the lock helper (one per host, on its own temp locks.json), the transfers' archives, the merge and
the output validator run for real. Only the remote side stands in: each host's SSH connection is a local shell over the
host's stand-in filesystem, in which the capture is played by a stand-in explorer that runs the kernel, which doubles
its input, for the workers its command names, on the inputs it names in its working directory. A transfer's archive
command runs in a local shell, the lock helper is reached over a channel that dies with its connection, its rendezvous
checks run on a stand-in network on which every check passes (every port is free, the root listens and every other
host connects to it), and the clock is fake. A second deployment stands by in the fleet, so a request that ran its capture again
would run it there.
"""

import contextlib
import glob
import json
import logging
import os
import re
import shlex
import subprocess
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import fabric2
import numpy as np
import pytest
from invoke import Result
from invoke.exceptions import CommandTimedOut
from paramiko import SSHException

import test.unit.test_host_communication as thc
import test.unit.test_host_management as thm
from test.utils.artifact_merge import MEMBER_STAGING_DIR, ArtifactMergeError, MergeProblem, MergeProblemKind
from test.utils.bir_neff_cache import CachedCompiledKernel
from test.utils.common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    PerRankLazyGoldenGenerator,
    PerRankLazyInputGenerator,
    Platforms,
    ResolvedHost,
    TraceMode,
    ValidationArgs,
)
from test.utils.core_lock_manager import LOCK_EXPIRY_RESOLUTION_SECONDS
from test.utils.exceptions import InferenceException, RemoteExecutionException, ValidationException
from test.utils.host_communication import ParamikoCommunication, SshChannel, SshChannelOpenError
from test.utils.host_management import HostManager, SshHost
from test.utils.host_state import HostRecord, HostState, HostStateStore
from test.utils.inference_execution import (
    CompletionBasis,
    ExecutionFailed,
    ExecutionPhase,
    declared_capture_artifacts,
    rank_output_directory,
)
from test.utils.metrics_collector import IMetricsCollector, MetricName
from test.utils.profiler_utils import CLEANUP_MARGIN_SECONDS, KILL_GRACE_SECONDS, RESPONSE_DELIVERY_ALLOWANCE_SECONDS
from test.utils.scripts import remote_lock_scripts
from test.utils.test_orchestrator import FilesystemArgs, Orchestrator

# A request whose hosts kept waiting on each other would hang; the limit turns that into a failure.
pytestmark = pytest.mark.timeout(60)

# The serving deployment's hosts, in rank order, and the deployment that stands by.
_SERVING = ("node-a", "node-b", "node-c", "node-d")
_STANDBY = ("spare-a", "spare-b", "spare-c", "spare-d")
_LNC = 2
# neuron-ls of a trn2 host: 16 devices of 4 NeuronCores at LNC2, the 128 physical cores its lock helper manages.
_NEURON_LS_REPORT = thm._neuron_ls_stdout(num_devices=16)
_HOST_PHYSICAL_CORES = 128
# Each host runs one rank on each of its logical cores, so the world takes every physical core of the deployment.
_MEMBER_RANKS = _HOST_PHYSICAL_CORES // _LNC
_WORLD = len(_SERVING) * _MEMBER_RANKS
# The test's declared hardware-hold budget.
_HOLD_BUDGET_SECONDS = 45
# Every host's cores are committed in the same second and the captures launch at once, so their deadline is the longest
# that fits in the whole lease: the budget, less the second the lease is counted short for the helper's whole-second
# expiry, the kill grace and the cleanup margin.
_CAPTURE_SECONDS = _HOLD_BUDGET_SECONDS - LOCK_EXPIRY_RESOLUTION_SECONDS - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS
# Each host's controller wait lasts through its capture's remote cutoff, the deadline plus the kill grace, and then for
# the result to arrive.
_CONTROLLER_WAIT_SECONDS = _CAPTURE_SECONDS + KILL_GRACE_SECONDS + RESPONSE_DELIVERY_ALLOWANCE_SECONDS
# The collective address the host state records for the serving deployment's rank-0 host.
_ROOT_ADDRESS = "10.0.0.1"

# The kernel doubles its input `x` into its output `out`.
_X = np.arange(8, dtype=np.float32)
_LOG = "log-infer.txt"
# The trace the profiled host records: of global rank 0, its first worker.
_TRACE = "profile_rank_0.ntff"
# The file post-lock profile processing derives from the trace.
_SESSION = "show_session_0.json"
# What profile processing prints when it cannot read the trace.
_CONVERSION_ERROR = "cannot read the trace"
# Capture command arguments, which end where the statement after the capture starts, and the directory a capture
# command changes into.
_CAPTURE_ARGS = re.compile(r"neuron-explorer capture ([^;)&]*)[;)&]")
_CAPTURE_DIR = re.compile(r"; cd (\S+) && ")
# A download's archive command: the directory it archives and the files it names.
_DOWNLOAD = re.compile(r"tar --ignore-failed-read -czf - -C (\S+) (.+)")
_EXPORT = re.compile(r'export (\w+)="([^"]*)"')

# Captured before any test patches subprocess.Popen, so the stand-in channels can still start one.
_REAL_POPEN = subprocess.Popen


def _ranks_of(member: int) -> range:
    """Global ranks the serving deployment's host of rank ``member`` runs."""
    return range(member * _MEMBER_RANKS, (member + 1) * _MEMBER_RANKS)


def _declared(member: int) -> frozenset[str]:
    """What host ``member``'s capture is declared to write: its ranks' outputs and, on the profiled host 0, the trace."""
    return declared_capture_artifacts(["out"], _ranks_of(member), 1, False, [_TRACE] if member == 0 else []).required


def _merged() -> set[str]:
    """What a completed capture leaves in the local artifact directory once its hosts' downloads merged: every rank's
    output, and the profiled host's log, trace and post-lock summary at the top; each host's own log in its staging
    directory."""
    return (
        {f"{rank_output_directory(rank)}/out" for rank in range(_WORLD)}
        | {_LOG, _TRACE, _SESSION}
        | {f"{MEMBER_STAGING_DIR}/{member}/{_LOG}" for member in range(len(_SERVING))}
    )


def _rank_input(*, rank_id: int) -> dict[str, np.ndarray]:
    """Rank ``rank_id``'s own input ``x``."""
    return {"x": _X + rank_id}


def _rank_golden(*, rank_id: int) -> dict[str, np.ndarray]:
    """Rank ``rank_id``'s own golden ``out``."""
    return {"out": 2 * (_X + rank_id)}


def _shared_value_golden(*, rank_id: int) -> dict[str, np.ndarray]:
    """Rank ``rank_id``'s golden ``out`` when every rank ran the shared input: the same value for every rank."""
    return {"out": 2 * _X}


def _kernel_function(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which inference never calls."""


@dataclass(frozen=True)
class _Inputs:
    """How the kernel's input spans the world: one input every rank shares, or with ``per_rank`` an input of each
    rank's own. The golden is each rank's own either way, as a multi-node request requires; with a shared input every
    rank's golden is the same value."""

    per_rank: bool

    def output(self, rank: int) -> bytes:
        """What rank ``rank``'s output ``out`` holds when the kernel ran on its input."""
        return (2 * (_X + rank if self.per_rank else _X)).tobytes()

    def payload(self, member: int) -> set[str]:
        """The files host ``member``'s working directory receives: the NEFF and the inputs of its ranks, which with
        per-rank inputs are its ranks' tensors and the manifest listing them."""
        if not self.per_rank:
            return {"file.neff", "inp-x-000.bin"}
        return {"file.neff", f"member{member}_inputs.txt", *(f"inp-x-rank{rank}.bin" for rank in _ranks_of(member))}

    def kernel(self, collector: IMetricsCollector) -> KernelArgs:
        """The kernel of the 256-rank world at LNC2 with this input and golden and the declared hold budget, bound to
        ``collector`` as the orchestrator binds the kernels it executes."""
        kernel_input: dict[str, Any] | PerRankLazyInputGenerator
        if self.per_rank:
            kernel_input = PerRankLazyInputGenerator(generator=_rank_input)
            golden = PerRankLazyGoldenGenerator(generator=_rank_golden, output_keys=["out"])
        else:
            kernel_input = {"x": _X}
            golden = PerRankLazyGoldenGenerator(generator=_shared_value_golden, output_keys=["out"])
        return KernelArgs(
            kernel_func=_kernel_function,
            compiler_input=CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=_LNC),
            kernel_input=kernel_input,
            validation_args=ValidationArgs(golden_output=golden),
            inference_args=InferenceArgs(collective_ranks=_WORLD, hold_budget_seconds=_HOLD_BUDGET_SECONDS),
            collector=collector,
        )


_SHARED = _Inputs(per_rank=False)
_PER_RANK = _Inputs(per_rank=True)
_EITHER_INPUTS = pytest.mark.parametrize(
    "inputs", [_SHARED, _PER_RANK], ids=["input_every_rank_shares", "input_of_each_rank"]
)


@dataclass(frozen=True)
class _CaptureScript:
    """How one host's capture plays, beyond running the kernel for its workers.

    Attributes:
        ends: How the capture's call ends: the exit status it reports, or how its result is lost (see
            ``_ScriptedCaptureHost``).
        wrong: Global ranks whose output the capture writes wrong.
        partly_written: Global ranks whose output the capture writes only the first half of.
        unwritten: Global ranks whose output the capture never writes.
        also_writes: Global ranks of another host whose output directory the capture writes and reports too.
        unreachable_after: Whether the host can never be reached again once its capture's result is lost.
        removal_fails: Whether the connection to the host is lost while a directory on it is removed, and stays lost.
    """

    ends: int | BaseException | thc._ClosedChannel = 0
    wrong: frozenset[int] = frozenset()
    partly_written: frozenset[int] = frozenset()
    unwritten: frozenset[int] = frozenset()
    also_writes: tuple[int, ...] = ()
    unreachable_after: bool = False
    removal_fails: bool = False


def _worker_inputs(args: list[str], working_dir: Path, workers: int) -> list[dict[str, str]]:
    """Each worker's input files by input name: from the manifest ``--multi-input`` names, whose row j lists worker
    j's, or else from the name and file pairs that end the arguments, which every worker shares."""
    if "--multi-input" in args:
        manifest = working_dir / args[args.index("--multi-input") + 1]
        rows = [line.split() for line in manifest.read_text().splitlines() if line.strip()]
    else:
        last_option = max(index for index, arg in enumerate(args) if arg.startswith("--"))
        rows = [args[last_option + 1 :]] * workers
    assert len(rows) == workers, f"the capture's inputs list {len(rows)} workers, but it runs {workers}"
    return [dict(zip(row[::2], row[1::2], strict=True)) for row in rows]


def _play_capture(command: str, working_dir: Path, script: _CaptureScript) -> tuple[dict[str, bytes], str]:
    """Play the explorer capture in ``command`` as the stand-in explorer does, in ``working_dir``.

    The capture runs the workers its collective arguments give it: worker j has global rank start id + j, reads its
    input ``x`` from the file its inputs name and saves twice that as ``out`` in its rank's output directory, then
    reports saving it. A profiled capture also records the trace of its first worker. ``script`` says what the capture
    writes otherwise. What it prints is its log too, which its command writes there.

    Returns:
        The files the capture writes, by path in ``working_dir``, and what it prints.
    """
    match = _CAPTURE_ARGS.search(command)
    assert match is not None, f"no explorer capture in {command}"
    args = match.group(1).split()
    layout = {
        name: value for name, _, value in (arg.partition("=") for arg in args if arg.startswith("--collectives-"))
    }
    first_rank = int(layout["--collectives-worker-start-id"])
    workers = int(layout["--collectives-workers-per-node"])
    outputs: dict[int, bytes] = {}
    for worker, inputs in enumerate(_worker_inputs(args, working_dir, workers)):
        rank = first_rank + worker
        out = 2 * np.fromfile(working_dir / inputs["x"], dtype=np.float32)
        data = (out + 1 if rank in script.wrong else out).tobytes()
        if rank in script.partly_written:
            data = data[: len(data) // 2] + bytes(len(data) - len(data) // 2)
        if rank not in script.unwritten:
            outputs[rank] = data
    for rank in script.also_writes:
        outputs[rank] = outputs[first_rank]
    printed = "".join(f'saved output "out" as "{rank_output_directory(rank)}/out"\n' for rank in outputs)
    files = {f"{rank_output_directory(rank)}/out": data for rank, data in outputs.items()}
    if "--collectives-profile-id" in layout:
        files[f"profile_rank_{first_rank}.ntff"] = b"stand-in trace"
    files[_LOG] = printed.encode()
    return files, printed


class _MemberShell(thm._InferenceHost):
    """A host's shell, as its SSH connection reaches it.

    Commands run in a local shell over the host's stand-in filesystem, except for two. Creating a virtual environment
    lays down only the activation script the other commands source. The capture is played by
    ``_play_capture`` with ``script`` in the directory its command changes into, and its call then ends as
    ``script.ends`` says, at once. Post-lock profile processing and each directory removal are stamped on the timeline
    as they arrive, and with ``script.removal_fails`` the connection is lost during a removal, which fails. While the
    connection is lost every command fails, and is still recorded.
    """

    def __init__(self, root: Path, timeline: thm._Timeline, script: _CaptureScript) -> None:
        super().__init__(
            root / "shell",
            timeline,
            ends=script.ends,
            takes_seconds=0.0,
            unreachable_after=script.unreachable_after,
        )
        self._script = script
        # Files in the capture's working directory when it arrived, before it wrote anything.
        self.prepared_at_capture: set[str] = set()

    @property
    def presence_checks(self) -> list[thc._SentCommand]:
        """Capture-artifact presence checks the host received."""
        return [sent for sent in self.commands if thm._is_presence_check(sent.command)]

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if self.connection_lost:
            return super().run(command, hide=hide, warn=warn, timeout=timeout)
        if thm._CAPTURE_INVOCATION in command:
            match = _CAPTURE_DIR.search(command)
            assert match is not None, f"the capture does not say where it runs: {command}"
            working_dir = Path(match.group(1))
            self.prepared_at_capture = thm._files_under(working_dir)
            files, printed = _play_capture(command, working_dir, self._script)
            thc._write_files(working_dir, files)
            # As the PTY the connection runs commands on delivers it.
            self._reports = printed.replace("\n", "\r\n")
        elif (venv := re.fullmatch(r"python3 -m venv (\S+)", command)) is not None:
            command = f"mkdir -p {venv.group(1)}/bin && : > {venv.group(1)}/bin/activate"
        elif " show-session " in command:
            self._timeline.stamp("post_lock")
        elif command.startswith("rm -rf "):
            self._timeline.stamp("cleanup")
            if self._script.removal_fails:
                # The connection drops as the removal arrives: the removal fails, and so does whatever follows it.
                self._failure = SSHException("Socket is closed")
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


class _LocalPipeChannel(SshChannel):
    """An exec channel whose command runs in a local shell, so it acts on local files: what is sent is the command's
    input, what is received its output, and the exit status is the command's."""

    def __init__(self, command: str) -> None:
        self._process = _REAL_POPEN(["bash", "-c", command], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        stdin, stdout = self._process.stdin, self._process.stdout
        assert stdin is not None and stdout is not None, "stdin=PIPE and stdout=PIPE were requested"
        self._stdin, self._stdout = stdin, stdout

    def recv(self, n: int) -> bytes:
        return os.read(self._stdout.fileno(), n)

    def settimeout(self, seconds: float | None) -> None:
        pass

    def send(self, data: bytes | memoryview) -> int:
        return self._stdin.write(data)

    def sendall(self, data: bytes) -> None:
        self._stdin.write(data)

    def shutdown_write(self) -> None:
        self._stdin.close()

    def recv_exit_status(self) -> int:
        return self._process.wait()

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self._stdin.close()
        self._stdout.close()
        self._process.wait()


@dataclass(frozen=True)
class _Download:
    """One download from a host: the files it named, and the core locks in force on the host as it started."""

    files: tuple[str, ...]
    locks: dict[str, int]


class _MemberTransport(ParamikoCommunication):
    """The paramiko transport to a host whose shell is ``shell``: commands run over that connection, and every exec
    channel, which carries a file transfer, runs its command in a local shell too.

    No channel opens while the connection is lost. Each download is stamped on the timeline as it starts and recorded
    with the core locks in force on the host then.
    """

    def __init__(self, shell: _MemberShell, alias: str, timeline: thm._Timeline, locks_json: str) -> None:
        super().__init__("/tmp/fake_ssh_config", alias)
        self._connection = cast(fabric2.Connection, shell)
        self._shell = shell
        self._timeline = timeline
        self._locks_json = locks_json
        self.downloads: list[_Download] = []

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:  # noqa: ARG002
        if self._shell.connection_lost:
            raise SshChannelOpenError(f"Failed to open channel for: {command}")
        if (download := _DOWNLOAD.fullmatch(command)) is not None:
            self._timeline.stamp("download")
            self.downloads.append(_Download(tuple(download.group(2).split()), thm._core_locks(self._locks_json)))
        return _LocalPipeChannel(command)


@dataclass(frozen=True)
class _Member:
    """One host of the fleet: the ``SshHost`` the host manager serves it as, and the stand-ins it is reached through."""

    host: SshHost
    shell: _MemberShell
    helper: thm._LockHelperOverConnection
    transport: _MemberTransport
    locks_json: str
    # The core locks in force when the capture arrived (core: lock expiry); empty until it does.
    locks_at_capture: dict[str, int] = field(default_factory=dict)

    @contextlib.contextmanager
    def wired(self) -> Iterator[None]:
        """Reach the host's lock helper through its stand-in."""
        with patch.object(self.host, "_get_remote_executor", return_value=self.helper):
            yield

    def core_locks(self) -> dict[str, int]:
        """The core locks in the host's locks.json now."""
        return thm._core_locks(self.locks_json)

    def helper_events(self, name: str) -> list[dict]:
        """The events named ``name`` that the host's lock helper logged, oldest first."""
        events: list[dict] = []
        for log in sorted(glob.glob(os.path.join(os.path.dirname(self.locks_json), "events-*.log"))):
            with open(log) as f:
                events.extend(json.loads(line) for line in f if line.strip())
        return [event for event in events if event["event"] == name]

    @property
    def released(self) -> bool:
        """Whether the host's cores were released: its lock helper logged one release and holds none of them."""
        return len(self.helper_events("RELEASE")) == 1 and self.core_locks() == {}

    @property
    def left_to_expire(self) -> bool:
        """Whether the host's cores were left locked until their lease expires: still locked as while its capture ran,
        with no release logged."""
        return self.helper_events("RELEASE") == [] and self.core_locks() == self.locks_at_capture != {}


def _member(root: Path, alias: str, tools: Path, timeline: thm._Timeline, script: _CaptureScript) -> _Member:
    """Host ``alias``, with its stand-in filesystem under ``root``, its 128 physical cores free and ``tools`` installed,
    whose capture plays as ``script`` says."""
    root.mkdir()
    locks_json = str(root / "locks.json")
    Path(locks_json).write_text(json.dumps({"version": 3, "physical_neuron_cores_lock_timeout": {}}))
    shell = _MemberShell(root, timeline, script)
    helper = thm._LockHelperOverConnection(
        thm._HelperExecutor(str(remote_lock_scripts.__file__), str(root / "atomic_lock"), locks_json), shell, timeline
    )
    transport = _MemberTransport(shell, alias, timeline, locks_json)
    host = thm._make_ssh_host(root, total_physical_cores=_HOST_PHYSICAL_CORES, ssh_alias=alias)
    host._comm = transport
    # The host's tools, and the directory under which it prepares each attempt, are on its stand-in filesystem.
    host.neuron_ls_path = str(tools / "neuron-ls")
    host.remote_base_path = str(root / "attempts")
    member = _Member(host, shell, helper, transport, locks_json)
    shell.on_capture = lambda: member.locks_at_capture.update(member.core_locks())
    return member


def _stand_in_tools(directory: Path, *, profile_processing_fails: bool) -> Path:
    """The Neuron tools every host has, in ``directory``: a neuron-ls reporting ``_NEURON_LS_REPORT``, and a
    neuron-explorer that only processes profiles and, with ``profile_processing_fails``, cannot read the trace. Captures
    never reach it: each host's shell plays them. Returns ``directory``."""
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


def _deployment(deployment_id: str, aliases: tuple[str, ...], subnet: str, depth: int) -> list[HostRecord]:
    """The host-state rows of four-host deployment ``deployment_id``: its hosts ``aliases`` in rank order, each with its
    128 physical cores and the collective address ``{subnet}.{rank + 1}``, ``depth`` physical cores of each reserved."""
    return [
        HostRecord(
            resolved=ResolvedHost(
                ssh_host=alias,
                host_type=Platforms.TRN2,
                num_physical_cores=_HOST_PHYSICAL_CORES,
                logical_host_id=deployment_id,
                logical_host_rank=rank,
                logical_host_size=len(aliases),
                collective_address=f"{subnet}.{rank + 1}",
            ),
            work_queue_depth=depth,
        )
        for rank, alias in enumerate(aliases)
    ]


@dataclass(frozen=True)
class _Fleet:
    """The deployments a test can be served by, the host manager serving them from the host-state store, the timeline
    every stand-in stamps, and the hosts' tools."""

    manager: HostManager
    members: tuple[_Member, ...]  # the serving deployment's hosts, in rank order
    standby: tuple[_Member, ...]
    timeline: thm._Timeline
    tools: Path

    @contextlib.contextmanager
    def wired(self) -> Iterator[None]:
        """Reach every host through its stand-ins, with the hosts, their lock helpers and the controller's threads on
        one fake clock without poll jitter."""
        with thm._on_fake_time(thm._SharedClock(thm._REALISTIC_EPOCH)), contextlib.ExitStack() as stack:
            for member in (*self.members, *self.standby):
                stack.enter_context(member.wired())
            yield

    def captures(self) -> dict[str, int]:
        """How many captures each host received."""
        return {member.host.get_host_id(): len(member.shell.captures) for member in (*self.members, *self.standby)}

    def standby_untouched(self) -> bool:
        """Whether no command and no lock call reached any host of the standby deployment."""
        return all(member.shell.commands == [] and member.helper.helper.calls == 0 for member in self.standby)

    def bookkeeping(self) -> dict[str, tuple[bool, int]]:
        """Each host's availability and reserved physical cores in the host-state store."""
        state = self.manager.state_store.read()
        assert state is not None
        return {rec.resolved.ssh_host: (rec.available, rec.work_queue_depth) for rec in state.hosts}


# Each host's capture once, on the serving deployment only.
_ONE_CAPTURE_EACH = {**dict.fromkeys(_SERVING, 1), **dict.fromkeys(_STANDBY, 0)}
# The host-state store once the request ended: no host marked unavailable, and only the standby deployment's prior
# reservation left.
_SETTLED = {**dict.fromkeys(_SERVING, (True, 0)), **dict.fromkeys(_STANDBY, (True, 1))}


def _fleet(
    tmp_path: Path, *, scripts: Mapping[int, _CaptureScript] | None = None, profile_processing_fails: bool = False
) -> _Fleet:
    """The serving deployment, whose host of rank k plays its capture as ``scripts[k]`` says (by default running the
    kernel for its workers and reporting success), and the standby deployment, on each of whose hosts another request
    already holds a core, so the serving deployment is claimed first. Every host has the stand-in tools."""
    tools = _stand_in_tools(tmp_path / "neuron_tools", profile_processing_fails=profile_processing_fails)
    timeline = thm._Timeline()
    members = tuple(
        _member(tmp_path / alias, alias, tools, timeline, (scripts or {}).get(rank, _CaptureScript()))
        for rank, alias in enumerate(_SERVING)
    )
    standby = tuple(_member(tmp_path / alias, alias, tools, timeline, _CaptureScript()) for alias in _STANDBY)
    state_dir = tmp_path / "host_state"
    state_dir.mkdir()
    store = HostStateStore(str(state_dir))
    # The host-state file as the controller recorded both deployments.
    rows = [*_deployment("dep-serving", _SERVING, "10.0.0", 0), *_deployment("dep-standby", _STANDBY, "10.0.1", 1)]
    store._update(lambda _state: HostState(hosts=rows))
    manager = HostManager(
        state_store=store,
        neuron_installation_path=str(tools),
        ssh_config_path=str(tmp_path / "ssh_config"),
        testrun_uid="test-run",
        needs_local_host=False,
    )
    manager.target_hosts.update({member.host.get_host_id(): member.host for member in (*members, *standby)})
    return _Fleet(manager, members, standby, timeline, tools)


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
class _GroupTestRun:
    """One hardware test of the kernel on the fleet, past its compilation: what inference returned or raised, what was
    collected, and what validation raised."""

    artifact_dir: str | None  # what inference returned; None when it raised
    inference_error: InferenceException | None
    validation_error: ValidationException | None  # None also when validation did not run
    collected: dict[str, bytes]  # files in the local inference artifact directory once inference ended, with content
    fleet: _Fleet
    collector: thm._RecordingCollector
    test_dir: Path

    @property
    def infer_dir(self) -> Path:
        """The local inference artifact directory."""
        return self.test_dir / INF_ARTIFACT_DIR_NAME

    def staged(self) -> list[str]:
        """The staging directories the hosts' downloads are kept in, by host rank."""
        return sorted(os.listdir(self.infer_dir / MEMBER_STAGING_DIR))

    def validated_ranks(self) -> list[int]:
        """The ranks validation compared, in order, as its log lists them."""
        log = (self.infer_dir / "log-validate.txt").read_text()
        return [int(rank) for rank in re.findall(r"^Validating rank (\d+)$", log, flags=re.MULTILINE)]


def _run_group_test(tmp_path: Path, fleet: _Fleet, inputs: _Inputs = _PER_RANK) -> _GroupTestRun:
    """Run the hardware test of the kernel with ``inputs`` on ``fleet`` as the orchestrator executes it: check the
    request before its kernel is compiled, then dump its inputs, run inference, rename its outputs and, when inference
    returned, validate them."""
    collector = thm._RecordingCollector("test_collective")
    test_dir = tmp_path / "test_collective"
    test_dir.mkdir()
    orchestrator = _orchestrator(fleet, test_dir, collector)
    kernel = inputs.kernel(collector)
    artifact_dir: str | None = None
    inference_error: InferenceException | None = None
    validation_error: ValidationException | None = None
    with fleet.wired():
        orchestrator._reject_unsupported_request(kernel)
        input_files = orchestrator.__dump_kernel_inputs__(str(test_dir), kernel)
        try:
            artifact_dir = orchestrator._run_inference(kernel, input_files)
        except InferenceException as e:
            inference_error = e
        infer_dir = test_dir / INF_ARTIFACT_DIR_NAME
        collected = {name: (infer_dir / name).read_bytes() for name in thm._files_under(infer_dir)}
        if artifact_dir is not None:
            orchestrator._rename_neff_outputs_to_python_names(
                artifact_dir, orchestrator._kernel_output_names(kernel), kernel.inference_args
            )
            try:
                orchestrator._run_validation(kernel, artifact_dir)
            except ValidationException as e:
                validation_error = e
    return _GroupTestRun(artifact_dir, inference_error, validation_error, collected, fleet, collector, test_dir)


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


def _execution_failure(run: _GroupTestRun) -> ExecutionFailed:
    """The attempt's failure that inference raised."""
    assert isinstance(run.inference_error, ExecutionFailed), f"inference raised {run.inference_error!r}"
    return run.inference_error


def _capture_env(command: str) -> dict[str, str]:
    """The environment the capture command exports."""
    return dict(_EXPORT.findall(command))


def _physical_cores_running(command: str) -> set[str]:
    """Physical cores, as locks.json names them, behind the logical cores made visible to the capture in ``command``:
    two per logical core at LNC 2."""
    visible = _capture_env(command)["NEURON_RT_VISIBLE_CORES"]
    return {str(2 * int(core) + half) for core in visible.split(",") for half in range(2)}


def _event_counts(timeline: thm._Timeline) -> dict[str, int]:
    """How many releases, post-lock processings, downloads and directory removals the timeline holds."""
    return {event: len(timeline.ticks(event)) for event in ("release", "post_lock", "download", "cleanup")}


def _released_before_anything_else(timeline: thm._Timeline) -> bool:
    """Whether there were releases and later events, and every release came before any post-lock processing and any
    download."""
    releases, later = timeline.ticks("release"), timeline.ticks("post_lock") + timeline.ticks("download")
    return bool(releases and later) and max(releases) < min(later)


@_EITHER_INPUTS
def test_every_host_runs_its_part_of_the_world_once_inside_its_lease_and_every_rank_validates(
    tmp_path, inputs: _Inputs
) -> None:
    """The test's 45 s budget, shorter than the 60 s default, is the lock committed on every core of the serving
    deployment's four hosts; the standby deployment is never contacted. Each host is sent only the files of the ranks it
    runs and runs its capture once, on the cores it locked, as its part of the world rooted at the rank-0 host's
    collective address, under the one deadline that fits in the leases, cut on the host as it starts to the time left
    before its own lock's expiry. Once every host reported success, every host's cores are released before the
    profiled host processes its profile and the downloads start; the hosts' working directories are removed only after
    the downloads. The downloads merge into the layout a single-host capture leaves, and validation compares every
    rank, each matching."""
    run = _run_group_test(tmp_path, _fleet(tmp_path), inputs)

    assert (run.inference_error, run.validation_error) == (None, None)
    assert run.artifact_dir == str(run.infer_dir)
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()
    assert _metric_values(run.collector, MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [_HOLD_BUDGET_SECONDS]

    members = run.fleet.members
    root_endpoints = set()
    for rank, member in enumerate(members):
        (capture,) = member.shell.captures
        (commit,) = member.helper_events("COMMIT")
        lock_expiry = commit["ts"] + _HOLD_BUDGET_SECONDS
        assert len(member.locks_at_capture) == _HOST_PHYSICAL_CORES
        assert set(member.locks_at_capture.values()) == {lock_expiry}
        assert _physical_cores_running(capture.command) == set(member.locks_at_capture)
        assert thm._capture_deadline(capture.command) == (KILL_GRACE_SECONDS, _CAPTURE_SECONDS)
        assert thm._capture_lock_expiry(capture.command) == lock_expiry
        assert capture.timeout == _CONTROLLER_WAIT_SECONDS
        env = _capture_env(capture.command)
        assert (env["NEURON_GLOBAL_TOPOID"], env["NEURON_GLOBAL_TOPOID0_HOST"]) == (str(rank), _ROOT_ADDRESS)
        root_endpoints.add(env["NEURON_RT_ROOT_COMM_ID"])
        assert member.shell.prepared_at_capture == inputs.payload(rank) | {".venv/bin/activate"}
        assert member.shell.presence_checks == []
    (root_endpoint,) = root_endpoints
    assert root_endpoint.startswith(f"{_ROOT_ADDRESS}:")

    timeline = run.fleet.timeline
    assert _event_counts(timeline) == {"release": 4, "post_lock": 1, "download": 4, "cleanup": 4}
    assert _released_before_anything_else(timeline)
    assert max(timeline.ticks("post_lock")) < min(timeline.ticks("download"))
    assert max(timeline.ticks("download")) < min(timeline.ticks("cleanup"))
    assert [member.transport.downloads[0].locks for member in members] == [{}] * 4
    assert [member.released for member in members] == [True] * 4
    assert not any(os.path.exists(cast(str, member.host.remote_full_path)) for member in members)

    assert set(run.collected) == _merged()
    assert all(run.collected[f"{rank_output_directory(rank)}/out"] == inputs.output(rank) for rank in range(_WORLD))
    assert run.validated_ranks() == list(range(_WORLD))
    assert thm._phase_counts(run.collector) == _counts(recovered=[0], failed_members=[0], unconfirmed=[])
    assert _metric_values(run.collector, MetricName.OUTPUT_COVERAGE_RANK_COUNT) == [_WORLD]
    assert thm._release_failures(run.collector) == []
    assert run.fleet.bookkeeping() == _SETTLED


@_EITHER_INPUTS
def test_a_wrong_output_of_a_rank_another_host_ran_fails_validation_naming_that_rank(tmp_path, inputs: _Inputs) -> None:
    """Rank 130, run by the host of rank 2, saved a wrong output while every host reported success. Validation compares
    every rank against its own golden, and fails naming rank 130 alone."""
    run = _run_group_test(tmp_path, _fleet(tmp_path, scripts={2: _CaptureScript(wrong=frozenset({130}))}), inputs)

    assert run.inference_error is None
    assert isinstance(run.validation_error, ValidationException)
    assert "Validation failed for ['rank130:out']" in str(run.validation_error)
    assert run.collected[f"{rank_output_directory(130)}/out"] != inputs.output(130)
    assert run.staged() == ["0", "1", "2", "3"]
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()


def test_a_lost_result_with_its_artifacts_present_releases_every_host_first_and_validation_then_judges_them(
    tmp_path,
) -> None:
    """The connection to the host of rank 2 drops before its capture's result arrives, while the other hosts report
    success. Its capture had written every output it is declared to write, none of which was there before it ran, so it
    counts as completed without its exit status: it is not submitted again, and only that host is checked. Every host's
    cores are released, that one's over a fresh channel since the lock helper's died with the connection, before the
    profile is processed and the downloads start; that host's declared artifacts are downloaded in place of the outputs
    its lost result would have reported. Presence vouches for nothing more: validation, which runs once all that is
    done, fails on the output of rank 150 that the capture wrote only half of."""
    script = _CaptureScript(ends=SSHException("Socket is closed"), partly_written=frozenset({150}))
    run = _run_group_test(tmp_path, _fleet(tmp_path, scripts={2: script}))

    assert run.inference_error is None
    assert run.artifact_dir == str(run.infer_dir)
    assert isinstance(run.validation_error, ValidationException)
    assert "Validation failed for ['rank150:out']" in str(run.validation_error)
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()

    members = run.fleet.members
    assert not members[2].shell.prepared_at_capture & _declared(2)
    assert [bool(member.shell.presence_checks) for member in members] == [False, False, True, False]
    assert thm._phase_counts(run.collector) == _counts(recovered=[1], failed_members=[0], unconfirmed=[])
    assert _event_counts(run.fleet.timeline) == {"release": 4, "post_lock": 1, "download": 4, "cleanup": 4}
    assert _released_before_anything_else(run.fleet.timeline)
    assert [member.released for member in members] == [True] * 4
    assert [member.helper.failed for member in members] == [[], [], ["release"], []]
    assert [member.transport.downloads[0].locks for member in members] == [{}] * 4
    assert _declared(2) <= set(members[2].transport.downloads[0].files)
    assert set(run.collected) == _merged()
    assert run.staged() == ["0", "1", "2", "3"]


def test_every_result_lost_with_every_artifact_present_completes_without_any_host_reporting_success(tmp_path) -> None:
    """No host's result arrives: two connections drop, one channel closes without an exit status and one controller
    wait expires, which the stand-in reports as soon as its capture has played. No host reported a failure and every
    host's declared artifacts are found on it, so the capture counts as completed without any host having reported
    success. Every host's cores are released before anything else, and validation passes on what was collected."""
    wait_expired = CommandTimedOut(Result(command="capture"), timeout=_CONTROLLER_WAIT_SECONDS)
    scripts = {
        0: _CaptureScript(ends=SSHException("Socket is closed")),
        1: _CaptureScript(ends=thc._ClosedChannel("capture output\r\n")),
        2: _CaptureScript(ends=wait_expired),
        3: _CaptureScript(ends=SSHException("Connection reset by peer")),
    }
    run = _run_group_test(tmp_path, _fleet(tmp_path, scripts=scripts))

    assert (run.inference_error, run.validation_error) == (None, None)
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()

    members = run.fleet.members
    assert all(member.shell.presence_checks for member in members)
    assert thm._phase_counts(run.collector) == _counts(recovered=[1], failed_members=[0], unconfirmed=[])
    assert _event_counts(run.fleet.timeline) == {"release": 4, "post_lock": 1, "download": 4, "cleanup": 4}
    assert _released_before_anything_else(run.fleet.timeline)
    assert [member.released for member in members] == [True] * 4
    # An expired wait leaves the connection, and so the lock helper's channel, usable; a lost connection does not.
    assert [member.helper.failed for member in members] == [["release"], ["release"], [], ["release"]]
    assert set(run.collected) == _merged()
    assert run.validated_ranks() == list(range(_WORLD))


def test_a_missing_artifact_fails_the_whole_test_and_only_that_host_keeps_its_cores_locked(tmp_path, caplog) -> None:
    """The host of rank 1 loses its result, and its capture never wrote rank 70's output; every other host reports
    success. A missing declared artifact fails the whole test: no capture is submitted again, on any host of either
    deployment. That host's capture may still be running, so its cores stay locked in its locks.json under the
    committed lease, through the download of its diagnostics, for the lease to expire on its own, and that unconfirmed
    stop is logged as an operational error and counted. Every other host's cores are released. Nothing is processed
    after the lock, every host's download stays staged apart, unmerged, and no host is marked unavailable."""
    script = _CaptureScript(ends=SSHException("Socket is closed"), unwritten=frozenset({70}))
    with caplog.at_level(logging.ERROR):
        run = _run_group_test(tmp_path, _fleet(tmp_path, scripts={1: script}))

    outcome = _execution_failure(run).outcome
    assert (outcome.phase, outcome.basis) == (ExecutionPhase.RECOVERY, CompletionBasis.FAILED)
    assert (outcome.recovered_members, outcome.unconfirmed_members) == ((), (1,))
    assert outcome.primary_cause is not None and f"{rank_output_directory(70)}/out" in outcome.primary_cause
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()

    members = run.fleet.members
    assert [member.released for member in members] == [True, False, True, True]
    assert members[1].left_to_expire
    (commit,) = members[1].helper_events("COMMIT")
    assert set(members[1].locks_at_capture.values()) == {commit["ts"] + _HOLD_BUDGET_SECONDS}
    assert [member.transport.downloads[0].locks for member in members] == [{}, members[1].locks_at_capture, {}, {}]
    assert thm._phase_counts(run.collector) == _counts(recovered=[0], failed_members=[1], unconfirmed=[1])
    assert "[node-b] Capture outcome unconfirmed; leaving cores" in caplog.text

    assert _event_counts(run.fleet.timeline) == {"release": 3, "post_lock": 0, "download": 4, "cleanup": 4}
    assert sorted(os.listdir(run.infer_dir)) == [MEMBER_STAGING_DIR]
    assert run.staged() == ["0", "1", "2", "3"]
    assert run.fleet.bookkeeping() == _SETTLED


def test_a_host_that_cannot_be_reached_again_fails_the_test_without_its_capture_running_anywhere_again(
    tmp_path, caplog
) -> None:
    """The host of rank 2 loses its capture's result and can never be reached again, so whether its capture wrote its
    artifacts cannot be established: the test fails as an unresolved recovery, not on a missing artifact. That host's
    capture may still be running, so its cores stay locked until their lease expires, while every other host's are
    released. The other hosts' downloads stay staged, and the download that could not reach the host is noted on the
    failure. Removing that host's working directory fails too, which is logged and noted on the failure rather than
    raised in its place: the request ends with its own failure, its capture is not run again on the standby
    deployment, and no host is marked unavailable."""
    script = _CaptureScript(ends=SSHException("Socket is closed"), unreachable_after=True)
    with caplog.at_level(logging.WARNING):
        run = _run_group_test(tmp_path, _fleet(tmp_path, scripts={2: script}))

    failure = _execution_failure(run)
    outcome = failure.outcome
    assert (outcome.phase, outcome.basis) == (ExecutionPhase.RECOVERY, CompletionBasis.UNKNOWN)
    assert (outcome.recovered_members, outcome.unconfirmed_members) == ((), (2,))
    assert (
        outcome.primary_cause is not None
        and "recovery check could not reach member 2 (node-c)" in outcome.primary_cause
    )
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()

    members = run.fleet.members
    assert [member.released for member in members] == [True, True, False, True]
    assert members[2].left_to_expire
    assert thm._phase_counts(run.collector) == _counts(recovered=[0], failed_members=[1], unconfirmed=[1])
    # Nothing reaches the unreachable host after its capture: no release, download or removal.
    assert _event_counts(run.fleet.timeline) == {"release": 3, "post_lock": 0, "download": 3, "cleanup": 3}
    assert _released_before_anything_else(run.fleet.timeline)
    assert [len(member.transport.downloads) for member in members] == [1, 1, 0, 1]
    # The download that could not reach the host collected nothing into its staging directory.
    assert run.staged() == ["0", "1", "2", "3"]
    assert [name for name in run.collected if name.startswith(f"{MEMBER_STAGING_DIR}/2/")] == []
    working_dir = cast(str, members[2].host.remote_full_path)
    notes = getattr(failure, "__notes__", [])
    assert ["member 2 (node-c)" in note for note in notes] == [True, False]
    assert working_dir in notes[1]
    assert f"[node-c] Removing {working_dir}" in caplog.text
    assert run.fleet.bookkeeping() == _SETTLED


def test_a_reported_capture_failure_fails_the_whole_test_without_checking_any_artifacts(tmp_path) -> None:
    """The host of rank 3 reports its capture exited 1, although it wrote every artifact it is declared to write. A
    reported failure is never masked by the files left behind: no host's artifacts are checked, and no capture is
    submitted again. Every capture stopped, so every host's cores are released before the downloads, which stay staged
    apart for diagnosis. Nothing is processed after the lock, and no host is marked unavailable."""
    run = _run_group_test(tmp_path, _fleet(tmp_path, scripts={3: _CaptureScript(ends=1)}))

    failure = _execution_failure(run)
    outcome = failure.outcome
    assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
    assert (
        outcome.primary_cause is not None and "member 3 (node-d) capture exited with status 1" in outcome.primary_cause
    )
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()

    members = run.fleet.members
    assert [member.shell.presence_checks for member in members] == [[]] * 4
    assert thm._phase_counts(run.collector) == _counts(recovered=[0], failed_members=[1], unconfirmed=[])
    assert _event_counts(run.fleet.timeline) == {"release": 4, "post_lock": 0, "download": 4, "cleanup": 4}
    assert _released_before_anything_else(run.fleet.timeline)
    assert [member.released for member in members] == [True] * 4
    assert sorted(os.listdir(run.infer_dir)) == [MEMBER_STAGING_DIR]
    assert run.staged() == ["0", "1", "2", "3"]
    # Every host's download was staged, so no failed collection is noted on the capture's failure.
    assert getattr(failure, "__notes__", []) == []
    assert run.fleet.bookkeeping() == _SETTLED


def test_profile_processing_failure_fails_the_test_once_every_ranks_output_is_collected(tmp_path) -> None:
    """Every host reported success, but processing the profiled host's trace, once every host's cores were released,
    fails, and that fails the test. Collection still runs first: every rank's output is collected intact and merged,
    each host's log is kept, and the profiled host's log carries why the processing failed. No capture is submitted
    again."""
    run = _run_group_test(tmp_path, _fleet(tmp_path, profile_processing_fails=True))

    failure = _execution_failure(run)
    assert (failure.outcome.phase, failure.outcome.basis) == (
        ExecutionPhase.POST_LOCK,
        CompletionBasis.REPORTED_SUCCESS,
    )
    assert isinstance(failure.__cause__, RemoteExecutionException)
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()

    timeline = run.fleet.timeline
    assert _event_counts(timeline) == {"release": 4, "post_lock": 1, "download": 4, "cleanup": 4}
    assert _released_before_anything_else(timeline)
    assert max(timeline.ticks("post_lock")) < min(timeline.ticks("download"))
    assert set(run.collected) == _merged()
    assert all(run.collected[f"{rank_output_directory(rank)}/out"] == _PER_RANK.output(rank) for rank in range(_WORLD))
    assert run.staged() == ["0", "1", "2", "3"]
    assert _CONVERSION_ERROR in run.collected[_LOG].decode()
    assert run.fleet.bookkeeping() == _SETTLED


def test_a_rank_output_delivered_by_two_hosts_fails_the_merge_and_nothing_is_merged(tmp_path) -> None:
    """The host of rank 1 also writes and reports an output for rank 63, which the host of rank 0 runs. Both hosts'
    downloads stage rank 63's output directory, so the merge refuses them and moves nothing, which fails the completed
    capture in phase ARTIFACT_COLLECTION. Every host's cores were released before the downloads, which stay staged for
    diagnosis, and no capture is submitted again."""
    run = _run_group_test(tmp_path, _fleet(tmp_path, scripts={1: _CaptureScript(also_writes=(63,))}))

    failure = _execution_failure(run)
    assert (failure.outcome.phase, failure.outcome.basis) == (
        ExecutionPhase.ARTIFACT_COLLECTION,
        CompletionBasis.REPORTED_SUCCESS,
    )
    merge_error = failure.__cause__
    assert isinstance(merge_error, ArtifactMergeError)
    duplicate = MergeProblem(
        MergeProblemKind.DUPLICATE_RANK, rank_output_directory(63), "rank 63 is staged by members 0 and 1"
    )
    assert duplicate in merge_error.problems
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()

    members = run.fleet.members
    assert _event_counts(run.fleet.timeline) == {"release": 4, "post_lock": 1, "download": 4, "cleanup": 4}
    assert _released_before_anything_else(run.fleet.timeline)
    assert [member.released for member in members] == [True] * 4
    assert sorted(os.listdir(run.infer_dir)) == [MEMBER_STAGING_DIR]
    assert run.staged() == ["0", "1", "2", "3"]
    assert (run.infer_dir / MEMBER_STAGING_DIR / "1" / rank_output_directory(63) / "out").is_file()
    assert run.fleet.bookkeeping() == _SETTLED


@pytest.mark.parametrize("failing_rank", [2, 0], ids=["another_host", "the_primary_host"])
def test_a_failed_removal_on_one_host_after_every_host_succeeded_passes_the_test_and_marks_no_host(
    tmp_path, caplog, failing_rank: int
) -> None:
    """Every host reported success and every host's artifacts were collected, but the connection to one host is lost
    while its working directory is removed, and stays lost. The attempt had completed, so that failure is logged and
    the directory is left on that host, while the other hosts' directories are removed all the same, and nothing more
    is sent to that host. It is not taken for a failure of the host: validation compares every rank, no capture is
    submitted again, on any host of either deployment, and no host is marked unavailable. The primary host's metrics
    are the test's own, so a failed removal there is counted on the test's collector."""
    with caplog.at_level(logging.WARNING):
        run = _run_group_test(tmp_path, _fleet(tmp_path, scripts={failing_rank: _CaptureScript(removal_fails=True)}))

    assert (run.inference_error, run.validation_error) == (None, None)
    assert run.validated_ranks() == list(range(_WORLD))
    assert run.fleet.captures() == _ONE_CAPTURE_EACH
    assert run.fleet.standby_untouched()
    assert _event_counts(run.fleet.timeline) == {"release": 4, "post_lock": 1, "download": 4, "cleanup": 4}
    working_dirs = [cast(str, member.host.remote_full_path) for member in run.fleet.members]
    assert [os.path.isdir(working_dir) for working_dir in working_dirs] == [rank == failing_rank for rank in range(4)]
    failing = run.fleet.members[failing_rank]
    removal_failed = f"Removing {working_dirs[failing_rank]} after the attempt completed failed"
    assert f"[{failing.host.get_host_id()}] {removal_failed}" in caplog.text
    # The removal, the only one the host was sent, was the last command it was sent, and no lock helper call was made
    # over the lost connection.
    assert failing.shell.connection_lost
    sent = [command.command for command in failing.shell.commands]
    assert [index for index, command in enumerate(sent) if command.startswith("rm -rf ")] == [len(sent) - 1]
    assert failing.helper.failed == []
    if failing_rank == 0:
        assert _metric_values(run.collector, MetricName.REMOTE_CLEANUP_FAILED_COUNT) == [1]
    assert run.fleet.bookkeeping() == _SETTLED
