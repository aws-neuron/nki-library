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
"""Unit tests for the transport-level P0 outage hardening.

Per-command timeouts + keepalive live inside the ``HostCommunication``
transports so a wedged host surfaces as a catchable ``TimeoutException`` that
feeds the existing host-rotation loop, instead of hanging the caller.

``run_once`` submits a command exactly once on both transports: a result lost
after the command may have been sent is reported, never replayed, while ``run``
keeps its retries for control commands. On paramiko, a connection error before
fabric sends the request that starts the command is reported as not sent; on
native ssh, so is an exit 255 whose diagnostics show that the connection failed
before any session was opened, when the command printed nothing. Native ssh's
``run`` raises a connection that still could not be opened once its retries
are spent as a connection failure, as paramiko's ``run`` does, so the
host-rotation loop marks the host and moves on; it says the command was not
sent only when no attempt opened a session, and whether the host answered at
all. Its retries stay within the command's wait, and a connection to a host
that let the connect timeout pass, or that no route leads to, is not retried;
a connect timeout cut to the wait left below the time the host took to answer
an earlier attempt does not say the host did not answer when it passes.
Native ssh's connect timeout is the one an ssh config sets for the host, else
60 s, cut to fire before the command's own wait runs out.

``nonempty_files`` reports which requested files exist and are non-empty; a
check that did not finish raises instead of reporting files missing.
"""

import contextlib
import itertools
import logging
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import fabric2
import paramiko
import pytest
from invoke.exceptions import CommandTimedOut, ThreadException, UnexpectedExit
from invoke.util import ExceptionWrapper
from paramiko.ssh_exception import ChannelException, NoValidConnectionsError

from test.utils.exceptions import (
    CommandNotSubmittedException,
    RemoteExecutionException,
    TimeoutException,
    TransportInterruptedException,
)
from test.utils.host_communication import (
    _CONNECT_TIMEOUT_MARGIN_SECONDS,
    SSH_INFERENCE_TIMEOUT_SECONDS,
    CommandResult,
    ConnectionNotOpenedError,
    HostCommunication,
    ParamikoCommunication,
    SshChannelOpenError,
    SshChannelOpenTimeout,
    SshCommandNotSubmittedError,
    SshCommunication,
    _ChannelStart,
    _ParamikoChannel,
)

# Controller wait a capture submission passes; distinct from every default budget.
_CAPTURE_WAIT_SECONDS = 63
# Exit statuses the remote command reports itself: success, failure, TERM and KILL at the
# remote deadline, and a start refused for too little time left on its core lease.
_REPORTED_EXIT_STATUSES = (0, 1, 124, 137, 97)
# An ssh config path no file can be at, so native ssh reads no config from it.
_FAKE_SSH_CONFIG = "/nonexistent/fake_ssh_config"
# The ssh config of a host reached through a slow proxy, which allows its connection 60 s.
_CONFIGURED_60S = "Host fake-host\n  ConnectTimeout 60\n"
# Wait of a command long enough for any connect timeout configured here to fire before it runs out.
_LONG_COMMAND_WAIT_SECONDS = 600
# ssh's diagnostics of a connection the host refused, as when nothing listens on its port, or that sshd closed at the
# banner exchange as it does to throttle new connections, before any session was opened.
_CONNECT_REFUSED = "ssh: connect to host 10.0.0.1 port 22: Connection refused\n"
_BANNER_CLOSED = (
    "kex_exchange_identification: Connection closed by remote host\nConnection closed by 10.0.0.1 port 22\n"
)
# ssh's diagnostics of a host that does not answer: its connect, or its banner exchange, timed out, or no route leads
# to it.
_CONNECT_TIMED_OUT = "ssh: connect to host 10.0.0.1 port 22: Connection timed out\n"
_BANNER_TIMED_OUT = "Connection timed out during banner exchange\nConnection to 10.0.0.1 port 22 timed out\n"
_NO_ROUTE_TO_HOST = "ssh: connect to host 10.0.0.1 port 22: No route to host\n"
# ssh's diagnostic of an open session whose connection dropped: the command ran, and run() retries it.
_SESSION_RESET = "client_loop: send disconnect: Connection reset by peer\n"
# How the diagnostics begin that ssh prints as it gives up on a connection before any session opened, its connect or
# its banner exchange having failed; _SESSION_RESET's, of a session that opened, does not.
_PRE_SESSION_DIAGNOSTIC_STARTS = (
    "ssh: connect to host ",
    "kex_exchange_identification:",
    "Connection timed out during banner exchange",
)


def _make_paramiko_comm(**kwargs) -> tuple[ParamikoCommunication, MagicMock]:
    """A ParamikoCommunication with a pre-injected MagicMock connection."""
    comm = ParamikoCommunication("/tmp/fake_ssh_config", "fake-host", **kwargs)
    conn = MagicMock()
    conn.is_connected = True
    comm._connection = conn
    return comm, conn


def _make_ssh_comm() -> SshCommunication:
    return SshCommunication(ssh_config_path=_FAKE_SSH_CONFIG, alias="fake-host")


def _ssh_comm_with_config(directory: Path, config: str | None) -> SshCommunication:
    """A native-ssh transport for ``fake-host`` whose ssh config holds ``config``; None leaves no file at its path."""
    path = directory / "ssh_config"
    if config is not None:
        path.write_text(config)
    return SshCommunication(ssh_config_path=str(path), alias="fake-host")


def _connect_timeouts(argv: list[str]) -> list[str]:
    """The values of the ``ConnectTimeout`` options ``argv`` gives ssh on its command line."""
    options = [value for flag, value in zip(argv, argv[1:], strict=False) if flag == "-o"]
    return [option.removeprefix("ConnectTimeout=") for option in options if option.startswith("ConnectTimeout=")]


def _applied_connect_timeout(argv: list[str]) -> int:
    """The connect timeout, in whole seconds, that ssh run with the command line ``argv`` applies: the ``ConnectTimeout``
    option on it, else the one the ssh config it reads (``-F``) sets for the host it connects to."""
    given = _connect_timeouts(argv)
    if given:
        [value] = given
        return int(value)
    host_options = paramiko.SSHConfig.from_path(argv[argv.index("-F") + 1]).lookup(argv[-2])
    if "connecttimeout" not in host_options:
        raise pytest.fail.Exception(f"ssh run with {argv} would apply no connect timeout")
    return int(host_options["connecttimeout"])


def _ssh_run_by(submit: Callable[[], object]) -> tuple[list[str], float]:
    """The argv and the wait of the one ``ssh`` invocation ``submit`` makes, which succeeds."""
    ssh = _ScriptedSsh((0, ""))
    with ssh.patched():
        submit()
    [submission] = ssh.submissions
    return submission


def _connect_timeout_fallback_logs(caplog: pytest.LogCaptureFixture) -> list[int]:
    """The levels of the log records saying that ssh is given the fallback connect timeout."""
    return [record.levelno for record in caplog.records if "sets no ConnectTimeout" in record.getMessage()]


_CONNECT_TIMEOUT_CUT_LOG = re.compile(
    r"sets ConnectTimeout (?P<configured>\S+) .* (?P<wait>[\d.]+)s wait .* ConnectTimeout=(?P<given>\d+)"
)


def _connect_timeout_cut_logs(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str, str, str]]:
    """For each log record saying that ssh is given less than the ssh config's connect timeout: its level, and the
    configured value, the command's wait and the value given that it names."""
    return [
        (record.levelno, *match.group("configured", "wait", "given"))
        for record in caplog.records
        if (match := _CONNECT_TIMEOUT_CUT_LOG.search(record.getMessage()))
    ]


_NOT_RETRIED_LOG = re.compile(r"\(attempt (?P<attempt>\d+), not retried: (?P<why>[^)]*)\)")


def _not_retried_logs(caplog: pytest.LogCaptureFixture) -> list[tuple[int, int, str]]:
    """For each log record saying that native ssh's run does not retry a transient failure: its level, the attempt and
    the reason it gives."""
    return [
        (record.levelno, int(match["attempt"]), match["why"])
        for record in caplog.records
        if (match := _NOT_RETRIED_LOG.search(record.getMessage()))
    ]


_THROTTLING_VERDICT_LOG = re.compile(
    r"under a (?P<connect_timeout>\S+)s connect timeout, .* below the (?P<slowest_answer>\S+)s the host needed .*throttl"
)


def _throttling_verdict_logs(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str, str]]:
    """For each log record saying that native ssh's run takes a timeout for one of a host that throttles new connections
    rather than of one that does not answer: its level, and the connect timeout and the slowest earlier answer it
    names."""
    return [
        (record.levelno, *match.group("connect_timeout", "slowest_answer"))
        for record in caplog.records
        if (match := _THROTTLING_VERDICT_LOG.search(record.getMessage()))
    ]


def _script_paramiko_runs(conn: MagicMock, *outcomes: int | BaseException) -> list[dict[str, Any]]:
    """Make ``conn.run`` behave like ``fabric2.Connection.run``, one scripted outcome per call.

    An exception outcome is raised the way the connection raises it. An exit-status outcome
    becomes the ``fabric2.Result`` fabric returns which, as in fabric, raises ``UnexpectedExit``
    for a nonzero status unless ``warn`` is set. Returns the list each submission's arguments are
    appended to.
    """
    submissions: list[dict[str, Any]] = []
    remaining = list(outcomes)

    def run(command: str, **kwargs: Any) -> fabric2.Result:
        submissions.append({"command": command, **kwargs})
        outcome = remaining.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        result = fabric2.Result(connection=conn, command=command, exited=outcome, stdout="capture output\r\n")
        if outcome != 0 and not kwargs["warn"]:
            raise UnexpectedExit(result)
        return result

    conn.run.side_effect = run
    return submissions


class _ScriptedSsh:
    """Stands in for ``subprocess.run`` of the local ``ssh`` client, one scripted outcome per call.

    An exception outcome is raised; an ``(exit status, stderr)`` outcome becomes the completed
    ``ssh`` process, which printed the command's output, and an ``(exit status, stderr, stdout)``
    one the process that printed ``stdout``. Both streams are given as ``text=True`` hands them over,
    which reads ssh's CRLF line ends as LF. Each submission's argv and timeout are recorded.
    """

    def __init__(self, *outcomes: tuple[int, str] | tuple[int, str, str] | BaseException) -> None:
        self._outcomes = list(outcomes)
        self.submissions: list[tuple[list[str], float]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.submissions.append((argv, kwargs["timeout"]))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return_code, stderr, *printed = outcome
        stdout = printed[0] if printed else "capture output\n"
        return subprocess.CompletedProcess(argv, return_code, stdout=stdout, stderr=stderr)

    def patched(self):
        return patch("test.utils.host_communication.subprocess.run", self)


class _SshClock:
    """A monotonic clock that only ``time.sleep`` and a stand-in ``ssh`` (``_UnopenedSsh``) advance. Each sleep is
    recorded in ``sleeps`` and lasts ``sleep_overrun`` seconds longer than asked, as on a loaded machine."""

    def __init__(self, start: float = 1_000.0, *, sleep_overrun: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self._sleep_overrun = sleep_overrun

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds + self._sleep_overrun

    @contextlib.contextmanager
    def patched(self) -> Iterator[None]:
        with (
            patch("test.utils.host_communication.time.monotonic", lambda: self.now),
            patch("test.utils.host_communication.time.sleep", self.sleep),
        ):
            yield


@dataclass(frozen=True)
class _SshAttempt:
    """An ``ssh`` invocation: when it started and ended on its clock, the wait it was given, and the connect timeout it
    applied (``_applied_connect_timeout``)."""

    started: float
    ended: float
    wait: float
    connect_timeout: int


class _UnopenedSsh:
    """Stands in for ``subprocess.run`` of the local ``ssh`` client on ``clock``, to a host whose every connection fails:
    before a session opens or, as ``_SESSION_RESET`` reports, once one has opened.

    Each invocation prints ``diagnostic`` and exits 255 ``seconds`` after it started or, for a host that does not answer
    (``seconds`` None), once its connect timeout has passed (``_applied_connect_timeout``); ``earlier`` scripts the first
    invocations otherwise, each as a ``(seconds, diagnostic)`` pair. Before a session opens, ssh gives up on an answer
    that would come later than that connect timeout once it has passed, printing that the banner exchange timed out
    (``_BANNER_TIMED_OUT``); a session that opened is not bound by it. When its wait runs out first it is killed then,
    raising ``TimeoutExpired``. Each invocation is recorded in ``attempts``.
    """

    def __init__(
        self,
        clock: _SshClock,
        diagnostic: str,
        *,
        seconds: float | None = None,
        earlier: Sequence[tuple[float | None, str]] = (),
    ) -> None:
        self._clock = clock
        self._script = [*earlier, (seconds, diagnostic)]
        self.attempts: list[_SshAttempt] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        wait = kwargs["timeout"]
        connect_timeout = _applied_connect_timeout(argv)
        seconds, diagnostic = self._script[min(len(self.attempts), len(self._script) - 1)]
        took = connect_timeout if seconds is None else seconds
        if took > connect_timeout and diagnostic.startswith(_PRE_SESSION_DIAGNOSTIC_STARTS):
            diagnostic, took = _BANNER_TIMED_OUT, connect_timeout
        started = self._clock.now
        self._clock.now += min(took, wait)
        self.attempts.append(_SshAttempt(started, self._clock.now, wait, connect_timeout))
        if took >= wait:
            raise TimeoutExpired(argv, wait)
        return subprocess.CompletedProcess(argv, 255, stdout="", stderr=diagnostic)

    def patched(self):
        return patch("test.utils.host_communication.subprocess.run", self)


# Captured before any test patches subprocess.run, so stand-ins for the remote shell can still run one.
_REAL_SUBPROCESS_RUN = subprocess.run


def _run_in_local_shell(command: str, cwd: Path | None) -> subprocess.CompletedProcess[str]:
    """Run ``command`` the way the remote host's login shell would, on this machine."""
    return _REAL_SUBPROCESS_RUN(["bash", "-c", command], cwd=cwd, capture_output=True, text=True, check=False)


@dataclass(frozen=True)
class _SentCommand:
    """A command a stand-in connection received, the wait it was given, and when it arrived (monotonic)."""

    command: str
    timeout: float
    sent_at: float


@dataclass(frozen=True)
class _ClosedChannel:
    """A channel that closed after printing ``partial_output``, without the remote side reporting an exit status."""

    partial_output: str


class _LocalShellConnection:
    """Stands in for a paramiko connection whose remote shell is a local shell, so commands act on local files.

    Output comes back as from the PTY the connection runs commands on: stderr merged into stdout and lines
    ending in CRLF. Built with a ``failure``, the connection is broken: every command fails that way until
    the connection is reopened (closed, then opened). ``open_errors`` fail the first calls to ``open``, and
    an ``unreachable`` host never opens. Commands and opens are recorded with the monotonic time they were
    made.
    """

    def __init__(
        self,
        failure: BaseException | _ClosedChannel | None = None,
        *,
        cwd: Path | None = None,
        open_errors: Sequence[BaseException] = (),
        unreachable: bool = False,
    ) -> None:
        # A lost connection still looks open until it is reopened.
        self.is_connected = True
        self._failure = failure
        self._cwd = cwd
        self._open_errors = list(open_errors)
        self._unreachable = unreachable
        self.commands: list[_SentCommand] = []
        self.opened_at: list[float] = []

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        self.commands.append(_SentCommand(command, timeout, time.monotonic()))
        if isinstance(self._failure, BaseException):
            raise self._failure
        if isinstance(self._failure, _ClosedChannel):
            return fabric2.Result(
                connection=self, command=command, exited=-1, stdout=self._failure.partial_output, stderr=""
            )
        proc = _run_in_local_shell(command, self._cwd)
        merged = (proc.stdout + proc.stderr).replace("\n", "\r\n")
        return fabric2.Result(connection=self, command=command, exited=proc.returncode, stdout=merged, stderr="")

    def open(self) -> None:
        self.opened_at.append(time.monotonic())
        if self._unreachable:
            raise NoValidConnectionsError({("10.0.0.1", 22): ConnectionRefusedError("refused")})
        if self._open_errors:
            raise self._open_errors.pop(0)
        self.is_connected = True
        self._failure = None

    def close(self) -> None:
        self.is_connected = False


def _paramiko_comm_on(connection: _LocalShellConnection, alias: str = "fake-host") -> ParamikoCommunication:
    """A paramiko transport for ``alias`` whose connection is ``connection``."""
    comm = ParamikoCommunication("/tmp/fake_ssh_config", alias)
    comm._connection = cast(fabric2.Connection, connection)
    return comm


class _StandInSession:
    """A session channel opened on a ``_StandInTransport``, as fabric's runner drives it: its PTY request fails with the
    transport's ``pty_error``; the request that starts its command is recorded on the transport, as having reached the
    host, then fails with the transport's ``exec_error``."""

    def __init__(self, transport: "_StandInTransport") -> None:
        self._transport = transport

    def get_pty(self, **_size: int) -> None:
        if self._transport.pty_error is not None:
            raise self._transport.pty_error

    def exec_command(self, command: str) -> None:
        self._transport.started_commands.append(command)
        if self._transport.exec_error is not None:
            raise self._transport.exec_error

    def close(self) -> None:
        return None


class _StandInTransport:
    """Stands in for the paramiko transport of an open connection, beneath fabric's own connection and runner. Opening
    a session fails with ``refuses``; otherwise it is a ``_StandInSession``. ``session_opens`` counts the sessions it was
    asked to open, and ``started_commands`` lists the commands whose start request reached the host."""

    active = True

    def __init__(
        self,
        *,
        refuses: Exception | None = None,
        pty_error: Exception | None = None,
        exec_error: Exception | None = None,
    ) -> None:
        self.refuses = refuses
        self.pty_error = pty_error
        self.exec_error = exec_error
        self.session_opens = 0
        self.started_commands: list[str] = []

    def open_session(self) -> _StandInSession:
        self.session_opens += 1
        if self.refuses is not None:
            raise self.refuses
        return _StandInSession(self)


def _paramiko_comm_over(transport: _StandInTransport, directory: Path) -> ParamikoCommunication:
    """A paramiko transport for ``fake-host`` whose fabric connection is its own, open on ``transport``."""
    ssh_config = directory / "ssh_config"
    ssh_config.write_text("")
    comm = ParamikoCommunication(str(ssh_config), "fake-host")
    comm._conn().transport = cast(paramiko.Transport, transport)
    return comm


@pytest.fixture(params=["native_ssh", "paramiko_pty"])
def local_shell_comm(request, tmp_path) -> Iterator[HostCommunication]:
    """Each transport backend, with a local shell standing in for the remote one, started in ``tmp_path``."""
    if request.param == "paramiko_pty":
        yield _paramiko_comm_on(_LocalShellConnection(cwd=tmp_path))
        return
    with patch(
        "test.utils.host_communication.subprocess.run",
        lambda argv, **_kwargs: _run_in_local_shell(argv[-1], tmp_path),
    ):
        yield _make_ssh_comm()


def _write_files(directory: Path, files: dict[str, bytes]) -> None:
    for relative_path, content in files.items():
        path = directory / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


class TestTimeoutBudgets:
    """Effective-timeout resolution: explicit > control default."""

    def test_timeout_constants(self) -> None:
        from test.utils.core_lock_client import DEFAULT_LOCK_TIMEOUT_SECONDS

        # Inference budget reuses the lock-lease constant; control is half of it.
        assert SSH_INFERENCE_TIMEOUT_SECONDS == DEFAULT_LOCK_TIMEOUT_SECONDS == 60
        assert ParamikoCommunication.SSH_KEEPALIVE_SECONDS == 15
        assert HostCommunication.CONTROL_COMMAND_TIMEOUT == SSH_INFERENCE_TIMEOUT_SECONDS / 2
        assert HostCommunication.WORKLOAD_COMMAND_TIMEOUT == SSH_INFERENCE_TIMEOUT_SECONDS

    def test_default_run_uses_control_budget(self) -> None:
        comm, conn = _make_paramiko_comm()
        comm.run("echo hi")
        assert conn.run.call_args.kwargs["timeout"] == HostCommunication.CONTROL_COMMAND_TIMEOUT

    def test_workload_timeout_uses_max_budget(self) -> None:
        comm, conn = _make_paramiko_comm()
        comm.run("inference_cmd", timeout=comm.WORKLOAD_COMMAND_TIMEOUT)
        assert conn.run.call_args.kwargs["timeout"] == SSH_INFERENCE_TIMEOUT_SECONDS

    def test_explicit_timeout_overrides_budgets(self) -> None:
        comm, conn = _make_paramiko_comm()
        comm.run("long_capture", timeout=900)
        assert conn.run.call_args.kwargs["timeout"] == 900

    def test_run_forwards_hide_and_warn_kwargs(self) -> None:
        """hide/warn reach the underlying connection alongside the resolved timeout."""
        comm, conn = _make_paramiko_comm()
        comm.run("echo hi", hide=True, warn=False, timeout=12)
        conn.run.assert_called_once_with("echo hi", hide=True, warn=False, timeout=12)

    def test_constructor_max_budget_is_honored(self) -> None:
        comm, conn = _make_paramiko_comm(max_timeout_seconds=1200)
        comm.run("cmd", timeout=comm.WORKLOAD_COMMAND_TIMEOUT)
        assert conn.run.call_args.kwargs["timeout"] == 1200

    def test_constructor_control_budget_is_honored(self) -> None:
        comm, conn = _make_paramiko_comm(max_timeout_seconds=1200, control_timeout_seconds=45)
        comm.run("cmd")
        assert conn.run.call_args.kwargs["timeout"] == 45


class TestTimeoutTranslation:
    """A command exceeding its budget becomes TimeoutException so HostManager's
    rotation loop marks the host failed and rotates instead of hanging."""

    def test_paramiko_maps_command_timeout_to_timeout_exception(self) -> None:
        comm, conn = _make_paramiko_comm()
        conn.run.side_effect = CommandTimedOut(result=MagicMock(), timeout=30)
        with pytest.raises(TimeoutException):
            comm.run("sleep 999")


class TestChannelTimeout:
    """A channel read or write bounded with ``settimeout`` gives up with ``TimeoutError`` instead of waiting forever."""

    @pytest.mark.parametrize(
        "blocking_call",
        [
            pytest.param(lambda channel: channel.recv(1), id="recv"),
            pytest.param(lambda channel: channel.send(b"data"), id="send"),
        ],
    )
    def test_paramiko_channel_raises_timeout_error_once_the_timeout_expires(self, blocking_call) -> None:
        channel = _ParamikoChannel(paramiko.Channel(1))  # nothing arrives, and the peer has given no room to send

        channel.settimeout(0.05)

        with pytest.raises(TimeoutError):
            blocking_call(channel)


class TestChannelSend:
    """The executor gives each partial send a view of what is left of a request, which paramiko must take as bytes."""

    def test_paramiko_channel_sends_the_start_of_a_view_of_the_data(self) -> None:
        messages = []
        raw = paramiko.Channel(1)
        raw.transport = SimpleNamespace(_send_user_message=messages.append)
        raw.out_window_size = 4  # room for four bytes
        raw.out_max_packet_size = 1000

        taken = _ParamikoChannel(raw).send(memoryview(b"abcdefgh")[2:])

        assert taken == 4
        assert messages[0].asbytes().endswith(b"cdef"), "the bytes that go out are the start of the view"


class _ServerThatAnswersLate:
    """A paramiko channel whose server accepts the command only when a test sets ``answer``.

    As in paramiko, ``exec_command`` waits for the answer with no time limit. Closing the channel does not end the wait,
    as when the close lands just before the wait begins and its wake-up is lost. ``closed`` is set by ``close``.
    """

    def __init__(self) -> None:
        self.answer = threading.Event()
        self.closed = threading.Event()

    def exec_command(self, command: str) -> None:
        if not self.answer.wait(timeout=5):
            raise AssertionError("exec_command waits forever: the server never answers")

    def close(self) -> None:
        self.closed.set()


class _ChannelThatCannotSendTheCommand:
    """A paramiko channel whose ``exec_command`` fails before the request is sent, as when a key exchange times out.
    The channel is then still open. ``closed`` is set by ``close``."""

    def __init__(self) -> None:
        self.closed = threading.Event()

    def exec_command(self, command: str) -> None:
        raise paramiko.SSHException("Key-exchange timed out waiting for key negotiation")

    def close(self) -> None:
        self.closed.set()


class _InterruptedWait(threading.Event):
    """An event whose wait is ended by an interrupt, as when Ctrl-C or a test timeout lands while a caller waits.

    With ``finished_first`` the interrupt lands only once the event has been set.
    """

    def __init__(self, *, finished_first: bool) -> None:
        super().__init__()
        self._finished_first = finished_first

    def wait(self, timeout: float | None = None) -> bool:
        if self._finished_first:
            super().wait(5)
        raise KeyboardInterrupt


class _WaitThatExpiresAsTheThreadFinishes(threading.Event):
    """An event whose timed wait expires, then lets the server answer, and returns only once the thread has handed over
    its result. The wait reports a timeout, and the caller finds the thread done as it settles who owns the channel,
    as when the thread finishes right after the time is up.
    """

    def __init__(self, server: _ServerThatAnswersLate) -> None:
        super().__init__()
        self._server = server

    def wait(self, timeout: float | None = None) -> bool:
        assert not super().wait(timeout), "the thread was done before the time was up"
        self._server.answer.set()
        assert super().wait(5), "the thread never finished"
        return False


class TestOpenChannelTimeout:
    """Opening a channel can be bounded in time, so that a server that does not answer cannot hold the caller."""

    def test_a_server_that_never_accepts_a_session_fails_the_open(self) -> None:
        def open_session(*, timeout=None):
            # paramiko gives up when its timeout expires, and waits for an hour when none is passed.
            if timeout is None:
                raise AssertionError("open_session waits for an hour: no timeout is passed")
            raise paramiko.SSHException("Timeout opening channel.")

        comm, conn = _make_paramiko_comm()
        conn.transport.open_session.side_effect = open_session

        with pytest.raises(SshChannelOpenError):
            comm.open_channel("serve", timeout=5)

    @pytest.mark.parametrize(
        "timeout", [pytest.param(None, id="without-a-timeout"), pytest.param(5, id="with-a-timeout")]
    )
    def test_a_server_that_accepts_the_command_in_time_yields_the_channel_with_the_command_started(
        self, timeout
    ) -> None:
        channel = MagicMock()
        channel.recv.return_value = b"ok"
        comm, conn = _make_paramiko_comm()
        conn.transport.open_session.return_value = channel

        opened = comm.open_channel("serve", timeout=timeout)

        channel.exec_command.assert_called_once_with("serve")
        assert opened.recv(2) == b"ok", "the channel that is returned is the one the command started on"

    def test_a_server_that_accepts_the_command_too_late_fails_the_open_and_the_late_channel_is_closed(self) -> None:
        channel = _ServerThatAnswersLate()
        comm, conn = _make_paramiko_comm()
        conn.transport.open_session.return_value = channel
        started = time.monotonic()

        with pytest.raises(SshChannelOpenTimeout, match="accept the command"):
            comm.open_channel("serve", timeout=0.2)

        assert time.monotonic() - started < 3, "the open ended with its timeout, not when the wait was given up"
        channel.answer.set()  # the server accepts the command after all, and nobody is waiting for the channel
        assert channel.closed.wait(timeout=5), "a channel that came too late is closed, not left open"

    def test_a_start_that_finishes_just_after_the_time_is_up_fails_the_open_and_its_channel_is_closed(self) -> None:
        channel = _ServerThatAnswersLate()
        transport = MagicMock()
        transport.open_session.return_value = channel
        start = _ChannelStart(transport, "serve", timeout=0.05)
        start._done = _WaitThatExpiresAsTheThreadFinishes(channel)

        with pytest.raises(SshChannelOpenTimeout, match="accept the command"):
            start.open()

        assert channel.closed.is_set(), "a channel that was ready only after the time was up is closed, not returned"

    def test_a_command_that_cannot_be_started_fails_the_open_and_the_channel_is_closed(self) -> None:
        channel = _ChannelThatCannotSendTheCommand()
        comm, conn = _make_paramiko_comm()
        conn.transport.open_session.return_value = channel

        with pytest.raises(SshChannelOpenError):
            comm.open_channel("serve", timeout=5)

        assert channel.closed.is_set(), "the channel of a command that did not start is closed, not left open"

    @pytest.mark.parametrize(
        "thread_finished_first",
        [pytest.param(False, id="channel-not-ready-yet"), pytest.param(True, id="channel-ready")],
    )
    def test_a_caller_that_is_interrupted_while_it_waits_leaves_no_channel_open(self, thread_finished_first) -> None:
        channel = _ServerThatAnswersLate()
        transport = MagicMock()
        transport.open_session.return_value = channel
        start = _ChannelStart(transport, "serve", timeout=30)
        start._done = _InterruptedWait(finished_first=thread_finished_first)
        if thread_finished_first:
            channel.answer.set()  # the server accepts the command at once

        with pytest.raises(KeyboardInterrupt):
            start.open()

        channel.answer.set()  # a server that was slow to answer does so now, and nobody is waiting for the channel
        assert channel.closed.wait(timeout=5), "the channel of an interrupted caller is closed, not left to nobody"


class TestKeepalive:
    """Keepalive self-contained in the transports: paramiko set_keepalive(15)."""

    def test_apply_keepalive_sets_interval_on_transport(self) -> None:
        comm, conn = _make_paramiko_comm()
        transport = MagicMock()
        conn.client.get_transport.return_value = transport
        comm._apply_keepalive()
        transport.set_keepalive.assert_called_once_with(ParamikoCommunication.SSH_KEEPALIVE_SECONDS)

    def test_run_applies_keepalive(self) -> None:
        comm, conn = _make_paramiko_comm()
        with patch.object(comm, "_apply_keepalive") as apply_keepalive:
            comm.run("echo hi")
        apply_keepalive.assert_called_once()

    def test_apply_keepalive_opens_closed_connection(self) -> None:
        comm, conn = _make_paramiko_comm()
        conn.is_connected = False
        comm._apply_keepalive()
        conn.open.assert_called_once()

    def test_apply_keepalive_tolerates_missing_transport(self) -> None:
        comm, conn = _make_paramiko_comm()
        conn.client.get_transport.return_value = None
        comm._apply_keepalive()  # must not raise


class TestParamikoChannel:
    """A paramiko session channel adapted to ``SshChannel``."""

    def test_a_receive_waits_for_data_no_longer_than_the_timeout_set(self) -> None:
        channel = _ParamikoChannel(paramiko.Channel(0))
        channel.settimeout(0.05)

        started = time.monotonic()
        with pytest.raises(TimeoutError):
            channel.recv(1)

        assert time.monotonic() - started < 5


class TestSshCommunication:
    """Native-ssh transport: argv shape, connect timeout and command-timeout translation."""

    def test_ssh_argv_uses_config_and_per_process_control_path(self) -> None:
        comm = _make_ssh_comm()
        connect_timeout_opts, _ = comm._connect_timeout(_LONG_COMMAND_WAIT_SECONDS)
        argv = comm._ssh_argv("echo hi", connect_timeout_opts)
        assert argv[:3] == ["ssh", "-F", _FAKE_SSH_CONFIG]
        assert argv[-2:] == ["fake-host", "echo hi"]
        control_paths = [a for a in argv if a.startswith("ControlPath=")]
        assert control_paths == [f"ControlPath={comm._control_path}"]
        assert comm._control_path.endswith("-%C")
        assert "ControlMaster=auto" in argv
        assert "ControlPersist=30" in argv

    @pytest.mark.parametrize(
        ("config", "wait"),
        [
            # As generated for a host reached through a ProxyCommand that opens its tunnel before ssh sees a banner.
            pytest.param(
                "Host fake-host\n  HostName fake-host\n  ConnectTimeout 60\n  ProxyCommand open-tunnel %h\n",
                _LONG_COMMAND_WAIT_SECONDS,
                id="the_hosts_stanza",
            ),
            pytest.param(
                "Host other-host\n  HostName 10.0.0.2\n\nHost *\n  ConnectTimeout 45\n",
                _LONG_COMMAND_WAIT_SECONDS,
                id="a_catch_all_stanza",
            ),
            # ssh reads a time with units, here 90 s, which fires before a 100 s wait runs out; read as 130 s, it
            # would not.
            pytest.param("Host fake-host\n  ConnectTimeout 1m30s\n", 100, id="a_time_with_units"),
        ],
    )
    def test_a_connect_timeout_the_ssh_config_sets_for_the_host_is_left_to_it(
        self, tmp_path: Path, config: str, wait: float, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An option on ssh's command line overrides the config's, so none is given when the config sets one for the
        host that fires before the command's wait runs out: a config that allows a slow proxied connection longer keeps
        it."""
        caplog.set_level(logging.DEBUG)
        comm = _ssh_comm_with_config(tmp_path, config)
        argv, _ = _ssh_run_by(lambda: comm.run("mkdir -p /tmp/attempt", timeout=wait))
        assert _connect_timeouts(argv) == []
        assert _connect_timeout_fallback_logs(caplog) == []
        assert _connect_timeout_cut_logs(caplog) == []

    @pytest.mark.parametrize(
        "config",
        [
            pytest.param(
                "Host fake-host\n  HostName 10.0.0.1\n\nHost other-host\n  ConnectTimeout 45\n",
                id="set_for_another_host_only",
            ),
            # As for ssh, none leaves the option unset.
            pytest.param("Host fake-host\n  ConnectTimeout none\n", id="set_to_none"),
            # A value ssh rejects is read at once, in time linear in its length.
            pytest.param(
                f"Host fake-host\n  ConnectTimeout {'1' * 64}x\n",
                marks=pytest.mark.timeout(10),
                id="set_to_a_long_value_ssh_rejects",
            ),
            pytest.param(None, id="no_config_file"),
            pytest.param("Host\n", id="config_that_cannot_be_parsed"),
            pytest.param("Host fake-host\n  CanonicalizeMaxDots many\n", id="config_whose_lookup_fails"),
        ],
    )
    def test_without_a_connect_timeout_for_the_host_ssh_gives_up_on_a_connection_after_60s(
        self, tmp_path: Path, config: str | None, caplog: pytest.LogCaptureFixture
    ) -> None:
        """ssh gives up on a host that does not answer its connect, or its banner exchange, after 60 s, long enough for a
        proxied connection, rather than after the system's TCP timeout or never. That it falls back so is logged."""
        caplog.set_level(logging.DEBUG)
        comm = _ssh_comm_with_config(tmp_path, config)
        argv, _ = _ssh_run_by(lambda: comm.run("mkdir -p /tmp/attempt", timeout=_LONG_COMMAND_WAIT_SECONDS))
        assert _connect_timeouts(argv) == ["60"]
        assert _connect_timeout_fallback_logs(caplog) == [logging.DEBUG]

    @pytest.mark.parametrize(
        ("config", "submit", "wait", "connect_timeout"),
        [
            # A capture's controller wait is its hold budget and 13 s, so 43 s for a 30 s budget.
            pytest.param(
                _CONFIGURED_60S,
                lambda comm: comm.run_once("capture", timeout=43),
                43,
                43 - _CONNECT_TIMEOUT_MARGIN_SECONDS,
                id="capture_of_a_30s_budget",
            ),
            pytest.param(
                _CONFIGURED_60S,
                lambda comm: comm.run("mkdir -p /tmp/attempt"),
                HostCommunication.CONTROL_COMMAND_TIMEOUT,
                30 - _CONNECT_TIMEOUT_MARGIN_SECONDS,
                id="control_command",
            ),
            pytest.param(
                None,
                lambda comm: comm.run_once("capture", timeout=43),
                43,
                43 - _CONNECT_TIMEOUT_MARGIN_SECONDS,
                id="capture_of_a_30s_budget_without_a_config",
            ),
            # A connect timeout of 0 sets no limit.
            pytest.param(
                "Host fake-host\n  ConnectTimeout 0\n",
                lambda comm: comm.run("mkdir -p /tmp/attempt", timeout=_LONG_COMMAND_WAIT_SECONDS),
                _LONG_COMMAND_WAIT_SECONDS,
                _LONG_COMMAND_WAIT_SECONDS - _CONNECT_TIMEOUT_MARGIN_SECONDS,
                id="configured_without_a_limit",
            ),
            # 90 s, which would not fire before an 80 s wait runs out; read as 31 s, it would.
            pytest.param(
                "Host fake-host\n  ConnectTimeout 1m30s\n",
                lambda comm: comm.run("mkdir -p /tmp/attempt", timeout=80),
                80,
                80 - _CONNECT_TIMEOUT_MARGIN_SECONDS,
                id="a_time_with_units",
            ),
            # ssh needs a positive one, however short the wait.
            pytest.param(None, lambda comm: comm.run("true", timeout=3.5), 3.5, 1, id="a_wait_within_the_margin"),
        ],
    )
    def test_a_connect_timeout_that_would_outlast_the_commands_wait_is_cut_to_end_before_it(
        self,
        tmp_path: Path,
        config: str | None,
        submit: Callable[[SshCommunication], object],
        wait: float,
        connect_timeout: int,
    ) -> None:
        """A connection ssh has not given up on when the command's wait runs out leaves the command's outcome unknown, as
        for a capture whose result was lost, rather than not sent, so its host is not marked. A connect timeout,
        configured or the 60 s fallback, that would not fire before the wait runs out is cut to end a margin before
        it."""
        comm = _ssh_comm_with_config(tmp_path, config)
        argv, timeout = _ssh_run_by(lambda: submit(comm))
        assert timeout == wait
        assert _connect_timeouts(argv) == [str(connect_timeout)]

    def test_a_configured_connect_timeout_that_is_cut_is_logged_once_for_each_value_given(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """That ssh is given less than the ssh config sets for the host is logged at DEBUG, naming the configured value,
        the command's wait and the value given, once for each value given."""
        caplog.set_level(logging.DEBUG)
        comm = _ssh_comm_with_config(tmp_path, _CONFIGURED_60S)
        for wait in (30, 43, 30):
            _ssh_run_by(lambda wait=wait: comm.run("mkdir -p /tmp/attempt", timeout=wait))
        assert _connect_timeout_cut_logs(caplog) == [
            (logging.DEBUG, "60s", "30", "25"),
            (logging.DEBUG, "60s", "43", "38"),
        ]

    def test_run_maps_command_timeout_to_timeout_exception(self) -> None:
        comm = _make_ssh_comm()
        with patch(
            "test.utils.host_communication.subprocess.run",
            side_effect=TimeoutExpired(cmd="ssh", timeout=30),
        ):
            with pytest.raises(TimeoutException):
                comm.run("sleep 999", timeout=30)


class TestSshRunOnce:
    """Native-ssh ``run_once``: one ``ssh`` invocation per call, whatever its outcome."""

    @pytest.mark.parametrize(
        ("stderr", "stdout"),
        [
            # A failure run() replays.
            pytest.param("client_loop: send disconnect: Connection reset by peer\n", "", id="transient_for_run"),
            pytest.param("Connection to fake-host closed by remote host.\n", "", id="connection_closed"),
            # What ssh prints last when the banner exchange fails, and also when a session's connection drops.
            pytest.param("Connection closed by 10.0.0.1 port 22\n", "", id="connection_closed_by_address"),
            pytest.param(
                "mux_client_request_session: read from master failed: Broken pipe\n", "", id="master_connection_lost"
            ),
            # The master refused the session, so ssh opened a connection of its own, which ran the command and dropped.
            pytest.param(
                "mux_client_request_session: session request failed: Session open refused by peer\n"
                "ControlSocket /tmp/nkilib-cm-4242-0123abcd already exists, disabling multiplexing\n"
                "Connection to fake-host closed by remote host.\n",
                "",
                id="master_refused_the_session",
            ),
            # Output from the command proves it ran, whatever ssh reports.
            pytest.param(
                "kex_exchange_identification: Connection closed by remote host\n",
                "capture output\n",
                id="pre_session_diagnostic_after_output",
            ),
            pytest.param("", "", id="no_diagnostics"),
            # Hostname canonicalization logs a candidate name it could not resolve and connects with the next, which ran
            # the command; the connection then dropped without a word.
            pytest.param(
                "ssh: Could not resolve hostname fake-host.a.example.: Temporary failure in name resolution\n",
                "",
                id="canonicalization_candidate_unresolved_then_silent_drop",
            ),
            # A name that is not known at all reads the same as the line canonicalization logs before it connects.
            pytest.param(
                "ssh: Could not resolve hostname fake-host: Name or service not known\n", "", id="name_not_resolved"
            ),
        ],
    )
    def test_exit_255_is_an_interruption_and_is_never_replayed(self, stderr: str, stdout: str) -> None:
        """Unless ssh's diagnostics show that its connection failed before any session was opened and the command
        printed nothing, a 255 may come from a connection that dropped while the command ran, so the outcome is
        unknown: it is reported, and the command is not sent again even though a second attempt would now succeed."""
        ssh = _ScriptedSsh((255, stderr, stdout), (0, ""))
        with ssh.patched():
            with pytest.raises(TransportInterruptedException) as exc_info:
                _make_ssh_comm().run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert len(ssh.submissions) == 1  # contract: no replay
        assert exc_info.value.host_id == "fake-host"
        assert exc_info.value.detail == (stderr.strip() or "ssh exited 255 with no diagnostics")

    @pytest.mark.parametrize(
        "stderr",
        [
            pytest.param(
                "kex_exchange_identification: Connection closed by remote host\n"
                "Connection closed by 10.0.0.1 port 22\n",
                id="banner_closed",
            ),
            pytest.param(
                "ssh_exchange_identification: Connection closed by remote host\n", id="banner_closed_before_openssh_8"
            ),
            pytest.param("ssh: connect to host 10.0.0.1 port 22: Connection refused\n", id="connect_refused"),
            # The host accepted the connection but sent no banner within the connect timeout.
            pytest.param(
                "Connection timed out during banner exchange\nConnection to 10.0.0.1 port 22 timed out\n",
                id="banner_timed_out",
            ),
            # The master refused the session; the connection ssh then opened of its own failed at the banner exchange.
            pytest.param(
                "mux_client_request_session: session request failed: Session open refused by peer\n"
                "kex_exchange_identification: Connection closed by remote host\n"
                "Connection closed by 10.0.0.1 port 22\n",
                id="master_refused_the_session_then_banner_closed",
            ),
        ],
    )
    def test_exit_255_before_any_session_opened_is_reported_as_not_sent(self, stderr: str) -> None:
        """ssh's diagnostics of a connection that failed before any session was opened, with no output from the
        command, prove the command never reached the host: it is reported as not sent, for the attempt to mark the
        host and try another, and it is still not sent again here."""
        ssh = _ScriptedSsh((255, stderr, ""), (0, ""))
        with ssh.patched():
            with pytest.raises(CommandNotSubmittedException) as exc_info:
                _make_ssh_comm().run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert len(ssh.submissions) == 1  # contract: no replay
        assert exc_info.value.host_id == "fake-host"
        assert exc_info.value.detail == f"the connection could not be opened: {stderr.strip()}"

    def test_controller_wait_expiry_is_a_timeout_and_is_never_replayed(self) -> None:
        ssh = _ScriptedSsh(TimeoutExpired(cmd="ssh", timeout=_CAPTURE_WAIT_SECONDS), (0, ""))
        with ssh.patched():
            with pytest.raises(TimeoutException):
                _make_ssh_comm().run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert [timeout for _, timeout in ssh.submissions] == [_CAPTURE_WAIT_SECONDS]

    @pytest.mark.parametrize("exit_status", _REPORTED_EXIT_STATUSES)
    def test_reported_exit_status_is_returned_as_the_result(self, exit_status: int) -> None:
        """A status the remote command reported is known, so it is the result, never an error."""
        comm = _make_ssh_comm()
        ssh = _ScriptedSsh((exit_status, "remote stderr"))
        with ssh.patched():
            result = comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert result == CommandResult(
            command="capture", return_code=exit_status, stdout="capture output\n", stderr="remote stderr"
        )
        connect_timeout_opts, _ = comm._connect_timeout(_CAPTURE_WAIT_SECONDS)
        assert ssh.submissions == [(comm._ssh_argv("capture", connect_timeout_opts), _CAPTURE_WAIT_SECONDS)]

    def test_a_reported_status_beside_a_pre_session_diagnostic_and_no_output_is_the_result(self) -> None:
        """Only ssh's own status, 255, can mean that it failed before any session was opened: a status the remote
        command reported is the result, even with no output and a pre-session diagnostic on stderr, as an ssh the
        command ran itself prints."""
        comm = _make_ssh_comm()
        stderr = "ssh: connect to host peer port 22: Connection refused\n"
        ssh = _ScriptedSsh((1, stderr, ""))
        with ssh.patched():
            result = comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert result == CommandResult(command="capture", return_code=1, stdout="", stderr=stderr)
        assert len(ssh.submissions) == 1

    @pytest.mark.parametrize("timeout", [0, -1.0])
    def test_non_positive_wait_is_rejected_before_anything_is_sent(self, timeout: float) -> None:
        ssh = _ScriptedSsh((0, ""))
        with ssh.patched():
            with pytest.raises(ValueError, match="positive"):
                _make_ssh_comm().run_once("capture", timeout=timeout)
        assert ssh.submissions == []


class TestParamikoRunOnce:
    """Paramiko ``run_once``: one ``Connection.run`` per call, whatever its outcome."""

    @pytest.mark.parametrize(
        "error",
        [paramiko.SSHException("Channel closed."), OSError("Socket is closed"), EOFError()],
        ids=["ssh_exception", "os_error", "eof_error"],
    )
    def test_transport_error_is_an_interruption_and_is_never_replayed(self, error: Exception) -> None:
        comm, conn = _make_paramiko_comm()
        submissions = _script_paramiko_runs(conn, error, 0)
        with pytest.raises(TransportInterruptedException) as exc_info:
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert len(submissions) == 1  # contract: no replay
        assert exc_info.value.host_id == "fake-host"
        assert exc_info.value.__cause__ is error

    def test_transport_error_in_the_output_threads_is_an_interruption(self) -> None:
        """invoke reports an error raised while its background threads read the channel as a
        ThreadException wrapping it."""
        comm, conn = _make_paramiko_comm()
        lost = EOFError("socket closed while reading output")
        submissions = _script_paramiko_runs(conn, ThreadException([ExceptionWrapper({}, EOFError, lost, None)]), 0)
        with pytest.raises(TransportInterruptedException) as exc_info:
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert len(submissions) == 1
        assert "socket closed while reading output" in exc_info.value.detail

    def test_error_in_the_output_threads_that_is_not_a_connection_failure_leaves_the_outcome_unknown(self) -> None:
        """The threads read the output of a command already sent, so whatever they raise, the command may be running:
        its outcome is unknown, and it is not sent again."""
        comm, conn = _make_paramiko_comm()
        failed = ThreadException([ExceptionWrapper({}, ValueError, ValueError("output could not be decoded"), None)])
        submissions = _script_paramiko_runs(conn, failed, 0)
        with pytest.raises(TransportInterruptedException) as exc_info:
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert len(submissions) == 1
        assert "output could not be decoded" in exc_info.value.detail
        assert exc_info.value.__cause__ is failed

    def test_channel_closed_without_an_exit_status_is_an_interruption(self) -> None:
        """When the connection drops mid-command fabric does not raise: it returns a result carrying
        paramiko's -1 placeholder for an exit status that never arrived. The outcome is unknown, so it
        is reported rather than returned as a failed result."""
        comm, conn = _make_paramiko_comm()
        submissions = _script_paramiko_runs(conn, -1, 0)
        with pytest.raises(TransportInterruptedException):
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert len(submissions) == 1

    def test_controller_wait_expiry_is_a_timeout_and_is_never_replayed(self) -> None:
        comm, conn = _make_paramiko_comm()
        expired = CommandTimedOut(result=MagicMock(), timeout=_CAPTURE_WAIT_SECONDS)
        submissions = _script_paramiko_runs(conn, expired, 0)
        with pytest.raises(TimeoutException):
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert [submission["timeout"] for submission in submissions] == [_CAPTURE_WAIT_SECONDS]

    @pytest.mark.parametrize("exit_status", _REPORTED_EXIT_STATUSES)
    def test_reported_exit_status_is_returned_as_the_result(self, exit_status: int) -> None:
        """A status the remote command reported is known, so it is the result, never an error, even
        though the connection raises for a nonzero status unless asked to warn."""
        comm, conn = _make_paramiko_comm()
        submissions = _script_paramiko_runs(conn, exit_status)
        result = comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS, hide=True)
        assert (result.command, result.exited, result.stdout) == ("capture", exit_status, "capture output\r\n")
        assert [(s["command"], s["hide"], s["timeout"]) for s in submissions] == [
            ("capture", True, _CAPTURE_WAIT_SECONDS)
        ]

    @pytest.mark.parametrize(
        "error",
        [
            NoValidConnectionsError({("10.0.0.1", 22): ConnectionRefusedError("refused")}),
            paramiko.AuthenticationException("Authentication failed."),
            TimeoutError("timed out"),
        ],
        ids=["refused", "authentication_failed", "timed_out"],
    )
    def test_failure_to_connect_before_sending_is_reported_as_not_sent(self, error: Exception) -> None:
        """The connection is opened before the command is sent, so failing to open it proves the command never
        reached the host: it is reported as not sent, not as an interruption of a command that may be running."""
        comm, conn = _make_paramiko_comm()
        conn.is_connected = False
        conn.open.side_effect = error
        submissions = _script_paramiko_runs(conn, 0)
        with pytest.raises(CommandNotSubmittedException) as exc_info:
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert exc_info.value.__cause__ is error
        assert exc_info.value.host_id == "fake-host"
        assert submissions == []

    def test_error_that_is_not_a_connection_failure_propagates_unchanged(self) -> None:
        comm, conn = _make_paramiko_comm()
        error = ValueError("not a connection failure")
        _script_paramiko_runs(conn, error)
        with pytest.raises(ValueError) as exc_info:
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert exc_info.value is error

    @pytest.mark.parametrize("timeout", [0, -1.0])
    def test_non_positive_wait_is_rejected_before_anything_is_sent(self, timeout: float) -> None:
        comm, conn = _make_paramiko_comm()
        submissions = _script_paramiko_runs(conn, 0)
        with pytest.raises(ValueError, match="positive"):
            comm.run_once("capture", timeout=timeout)
        assert submissions == []


class TestParamikoCommandSession:
    """Paramiko commands through fabric's own connection and runner, over a stand-in transport. fabric opens the
    command's session channel and requests its PTY before it sends the request that starts the command: a connection
    error before that request proves the command never reached the host, and one from that request on leaves its
    outcome unknown."""

    @pytest.mark.parametrize(
        ("failing", "error"),
        [
            pytest.param("refuses", ChannelException(1, "Administratively prohibited"), id="session_refused"),
            pytest.param("refuses", EOFError(), id="connection_lost_opening_the_session"),
            pytest.param("pty_error", paramiko.SSHException("Channel closed."), id="pty_refused"),
        ],
    )
    def test_a_connection_error_before_the_command_is_started_is_reported_as_not_sent(
        self, tmp_path: Path, failing: str, error: Exception
    ) -> None:
        """The session channel could not be opened, or its PTY could not be obtained, so the request that starts the
        command was never sent: the command is reported as not sent, not as an interruption of a command that may be
        running, and its session is not opened again."""
        transport = _StandInTransport(**{failing: error})
        comm = _paramiko_comm_over(transport, tmp_path)
        with pytest.raises(CommandNotSubmittedException) as exc_info:
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert exc_info.value.__cause__ is error
        assert exc_info.value.host_id == "fake-host"
        assert transport.session_opens == 1  # contract: no replay
        assert transport.started_commands == []

    def test_a_connection_error_once_the_command_is_started_leaves_its_outcome_unknown(self, tmp_path: Path) -> None:
        """Contract: once the request that starts the command is being sent, the command may be running even when that
        request fails, so the outcome is unknown and the command is not sent again."""
        error = EOFError()
        transport = _StandInTransport(exec_error=error)
        comm = _paramiko_comm_over(transport, tmp_path)
        with pytest.raises(TransportInterruptedException) as exc_info:
            comm.run_once("capture", timeout=_CAPTURE_WAIT_SECONDS)
        assert exc_info.value.__cause__ is error
        assert transport.session_opens == 1  # contract: no replay
        assert transport.started_commands == ["capture"]

    def test_a_session_that_could_not_be_opened_reaches_the_callers_of_run_as_a_connection_error(
        self, tmp_path: Path
    ) -> None:
        """Callers of ``run`` that reconnect, or rotate to another host, on an SSH error do so for a session that could
        not be opened, whatever error failed it; that error is the cause. A presence check, which runs through ``run``,
        reports that it got no answer, naming that error rather than the session error, whose "not sent" would
        contradict the unknown outcome reported around it."""
        error = EOFError()
        transport = _StandInTransport(refuses=error)
        comm = _paramiko_comm_over(transport, tmp_path)
        with pytest.raises(paramiko.SSHException) as exc_info:
            comm.run("mkdir -p /tmp/attempt")
        assert exc_info.value.__cause__ is error
        with pytest.raises(TransportInterruptedException) as no_answer:
            comm.nonempty_files("/remote/work", ["out"], timeout=5)
        assert no_answer.value.detail == "EOFError"
        assert transport.started_commands == []


class TestNonemptyFiles:
    """``nonempty_files`` reports which requested paths are non-empty files, the same through either transport."""

    def test_reports_exactly_the_requested_paths_that_are_non_empty_files(
        self, local_shell_comm: HostCommunication, tmp_path: Path
    ) -> None:
        work = tmp_path / "work"
        _write_files(
            work,
            {
                "out": b"\x01",
                "empty": b"",
                "output_worker_1/out.2": b"\x01",
                "profile_rank_0.ntff/part": b"\x01",  # a directory carrying a requested file's name
                "inputs.bin": b"\x01",  # present but not requested
            },
        )
        present = local_shell_comm.nonempty_files(
            str(work), ["out", "empty", "missing", "output_worker_1/out.2", "profile_rank_0.ntff"], timeout=5
        )
        assert isinstance(present, frozenset)
        assert present == {"out", "output_worker_1/out.2"}

    def test_paths_reach_the_shell_as_literal_names(self, local_shell_comm: HostCommunication, tmp_path: Path) -> None:
        """The directory and every path stay single literal words: nothing in them is expanded, globbed or run."""
        work = tmp_path / "work dir"
        hostile = "a b'$(touch injected);*.bin"
        _write_files(work, {hostile: b"\x01", "-n": b"\x01", "out1": b"\x01"})
        present = local_shell_comm.nonempty_files(str(work), [hostile, "-n", "out*", "$HOME"], timeout=5)
        assert present == {hostile, "-n"}
        assert list(tmp_path.rglob("injected")) == []

    def test_missing_directory_reports_every_path_absent(
        self, local_shell_comm: HostCommunication, tmp_path: Path
    ) -> None:
        assert local_shell_comm.nonempty_files(str(tmp_path / "never_created"), ["out"], timeout=5) == frozenset()

    @pytest.mark.parametrize(
        "first_stderr",
        [
            pytest.param(_CONNECT_REFUSED, id="every_attempt_refused"),
            pytest.param(_SESSION_RESET, id="refused_after_a_session_that_dropped"),
        ],
    )
    def test_a_check_whose_connection_would_not_open_got_no_answer(self, first_stderr: str) -> None:
        """A check only reads, so a connection that would not open leaves it unanswered, as one lost while it ran does. It
        is described by ssh's diagnostic, not by whether the command was sent, which would contradict the unknown
        outcome reported around it."""
        retries = SshCommunication._MAX_TRANSIENT_RETRIES - 1
        ssh = _ScriptedSsh((255, first_stderr, ""), *[(255, _CONNECT_REFUSED, "")] * retries)
        with ssh.patched(), patch("test.utils.host_communication.time.sleep"):
            with pytest.raises(TransportInterruptedException) as exc_info:
                # Long enough for every retry: a wait of 5 s leaves less than run() needs for one.
                _make_ssh_comm().nonempty_files(
                    "/remote/work", ["out"], timeout=HostCommunication.CONTROL_COMMAND_TIMEOUT
                )
        assert exc_info.value.host_id == "fake-host"
        assert exc_info.value.detail == f"the connection could not be opened: {_CONNECT_REFUSED.strip()}"

    def test_output_lines_naming_no_requested_path_are_ignored(self) -> None:
        """Output such as a login banner, or a name that was not asked about, is not reported."""
        output = "Last login: Thu Oct  9 21:25:00 2025 from 10.0.0.1\nout\nnot_requested.bin\n"
        completed = subprocess.CompletedProcess(["ssh"], 0, stdout=output, stderr="")
        with patch("test.utils.host_communication.subprocess.run", return_value=completed):
            present = _make_ssh_comm().nonempty_files("/remote/work", ["out", "out.2"], timeout=5)
        assert present == {"out"}

    @staticmethod
    @contextlib.contextmanager
    def _native_exiting(status: int, stderr: str) -> Iterator[HostCommunication]:
        """The native transport, every ``ssh`` invocation exiting ``status``, even when ``run`` retries it."""
        ssh = _ScriptedSsh(*[(status, stderr)] * SshCommunication._MAX_TRANSIENT_RETRIES)
        with ssh.patched(), patch("test.utils.host_communication.time.sleep"):
            yield _make_ssh_comm()

    @pytest.mark.parametrize(
        ("transport", "error_type"),
        [
            pytest.param(
                lambda: TestNonemptyFiles._native_exiting(255, "Connection closed by remote host"),
                RemoteExecutionException,
                id="ssh_session_dropped",
            ),
            pytest.param(
                lambda: TestNonemptyFiles._native_exiting(137, ""),
                RemoteExecutionException,
                id="remote_shell_killed",
            ),
            pytest.param(
                # The partial output names a requested path; it must not be read as the answer.
                lambda: contextlib.nullcontext(_paramiko_comm_on(_LocalShellConnection(_ClosedChannel("out\r\n")))),
                RemoteExecutionException,
                id="channel_closed_without_exit_status",
            ),
            pytest.param(
                lambda: contextlib.nullcontext(
                    _paramiko_comm_on(_LocalShellConnection(paramiko.SSHException("Socket is closed")))
                ),
                TransportInterruptedException,
                id="connection_lost",
            ),
        ],
    )
    def test_check_that_did_not_finish_raises_rather_than_reporting_paths_absent(
        self, transport, error_type: type[Exception]
    ) -> None:
        with transport() as comm:
            with pytest.raises(error_type) as exc_info:
                comm.nonempty_files("/remote/work", ["out"], timeout=5)
        assert "fake-host" in str(exc_info.value)

    def test_empty_request_is_answered_without_contacting_the_host(self) -> None:
        ssh = _ScriptedSsh()  # contacting the host would fail: nothing is scripted
        with ssh.patched():
            assert _make_ssh_comm().nonempty_files("/remote/work", [], timeout=5) == frozenset()
        assert ssh.submissions == []

    @pytest.mark.parametrize("path", ["out\nforged", "out\r", "out\0"], ids=["line_feed", "carriage_return", "nul"])
    def test_path_that_cannot_be_reported_on_one_line_is_rejected_before_anything_is_sent(self, path: str) -> None:
        ssh = _ScriptedSsh()
        with ssh.patched():
            with pytest.raises(ValueError, match="line break or NUL"):
                _make_ssh_comm().nonempty_files("/remote/work", ["out", path], timeout=5)
        assert ssh.submissions == []


class TestRunKeepsControlCommandBehaviour:
    """``run`` is unchanged for control commands: native ssh still replays a transient transport
    failure, and paramiko errors still reach callers that reconnect on them."""

    def test_ssh_run_replays_a_transient_transport_failure(self) -> None:
        # No output from the command, as when the banner exchange fails: what run_once reports as not sent, run still
        # replays.
        ssh = _ScriptedSsh((255, "kex_exchange_identification: Connection closed by remote host\n", ""), (0, ""))
        with ssh.patched(), patch("test.utils.host_communication.time.sleep"):
            result = _make_ssh_comm().run("mkdir -p /tmp/attempt")
        assert result.ok
        assert len(ssh.submissions) == 2

    def test_paramiko_run_raises_transport_errors_unchanged(self) -> None:
        comm, conn = _make_paramiko_comm()
        error = paramiko.SSHException("Channel closed.")
        _script_paramiko_runs(conn, error)
        with pytest.raises(paramiko.SSHException) as exc_info:
            comm.run("mkdir -p /tmp/attempt")
        assert exc_info.value is error


class TestSshRunOfAHostThatDoesNotAnswer:
    """Native-ssh ``run`` whose connection could not be opened: ssh's diagnostics of the last attempt show that the
    connection failed before any session was opened, with no output from the command. That is raised as a connection
    failure, which the host-rotation loop marks the host for and moves on from, as paramiko raises one for a connection
    it could not open, rather than returned as a failed command. It says that the command was not sent only when no
    attempt opened a session. A command that may have run is still its result.

    A connection the host refused, as when nothing listens on its port, or closed or reset, as one that throttles new
    connections does, is opened again after a backoff, but only within the command's wait; one to a host that did not
    answer at all, as it timed out or no route led to it, is not opened again. A timeout says the host did not answer
    only under a connect timeout at least as long as the host needed to answer an earlier attempt of the command; no
    route to it says so under any."""

    @pytest.mark.parametrize(
        ("diagnostic", "seconds", "warn"),
        [
            pytest.param(_NO_ROUTE_TO_HOST, 0.0, True, id="no_route_to_host"),
            pytest.param(
                "ssh: connect to host 10.0.0.1 port 22: Network is unreachable\n", 0.0, True, id="network_unreachable"
            ),
            pytest.param(_CONNECT_TIMED_OUT, None, True, id="connect_timed_out"),
            # Without warn a failed command raises, but a command that was not sent has no status to fail with.
            pytest.param(_BANNER_TIMED_OUT, None, False, id="banner_timed_out"),
        ],
    )
    def test_a_host_that_does_not_answer_is_raised_as_not_sent_after_one_attempt_within_the_wait(
        self, diagnostic: str, seconds: float | None, warn: bool
    ) -> None:
        """A host that no route leads to, or that let ssh's connect timeout pass, does not answer, so its connection is
        not opened again: the command, not sent, ends within its wait, however much of it the connect timeout took."""
        clock = _SshClock()
        started = clock.now
        ssh = _UnopenedSsh(clock, diagnostic, seconds=seconds)
        with ssh.patched(), clock.patched():
            with pytest.raises(SshCommandNotSubmittedError) as exc_info:
                _make_ssh_comm().run("mkdir -p /tmp/attempt", warn=warn, timeout=30)
        assert clock.now - started <= 30
        assert len(ssh.attempts) == 1
        assert exc_info.value.host_id == "fake-host"
        assert exc_info.value.detail == f"the connection could not be opened: {diagnostic.strip()}"
        assert exc_info.value.unreachable

    @pytest.mark.parametrize(
        ("earlier", "timeout", "error_type"),
        [
            pytest.param((), 30, SshCommandNotSubmittedError, id="never_answers"),
            # After a session that dropped after 50 s, 29.5 s of the wait is left, for which the 20 s still fits.
            pytest.param(
                [(50.0, _SESSION_RESET)], 80, ConnectionNotOpenedError, id="after_a_session_that_ran_longer_than_it"
            ),
        ],
    )
    def test_a_host_that_does_not_answer_is_given_up_on_once_the_connect_timeout_its_ssh_config_sets_has_passed(
        self,
        tmp_path: Path,
        earlier: Sequence[tuple[float, str]],
        timeout: float,
        error_type: type[SshCommandNotSubmittedError | ConnectionNotOpenedError],
    ) -> None:
        """A connect timeout the ssh config sets for the host that fires the margin before the command's wait runs out is
        left to ssh, which gives up on a host that does not answer once it has passed: the command ends then, and the
        host did not answer. A session that opened answered within that connect timeout, however long it then ran, so
        a retry's timeout under the same connect timeout says so too."""
        clock = _SshClock()
        comm = _ssh_comm_with_config(tmp_path, "Host fake-host\n  ConnectTimeout 20\n")
        ssh = _UnopenedSsh(clock, _CONNECT_TIMED_OUT, earlier=earlier)
        with ssh.patched(), clock.patched():
            with pytest.raises(error_type) as exc_info:
                comm.run("mkdir -p /tmp/attempt", timeout=timeout)
        assert [attempt.connect_timeout for attempt in ssh.attempts] == [20] * (len(earlier) + 1)
        assert clock.now - ssh.attempts[-1].started == 20
        assert exc_info.value.detail == f"the connection could not be opened: {_CONNECT_TIMED_OUT.strip()}"
        assert exc_info.value.unreachable

    @pytest.mark.parametrize(
        ("diagnostic", "seconds", "attempts", "why"),
        [
            # Every retry fits in the wait: as many attempts as run() makes.
            pytest.param(
                _CONNECT_REFUSED,
                0.0,
                SshCommunication._MAX_TRANSIENT_RETRIES,
                f"attempt cap of {SshCommunication._MAX_TRANSIENT_RETRIES}",
                id="refused_at_once",
            ),
            # As behind a slow proxy: after the third attempt and its backoff, too little of the wait would be left for a
            # connect timeout that fires the margin before it runs out.
            pytest.param(_BANNER_CLOSED, 7.0, 3, "5.5s of the wait left", id="closed_at_the_banner_after_7s"),
        ],
    )
    def test_a_host_that_refuses_every_connection_is_retried_within_the_wait_and_raised_as_not_sent(
        self, diagnostic: str, seconds: float, attempts: int, why: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A connection the host refused, or closed as one that throttles new connections does, is opened again after a
        backoff that doubles from 0.5 s, each attempt given what is left of the command's wait and a connect timeout
        that fires the margin before it runs out. Once no attempt is to follow, the command ends with the last one
        rather than after another backoff, and the warning of its failure says why. The host answered, so the error
        does not say it is unreachable."""
        caplog.set_level(logging.WARNING)
        clock = _SshClock()
        deadline = clock.now + 30
        ssh = _UnopenedSsh(clock, diagnostic, seconds=seconds)
        with ssh.patched(), clock.patched():
            with pytest.raises(SshCommandNotSubmittedError) as exc_info:
                _make_ssh_comm().run("mkdir -p /tmp/attempt", timeout=30)
        assert clock.now == ssh.attempts[-1].ended <= deadline
        assert len(ssh.attempts) == attempts
        backoffs = [later.started - earlier.ended for earlier, later in itertools.pairwise(ssh.attempts)]
        assert backoffs == pytest.approx([0.5, 1, 2][: attempts - 1])
        assert [attempt.started + attempt.wait for attempt in ssh.attempts] == pytest.approx([deadline] * attempts)
        assert all(
            attempt.started + attempt.connect_timeout + _CONNECT_TIMEOUT_MARGIN_SECONDS <= deadline
            for attempt in ssh.attempts
        )
        assert exc_info.value.detail == f"the connection could not be opened: {diagnostic.strip()}"
        assert not exc_info.value.unreachable
        [(level, attempt, reason)] = _not_retried_logs(caplog)
        assert (level, attempt) == (logging.WARNING, attempts)
        assert why in reason

    def test_a_timeout_under_a_connect_timeout_cut_below_what_the_host_took_to_answer_is_not_taken_for_no_answer(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A host that throttles new connections may close them more slowly than a retry's connect timeout, cut to the
        wait left, lets it: the retry's timeout is no sign that the host does not answer, so the error does not say it
        is unreachable, for the caller's jittered retries to run rather than the host to be marked, and that is logged,
        naming the connect timeout and the slowest earlier answer."""
        caplog.set_level(logging.WARNING)
        clock = _SshClock()
        deadline = clock.now + 30
        ssh = _UnopenedSsh(clock, _BANNER_CLOSED, seconds=8.0)
        with ssh.patched(), clock.patched():
            with pytest.raises(SshCommandNotSubmittedError) as exc_info:
                _make_ssh_comm().run("mkdir -p /tmp/attempt", timeout=30)
        assert clock.now <= deadline
        assert len(ssh.attempts) == 3
        # After two attempts closed after 8 s and their backoffs, 12.5 s of the wait is left: a 7 s connect timeout.
        assert ssh.attempts[-1].connect_timeout == 7
        assert exc_info.value.detail == f"the connection could not be opened: {_BANNER_TIMED_OUT.strip()}"
        assert not exc_info.value.unreachable
        assert _throttling_verdict_logs(caplog) == [(logging.WARNING, "7", "8.0")]

    def test_no_route_says_the_host_did_not_answer_even_after_answers_slower_than_the_cut_connect_timeout(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No route leading to the host says that it does not answer under any connect timeout: after the host closed
        earlier attempts at the banner more slowly than the last attempt's connect timeout, cut to the wait left, lets
        it, the error still says that the host is unreachable, and nothing is taken for throttling."""
        caplog.set_level(logging.WARNING)
        clock = _SshClock()
        ssh = _UnopenedSsh(clock, _NO_ROUTE_TO_HOST, seconds=0.0, earlier=[(8.0, _BANNER_CLOSED)] * 2)
        with ssh.patched(), clock.patched():
            with pytest.raises(SshCommandNotSubmittedError) as exc_info:
                _make_ssh_comm().run("mkdir -p /tmp/attempt", timeout=30)
        # After two attempts closed after 8 s and their backoffs, 12.5 s of the wait is left: a 7 s connect timeout.
        assert [attempt.connect_timeout for attempt in ssh.attempts] == [25, 16, 7]
        assert exc_info.value.detail == f"the connection could not be opened: {_NO_ROUTE_TO_HOST.strip()}"
        assert exc_info.value.unreachable
        assert _throttling_verdict_logs(caplog) == []

    @pytest.mark.parametrize(
        ("earlier", "timeout", "connect_timeout", "error_type", "unreachable"),
        [
            # The retry, with 26.5 s of the wait left, gets a 21 s connect timeout: long enough for the host to answer as
            # it did, so its timeout says that the host no longer answers.
            pytest.param([(3.0, _BANNER_CLOSED)], 30, 21, SshCommandNotSubmittedError, True, id="closed_after_3s"),
            # A session that opened is an answer too, which came no later than the session ended: after one that dropped
            # after 20 s, 9.5 s of the wait is left, a 4 s connect timeout.
            pytest.param(
                [(20.0, _SESSION_RESET)], 30, 4, ConnectionNotOpenedError, False, id="session_dropped_after_20s"
            ),
            # The slowest earlier answer counts, not the last: after one closed after 14 s and one after 1 s, 13.5 s of
            # the wait is left, an 8 s connect timeout, shorter than the first took.
            pytest.param(
                [(14.0, _BANNER_CLOSED), (1.0, _BANNER_CLOSED)],
                30,
                8,
                SshCommandNotSubmittedError,
                False,
                id="slower_before_a_faster_answer",
            ),
            # A session that opened answered within its connect timeout, however long it then ran: after one that
            # dropped after 65 s under a 60 s connect timeout, 74.5 s of the wait is left, for 60 s again.
            pytest.param(
                [(65.0, _SESSION_RESET)],
                140,
                60,
                ConnectionNotOpenedError,
                True,
                id="session_dropped_after_its_connect_timeout",
            ),
        ],
    )
    def test_a_timeout_after_an_answer_says_the_host_did_not_answer_only_under_a_connect_timeout_as_long_as_it_took(
        self,
        earlier: Sequence[tuple[float, str]],
        timeout: float,
        connect_timeout: int,
        error_type: type[SshCommandNotSubmittedError | ConnectionNotOpenedError],
        unreachable: bool,
    ) -> None:
        """Once the host answered attempts of the command, a later connection that timed out says that the host did not
        answer only when its connect timeout was at least as long as the slowest of those answers took, each counted for
        no longer than its attempt's connect timeout, within which a session that opened answered, however long it then
        ran."""
        clock = _SshClock()
        ssh = _UnopenedSsh(clock, _BANNER_TIMED_OUT, earlier=earlier)
        with ssh.patched(), clock.patched():
            with pytest.raises(error_type) as exc_info:
                _make_ssh_comm().run("mkdir -p /tmp/attempt", timeout=timeout)
        assert len(ssh.attempts) == len(earlier) + 1
        assert ssh.attempts[-1].connect_timeout == connect_timeout
        assert exc_info.value.detail == f"the connection could not be opened: {_BANNER_TIMED_OUT.strip()}"
        assert exc_info.value.unreachable is unreachable

    def test_no_retry_is_made_once_its_backoff_overran_what_it_needs_of_the_wait(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A backoff that sleeps longer than asked, as on a loaded machine, can leave too little of the command's wait for
        a retry: none is made, rather than an ssh given too little time to give up on its connection, and the command
        ends with the attempt before, the warning of its failure saying why."""
        caplog.set_level(logging.WARNING)
        # Some of the wait is left, but too little for a connect timeout that fires the margin before it runs out.
        clock = _SshClock(sleep_overrun=26.0)
        ssh = _UnopenedSsh(clock, _CONNECT_REFUSED, seconds=0.0)
        with ssh.patched(), clock.patched():
            with pytest.raises(SshCommandNotSubmittedError) as exc_info:
                _make_ssh_comm().run("mkdir -p /tmp/attempt", timeout=30)
        assert len(ssh.attempts) == 1
        assert exc_info.value.detail == f"the connection could not be opened: {_CONNECT_REFUSED.strip()}"
        assert not exc_info.value.unreachable
        [(level, attempt, why)] = _not_retried_logs(caplog)
        assert (level, attempt) == (logging.WARNING, 1)
        assert "of the wait left" in why

    @pytest.mark.parametrize(
        ("later_stderr", "attempts", "unreachable"),
        [
            pytest.param(_CONNECT_REFUSED, SshCommunication._MAX_TRANSIENT_RETRIES, False, id="refused"),
            # The banner exchange that timed out is not retried.
            pytest.param(_BANNER_TIMED_OUT, 2, True, id="banner_timed_out"),
        ],
    )
    def test_only_a_command_no_attempt_opened_a_session_for_is_raised_as_not_sent(
        self, later_stderr: str, attempts: int, unreachable: bool
    ) -> None:
        """An attempt whose session dropped is retried like one whose connection never opened, so once the host refuses
        the retries, or no longer answers, the command may have reached it: the connection failure raised then says
        nothing of whether it was sent, only whether the host answered."""
        retries = SshCommunication._MAX_TRANSIENT_RETRIES - 1
        ssh = _ScriptedSsh((255, _SESSION_RESET, ""), *[(255, later_stderr, "")] * retries)
        with ssh.patched(), patch("test.utils.host_communication.time.sleep"):
            with pytest.raises(ConnectionNotOpenedError) as exc_info:
                _make_ssh_comm().run("mkdir -p /tmp/attempt")
        assert len(ssh.submissions) == attempts
        assert exc_info.value.host_id == "fake-host"
        assert exc_info.value.detail == f"the connection could not be opened: {later_stderr.strip()}"
        assert exc_info.value.unreachable is unreachable

    @pytest.mark.parametrize(
        ("return_code", "stderr", "stdout"),
        [
            # Only ssh's own status, 255, can mean that it failed before any session was opened: an ssh the command ran
            # itself prints the same diagnostic.
            pytest.param(1, "ssh: connect to host peer port 22: Connection refused\n", "", id="status_of_the_command"),
            # Output from the command proves it ran, whatever ssh reports.
            pytest.param(
                255, "kex_exchange_identification: Connection closed by remote host\n", "partial\n", id="after_output"
            ),
            pytest.param(255, "Connection to fake-host closed by remote host.\n", "", id="session_dropped"),
        ],
    )
    def test_a_command_that_may_have_run_is_returned_as_its_result(
        self, return_code: int, stderr: str, stdout: str
    ) -> None:
        ssh = _ScriptedSsh(*[(return_code, stderr, stdout)] * SshCommunication._MAX_TRANSIENT_RETRIES)
        with ssh.patched(), patch("test.utils.host_communication.time.sleep"):
            result = _make_ssh_comm().run("mkdir -p /tmp/attempt")
        assert result == CommandResult(
            command="mkdir -p /tmp/attempt", return_code=return_code, stdout=stdout, stderr=stderr
        )
