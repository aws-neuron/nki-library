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
"""Transport-agnostic host communication.

A ``HostCommunication`` is just the wire to a machine: ``run`` a command
(``run_once`` when it must never be sent twice), ``nonempty_files`` to check
which files exist, ``directory`` for file I/O, ``open_channel`` for streaming,
and enter/exit. All workload logic (core locking, env setup, venv, neuron-ls,
artifacts) lives on ``Host`` and is expressed in terms of ``run``/``directory``
so it is written once regardless of backend. Two backends:

- ``ParamikoCommunication`` — fabric2/paramiko, one connection per worker. The
  default shared-fleet transport.
- ``SshCommunication``      — native ``ssh`` subprocess per command, stateless,
  for exclusive sessions.

The two are interchangeable behind the ``HostCommunication`` surface; the only
backend-specific knob ``Host`` needs is ``wrap_command`` (the venv-activate
prefix).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import re
import shlex
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import fabric2
import paramiko
from attr import dataclass
from invoke.exceptions import CommandTimedOut, ThreadException
from typing_extensions import override

from .core_lock.client import DEFAULT_LOCK_TIMEOUT_SECONDS
from .exceptions import (
    CommandNotSubmittedException,
    LocalExecutionException,
    RemoteExecutionException,
    TimeoutException,
    TransportInterruptedException,
)

if TYPE_CHECKING:
    from .host_io import HostDirectory
    from .metrics_collector import IMetricsCollector
    from .s3_utils import S3ArtifactUploadConfig

# Default budget of a workload command: the default lock lease; a control command gets half
# of it. A capture is bound by neither: it waits for as long as its own hold budget allows
# (``CaptureTimeout.controller_wait_seconds``). Longer commands pass ``timeout=``.
SSH_INFERENCE_TIMEOUT_SECONDS = DEFAULT_LOCK_TIMEOUT_SECONDS  # = 60

# Raised by paramiko and the socket layer when a connection fails or is lost.
_CONNECTION_ERRORS = (paramiko.SSHException, OSError, EOFError)


def _require_positive_wait(timeout: float) -> None:
    if not timeout > 0:
        raise ValueError(f"run_once needs a positive timeout, got {timeout!r}")


def _wait_expired_message(host_id: str, timeout: float, command: str) -> str:
    return f"[{host_id}] no result within {timeout}s; the remote command may still be running: {command[:120]}"


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _unanswered_detail(error: BaseException) -> str:
    """Detail of connection error ``error`` for the report that a command that only reads got no answer. A command
    whose connection or session could not be opened is described by what kept it from opening, not by whether the
    command was sent, which would contradict the unknown outcome reported around it."""
    if isinstance(error, SessionNotOpenedError):
        return _describe(error.error)
    if isinstance(error, (CommandNotSubmittedException, ConnectionNotOpenedError)):
        return error.detail
    return _describe(error)


# Characters that would split or truncate a path printed on one output line.
_UNREPORTABLE_PATH_CHARACTERS = ("\n", "\r", "\0")


def _nonempty_files_command(directory: str, relative_paths: Iterable[str]) -> str:
    """Shell command printing each of ``relative_paths`` that is a non-empty regular file under ``directory``.

    Prints one path per line. The trailing ``true`` makes the command exit 0 whenever it ran to the end,
    even when the last path is absent or ``directory`` does not exist (then nothing is printed), so any
    other exit status means the check did not finish.
    """
    paths = " ".join(shlex.quote(path) for path in relative_paths)
    return (
        f"cd {shlex.quote(directory)} && "
        f"for p in {paths}; do [ -f \"$p\" ] && [ -s \"$p\" ] && printf '%s\\n' \"$p\"; done; true"
    )


class SshChannelOpenError(Exception):
    """Raised by ``open_channel`` when the session channel cannot be opened on the connection or the command cannot be
    started on it, so the command may have reached the host. It is not a connection error to the handlers of
    ``_CONNECTION_ERRORS``; a command ``run`` sends whose session could not be opened, so that nothing of it was sent,
    raises ``SessionNotOpenedError`` instead."""


class SshChannelOpenTimeout(SshChannelOpenError):
    """Raised when a session channel is not open, with its command started, within the time allowed."""


class SessionNotOpenedError(paramiko.SSHException):
    """Raised when the session a command was to run in could not be opened: its channel could not be opened, or its
    PTY could not be obtained. The request that starts the command was never sent, so nothing of the command reached
    the host (see ``_SubmissionTrackingRemote``).

    Being a ``paramiko.SSHException``, it is handled as a connection error wherever one is, as by ``run``'s callers;
    ``run_once`` reports it as a command that was not sent. ``error`` is the connection error that failed the session.
    It covers ``run`` and ``run_once`` only: ``open_channel``, which opens a channel and starts its command in one step,
    raises ``SshChannelOpenError`` whichever of the two failed.
    """

    def __init__(self, error: Exception) -> None:
        super().__init__(f"the command's session could not be opened, so the command was not sent: {_describe(error)}")
        self.error = error


class ConnectionNotOpenedError(ConnectionError):
    """Raised by native ssh's ``run`` when the connection of its last attempt could not be opened, but an earlier attempt
    may have run the command, as one whose session dropped while the command ran.

    Being a ``ConnectionError``, it counts against the host wherever a connection error does. Unlike
    ``CommandNotSubmittedException``, it does not say that the command never reached the host. ``detail`` is ssh's
    diagnostic of the last attempt, and ``unreachable`` says whether the host did not answer at all (see
    ``SshCommandNotSubmittedError``).
    """

    def __init__(self, host_id: str, detail: str, *, unreachable: bool) -> None:
        super().__init__(f"[{host_id}] {detail}; an earlier attempt may have run the command")
        self.host_id = host_id
        self.detail = detail
        self.unreachable = unreachable


class SshCommandNotSubmittedError(CommandNotSubmittedException):
    """Raised by native ssh's ``run`` when no attempt's connection could be opened, so the command was not sent.

    ``unreachable`` says whether the host did not answer at all, as when no route led to it or its connect or banner
    exchange timed out (see ``SshCommunication.run``), rather than refusing the connection, as when nothing listens on
    its port, or closing or resetting it, as a host that throttles new connections does. ``host_did_not_answer`` reads
    it off either native ssh error.
    """

    def __init__(self, host_id: str, detail: str, *, unreachable: bool) -> None:
        super().__init__(host_id, detail)
        self.unreachable = unreachable


def host_did_not_answer(error: BaseException) -> bool:
    """Whether ``error``, raised by a transport's ``run``, says that the host did not answer at all, so that sending the
    command to it again would not help: a native ssh error whose ``unreachable`` says so."""
    return isinstance(error, (SshCommandNotSubmittedError, ConnectionNotOpenedError)) and error.unreachable


@dataclass(frozen=True)
class CommandResult:
    """Backend-neutral stand-in for ``fabric2.Result``.

    Exposes exactly the attributes the call sites read (``stdout``/``stderr``/
    ``return_code``/``ok``/``failed``) so a native-backend result is
    interchangeable with a ``fabric2.Result`` without callers type-checking.
    """

    command: str
    return_code: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.return_code == 0

    @property
    def failed(self) -> bool:
        return self.return_code != 0

    @property
    def exited(self) -> int:
        # fabric2.Result alias; kept for defensive parity.
        return self.return_code


class SshChannel(ABC):
    """A single exec session over a connection, for binary streaming.

    The method surface matches ``paramiko.Channel`` exactly so both backends can
    satisfy it with minimal adaptation. Used by RemoteExecutor (persistent
    JSON-RPC server) and the remote HostDirectory I/O (tar-pipe upload/download).
    """

    @abstractmethod
    def recv(self, n: int) -> bytes:
        """Return up to ``n`` bytes from the channel; ``b""`` at EOF."""
        raise NotImplementedError

    @abstractmethod
    def send(self, data: bytes | memoryview) -> int:
        """Send the start of ``data`` and return how many bytes were sent, which can be fewer than ``len(data)``.

        Waits until the peer has room for at least one byte, for ``settimeout`` seconds at most. Returns 0 when the
        channel can send no more. The caller sends the rest of the data with further calls, and can pass a view of
        what is left, so that sending a large request in many parts does not copy it for each part.
        """
        raise NotImplementedError

    @abstractmethod
    def sendall(self, data: bytes) -> None:
        """Send all of ``data``, which takes as many calls of ``send`` as the peer's room requires. The ``settimeout``
        limit applies to each wait for room, not to the whole call."""
        raise NotImplementedError

    @abstractmethod
    def settimeout(self, seconds: float | None) -> None:
        """Bound each later blocking wait of ``recv``, ``send`` and ``sendall`` to ``seconds``, after which it raises
        ``TimeoutError``. ``None`` removes the bound. The timeout must be positive: zero makes the channel
        non-blocking."""
        raise NotImplementedError

    @abstractmethod
    def shutdown_write(self) -> None:
        """Signal EOF to the remote command's stdin."""
        raise NotImplementedError

    @abstractmethod
    def recv_exit_status(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


class _ParamikoChannel(SshChannel):
    """Adapts a ``paramiko.Channel`` to the ``SshChannel`` interface."""

    def __init__(self, channel: paramiko.Channel) -> None:
        self._chan = channel

    def recv(self, n: int) -> bytes:
        return self._chan.recv(n)

    def send(self, data: bytes | memoryview) -> int:
        return self._chan.send(data)

    def sendall(self, data: bytes) -> None:
        self._chan.sendall(data)

    def settimeout(self, seconds: float | None) -> None:
        self._chan.settimeout(seconds)

    def shutdown_write(self) -> None:
        self._chan.shutdown_write()

    def recv_exit_status(self) -> int:
        return self._chan.recv_exit_status()

    def close(self) -> None:
        self._chan.close()


class HostCommunication(ABC):
    """Transport. Connection is established lazily on first use and reused;
    ``__enter__`` may warm it eagerly, ``__exit__`` releases it.

    Every ``run`` is bounded by a per-command timeout so a wedged host surfaces as a catchable ``TimeoutException``
    instead of hanging the caller. A command to a host that never answers ends, as a rule, as a connection error rather
    than a ``TimeoutException``: native ssh gives up on the connection a margin before the command's timeout runs out,
    paramiko once its own connect and banner timeouts pass. Native ssh's timeout can still run out first, raising
    ``TimeoutException``, when it is only a second or two, too short for ssh's shortest connect timeout to fire within
    it, or when resolving the host's name or starting its proxy uses up the margin. Unless the constructor is given
    others, the budget of a workload command (``WORKLOAD_COMMAND_TIMEOUT``) is the default lock lease, 60 s, and that
    of a control command (``CONTROL_COMMAND_TIMEOUT``: mkdir, rm, venv, neuron-ls, ...), which ``run`` uses unless
    given a timeout, is half of it. A capture is bound by neither: it passes its own wait
    (``CaptureTimeout.controller_wait_seconds``) to ``run_once``.
    """

    #: Default timeout for short control commands (mkdir, rm, venv, neuron-ls).
    CONTROL_COMMAND_TIMEOUT: float = SSH_INFERENCE_TIMEOUT_SECONDS / 2

    #: Default timeout for workload commands (inference, long-running ops).
    WORKLOAD_COMMAND_TIMEOUT: float = SSH_INFERENCE_TIMEOUT_SECONDS

    def __init__(
        self,
        *,
        max_timeout_seconds: float = SSH_INFERENCE_TIMEOUT_SECONDS,
        control_timeout_seconds: float | None = None,
    ) -> None:
        self._max_timeout = max_timeout_seconds
        self._control_timeout = (
            control_timeout_seconds if control_timeout_seconds is not None else max_timeout_seconds / 2
        )
        # Update instance-level constants to match constructor overrides.
        self.WORKLOAD_COMMAND_TIMEOUT = self._max_timeout
        self.CONTROL_COMMAND_TIMEOUT = self._control_timeout

    def _effective_timeout(self, timeout: float | None) -> float:
        """Resolve the per-command budget: explicit > control default."""
        if timeout is not None:
            return timeout
        return self._control_timeout

    @abstractmethod
    def run(
        self,
        command: str,
        *,
        hide: bool = False,
        warn: bool = True,
        timeout: float | None = None,
    ):
        """Run ``command`` to completion and return a Result-like object
        (``stdout``/``stderr``/``return_code``/``ok``/``failed``). ``warn=True``
        means a non-zero exit does NOT raise. The command is bounded by
        ``timeout``; defaults to ``CONTROL_COMMAND_TIMEOUT`` when not given.
        Exceeding it raises ``TimeoutException``. A connection to the host that
        could not be opened raises a connection error, an ``OSError`` or a
        ``paramiko.SSHException``, which the host-rotation loop counts against
        the host."""
        raise NotImplementedError

    @abstractmethod
    def run_once(self, command: str, *, timeout: float, hide: bool = False):
        """Send ``command`` exactly once and wait up to ``timeout`` seconds for its result.

        For commands that must not run twice: once the command may have reached the host, a lost
        result is reported instead of retried, because a resent command could start a second copy
        while the first is still running. ``run`` keeps its retries for commands that are safe to
        repeat.

        Returns a Result-like object, as ``run`` does, whenever the remote command reported an exit
        status, including a nonzero one.

        Raises:
            ValueError: ``timeout`` is not positive; nothing is sent.
            CommandNotSubmittedException: the connection to the host, or the session the command was to run in,
                could not be opened, so nothing was sent. A backend that cannot tell this apart from a later
                failure reports it as interrupted.
            TimeoutException: no result arrived within ``timeout``; the command may still be running.
            TransportInterruptedException: the connection failed, or reading the command's output failed,
                after the command may have been sent, so its outcome is unknown.
        """
        raise NotImplementedError

    def nonempty_files(self, directory: str, relative_paths: Iterable[str], *, timeout: float) -> frozenset[str]:
        """Return the paths in ``relative_paths`` that name a non-empty regular file under ``directory``.

        A path that is missing, empty or not a regular file is left out, and so is every path when
        ``directory`` does not exist. The check only reads, so it can be repeated; it runs through ``run``,
        waiting up to ``timeout`` seconds for the answer. All paths go on one command line, so a request
        must fit within the host's command-line length limit.

        Raises:
            ValueError: a path contains a line break or NUL, so it cannot be reported; nothing is sent.
            TimeoutException: the check did not answer within ``timeout``.
            TransportInterruptedException: the connection failed before the check answered.
            RemoteExecutionException: the check exited nonzero, so it did not finish and its output is
                incomplete.
        """
        requested = frozenset(relative_paths)
        for path in requested:
            if any(character in path for character in _UNREPORTABLE_PATH_CHARACTERS):
                raise ValueError(f"cannot check {path!r}: a path with a line break or NUL cannot be reported")
        if not requested:
            return frozenset()
        try:
            result = self.run(
                _nonempty_files_command(directory, sorted(requested)), hide=True, warn=True, timeout=timeout
            )
        except (*_CONNECTION_ERRORS, ThreadException) as e:
            # A ThreadException is an error raised while reading the output; either way there is no answer.
            raise TransportInterruptedException(self.get_host_id(), _unanswered_detail(e)) from e
        if result.failed:
            raise RemoteExecutionException(
                f"[{self.get_host_id()}] file presence check in {directory} exited {result.return_code} "
                "before finishing, so which files exist is unknown",
                result,
            )
        # Output can carry other lines, such as a login banner or an error message, and a PTY ends lines in CRLF.
        return requested & {line.removesuffix("\r") for line in result.stdout.split("\n")}

    @abstractmethod
    def directory(self, path: str, collector: "IMetricsCollector") -> HostDirectory:
        """Return the HostDirectory for file I/O at ``path`` on this host."""
        raise NotImplementedError

    @abstractmethod
    def open(self) -> None:
        """Ensure the underlying connection is established (idempotent)."""
        raise NotImplementedError

    @abstractmethod
    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:
        """Open a fresh session channel with ``command`` already exec'd on it.

        With a ``timeout``, in seconds, raises ``SshChannelOpenTimeout``, a kind of ``SshChannelOpenError``, unless
        the channel is open and the command started within that time; without one, waits as long as it takes. A
        channel that is ready only after the time is up is closed. Connecting to the host, when the connection is
        down, is not part of that time: it has the time limit of the connection.
        """
        raise NotImplementedError

    @abstractmethod
    def is_active(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def reconnect(self) -> None:
        """Drop and re-establish the connection (used by Host's retry path)."""
        raise NotImplementedError

    @abstractmethod
    def get_host_id(self) -> str:
        raise NotImplementedError

    def wrap_command(self, working_dir: str, command: str) -> str:
        """Wrap a command for execution in ``working_dir`` (e.g. venv activation).
        Default: identity (local). Remote backends prepend venv activation."""
        return command

    @abstractmethod
    def __enter__(self) -> HostCommunication:
        raise NotImplementedError

    @abstractmethod
    def __exit__(self, *exc) -> None:
        raise NotImplementedError


_SSH_CONNECT_TIMEOUT_SECONDS = 10
# ConnectTimeout native ssh is given for a host its ssh config sets none for: long enough for a connection through a
# ProxyCommand that sets up its tunnel before ssh sees a banner. A command whose wait is shorter gets less (see
# ``SshCommunication._connect_timeout``).
_NATIVE_SSH_CONNECT_TIMEOUT_SECONDS = 60
# Seconds before the end of a command's wait by which native ssh's connect timeout fires: time for ssh to start, read
# its config and resolve the host before it connects, and to report the connection it gave up on.
_CONNECT_TIMEOUT_MARGIN_SECONDS = 5
# Least time left of a command's wait for which native ssh's run retries a transient failure: enough for a connect
# timeout of at least 1 s that fires the margin before the wait runs out.
_MIN_RETRY_WAIT_SECONDS = _CONNECT_TIMEOUT_MARGIN_SECONDS + 1
# A time value as ssh_config reads one: whole seconds, or numbers each followed by its unit, as in 1m30s. A value splits
# into its parts one way only, so one that does not match is rejected in linear time.
_SSH_CONFIG_TIME = re.compile(r"\d+(?:[smhdw]\d+)*[smhdw]?", re.IGNORECASE)
_SSH_CONFIG_TIME_PART = re.compile(r"(\d+)([smhdw]?)", re.IGNORECASE)
_SSH_CONFIG_TIME_UNIT_SECONDS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def _fitting_connect_timeout(timeout: float) -> int:
    """The longest whole connect timeout that fires ``_CONNECT_TIMEOUT_MARGIN_SECONDS`` before a wait of ``timeout``
    seconds runs out, and at least the 1 s ssh needs."""
    return max(1, math.floor(timeout) - _CONNECT_TIMEOUT_MARGIN_SECONDS)


def _retry_wait_shortfall(left: float, backoff: float) -> str | None:
    """Why native ssh's ``run`` makes no retry with ``left`` seconds of the command's wait left after the ``backoff``
    slept before it, if it makes none: less than ``_MIN_RETRY_WAIT_SECONDS`` is left."""
    if left >= _MIN_RETRY_WAIT_SECONDS:
        return None
    return (
        f"{max(0.0, left):.1f}s of the wait left after the {backoff:g}s backoff, less than the "
        f"{_MIN_RETRY_WAIT_SECONDS}s a retry needs"
    )


def _ssh_config_seconds(value: str) -> float | None:
    """Seconds of the ssh_config time value ``value``: infinite for 0, which sets no limit; None for ``none``, which
    leaves the option unset, and for a value ssh rejects."""
    if _SSH_CONFIG_TIME.fullmatch(value) is None:
        return None
    parts = _SSH_CONFIG_TIME_PART.findall(value)
    seconds = sum(int(number) * _SSH_CONFIG_TIME_UNIT_SECONDS[unit.lower()] for number, unit in parts)
    return seconds or math.inf


class _SubmissionTrackingRemote(fabric2.Remote):
    """fabric's runner of a command on the host, telling a connection error raised before the request that starts the
    command was sent from one raised from that request on.

    fabric opens the command's session channel and requests its PTY before it sends that request, from
    ``send_start_message``. A connection error before then, the runner's cleanup of the unstarted session included, is
    raised as ``SessionNotOpenedError``: nothing of the command reached the host. From then on the command may be
    running, and the error is raised unchanged. A runner runs one command.
    """

    # Set as the request that starts the command is about to be sent.
    _start_requested = False

    @override
    def send_start_message(self, command: str) -> None:
        self._start_requested = True
        super().send_start_message(command)

    @override
    def run(self, command: str, **kwargs: Any) -> fabric2.Result | None:
        try:
            return super().run(command, **kwargs)
        except _CONNECTION_ERRORS as e:
            if self._start_requested:
                raise
            raise SessionNotOpenedError(e) from e


class _ChannelStart:
    """Opens a session channel on a transport and starts a command on it in a daemon thread, which the caller can stop
    waiting for.

    Paramiko has no time limit for the wait for the server to accept the command, and closing the channel from another
    thread does not always end that wait: a close that lands just before the wait begins is lost. So the caller bounds
    its own wait for the thread. The channel goes to the caller when the thread is done in time, and otherwise to the
    thread, which closes it once it is done; a caller that is interrupted while it waits gives the channel up in the
    same way. A thread whose wait never ends stays blocked, holding its channel, until the server answers, or until
    the process exits when the connection closes the channel just before the wait begins. The caller is not held by it.
    """

    def __init__(self, transport: paramiko.Transport, command: str, timeout: float) -> None:
        self._transport = transport
        self._command = command
        self._timeout = timeout
        self._lock = threading.Lock()  # decides who owns the channel, the caller or the thread
        self._done = threading.Event()
        self._abandoned = False
        self._channel: paramiko.Channel | None = None
        self._error: BaseException | None = None

    def open(self) -> paramiko.Channel:
        """Return the channel with the command started.

        Raises ``SshChannelOpenTimeout`` when that takes longer than the timeout, and the error of paramiko when it
        fails. An interrupt of the wait is raised as it is. Whenever the channel is not returned it is closed: by the
        caller if the thread has handed it over, and otherwise by the thread once it is done.
        """
        try:
            threading.Thread(target=self._work, name="start-session-channel", daemon=True).start()
            in_time = self._done.wait(self._timeout)
        except BaseException:
            # The interrupt ends the caller's wait, so nobody would use the channel or close it.
            self._give_up()
            raise
        if not in_time:
            # The thread may have finished since the wait expired. The start is late all the same.
            self._give_up()
            raise SshChannelOpenTimeout("Timed out waiting for the server to open a channel and accept the command")
        if self._error is not None:
            self._close_channel()  # the session opened, but the command did not start on it
            raise self._error
        assert self._channel is not None, "a start that did not fail yields a channel"
        return self._channel

    def _give_up(self) -> None:
        """Stop waiting for the thread, and settle who closes the channel.

        When the thread is not done, it closes the channel once it is. When it is, it has handed over the channel or
        its error, and the caller closes the channel.
        """
        with self._lock:
            done = self._done.is_set()
            if not done:
                self._abandoned = True
        if done:
            self._close_channel()

    def _close_channel(self) -> None:
        """Close the channel that the thread handed over, if it handed one over."""
        if self._channel is not None:
            with contextlib.suppress(Exception):
                self._channel.close()

    def _work(self) -> None:
        channel: paramiko.Channel | None = None
        error: BaseException | None = None
        try:
            channel = self._transport.open_session(timeout=self._timeout)
            with self._lock:
                abandoned = self._abandoned
            if not abandoned:
                channel.exec_command(self._command)
        except BaseException as e:
            error = e
        with self._lock:
            if not self._abandoned:
                self._channel, self._error = channel, error
                self._done.set()
                return
        # The caller has stopped waiting, so nobody will use the channel or hear of an error.
        if channel is not None:
            with contextlib.suppress(Exception):
                channel.close()


class ParamikoCommunication(HostCommunication):
    """fabric2/paramiko transport — one connection per worker (the default
    shared-fleet path)."""

    # SSH keepalive interval. paramiko probes the peer every N seconds so a host
    # that wedges or is silently recycled mid-operation is detected (within ~2
    # intervals) and ends a blocked run() as a lost connection, instead of
    # hanging the caller indefinitely.
    SSH_KEEPALIVE_SECONDS = 15

    # paramiko's exit status for a channel that closed without the remote side reporting one; a
    # connection lost mid-command ends this way rather than raising.
    _NO_EXIT_STATUS = -1

    def __init__(
        self,
        ssh_config_path: str,
        ssh_alias: str,
        *,
        s3_config: "S3ArtifactUploadConfig | None" = None,
        max_timeout_seconds: float = SSH_INFERENCE_TIMEOUT_SECONDS,
        control_timeout_seconds: float | None = None,
    ) -> None:
        super().__init__(max_timeout_seconds=max_timeout_seconds, control_timeout_seconds=control_timeout_seconds)
        self._ssh_config_path = ssh_config_path
        self._ssh_alias = ssh_alias
        self._s3_config = s3_config
        self._connection: fabric2.Connection | None = None

    def _conn(self) -> fabric2.Connection:
        if self._connection is None:
            config_overrides = {
                "run": {"in_stream": False, "warn": True, "pty": True},
                # Tells a command whose session could not be opened from one that may have started (see run_once).
                "runners": {"remote": _SubmissionTrackingRemote},
            }
            self._connection = fabric2.Connection(
                host=self._ssh_alias,
                connect_timeout=_SSH_CONNECT_TIMEOUT_SECONDS,
                config=fabric2.Config(runtime_ssh_path=self._ssh_config_path, overrides=config_overrides),
            )
        return self._connection

    def _apply_keepalive(self) -> None:
        """Open the connection if needed and enable SSH keepalive.

        Keepalive makes paramiko probe the peer every ``SSH_KEEPALIVE_SECONDS``,
        so a host that wedges or is silently recycled mid-operation ends a
        blocked ``run()`` as a lost connection (within ~2 intervals) instead
        of hanging the caller indefinitely.
        """
        conn = self._conn()
        if not conn.is_connected:
            conn.open()
        client = getattr(conn, "client", None)
        transport = client.get_transport() if client is not None else None
        if transport is not None:
            transport.set_keepalive(ParamikoCommunication.SSH_KEEPALIVE_SECONDS)

    def run(
        self,
        command: str,
        *,
        hide: bool = False,
        warn: bool = True,
        timeout: float | None = None,
    ) -> fabric2.Result:
        """See ``HostCommunication.run``.

        A connection error that keeps the command's session from opening, before anything of the command was sent, is
        raised as a ``paramiko.SSHException`` (``SessionNotOpenedError``) whatever error failed it, a lost connection's
        ``EOFError`` or ``OSError`` included: a handler of connection errors catches ``SSHException`` too, as
        ``_CONNECTION_ERRORS`` does, since one written as ``except (OSError, EOFError)`` would miss it.
        """
        eff = self._effective_timeout(timeout)
        self._apply_keepalive()
        try:
            return self._conn().run(command, hide=hide, warn=warn, timeout=eff)
        except CommandTimedOut as e:
            # Translated so the host-rotation loop treats a wedged host as a
            # connection failure and rotates away rather than hanging the test.
            raise TimeoutException(
                f"[{self.get_host_id()}] remote command exceeded {eff}s and was aborted: {command[:120]}"
            ) from e

    def run_once(self, command: str, *, timeout: float, hide: bool = False) -> fabric2.Result:
        """See ``HostCommunication.run_once``.

        Opening the connection (``_apply_keepalive``), then the command's session channel and its PTY (see
        ``_SubmissionTrackingRemote``), all come before the request that starts the command, so a connection error in
        any of these steps raises ``CommandNotSubmittedException``. One step before that request is reported as
        interrupted instead: fabric reopens a connection that dropped right after ``_apply_keepalive`` found it open,
        as ``Connection.run`` begins, and a failure of that reopen cannot be told apart there from one after the
        command was sent, so it is read the cautious way. From that request on, a connection error leaves the outcome
        unknown, and so does any error raised by the threads that read the command's output. The command runs with the
        same connection settings as ``run``, PTY included, so its output reads the same.
        """
        _require_positive_wait(timeout)
        try:
            self._apply_keepalive()
        except _CONNECTION_ERRORS as e:
            raise CommandNotSubmittedException(
                self.get_host_id(), f"the connection could not be opened: {_describe(e)}"
            ) from e
        try:
            result = self._conn().run(command, hide=hide, warn=True, timeout=timeout)
        except CommandTimedOut as e:
            raise TimeoutException(_wait_expired_message(self.get_host_id(), timeout, command)) from e
        except SessionNotOpenedError as e:
            raise CommandNotSubmittedException(
                self.get_host_id(), f"the session could not be opened: {_describe(e.error)}"
            ) from e.error
        except _CONNECTION_ERRORS as e:
            raise TransportInterruptedException(self.get_host_id(), _describe(e)) from e
        except ThreadException as e:
            # invoke wraps errors raised in the threads that read the command's output. The command was sent, so its
            # outcome is unknown whatever they raised; a connection error among them is the one reported.
            raised = [wrapped.value for wrapped in e.exceptions]
            cause = next((error for error in raised if isinstance(error, _CONNECTION_ERRORS)), None)
            if cause is None:
                cause = raised[0] if raised else e
            raise TransportInterruptedException(self.get_host_id(), _describe(cause)) from e
        if result.exited == self._NO_EXIT_STATUS:
            raise TransportInterruptedException(
                self.get_host_id(), "the channel closed before the command reported an exit status"
            )
        return result

    def directory(self, path: str, collector: "IMetricsCollector") -> HostDirectory:
        from .host_io import RemoteParamikoIO, RemoteS3IO  # noqa: PLC0415

        if self._s3_config is not None and self._s3_config.is_enabled():
            return RemoteS3IO(self, path, self._s3_config, collector)
        return RemoteParamikoIO(self, path, collector)

    def open(self) -> None:
        self._conn().open()
        self._apply_keepalive()

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:
        conn = self._conn()
        if not self.is_active():
            conn.open()
        transport = conn.transport
        assert transport is not None, "an opened connection exposes a transport"
        try:
            if timeout is None:
                channel = transport.open_session()
                channel.exec_command(command)
            else:
                channel = _ChannelStart(transport, command, timeout).open()
        except paramiko.SSHException as e:
            raise SshChannelOpenError(f"Failed to open channel for: {command}") from e
        return _ParamikoChannel(channel)

    def is_active(self) -> bool:
        transport = self._conn().transport
        return transport is not None and transport.is_active()

    def reconnect(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection.open()
            self._apply_keepalive()

    def get_host_id(self) -> str:
        return self._ssh_alias

    def wrap_command(self, working_dir: str, command: str) -> str:
        return f"source {working_dir}/.venv/bin/activate && {command}"

    def __enter__(self) -> ParamikoCommunication:
        self._conn().open()
        return self

    def __exit__(self, *exc) -> None:
        if self._connection is not None:
            self._connection.close()


class SshCommunication(HostCommunication):
    """Native ``ssh`` transport — stateless subprocess per command, multiplexed
    via ControlMaster. ``run`` retries transient SSH transport failures with
    exponential backoff within its timeout, and raises a connection that still
    could not be opened as a connection error (``SshCommandNotSubmittedError``
    when no attempt opened a session) that says whether the host answered at
    all; ``run_once`` never retries."""

    _SSH_TRANSPORT_FAILURE = 255
    _MAX_TRANSIENT_RETRIES = 4
    # Diagnostics of a failure ``run`` retries: a connection the host refused, as while nothing listens on its port, or
    # closed or reset, as sshd does to throttle new connections (MaxStartups), or a session that dropped. A connection
    # that failed before any session was opened because the host did not answer is not retried
    # (``_diagnostic_says_no_answer``).
    _TRANSIENT_PATTERNS = (
        "kex_exchange_identification",
        "Session open refused",
        "Connection closed",
        "Connection refused",
        "Connection timed out",
        "Connection reset",
        "broken pipe",
    )
    # ssh's own diagnostics of a connection that failed before any session was opened on the host: the TCP connect, or
    # the protocol banner exchange (``kex_exchange_identification`` since OpenSSH 8.0, ``ssh_exchange_identification``
    # before, and a banner that did not arrive within ``ConnectTimeout``). ssh prints each as it gives up on the
    # connection it was opening, then exits, so a 255 whose stderr carries one, and that printed no output, is taken
    # for a command that reached no shell on the host: not sent. A name ssh could not resolve is not among them: with
    # hostname canonicalization it logs that line for a candidate name and goes on to connect with the next, which may
    # run the command. Every other 255 can also come from a connection that dropped while the command ran ("Connection
    # closed by", "Connection reset", "Broken pipe" and the like), and so can one after a multiplexed session request
    # the master refused, since ssh then opens a connection of its own, which may run the command: those stay
    # interruptions with an unknown outcome.
    _NOT_SUBMITTED_PREFIXES = (
        "ssh: connect to host ",
        "kex_exchange_identification:",
        "ssh_exchange_identification:",
        "Connection timed out during banner exchange",
    )
    # Text, in lower case, by which one of those diagnostics tells of a host that did not answer at all: no route leads to
    # it (``_NO_ROUTE_DIAGNOSTICS``), which ``run`` takes for that under any connect timeout, or its connect or banner
    # exchange timed out (``_TIMED_OUT_DIAGNOSTIC``), which ``run`` takes for that only under a connect timeout as long
    # as the host needed to answer an earlier attempt. A host that refused the connection, or closed or reset it as one
    # that throttles new connections does, answered.
    _NO_ROUTE_DIAGNOSTICS = ("no route to host", "network is unreachable")
    _TIMED_OUT_DIAGNOSTIC = "timed out"
    _KEEPALIVE_OPTS = (
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
    )

    def __init__(
        self,
        *,
        ssh_config_path: str,
        alias: str,
        s3_config: "S3ArtifactUploadConfig | None" = None,
        max_timeout_seconds: float = SSH_INFERENCE_TIMEOUT_SECONDS,
        control_timeout_seconds: float | None = None,
    ) -> None:
        super().__init__(max_timeout_seconds=max_timeout_seconds, control_timeout_seconds=control_timeout_seconds)
        self._ssh_config_path = ssh_config_path
        self._alias = alias
        self._s3_config = s3_config
        # Per-process ControlPath so each xdist worker multiplexes over its own
        # SSH connection instead of serializing through a single shared socket.
        self._control_path = f"/tmp/nkilib-cm-{os.getpid()}-%C"
        # Connect timeouts given in place of a longer configured one, each logged once.
        self._logged_connect_timeout_cuts: set[int] = set()

    def _ssh_argv(self, command: str, connect_timeout_opts: tuple[str, ...]) -> list[str]:
        """ssh's command line running ``command`` on the host, given the ``ConnectTimeout`` option, if any, that
        ``_connect_timeout`` gives for the command's wait."""
        return [
            "ssh",
            "-F",
            self._ssh_config_path,
            *self._KEEPALIVE_OPTS,
            *connect_timeout_opts,
            "-o",
            f"ControlPath={self._control_path}",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=30",
            "-T",
            self._alias,
            command,
        ]

    def _connect_timeout(self, timeout: float) -> tuple[tuple[str, ...], float]:
        """The ``ConnectTimeout`` option for ssh's command line, for a command waited for up to ``timeout`` seconds, and
        the seconds of the connect timeout ssh applies with it; no option when the one the ssh config sets for the alias
        fits, and then that one's seconds.

        It bounds the connect and the banner exchange, so that ssh itself gives up on a host that does not answer
        before any session is opened, and reports it as such (``_failed_before_submission``), before the wait runs out
        and leaves the command's outcome unknown. It is the value the ssh config sets for the alias, else 60 s
        (``_NATIVE_SSH_CONNECT_TIMEOUT_SECONDS``), unless that would not fire ``_CONNECT_TIMEOUT_MARGIN_SECONDS``
        before the wait runs out: then it is cut to fire that margin before, and is at least 1 s. A longer one could
        not help, since the wait would run out first; a capture that starts late on its host is cut short to what its
        lock has left, or refused, by its start guard (see ``CaptureTimeout``). An option on the command line overrides
        the config's, so none is given when the config's own value fits: a config that allows a slow proxied
        connection longer keeps it.

        The config is read with paramiko's parser, which, unlike ssh, does not follow ``Include``: where an included
        file sets the alias's ``ConnectTimeout``, the value read is one the config sets later, which ssh does not use,
        or none, and then the fallback applies, as it does for a config that cannot be read or parsed. So when no
        option is given, the seconds returned are those of the value read, which may not be the connect timeout ssh
        applies. The fallback is logged at DEBUG, and so is a configured value that is cut, once for each value given
        in its place.
        """
        fitting = _fitting_connect_timeout(timeout)
        configured = self._configured_connect_timeout
        if configured is None:
            given = min(fitting, _NATIVE_SSH_CONNECT_TIMEOUT_SECONDS)
            return ("-o", f"ConnectTimeout={given}"), given
        if configured <= fitting:
            return (), configured
        if fitting not in self._logged_connect_timeout_cuts:
            self._logged_connect_timeout_cuts.add(fitting)
            setting = "0 (no limit)" if math.isinf(configured) else f"{configured:g}s"
            logging.debug(
                f"[{self._alias}] ssh config {self._ssh_config_path} sets ConnectTimeout {setting} for the alias, which "
                f"would not fire {_CONNECT_TIMEOUT_MARGIN_SECONDS}s before the command's {timeout:g}s wait runs out: "
                f"ssh is given ConnectTimeout={fitting}"
            )
        return ("-o", f"ConnectTimeout={fitting}"), fitting

    @functools.cached_property
    def _configured_connect_timeout(self) -> float | None:
        """Seconds of the ``ConnectTimeout`` the ssh config sets for the alias, as paramiko's parser reads it (see
        ``_connect_timeout``); None when it sets none, or cannot be read or parsed."""
        fallback = f"ssh is given {_NATIVE_SSH_CONNECT_TIMEOUT_SECONDS}s, or less to fire before a shorter wait"
        try:
            options = paramiko.SSHConfig.from_path(self._ssh_config_path).lookup(self._alias)
        # A ValueError comes from a file that is not text in the locale's encoding, or a CanonicalizeMaxDots that is not
        # a number.
        except (OSError, ValueError, paramiko.SSHException) as e:
            logging.debug(
                f"[{self._alias}] ssh config {self._ssh_config_path} could not be read ({_describe(e)}), so it sets no "
                f"ConnectTimeout for the alias: {fallback}"
            )
            return None
        value = options.get("connecttimeout")
        seconds = None if value is None else _ssh_config_seconds(value)
        if seconds is None:
            logging.debug(
                f"[{self._alias}] ssh config {self._ssh_config_path} sets no ConnectTimeout for the alias as paramiko's "
                f"parser reads it, which does not follow Include, so one an included file sets is not seen: {fallback}"
            )
        return seconds

    @classmethod
    def _is_transient(cls, returncode: int, stdout: str, stderr: str) -> bool:
        if returncode != cls._SSH_TRANSPORT_FAILURE or cls._diagnostic_says_no_answer(returncode, stdout, stderr):
            return False
        return any(p.lower() in stderr.lower() for p in cls._TRANSIENT_PATTERNS)

    @classmethod
    def _pre_session_diagnostics(cls, returncode: int, stdout: str, stderr: str) -> list[str]:
        """The lines of ssh's stderr that are diagnostics it prints as it gives up on a connection before any session was
        opened (``_NOT_SUBMITTED_PREFIXES``), for an ``ssh`` invocation that exited ``returncode`` 255 and printed
        nothing from the command; none for any other."""
        if returncode != cls._SSH_TRANSPORT_FAILURE or stdout:
            return []
        return [line for line in stderr.splitlines() if line.lstrip().startswith(cls._NOT_SUBMITTED_PREFIXES)]

    @classmethod
    def _failed_before_submission(cls, returncode: int, stdout: str, stderr: str) -> bool:
        """Whether an ``ssh`` invocation that exited ``returncode`` failed, by ssh's own account, before the command
        reached the host: it exited 255, printed nothing from the command, and one of its stderr lines is a diagnostic
        ssh prints as it gives up on a connection before any session was opened (``_pre_session_diagnostics``)."""
        return bool(cls._pre_session_diagnostics(returncode, stdout, stderr))

    @classmethod
    def _diagnostic_says_no_answer(cls, returncode: int, stdout: str, stderr: str) -> bool:
        """Whether, as ssh's own diagnostics read, an ``ssh`` invocation failed before the command reached the host
        because the host did not answer at all: no route led to it (``_no_route``), or its connect or banner exchange
        timed out (``_timed_out``). This reads ssh's output alone: under a connect timeout cut below what the host needed
        to answer an earlier attempt, ``run`` does not take a timeout for a host that did not answer, and
        ``host_did_not_answer`` reads its verdict off the error it raises."""
        return cls._no_route(returncode, stdout, stderr) or cls._timed_out(returncode, stdout, stderr)

    @classmethod
    def _no_route(cls, returncode: int, stdout: str, stderr: str) -> bool:
        """Whether one of the pre-session diagnostics of an ``ssh`` invocation (``_pre_session_diagnostics``) reports that
        no route leads to the host (``_NO_ROUTE_DIAGNOSTICS``)."""
        return cls._pre_session_diagnostics_report(returncode, stdout, stderr, cls._NO_ROUTE_DIAGNOSTICS)

    @classmethod
    def _timed_out(cls, returncode: int, stdout: str, stderr: str) -> bool:
        """Whether one of the pre-session diagnostics of an ``ssh`` invocation (``_pre_session_diagnostics``) reports a
        connect or banner exchange that timed out (``_TIMED_OUT_DIAGNOSTIC``)."""
        return cls._pre_session_diagnostics_report(returncode, stdout, stderr, (cls._TIMED_OUT_DIAGNOSTIC,))

    @classmethod
    def _pre_session_diagnostics_report(cls, returncode: int, stdout: str, stderr: str, texts: tuple[str, ...]) -> bool:
        """Whether one of the pre-session diagnostics of an ``ssh`` invocation (``_pre_session_diagnostics``) holds one of
        ``texts``, given in lower case."""
        return any(
            text in line.lower() for line in cls._pre_session_diagnostics(returncode, stdout, stderr) for text in texts
        )

    def run(
        self,
        command: str,
        *,
        hide: bool = False,
        warn: bool = True,
        timeout: float | None = None,
    ) -> CommandResult:
        """See ``HostCommunication.run``.

        The command ends within ``timeout``, its retries included: each attempt is given what is left of it, with a
        connect timeout cut to that (see ``_connect_timeout``). A transient transport failure (``_is_transient``)
        is retried with exponential backoff, in at most ``_MAX_TRANSIENT_RETRIES`` attempts, while at least
        ``_MIN_RETRY_WAIT_SECONDS`` is left once the backoff is slept; none is slept once no attempt is to follow, and
        none is made when the backoff overran into that. The warning of a failure no attempt follows says why: the
        attempt cap, or the wait left.

        When ssh's diagnostics of the last attempt show that its connection failed before any session was opened
        (``_failed_before_submission``), the connection could not be opened: that raises a connection error naming the
        diagnostic, as paramiko raises one for a connection it could not open, rather than returning a failed result.
        It is ``SshCommandNotSubmittedError`` only when every attempt failed that way; once an attempt may have run the
        command, as one whose session dropped, it is ``ConnectionNotOpenedError``.

        Either says whether the host did not answer at all (``unreachable``), rather than refusing, closing or resetting
        the connection; a connection whose diagnostic says so (``_diagnostic_says_no_answer``) is not opened again. No
        route to the host says so under any connect timeout. A connect or banner exchange that timed out says so only
        under a connect timeout at least as long as every earlier attempt the host answered needed for its answer: the
        time the attempt took, or its own connect timeout if shorter. A host that throttles new connections can answer
        more slowly than a retry's connect timeout, cut to the wait left, lets it, so the timeout of such a retry is not
        taken for a host that does not answer, and the caller's own retries run.
        """
        eff = self._effective_timeout(timeout)
        deadline = time.monotonic() + eff
        wait = eff
        never_opened = True
        # The longest an earlier attempt the host answered needed for its answer.
        slowest_answer = 0.0
        for attempt in range(1, self._MAX_TRANSIENT_RETRIES + 1):
            connect_timeout_opts, connect_timeout = self._connect_timeout(wait)
            started = time.monotonic()
            try:
                proc = subprocess.run(
                    self._ssh_argv(command, connect_timeout_opts), capture_output=True, text=True, timeout=wait
                )
            except subprocess.TimeoutExpired as e:
                raise TimeoutException(
                    f"[{self._alias}] remote command exceeded {eff}s and was aborted: {command[:120]}"
                ) from e
            never_opened = never_opened and self._failed_before_submission(proc.returncode, proc.stdout, proc.stderr)
            if not self._is_transient(proc.returncode, proc.stdout, proc.stderr):
                break
            slowest_answer = max(slowest_answer, min(time.monotonic() - started, connect_timeout))
            backoff = 0.5 * 2 ** (attempt - 1)
            if attempt == self._MAX_TRANSIENT_RETRIES:
                not_retried = f"attempt cap of {self._MAX_TRANSIENT_RETRIES} reached"
            else:
                not_retried = _retry_wait_shortfall(deadline - time.monotonic() - backoff, backoff)
            logging.warning(
                f"[{self._alias}] transient SSH failure (attempt {attempt}"
                f"{f', not retried: {not_retried}' if not_retried else ''}): {proc.stderr.strip()[:120]}"
            )
            if not_retried:
                break
            time.sleep(backoff)
            wait = deadline - time.monotonic()
            # The sleep can overrun, as on a loaded machine, and leave less of the wait than it was to.
            if not_retried := _retry_wait_shortfall(wait, backoff):
                logging.warning(
                    f"[{self._alias}] transient SSH failure (attempt {attempt}, not retried: {not_retried}): "
                    "the backoff overran"
                )
                break
        if self._failed_before_submission(proc.returncode, proc.stdout, proc.stderr):
            detail = f"the connection could not be opened: {proc.stderr.strip()}"
            timed_out = self._timed_out(proc.returncode, proc.stdout, proc.stderr)
            unreachable = self._no_route(proc.returncode, proc.stdout, proc.stderr) or (
                timed_out and connect_timeout >= slowest_answer
            )
            if timed_out and not unreachable:
                logging.warning(
                    f"[{self._alias}] SSH connection timed out (attempt {attempt}) under a {connect_timeout:g}s connect "
                    f"timeout, cut to the wait left below the {slowest_answer:.1f}s the host needed to answer an "
                    "earlier attempt: taken for a host that throttles new connections, not for one that does not answer"
                )
            if never_opened:
                raise SshCommandNotSubmittedError(self._alias, detail, unreachable=unreachable)
            raise ConnectionNotOpenedError(self._alias, detail, unreachable=unreachable)
        result = CommandResult(command=command, return_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        if not warn and result.failed:
            raise LocalExecutionException(
                f"[{self._alias}] command failed ({proc.returncode}): {command}\n{proc.stderr}", proc
            )
        return result

    def run_once(self, command: str, *, timeout: float, hide: bool = False) -> CommandResult:
        """See ``HostCommunication.run_once``.

        ssh exits 255 both for its own connection failures and when the remote command itself exits 255. When ssh's
        diagnostics show that its connection failed before any session was opened, and the command printed nothing
        (``_failed_before_submission``), the command is taken to have reached no shell on the host and is reported as
        not sent; every other 255 is an interruption with an unknown outcome. Nothing is ever sent twice here.
        """
        _require_positive_wait(timeout)
        connect_timeout_opts, _ = self._connect_timeout(timeout)
        try:
            proc = subprocess.run(
                self._ssh_argv(command, connect_timeout_opts), capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired as e:
            raise TimeoutException(_wait_expired_message(self._alias, timeout, command)) from e
        if self._failed_before_submission(proc.returncode, proc.stdout, proc.stderr):
            raise CommandNotSubmittedException(
                self._alias, f"the connection could not be opened: {proc.stderr.strip()}"
            )
        if proc.returncode == self._SSH_TRANSPORT_FAILURE:
            raise TransportInterruptedException(
                self._alias, proc.stderr.strip() or f"ssh exited {proc.returncode} with no diagnostics"
            )
        return CommandResult(command=command, return_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

    def directory(self, path: str, collector: "IMetricsCollector") -> HostDirectory:
        from .host_io import RemoteS3IO, ScpIO  # noqa: PLC0415

        if self._s3_config is not None and self._s3_config.is_enabled():
            return RemoteS3IO(self, path, self._s3_config, collector)
        return ScpIO(self._ssh_config_path, self._alias, path, collector)

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:
        raise NotImplementedError("SshCommunication does not support channels")

    def open(self) -> None:
        return None

    def is_active(self) -> bool:
        try:
            connect_timeout_opts, _ = self._connect_timeout(_SSH_CONNECT_TIMEOUT_SECONDS)
            proc = subprocess.run(
                self._ssh_argv("true", connect_timeout_opts),
                capture_output=True,
                timeout=_SSH_CONNECT_TIMEOUT_SECONDS,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def reconnect(self) -> None:
        return None

    def get_host_id(self) -> str:
        return self._alias

    def wrap_command(self, working_dir: str, command: str) -> str:
        return f"source {working_dir}/.venv/bin/activate && {command}"

    def __enter__(self) -> SshCommunication:
        return self

    def __exit__(self, *exc) -> None:
        return None
