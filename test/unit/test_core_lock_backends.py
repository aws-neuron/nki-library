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
"""Tests for LockBackend and its backends: the legacy helper (LegacyLockBackend) and trn-lockd (DaemonLockBackend)."""

import errno
import functools
import inspect
import json
import os
import shutil
import socket
import tempfile
import threading
import time
import typing
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from types import FunctionType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from ..utils import host_management
from ..utils.core_lock import (
    DaemonLockBackend,
    LegacyLockBackend,
    LockBackend,
    LockDaemonError,
    LockDaemonInternalError,
    LockDaemonProtocolError,
    LockDaemonRejectedError,
    LockDaemonUnavailableError,
    connect_daemon_backend,
)
from ..utils.core_lock import client as lock_client
from ..utils.core_lock.client import LOCK_RPC_TIMEOUT_SECONDS
from ..utils.core_lock.daemon import (
    DAEMON_REQUEST_TIMEOUT_SECONDS,
    DAEMON_SOCKET_PATH,
    SUPPORTED_DAEMON_PROTOCOL_VERSION,
    _remote_daemon_request,
)
from ..utils.remote_executor import RemoteExecutor
from ..utils.scripts import remote_lock_scripts, trn_lock_cli, trn_lockd
from ..utils.scripts.remote_lock_scripts import LockResult, LockStatus
from ..utils.scripts.trn_lockd import (
    Command,
    DaemonConfig,
    ErrorCode,
    LockDaemonServer,
    LockService,
    Request,
    prepare_state_dir,
)
from .test_host_management import _cm_collector, _make_ssh_host
from .test_trn_lock_cli import FakeDaemon

TOTAL_CORES = 8
# Short retry delays for tests that do not time a retry.
QUICK_RETRIES = (0.05, 0.1)


class InProcessExecutor(RemoteExecutor):
    """The real ``RemoteExecutor.call_function``, with the host side run in this process.

    The shipped function's source is exec'd in a fresh namespace, so anything it uses beyond its own
    body (module globals, closures) fails here as it would on a remote host.
    """

    def __init__(self) -> None:  # no transport: call() runs the code here
        self.calls: list[str] = []

    def call(self, method: str, *, timeout: float | None = None, **params: Any) -> Any:
        assert method == "exec_python", method
        code = params["code"]
        self.calls.append(code.removeprefix("def ").split("(", 1)[0])
        env: dict[str, Any] = {}
        exec(code, env)
        return env.get("result")


@dataclass(frozen=True)
class _Call:
    """One recorded ``call_function``: the shipped function's name, its keyword arguments and the call's timeout."""

    name: str
    kwargs: dict[str, Any]
    rpc_timeout: float | None = None


class ScriptedExecutor:
    """Records each call and answers from a script (a value, or a function of the kwargs)."""

    def __init__(self, *replies: Any) -> None:
        self._replies = list(replies)
        self.calls: list[_Call] = []

    def call_function(self, func: FunctionType, *, timeout: float | None = None, **kwargs: Any) -> Any:
        self.calls.append(_Call(func.__name__, kwargs, timeout))
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        return reply(kwargs) if callable(reply) else reply

    def requests(self) -> list[dict[str, Any]]:
        return [json.loads(call.kwargs["request_line"]) for call in self.calls]


def _ok(result: dict[str, Any]) -> dict[str, Any]:
    return {"response": {"result": result}}


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A short path under /tmp: Unix socket paths are limited to ~108 bytes."""
    path = Path(tempfile.mkdtemp(prefix="lkclient", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def daemon(short_dir: Path) -> Iterator[LockDaemonServer]:
    state_dir = short_dir / "state"
    prepare_state_dir(str(state_dir))
    # The test process is never an administrator, even when the suite runs as root.
    config = DaemonConfig(state_dir=str(state_dir), total_cores=TOTAL_CORES, admin_uids=frozenset({os.getuid() + 1}))
    server = LockDaemonServer(str(short_dir / "lockd.sock"), LockService(config))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.close()


def _daemon_with_cap(short_dir: Path, name: str, max_connections: int) -> LockDaemonServer:
    state_dir = short_dir / f"{name}-state"
    prepare_state_dir(str(state_dir))
    config = DaemonConfig(state_dir=str(state_dir), total_cores=TOTAL_CORES)
    server = LockDaemonServer(str(short_dir / f"{name}.sock"), LockService(config), max_connections=max_connections)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class TestRemoteDaemonRequest:
    """The shipped function, run the way the remote executor runs it."""

    def _call(self, **kwargs: Any) -> Any:
        defaults: dict[str, Any] = {
            "request_line": Request(Command.PING).to_json(),
            "socket_timeout": 5,
            "retry_delays": QUICK_RETRIES,
        }
        return InProcessExecutor().call_function(_remote_daemon_request, **{**defaults, **kwargs})

    def test_with_daemon(self, daemon: LockDaemonServer) -> None:
        reply = self._call(socket_path=daemon.socket_path)
        assert set(reply["response"]) == {"result"}
        assert reply["response"]["result"]["protocol_version"] == trn_lockd.PROTOCOL_VERSION

    def test_no_daemon_is_an_error_not_an_exception(self, short_dir: Path) -> None:
        reply = self._call(socket_path=str(short_dir / "none.sock"))
        assert "FileNotFoundError" in reply["error"]

    @pytest.mark.parametrize(
        "raw, reason",
        [
            (b"not json\n", "not valid JSON"),
            (b"[1, 2]\n", "not a JSON object"),
            (b"", "without a reply"),
        ],
    )
    def test_bad_replies(self, short_dir: Path, raw: bytes, reason: str) -> None:
        path = str(short_dir / "fake.sock")
        with FakeDaemon(path, raw):
            reply = self._call(socket_path=path)
        assert reason in reply["error"]


class TestRemoteDaemonRequestDeadline:
    """``socket_timeout`` bounds connecting, sending and the whole reply, not each read."""

    def test_a_reply_that_trickles_in(self, short_dir: Path) -> None:
        path = str(short_dir / "slow.sock")
        with FakeDaemon(path, b'{"result": {}}\n', byte_delay=0.3):
            started = time.monotonic()
            reply = TestRemoteDaemonRequest()._call(socket_path=path, socket_timeout=1)
            assert "timed out" in reply["error"] and time.monotonic() - started < 3

    def test_no_reply(self, short_dir: Path) -> None:
        path = str(short_dir / "mute.sock")
        with FakeDaemon(path, b"", hold_seconds=3):
            reply = TestRemoteDaemonRequest()._call(socket_path=path, socket_timeout=0.5)
        assert "timed out" in reply["error"]


class TestTransportParity:
    """The shipped request and trn_lock_cli.request treat the same daemon alike, retries included."""

    OK = b'{"result": {"status": "RELEASED"}}\n'
    BUSY = b'{"error": {"code": "internal", "message": "too many connections"}}\n'
    REFUSED = b'{"error": {"code": "bad_request", "message": "no"}}\n'
    # Longer than one 64 KiB read.
    LONG = b'{"result": {"status": "RELEASED", "message": "' + b"x" * 100_000 + b'"}}\n'

    @staticmethod
    def _shipped(path: str, retry_delays: tuple[float, ...] = QUICK_RETRIES) -> Any:
        """The reply the shipped request returns, or None for none."""
        outcome = TestRemoteDaemonRequest()._call(socket_path=path, retry_delays=retry_delays)
        return outcome.get("response")

    @staticmethod
    def _cli(path: str, retry_delays: tuple[float, ...] = QUICK_RETRIES) -> Any:
        """The reply trn_lock_cli.request returns, or None for none."""
        try:
            return trn_lock_cli.request(path, Request(Command.PING), timeout=5, retry_delays=retry_delays)
        except (OSError, ValueError):
            return None

    @pytest.mark.parametrize(
        "replies, reply, attempts",
        [
            ([OK], OK, 1),
            ([LONG], LONG, 1),
            ([b"not json\n"], None, 1),
            ([b"[1, 2]\n"], None, 1),
            ([REFUSED, OK], REFUSED, 1),
            ([b""], None, 3),
            ([b'{"result": {}}'], None, 3),
            ([b"", OK], OK, 2),
            ([BUSY, OK], OK, 2),
            ([BUSY, BUSY, OK], OK, 3),
            ([BUSY], BUSY, 3),
        ],
        ids=[
            "ok",
            "long",
            "not-json",
            "not-an-object",
            "refused",
            "closed",
            "cut-off",
            "closed-then-ok",
            "busy-then-ok",
            "busy-twice-then-ok",
            "busy",
        ],
    )
    def test_same_outcome(self, short_dir: Path, replies: list[bytes], reply: bytes | None, attempts: int) -> None:
        expected = None if reply is None else json.loads(reply)
        for name, send in (("shipped", self._shipped), ("cli", self._cli)):
            with FakeDaemon(str(short_dir / f"{name}.sock"), *replies) as fake:
                assert send(str(short_dir / f"{name}.sock")) == expected, name
            assert len(fake.requests) == attempts, name

    def test_a_restarting_daemon(self, short_dir: Path) -> None:
        # A restart leaves no socket for about half a second; the retries span 1.25 s.
        def start(path: str, started: list[FakeDaemon]) -> None:
            started.append(FakeDaemon(path, self.OK))

        for name, send in (("shipped", self._shipped), ("cli", self._cli)):
            path = str(short_dir / f"{name}.sock")
            started: list[FakeDaemon] = []
            timer = threading.Timer(0.5, start, args=(path, started))
            timer.start()
            try:
                assert send(path, trn_lock_cli.RETRY_DELAYS_SECONDS) == json.loads(self.OK), name
            finally:
                timer.join()
                for fake in started:
                    fake.close()

    def test_a_refused_permission_is_not_sent_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        attempts: list[str] = []

        class NoAccess:
            def __init__(self, *_args: Any) -> None: ...

            def __enter__(self) -> "NoAccess":
                return self

            def __exit__(self, *_exc: object) -> None: ...

            def settimeout(self, _seconds: float) -> None: ...

            def connect(self, path: str) -> None:
                attempts.append(path)
                raise PermissionError(errno.EACCES, "Permission denied")

        monkeypatch.setattr(socket, "socket", NoAccess)
        assert self._shipped("/shipped.sock") is None and self._cli("/cli.sock") is None
        assert attempts == ["/shipped.sock", "/cli.sock"]

    def test_a_busy_real_daemon(self, short_dir: Path) -> None:
        # One connection allowed, held by an idle client until 0.4 s in: the retry at 1.25 s gets the slot.
        server = _daemon_with_cap(short_dir, "busy", max_connections=1)
        try:
            for name, send in (("shipped", self._shipped), ("cli", self._cli)):
                idle = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                idle.connect(server.socket_path)
                timer = threading.Timer(0.4, idle.close)
                timer.start()
                try:
                    reply = send(server.socket_path, trn_lock_cli.RETRY_DELAYS_SECONDS)
                finally:
                    timer.join()
                assert reply is not None and "result" in reply, (name, reply)
        finally:
            server.shutdown()
            server.close()


class TestConnectDaemonBackend:
    def test_healthy_daemon(self, daemon: LockDaemonServer) -> None:
        executor = InProcessExecutor()
        assert isinstance(connect_daemon_backend(executor, socket_path=daemon.socket_path), DaemonLockBackend)
        assert executor.calls == ["_remote_daemon_request"], "no lock helper deployed"

    def test_no_daemon(self, short_dir: Path) -> None:
        with pytest.raises(LockDaemonUnavailableError) as info:
            connect_daemon_backend(InProcessExecutor(), socket_path=str(short_dir / "none.sock"))
        assert isinstance(info.value, ConnectionError)

    def test_unsupported_protocol(self) -> None:
        ping = {"protocol_version": SUPPORTED_DAEMON_PROTOCOL_VERSION + 1, "script_version": 8, "lock_version": 5}
        with pytest.raises(LockDaemonProtocolError) as info:
            connect_daemon_backend(ScriptedExecutor(_ok(ping)))
        assert info.value.retryable is True

    @pytest.mark.parametrize(
        "reply",
        [
            {"response": {"error": {"code": "internal", "message": "x"}}},
            {"response": {"error": {"code": "denied", "message": "x"}}},
            {"response": {}},
            {"response": {"result": {"protocol_version": "1"}}},
        ],
    )
    def test_bad_ping(self, reply: Any) -> None:
        with pytest.raises(LockDaemonUnavailableError):
            connect_daemon_backend(ScriptedExecutor(reply))

    def test_defaults(self) -> None:
        ping = {"protocol_version": SUPPORTED_DAEMON_PROTOCOL_VERSION, "script_version": 8, "lock_version": 5}
        executor = ScriptedExecutor(_ok(ping))
        connect_daemon_backend(executor)
        call = executor.calls[0]
        assert call.kwargs["socket_path"] == DAEMON_SOCKET_PATH
        assert call.kwargs["socket_timeout"] == DAEMON_REQUEST_TIMEOUT_SECONDS
        assert call.rpc_timeout == LOCK_RPC_TIMEOUT_SECONDS
        assert executor.requests() == [{"command": "ping", "args": {}}]

    def test_a_busy_daemon_is_asked_again(self, short_dir: Path) -> None:
        server = _daemon_with_cap(short_dir, "busy", max_connections=1)
        idle = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            idle.connect(server.socket_path)
            threading.Timer(0.4, idle.close).start()
            backend = connect_daemon_backend(InProcessExecutor(), socket_path=server.socket_path)
            assert backend.is_host_draining().status == LockStatus.UNDRAINED
        finally:
            idle.close()
            server.shutdown()
            server.close()


def _operations(cls: type) -> dict[str, inspect.Signature]:
    """The lock operations ``cls`` defines, with their signatures."""
    return {
        name: inspect.signature(member)
        for name, member in vars(cls).items()
        if callable(member) and not name.startswith("_") and name != "request"
    }


class TestLockBackend:
    """LockBackend is the lock code's functions without the state file and version, and DaemonLockBackend is one."""

    def test_operations_are_the_daemons_lock_commands(self) -> None:
        assert set(_operations(LockBackend)) == {command.value for command in trn_lockd.LOCK_COMMANDS}

    def test_parameters_match_the_lock_code(self) -> None:
        for name, signature in _operations(LockBackend).items():
            function = getattr(remote_lock_scripts, name)
            hints = typing.get_type_hints(function)
            expected = [
                (p.name, p.kind, p.default, hints[p.name])
                for p in inspect.signature(function).parameters.values()
                if p.name not in trn_lockd.DAEMON_ARGUMENTS
            ]
            if name == "release":
                # The one difference: a release must name its entry, as trn-lockd requires. The
                # lock code's release by expiry alone is LegacyLockBackend.release_by_expiry.
                entry_id = ("entry_id", inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.empty, str)
                expected = [entry_id if p[0] == "entry_id" else p for p in expected]
            protocol_hints = typing.get_type_hints(getattr(LockBackend, name))
            params = list(signature.parameters.values())[1:]
            assert [(p.name, p.kind, p.default, protocol_hints[p.name]) for p in params] == expected, name
            assert protocol_hints["return"] is hints["return"] is LockResult, name

    @pytest.mark.parametrize("backend", [LegacyLockBackend, DaemonLockBackend])
    def test_backends_implement_it(self, backend: type) -> None:
        assert _operations(LockBackend).items() <= _operations(backend).items()


class TestLegacyLockBackend:
    """Each operation makes exactly the remote call the module-level function makes today."""

    @pytest.mark.parametrize(
        "method, args, kwargs, function, function_args",
        [
            (
                "poll",
                [TOTAL_CORES, 2, 60, "e0", True, 2],
                {"caller_id": "c", "hold": True, "hold_cap_seconds": 9},
                lock_client.poll,
                [TOTAL_CORES, 2, 60, 5, "e0", True, 2],
            ),
            (
                "poll",
                [TOTAL_CORES, 2, 60, "e0", False, 1],
                {},
                lock_client.poll,
                [TOTAL_CORES, 2, 60, 5, "e0", False, 1],
            ),
            ("probe", [TOTAL_CORES, 2, 60], {}, lock_client.probe, [TOTAL_CORES, 2, 60, 5]),
            ("dequeue", [TOTAL_CORES, "e0"], {"caller_id": "c"}, lock_client.dequeue, [TOTAL_CORES, 5, "e0"]),
            ("release", [[0, 1]], {"entry_id": "e0", "expected_expiry": 7}, lock_client.release, [[0, 1], 5]),
            (
                "release",
                [[0, 1]],
                {"entry_id": "e0", "expected_expiry": 7, "clean_exit": False},
                lock_client.release,
                [[0, 1], 5],
            ),
            ("drain", [30], {}, lock_client.drain, [30, 5]),
            ("undrain", [], {}, lock_client.undrain, [5]),
            ("is_host_draining", [], {}, lock_client.is_host_draining, [5]),
        ],
    )
    def test_same_remote_call_as_today(
        self,
        method: str,
        args: list[Any],
        kwargs: dict[str, Any],
        function: Callable[..., Any],
        function_args: list[Any],
    ) -> None:
        via_backend = ScriptedExecutor({"status": "DRAINING"})
        result = getattr(LegacyLockBackend(via_backend, 5), method)(*args, **kwargs)
        direct = ScriptedExecutor({"status": "DRAINING"})
        function(direct, *function_args, **kwargs)
        assert via_backend.calls == direct.calls
        assert via_backend.calls[0].name == "_remote_lock_operation"
        assert result == LockResult(status=LockStatus.DRAINING)

    def test_release_by_expiry(self) -> None:
        via_backend = ScriptedExecutor({"status": "RELEASED"})
        LegacyLockBackend(via_backend, 5).release_by_expiry([0, 1], 7, caller_id="c", clean_exit=False)
        direct = ScriptedExecutor({"status": "RELEASED"})
        lock_client.release(direct, [0, 1], 5, caller_id="c", expected_expiry=7, clean_exit=False)
        assert via_backend.calls == direct.calls


def _backend(executor: ScriptedExecutor) -> DaemonLockBackend:
    return DaemonLockBackend(executor, socket_path="/s.sock", timeout=7)


def _poll_args(**overrides: Any) -> dict[str, Any]:
    """The arguments a poll sends: the required ones, and ``overrides``."""
    args = {"total_cores": TOTAL_CORES, "num_physical": 2, "timeout_seconds": 60, "entry_id": "e0", "ready": True}
    return {**args, "lnc_config": 2, **overrides}


class TestDaemonLockBackend:
    """Each operation sends one request named after its lock function, with the arguments not at their defaults."""

    @pytest.mark.parametrize(
        "call, expected",
        [
            (lambda b: b.poll(TOTAL_CORES, 2, 60, "e0", True, 2), {"command": "poll", "args": _poll_args()}),
            (
                lambda b: b.poll(TOTAL_CORES, 2, 60, "e0", False, 1, caller_id="c", hold=True, hold_cap_seconds=9),
                {
                    "command": "poll",
                    "args": _poll_args(ready=False, lnc_config=1, caller_id="c", hold=True, hold_cap_seconds=9),
                },
            ),
            (
                lambda b: b.probe(TOTAL_CORES, 2, 60),
                {"command": "probe", "args": {"total_cores": TOTAL_CORES, "num_physical": 2, "timeout_seconds": 60}},
            ),
            (
                lambda b: b.dequeue(TOTAL_CORES, "e0", caller_id="c"),
                {"command": "dequeue", "args": {"total_cores": TOTAL_CORES, "entry_id": "e0", "caller_id": "c"}},
            ),
            (
                lambda b: b.release([0, 1], caller_id="c", expected_expiry=7, entry_id="e0"),
                {
                    "command": "release",
                    "args": {"core_ids": [0, 1], "caller_id": "c", "expected_expiry": 7, "entry_id": "e0"},
                },
            ),
            (
                lambda b: b.release([0, 1], expected_expiry=7, clean_exit=False, entry_id="e0"),
                {
                    "command": "release",
                    "args": {"core_ids": [0, 1], "expected_expiry": 7, "clean_exit": False, "entry_id": "e0"},
                },
            ),
            (lambda b: b.drain(30), {"command": "drain", "args": {"timeout_seconds": 30}}),
            (lambda b: b.undrain(), {"command": "undrain", "args": {}}),
            (lambda b: b.is_host_draining(), {"command": "is_host_draining", "args": {}}),
        ],
        ids=[
            "poll",
            "poll-hold",
            "probe",
            "dequeue",
            "release",
            "release-failed-run",
            "drain",
            "undrain",
            "is_host_draining",
        ],
    )
    def test_request(self, call: Callable[[DaemonLockBackend], Any], expected: dict[str, Any]) -> None:
        executor = ScriptedExecutor(_ok({"status": "RELEASED"}))
        call(_backend(executor))
        assert executor.requests() == [expected]

    def test_transport(self) -> None:
        executor = ScriptedExecutor(_ok({"status": "RELEASED"}))
        _backend(executor).undrain()
        sent = executor.calls[0]
        assert sent.name == "_remote_daemon_request"
        assert (sent.kwargs["socket_path"], sent.kwargs["socket_timeout"]) == ("/s.sock", 7)
        # The command-line client's retries.
        assert sent.kwargs["retry_delays"] == trn_lock_cli.RETRY_DELAYS_SECONDS
        assert sent.rpc_timeout == LOCK_RPC_TIMEOUT_SECONDS

    def test_ping(self) -> None:
        versions = {"protocol_version": 1, "script_version": 8, "lock_version": 8}
        assert _backend(ScriptedExecutor(_ok(versions))).ping() == trn_lockd.PingResult(**versions)

    def test_errors_share_a_base(self) -> None:
        errors = [
            LockDaemonUnavailableError("x"),
            LockDaemonRejectedError(ErrorCode.DENIED, "x"),
            LockDaemonInternalError("x"),
            LockDaemonProtocolError(2, 1),
        ]
        assert all(isinstance(e, LockDaemonError) for e in errors)
        assert [e.retryable for e in errors] == [True, False, True, True]
        assert isinstance(errors[0], ConnectionError)

    # A value for each parameter of a lock operation; for an optional one, one that is not its default.
    VALUES: dict[str, Any] = {
        "total_cores": TOTAL_CORES,
        "num_physical": 2,
        "timeout_seconds": 60,
        "entry_id": "e0",
        "ready": True,
        "lnc_config": 2,
        "core_ids": [0, 1],
        "caller_id": "c",
        "hold": True,
        "hold_cap_seconds": 9,
        "expected_expiry": 7,
        "clean_exit": False,
    }

    @pytest.mark.parametrize("operation", sorted(_operations(LockBackend)))
    def test_arguments_at_their_defaults_are_not_sent(self, operation: str) -> None:
        parameters = list(_operations(LockBackend)[operation].parameters.values())[1:]
        required = {p.name: self.VALUES[p.name] for p in parameters if p.default is p.empty}
        defaults = {p.name: p.default for p in parameters if p.default is not p.empty}
        others = {name: self.VALUES[name] for name in defaults}
        for call, sent in [
            (required, required),
            ({**required, **defaults}, required),
            ({**required, **others}, {**required, **others}),
        ]:
            executor = ScriptedExecutor(_ok({"status": "RELEASED"}))
            getattr(_backend(executor), operation)(**call)
            assert executor.requests() == [{"command": operation, "args": sent}], call

    def test_result(self) -> None:
        result = {"status": "ALLOCATED", "cores": [2, 3], "expiry": 99, "should_reset_cores": False}
        got = _backend(ScriptedExecutor(_ok(result))).poll(TOTAL_CORES, 2, 60, "e0", True, 2)
        assert got == LockResult(status=LockStatus.ALLOCATED, cores=[2, 3], expiry=99, should_reset_cores=False)

    def test_internal_error_is_retryable(self) -> None:
        executor = ScriptedExecutor({"response": {"error": {"code": "internal", "message": "boom"}}})
        with pytest.raises(LockDaemonInternalError) as info:
            _backend(executor).probe(TOTAL_CORES, 1, 60)
        assert info.value.retryable is True
        assert "boom" in str(info.value)

    @pytest.mark.parametrize("code", ["bad_request", "denied"])
    def test_rejections_are_not_retryable(self, code: str) -> None:
        executor = ScriptedExecutor({"response": {"error": {"code": code, "message": "no"}}})
        with pytest.raises(LockDaemonRejectedError) as info:
            _backend(executor).drain(30)
        assert info.value.code is ErrorCode(code)
        assert info.value.retryable is False

    @pytest.mark.parametrize(
        "reply",
        [
            {"error": "ConnectionRefusedError: refused"},
            {"response": "nope"},
            {"response": {}},
            # A misspelt code is a malformed reply, not a refusal that retrying cannot help.
            {"response": {"error": {"code": "internl", "message": "x"}}},
            {"response": {"result": {"status": "NOT_A_STATUS"}}},
            None,
        ],
    )
    def test_transport_or_malformed_reply_fails_closed(self, reply: Any) -> None:
        with pytest.raises(LockDaemonUnavailableError):
            _backend(ScriptedExecutor(reply)).release([0], entry_id="e0")


class TestEndToEnd:
    """Real trn-lockd and the real shipped function."""

    def test_lock_cycle(self, daemon: LockDaemonServer) -> None:
        backend: LockBackend = connect_daemon_backend(InProcessExecutor(), socket_path=daemon.socket_path)
        assert backend.probe(TOTAL_CORES, 2, 60).status == LockStatus.IN_QUEUE
        assert backend.poll(TOTAL_CORES, 2, 60, "e0", True, 2).status == LockStatus.IN_QUEUE
        grant = backend.poll(TOTAL_CORES, 2, 60, "e0", True, 2, caller_id="gw0:test")
        assert grant.status == LockStatus.ALLOCATED and grant.cores is not None and len(grant.cores) == 2
        assert backend.is_host_draining().status == LockStatus.UNDRAINED
        not_mine = backend.release(grant.cores, expected_expiry=grant.expiry, entry_id="e1")
        assert not_mine.cores == [] and not_mine.message is not None
        released = backend.release(grant.cores, caller_id="gw0:test", expected_expiry=grant.expiry, entry_id="e0")
        assert released == LockResult(status=LockStatus.RELEASED, cores=grant.cores)
        assert backend.poll(TOTAL_CORES, 2, 60, "e2", False, 2).status == LockStatus.IN_QUEUE
        assert backend.dequeue(TOTAL_CORES, "e2").status == LockStatus.RELEASED

    def test_an_older_daemon_serves_calls_that_leave_newer_parameters_unset(
        self, daemon: LockDaemonServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A daemon installed before poll had ``hold_cap_seconds``, modelled by a poll without it."""
        original = trn_lockd.LOCK_COMMANDS[Command.POLL]

        def older_poll(
            *,
            locks_file: str,
            version: int,
            total_cores: int,
            num_physical: int,
            timeout_seconds: int,
            entry_id: str,
            ready: bool,
            lnc_config: int,
            caller_id: str | None = None,
            hold: bool = False,
        ) -> LockResult:
            return original.fn(
                locks_file=locks_file,
                version=version,
                total_cores=total_cores,
                num_physical=num_physical,
                timeout_seconds=timeout_seconds,
                entry_id=entry_id,
                ready=ready,
                lnc_config=lnc_config,
                caller_id=caller_id,
                hold=hold,
            )

        monkeypatch.setitem(trn_lockd.LOCK_COMMANDS, Command.POLL, replace(original, fn=older_poll))
        backend = connect_daemon_backend(InProcessExecutor(), socket_path=daemon.socket_path)
        assert backend.poll(TOTAL_CORES, 2, 60, "e0", True, 2, caller_id="c", hold=True).status == LockStatus.IN_QUEUE
        with pytest.raises(LockDaemonRejectedError, match="unexpected arguments: hold_cap_seconds"):
            backend.poll(TOTAL_CORES, 2, 60, "e1", True, 2, hold=True, hold_cap_seconds=9)

    def test_admin_commands_denied(self, daemon: LockDaemonServer) -> None:
        backend = connect_daemon_backend(InProcessExecutor(), socket_path=daemon.socket_path)
        with pytest.raises(LockDaemonRejectedError) as info:
            backend.drain(30)
        assert info.value.code is ErrorCode.DENIED


class TestSshHostOverTrnLockd:
    """A host in the trn-lockd lock mode: the harness takes and gives back its cores through the real trn-lockd."""

    def test_an_allocation_is_committed_and_released_through_trn_lockd(
        self, daemon: LockDaemonServer, tmp_path: Path
    ) -> None:
        host = _make_ssh_host(tmp_path, total_physical_cores=TOTAL_CORES)
        version_file = tmp_path / "infra_version.json"
        version_file.write_text(
            json.dumps(
                {
                    lock_client.MIN_CLIENT_VERSION_KEY: lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION,
                    lock_client.LOCK_MODE_KEY: lock_client.LockMode.TRN_LOCKD.value,
                }
            )
        )
        locks_file = Path(daemon.service.config.locks_file)
        deploy = MagicMock(side_effect=AssertionError("nothing is deployed on a host locked through trn-lockd"))
        with (
            patch.object(lock_client, "REMOTE_VERSION_JSON", str(version_file)),
            patch.object(lock_client, "initialize_and_deploy", deploy),
            patch.object(
                host_management,
                "connect_daemon_backend",
                functools.partial(connect_daemon_backend, socket_path=daemon.socket_path),
            ),
            patch.object(host, "_get_remote_executor", return_value=InProcessExecutor()),
            patch.object(host, "get_instance_type", return_value="trn2.3xlarge"),
        ):
            with host.get_core_allocation(_cm_collector(), collective_ranks=1, lnc_config=2) as allocation:
                manager = host._core_lock_manager
                assert manager is not None and not manager.uses_lock_helper
                held = json.loads(locks_file.read_text())["physical_neuron_cores_lock_owner"]
                assert len(allocation.logical_core_ids) == 1
                assert sorted(held.values()) == [manager.entry_id, manager.entry_id]
            state = json.loads(locks_file.read_text())

        assert not [
            core for core, expiry in state["physical_neuron_cores_lock_timeout"].items() if expiry > time.time()
        ]
        deploy.assert_not_called()
