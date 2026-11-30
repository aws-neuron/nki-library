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
"""``DaemonLockBackend``: the lock operations served by the host's trn-lockd, over its Unix socket."""

from collections.abc import Callable
from typing import Any, TypeVar

from ..scripts import trn_lock_cli, trn_lockd
from ..scripts.remote_lock_scripts import LockResult
from ..scripts.trn_lockd import (
    Command,
    ErrorCode,
    MalformedReplyError,
    PingResult,
    ReplyError,
    Request,
    parse_lock_result,
    parse_reply,
)
from .backend import LockBackend, RemoteCaller
from .client import LOCK_RPC_TIMEOUT_SECONDS

DAEMON_SOCKET_PATH = trn_lockd.DEFAULT_SOCKET_PATH
# The daemon protocol this client speaks: that of the trn-lockd it ships with.
SUPPORTED_DAEMON_PROTOCOL_VERSION = trn_lockd.PROTOCOL_VERSION
DAEMON_REQUEST_TIMEOUT_SECONDS = 30


class LockDaemonError(Exception):
    """An error from trn-lockd or the way to it. ``retryable`` says whether another attempt, on
    this host or another, may succeed."""

    retryable = False


class LockDaemonUnavailableError(LockDaemonError, ConnectionError):
    """The lock daemon could not be reached, or its reply was malformed.

    A ``ConnectionError`` (so an ``OSError``) on purpose: host selection treats it like a lost
    connection and marks the host unavailable, rather than falling back to the legacy lock
    files on a host whose lock state the daemon owns.
    """

    retryable = True


class LockDaemonRejectedError(LockDaemonError):
    """The lock daemon refused the request (``bad_request`` or ``denied``); retrying cannot help."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(f"lock daemon rejected the request ({code.value}): {message}")
        self.code = code
        self.message = message


class LockDaemonInternalError(LockDaemonError):
    """The lock daemon failed while serving the request; a later attempt may succeed."""

    retryable = True

    def __init__(self, message: str) -> None:
        super().__init__(f"lock daemon internal error: {message}")
        self.message = message


class LockDaemonProtocolError(LockDaemonError):
    """The lock daemon speaks a protocol version this client does not support; another host may."""

    retryable = True

    def __init__(self, daemon_version: int, supported_version: int) -> None:
        super().__init__(f"lock daemon speaks protocol v{daemon_version}, this client supports v{supported_version}")


def _remote_daemon_request(socket_path, request_line, socket_timeout, retry_delays):
    """Send one request line to the lock daemon socket and return its reply; runs on the host.

    The host's copy of ``trn_lock_cli.request``, which a unit test holds it to: ``socket_timeout``
    bounds the whole exchange, retries included, and the request is sent again after each of
    ``retry_delays`` when the daemon did not take it. Never raises for transport problems, so the
    caller gets a typed outcome rather than a remote traceback. Returns ``{"response": <decoded
    reply>}`` or ``{"error": "<reason>"}``. No parameter may be named ``timeout``:
    ``RemoteExecutor.call_function`` takes that keyword for the call itself.
    """
    import json
    import socket
    import time

    deadline = time.monotonic() + socket_timeout

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("timed out")
        return left

    def exchange():
        # One attempt. ConnectionError: the connection ended without a complete reply.
        data = b""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(remaining())
            sock.connect(socket_path)
            sock.settimeout(remaining())
            sock.sendall(request_line.encode() + b"\n")
            while b"\n" not in data:
                sock.settimeout(remaining())
                chunk = sock.recv(65536)
                if not chunk:
                    break
                data += chunk
        line = data[: data.index(b"\n") + 1] if b"\n" in data else data
        if not line.endswith(b"\n"):
            ended = "before the end of its reply" if line else "without a reply"
            raise ConnectionError(f"lock daemon closed the connection {ended}")
        try:
            response = json.loads(line)
        except (ValueError, RecursionError):
            raise ValueError("lock daemon reply is not valid JSON") from None
        if not isinstance(response, dict):
            raise ValueError("lock daemon reply is not a JSON object")
        return response

    def is_internal_error(response):
        error = response.get("error")
        return isinstance(error, dict) and error.get("code") == "internal"

    def send():
        for delay in retry_delays:
            try:
                response = exchange()
            except PermissionError:
                raise
            except OSError:
                if time.monotonic() + delay >= deadline:
                    raise
            else:
                if not is_internal_error(response) or time.monotonic() + delay >= deadline:
                    return response
            time.sleep(delay)
        return exchange()

    try:
        return {"response": send()}
    except (OSError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


_R = TypeVar("_R")


def _result_of(outcome: Any, parse_result: Callable[[Any], _R]) -> _R:
    """The result in an outcome of ``_remote_daemon_request``, read with ``parse_result``.

    A daemon that cannot be reached or answers a malformed reply raises
    ``LockDaemonUnavailableError``. An ``internal`` error raises ``LockDaemonInternalError``, and
    ``bad_request`` or ``denied`` raises ``LockDaemonRejectedError``.
    """
    if isinstance(outcome, dict) and "error" in outcome:
        raise LockDaemonUnavailableError(f"lock daemon unavailable: {outcome['error']}")
    if not isinstance(outcome, dict) or "response" not in outcome:
        raise LockDaemonUnavailableError(f"unexpected outcome from the lock daemon request: {outcome!r}")
    try:
        reply = parse_reply(outcome["response"], parse_result)
    except MalformedReplyError as e:
        raise LockDaemonUnavailableError(f"malformed lock daemon reply: {e}") from e
    if isinstance(reply, ReplyError):
        if reply.code is ErrorCode.INTERNAL:
            raise LockDaemonInternalError(reply.message)
        raise LockDaemonRejectedError(reply.code, reply.message)
    return reply


class DaemonLockBackend:
    """``LockBackend`` served by one host's trn-lockd: each operation is one daemon request.

    Requests are sent through ``executor``, so the daemon sees the session's own login user, with
    the retries of ``trn_lock_cli.request``. Arguments left at their defaults are not sent, so a
    daemon that predates an optional parameter still serves the calls that do not use it.

    Besides the ``LockDaemonError`` subclasses, an operation raises whatever ``executor`` raises for
    the call itself, such as ``RemoteExecutorError`` when the host cannot be reached.
    """

    def __init__(
        self,
        executor: RemoteCaller,
        socket_path: str = DAEMON_SOCKET_PATH,
        timeout: float = DAEMON_REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self._executor = executor
        self._socket_path = socket_path
        self._timeout = timeout

    def ping(self) -> PingResult:
        """The daemon's versions. Raises ``LockDaemonUnavailableError`` if it does not answer properly."""
        try:
            return self._request(Command.PING, {}, PingResult.parse)
        except (LockDaemonRejectedError, LockDaemonInternalError) as e:
            raise LockDaemonUnavailableError(f"lock daemon did not answer ping: {e}") from e

    def _request(self, command: Command, args: dict[str, Any], parse_result: Callable[[Any], _R]) -> _R:
        """Send one request to the daemon and return its result (see ``_result_of`` for errors)."""
        outcome = self._executor.call_function(
            _remote_daemon_request,
            timeout=LOCK_RPC_TIMEOUT_SECONDS,
            socket_path=self._socket_path,
            request_line=Request(command, args).to_json(),
            socket_timeout=self._timeout,
            retry_delays=trn_lock_cli.RETRY_DELAYS_SECONDS,
        )
        return _result_of(outcome, parse_result)

    def _lock(self, command: Command, args: dict[str, Any]) -> LockResult:
        return self._request(command, args, parse_lock_result)

    def poll(
        self,
        total_cores: int,
        num_physical: int,
        timeout_seconds: int,
        entry_id: str,
        ready: bool,
        lnc_config: int,
        caller_id: str | None = None,
        hold: bool = False,
        hold_cap_seconds: int | None = None,
    ) -> LockResult:
        args: dict[str, Any] = {
            "total_cores": total_cores,
            "num_physical": num_physical,
            "timeout_seconds": timeout_seconds,
            "entry_id": entry_id,
            "ready": ready,
            "lnc_config": lnc_config,
        }
        if caller_id is not None:
            args["caller_id"] = caller_id
        if hold:
            args["hold"] = True
        if hold_cap_seconds is not None:
            args["hold_cap_seconds"] = hold_cap_seconds
        return self._lock(Command.POLL, args)

    def probe(self, total_cores: int, num_physical: int, timeout_seconds: int) -> LockResult:
        args = {"total_cores": total_cores, "num_physical": num_physical, "timeout_seconds": timeout_seconds}
        return self._lock(Command.PROBE, args)

    def dequeue(self, total_cores: int, entry_id: str, caller_id: str | None = None) -> LockResult:
        args: dict[str, Any] = {"total_cores": total_cores, "entry_id": entry_id}
        if caller_id is not None:
            args["caller_id"] = caller_id
        return self._lock(Command.DEQUEUE, args)

    def release(
        self,
        core_ids: list[int],
        caller_id: str | None = None,
        expected_expiry: int | None = None,
        clean_exit: bool = True,
        *,
        entry_id: str,
    ) -> LockResult:
        args: dict[str, Any] = {"core_ids": core_ids, "entry_id": entry_id}
        if caller_id is not None:
            args["caller_id"] = caller_id
        if expected_expiry is not None:
            args["expected_expiry"] = expected_expiry
        if not clean_exit:
            args["clean_exit"] = False
        return self._lock(Command.RELEASE, args)

    def is_host_draining(self) -> LockResult:
        return self._lock(Command.IS_HOST_DRAINING, {})

    def drain(self, timeout_seconds: int) -> LockResult:
        return self._lock(Command.DRAIN, {"timeout_seconds": timeout_seconds})

    def undrain(self) -> LockResult:
        return self._lock(Command.UNDRAIN, {})


def connect_daemon_backend(
    executor: RemoteCaller,
    socket_path: str = DAEMON_SOCKET_PATH,
    timeout: float = DAEMON_REQUEST_TIMEOUT_SECONDS,
) -> LockBackend:
    """The lock backend of one host's trn-lockd, after checking that the daemon answers ``ping``.

    Raises ``LockDaemonUnavailableError`` if the daemon cannot be reached or does not answer
    ``ping`` properly, and ``LockDaemonProtocolError`` if it speaks an unsupported protocol.
    """
    backend = DaemonLockBackend(executor, socket_path=socket_path, timeout=timeout)
    protocol_version = backend.ping().protocol_version
    if protocol_version != SUPPORTED_DAEMON_PROTOCOL_VERSION:
        raise LockDaemonProtocolError(protocol_version, SUPPORTED_DAEMON_PROTOCOL_VERSION)
    return backend
