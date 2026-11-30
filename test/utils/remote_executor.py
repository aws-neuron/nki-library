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
"""Persistent remote Python process for low-latency command execution over SSH.

Opens a single SSH channel running a Python server process. Subsequent calls
exchange newline-delimited JSON, avoiding the ~1.4s overhead of opening a new
channel per command.

Usage::

    executor = RemoteExecutor(connection)
    executor.call("ping")                                    # -> "ok"
    executor.call("shell", command="whoami")                 # -> {"returncode": 0, "stdout": "..."}
    executor.call("exec_python", code="result = 1 + 1")     # -> 2
    executor.call_function_with_timeout(func, 30, x=1)      # -> func(x=1), or RemoteExecutorTimeout after 30 s
    executor.close()

A call with a time limit spends it on everything the call needs, starting the server included when it is not running.
"""

import contextlib
import filecmp
import inspect
import json
import logging
import os
import secrets
import shlex
import threading
import time
from collections.abc import Iterator
from types import FunctionType
from typing import TYPE_CHECKING, Any

from .host_communication import SshChannel, SshChannelOpenError, SshChannelOpenTimeout

if TYPE_CHECKING:
    from .host_communication import HostCommunication

logger = logging.getLogger(__name__)

# Seconds the executor's own exchanges with its server may take: the ping that checks a new channel and the shutdown
# that ends one. The server answers both without running anything.
CONTROL_CALL_TIMEOUT_SECONDS = 30.0


def _server_main():
    """JSON-RPC server loop. Runs on the remote host, reads stdin, writes stdout."""
    import json  # noqa: E401
    import os
    import subprocess
    import sys
    import traceback

    token = os.environ.get("_EXECUTOR_TOKEN", "")

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        rid = req.get("id")
        if req.get("token") != token:
            resp = {"id": rid, "error": "invalid token"}
            json.dump(resp, sys.stdout)
            sys.stdout.write("\n")
            sys.stdout.flush()
            continue
        method = req.get("method")
        params = req.get("params", {})
        try:
            if method == "ping":
                resp = {"id": rid, "result": "ok"}
            elif method == "shell":
                r = subprocess.run(params["command"], shell=True, capture_output=True, text=True)
                resp = {"id": rid, "result": {"returncode": r.returncode, "stdout": r.stdout, "stderr": r.stderr}}
            elif method == "exec_python":
                env: dict[str, Any] = {}
                exec(params["code"], env)
                resp = {"id": rid, "result": env.get("result")}
            elif method == "shutdown":
                json.dump({"id": rid, "result": "ok"}, sys.stdout)
                sys.stdout.write("\n")
                sys.stdout.flush()
                break
            else:
                resp = {"id": rid, "error": "unknown method: " + str(method)}
        except Exception:
            resp = {"id": rid, "error": traceback.format_exc()}
        json.dump(resp, sys.stdout)
        sys.stdout.write("\n")
        sys.stdout.flush()


class RemoteExecutorError(Exception):
    """Raised when the remote server returns an error or the channel fails."""


class RemoteExecutorTimeout(RemoteExecutorError):
    """Raised when a call with a time limit does not finish within it (see ``RemoteExecutor.call``)."""


class _Deadline:
    """The time by which a call, or a part of it, must be over, counted from the creation of the object."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._expires_at = time.monotonic() + seconds

    def left(self) -> float:
        """Return the seconds left, which are none, or fewer, once the deadline has passed."""
        return self._expires_at - time.monotonic()

    def or_sooner(self, seconds: float) -> "_Deadline":
        """Return this deadline, or a new one that ends in ``seconds`` when that is sooner."""
        return self if self.left() <= seconds else _Deadline(seconds)


def _opening_timeout(deadline: _Deadline) -> RemoteExecutorTimeout:
    """Return the error for a call whose new channel was not open, with its server started, in time."""
    return RemoteExecutorTimeout(
        f"The call's {deadline.seconds:g}s deadline passed while its channel was opened; nothing was sent"
    )


def _close_in_background(channel: SshChannel) -> None:
    """Close ``channel`` on a daemon thread, ignoring any error of the close.

    Closing a channel writes to its connection, which can block for as long as the connection is unresponsive: a
    paramiko channel waits up to 30 seconds for a key exchange to end, then writes with no time limit. A channel that
    is given up because its exchange failed or ran out of time is therefore closed on another thread, so that neither
    the call that gave it up nor the calls waiting for the executor wait for the close.
    """

    def close() -> None:
        with contextlib.suppress(Exception):
            channel.close()

    threading.Thread(target=close, name="close-remote-executor-channel", daemon=True).start()


def _bound_next_operation(channel: SshChannel, deadline: _Deadline | None) -> None:
    """Limit the next blocking operation of ``channel`` to the time left until ``deadline``.

    Each operation gets only the time that is left, so the deadline bounds the whole exchange. Does nothing without a
    deadline.

    Raises:
        TimeoutError: If the deadline has passed. No operation is bounded by a time that is already up.
    """
    if deadline is None:
        return
    left = deadline.left()
    if left <= 0:
        raise TimeoutError("the deadline has passed")
    channel.settimeout(left)


def _send(channel: SshChannel, data: bytes, deadline: _Deadline | None) -> None:
    """Send ``data`` on ``channel``, within ``deadline`` if there is one.

    A channel waits up to its timeout each time its peer has room for only a part of the data, and sending all the
    data takes as many waits as there are parts, so a timeout set once does not bound a send. With a deadline the
    data is sent a part at a time, and the time that is left is set before each part, so that no wait for the peer
    outlasts the deadline. Each part is offered as a view of what is left, so that a peer that takes a little at a
    time does not make the request be copied for every part.
    """
    if deadline is None:
        channel.sendall(data)
        return
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        _bound_next_operation(channel, deadline)
        taken = channel.send(view[sent:])
        if taken == 0:
            raise RemoteExecutorError("Remote executor channel closed unexpectedly")
        sent += taken


class RemoteSourceUnavailableError(RemoteExecutorError):
    """Raised when the source of a function to run remotely can't be loaded locally.

    A local fault, not a host one: it's raised before anything is sent to the host,
    and every host would fail the same way. It's deliberately not an ``OSError``, so a
    caller's connection-error handling doesn't take it for an unreachable host.
    """


def _same_file(path_a: str, path_b: str) -> bool:
    """Whether both paths name one existing file (one may reach it through a link)."""
    try:
        return os.path.samefile(path_a, path_b)
    except OSError:
        return False


def _same_content(path_a: str, path_b: str) -> bool:
    """Whether both paths name existing files with the same bytes."""
    try:
        return filecmp.cmp(path_a, path_b, shallow=False)
    except OSError:
        return False


def _function_source(func: FunctionType) -> str:
    """Return the source text of ``func`` with ``inspect.getsource``, or raise a local error.

    ``inspect.getsource`` reads the file the code object names (``co_filename``).
    pytest's assertion rewriter caches each rewritten ``.pyc`` with the path it
    imported the source by and, unlike Python's own loader, never corrects it. So a
    ``.pyc`` written in another tree names that tree's copy of the file: once that
    copy is gone ``inspect`` fails, and while it holds other code ``inspect`` returns
    that code. When ``co_filename`` names another file of the same name as the file
    of the module that defines ``func`` (its globals' ``__file__``), this refuses
    instead of shipping it, unless the two are one file through a link, or hold the
    same bytes (an unchanged copy, whose code ``inspect`` returns correctly).

    ``__file__`` is used, not ``__spec__.origin``: a module's spec can have no
    location, while ``__file__`` still names the module's file.

    Raises:
        TypeError: If ``func`` isn't a Python function, as ``inspect.getsource`` does.
        RemoteSourceUnavailableError: If the source can't be loaded, or the code object
            names another tree's copy of its module's file that is missing or differs,
            naming the function, the reason and, for another tree's copy, both paths.
    """
    func = inspect.unwrap(func)
    code_file = inspect.getfile(func)  # co_filename; TypeError for a non-Python callable, as before
    module_file = getattr(func, "__globals__", {}).get("__file__")
    name = f"{func.__module__}.{func.__qualname__}"
    if (
        module_file is not None
        and code_file != module_file
        and os.path.basename(code_file) == os.path.basename(module_file)
        and not _same_file(code_file, module_file)
        and not _same_content(code_file, module_file)
    ):
        pycache = os.path.join(os.path.dirname(module_file), "__pycache__")
        raise RemoteSourceUnavailableError(
            f"Cannot load the source of {name} to run it remotely: its code object names {code_file!r},"
            f" which is missing or differs from the module's file {module_file!r}. A .pyc compiled in"
            f" another tree causes this: set PYTHONPYCACHEPREFIX to a private directory, or delete {pycache!r}."
        )
    try:
        return inspect.getsource(func)
    except OSError as e:
        raise RemoteSourceUnavailableError(f"Cannot load the source of {name} to run it remotely: {e}.") from e


class RemoteExecutor:
    """Persistent remote Python process for low-latency command execution over SSH.

    Threads may share an executor: their calls take turns on its one channel, each sending its request and reading
    its response before the next call starts.
    """

    def __init__(self, client: "HostCommunication", *, start: bool = True):
        """Create an executor for a persistent Python server on the remote host.

        Args:
            client: A HostCommunication (must be open or openable).
            start: Whether to start the server now, its ping waiting for the answer no longer than
                ``CONTROL_CALL_TIMEOUT_SECONDS``. With ``start=False`` the server starts with the first call, and a
                call with a time limit bounds that start too.
        """
        self._client = client
        self._next_id = 0
        self._channel: SshChannel | None = None
        self._explicitly_closed = False
        # Held for each exchange on the channel. Re-entrant because a thread that holds it, in close() or in an
        # exclusive() block, makes calls.
        self._lock = threading.RLock()
        if start:
            self._start(None)

    @property
    def has_channel(self) -> bool:
        """Whether an open channel is held; reading this never opens one.

        No channel is held after ``close``, or after a call whose channel failed or that ran out of time once it had sent
        its request or while it opened a channel. Once one did, the next call opens a new channel before sending its
        request.
        """
        return self._channel is not None

    @contextlib.contextmanager
    def exclusive(self) -> Iterator[None]:
        """Hold off every other thread's calls until the block exits; this thread's calls in the block run as usual.

        No other thread's call or ``close`` can drop the channel while the block runs, so once ``has_channel`` reads
        True in the block, a call made in it uses that channel rather than opening one.
        """
        with self._lock:
            yield

    def _start(self, deadline: _Deadline | None) -> None:
        """Open a channel that runs the server and ping it, within ``deadline`` if there is one.

        The ping waits for its answer no longer than ``CONTROL_CALL_TIMEOUT_SECONDS``, nor past ``deadline``.
        Connecting to the host, when the connection is down, has the time limit of the connection, not ``deadline``.

        Raises:
            RemoteSourceUnavailableError: The server's source can't be loaded; nothing is opened then.
            RemoteExecutorTimeout: ``deadline`` passed while the channel was opened, or the ping ran out of time.
            RemoteExecutorError: The channel could not be opened or the ping failed. No channel is held after any of
                these errors.
        """
        # Load the source before connecting, so a local source fault leaves no connection open.
        server_code = _function_source(_server_main) + "\n_server_main()\n"
        if not self._client.is_active():
            self._client.open()
        self._token = secrets.token_hex(16)
        server_cmd = f"_EXECUTOR_TOKEN={self._token} python3 -u -c {shlex.quote(server_code)}"
        if deadline is not None and deadline.left() <= 0:
            raise _opening_timeout(deadline)
        try:
            if deadline is None:
                channel = self._client.open_channel(server_cmd)
            else:
                channel = self._client.open_channel(server_cmd, timeout=deadline.left())
        except SshChannelOpenError as e:
            if isinstance(e, SshChannelOpenTimeout) and deadline is not None:
                raise _opening_timeout(deadline) from e
            raise RemoteExecutorError(f"Failed to open remote executor channel: {e}") from e
        if deadline is not None and deadline.left() <= 0:
            # The channel came too late to be used, and is closed as one whose ping runs out of time is.
            _close_in_background(channel)
            raise _opening_timeout(deadline)
        self._channel = channel
        self._recv_buf = b""
        # Verify the server is alive, within the control time and the call's deadline
        if deadline is None:
            ping_deadline = _Deadline(CONTROL_CALL_TIMEOUT_SECONDS)
        else:
            ping_deadline = deadline.or_sooner(CONTROL_CALL_TIMEOUT_SECONDS)
        resp = self._exchange("ping", {}, ping_deadline)
        if resp != "ok":
            # Drop the channel so the next call self-heals cleanly instead of
            # reusing this half-started (live socket, bad server) channel.
            self._drop_channel()
            raise RemoteExecutorError(f"Remote executor ping failed: {resp}")

    def _drop_channel(self) -> None:
        """Forget the channel and close it if possible, so that its server ends and the next call opens a new channel.
        A response that comes later is never read. The channel is closed on another thread (see
        ``_close_in_background``), so the caller does not wait for the close and the next call can open a new channel
        while it goes on."""
        channel, self._channel = self._channel, None
        if channel is not None:
            _close_in_background(channel)

    def _recv_line(self, channel: SshChannel, deadline: _Deadline | None) -> str:
        """Read one newline-terminated line from ``channel`` using recv(), waiting for its data no later than
        ``deadline``."""
        while b"\n" not in self._recv_buf:
            _bound_next_operation(channel, deadline)
            data = channel.recv(65536)
            if not data:
                raise RemoteExecutorError("Remote executor channel closed unexpectedly")
            self._recv_buf += data
        line, self._recv_buf = self._recv_buf.split(b"\n", 1)
        return line.decode()

    def _recv_response(self, channel: SshChannel, req_id: int, deadline: _Deadline | None) -> dict[str, Any]:
        """Read the response to request ``req_id`` from ``channel``.

        Raises ``RemoteExecutorError`` for a line that is not that response: an unread response to an earlier request,
        or output that the remote code wrote to the channel.
        """
        line = self._recv_line(channel, deadline)
        try:
            resp = json.loads(line)
        except ValueError:
            resp = None
        if not isinstance(resp, dict) or resp.get("id") != req_id:
            raise RemoteExecutorError(f"Received a line that is not the response to request {req_id}: {line[:200]!r}")
        return resp

    def call(self, method: str, *, timeout: float | None = None, **params) -> Any:
        """Send a JSON-RPC request and return the result.

        Args:
            method: Handler name ("ping", "shell", "exec_python", "shutdown").
            timeout: Seconds the call may take from when it is made: waiting for another thread's call on the channel to
                end, opening a new channel when the last one failed or ran out of time, and the exchange, from sending
                the request to reading its whole response; None waits without a bound. A call whose time is up before
                its request is sent fails without sending it. One that runs out of time after sending it fails and
                drops its channel, so the request is never sent again, though the server may still be running it; the
                next call opens a new channel.
            **params: Handler-specific parameters.

        Returns:
            The "result" field from the server response.

        Raises:
            RemoteSourceUnavailableError: When a call that has to start the server cannot load the source of the server.
            RemoteExecutorTimeout: When the call runs out of time.
            RemoteExecutorError: On protocol or server-side errors.
        """
        deadline = None if timeout is None else _Deadline(timeout)
        if deadline is None:
            self._lock.acquire()
        elif not self._lock.acquire(timeout=max(0.0, deadline.seconds)):
            raise RemoteExecutorTimeout(
                f"Another call held the channel for the whole of the request's {deadline.seconds:g}s deadline; "
                "nothing was sent"
            )
        try:
            # Distinguish an intentional shutdown from a crashed channel. close() sets
            # _explicitly_closed; a transient I/O failure only nulls _channel. In the
            # latter case self-heal by rebuilding the channel before serving this request
            # (we never silently retry the in-flight request that hit the failure).
            if self._channel is None:
                if self._explicitly_closed:
                    raise RemoteExecutorError("Executor is closed")
                self._start(deadline)
            if deadline is not None and deadline.left() <= 0:
                # Nothing was sent, so the channel is left as it is for the next call.
                raise RemoteExecutorTimeout(
                    f"The request's {deadline.seconds:g}s deadline passed before it was sent; nothing was sent"
                )
            return self._exchange(method, params, deadline)
        finally:
            self._lock.release()

    def _exchange(self, method: str, params: dict[str, Any], deadline: _Deadline | None) -> Any:
        """Send one request on the started channel and return its result, by ``deadline`` when one is given; the caller
        holds ``_lock``.

        The channel is dropped when sending the request or reading its response fails, an interrupt that is not an
        ``Exception`` included, because a response may then be left unread. An error that the server answers with is
        a complete response, so it leaves the channel in use.
        """
        channel = self._channel
        assert channel is not None, "a started executor holds an open channel"
        req_id = self._next_id
        self._next_id += 1
        request = {"id": req_id, "token": self._token, "method": method, "params": params}
        try:
            _send(channel, (json.dumps(request) + "\n").encode(), deadline)
            resp = self._recv_response(channel, req_id, deadline)
            if deadline is not None:
                # The channel is shared by later calls, which have no deadline of their own.
                channel.settimeout(None)
        except RemoteExecutorError:
            self._drop_channel()
            raise
        except Exception as e:
            self._drop_channel()
            if isinstance(e, TimeoutError) and deadline is not None:
                # The channel is dropped, so a response that comes later is never read.
                raise RemoteExecutorTimeout(
                    f"No response to the request within its {deadline.seconds:g}s deadline; the channel is dropped and "
                    "the request is not sent again"
                ) from e
            raise RemoteExecutorError(f"Channel I/O failed: {e}") from e
        except BaseException:
            self._drop_channel()
            raise
        if "error" in resp:
            raise RemoteExecutorError(f"Remote error: {resp['error']}")
        return resp.get("result")

    def call_function(self, func: FunctionType, *, timeout: float | None = None, **kwargs) -> Any:
        """Send a Python function to execute remotely and return its result.

        The function's source is shipped via ``inspect.getsource`` and exec'd on
        the remote, so it must not close over local state. It may ``import``
        modules available on the remote (e.g. a previously deployed helper).

        Args:
            func: A Python function. Its source is sent via inspect.getsource().
            timeout: Seconds the call may take, as for ``call``. A keyword argument of the remote function cannot be
                named ``timeout``; ``call_function_with_timeout`` passes every keyword argument on.
            **kwargs: Arguments passed to the function.

        Returns:
            The return value of the function.

        Raises:
            RemoteSourceUnavailableError: When the source of ``func``, or of the server that has to start, can't be
                loaded.
            RemoteExecutorTimeout: When a call with a ``timeout`` does not finish in time.
            RemoteExecutorError: On the errors of ``call``.
        """
        return self._call_function(func, kwargs, timeout)

    def call_function_with_timeout(self, func: FunctionType, timeout_seconds: float, /, **kwargs) -> Any:
        """Like ``call_function``, but gives up when the call takes longer than ``timeout_seconds``.

        ``func`` and ``timeout_seconds`` are positional-only, so every keyword argument is passed on to the remote
        function, whatever its name. The timeout covers starting the server when it is not running, sending the
        request and waiting for the response. Connecting to the host, when the connection is down, has the time limit
        of the connection, so a connect that begins within the timeout can end after it. When the timeout expires, or
        the exchange with the server fails in any other way (the channel closes, its I/O fails, a line comes back that
        is not the response, or the caller is interrupted), the channel is dropped and the next call opens a new one;
        the remote function may still be running. An error that the remote function raises comes back as a complete
        response, so it leaves the channel in use and the next call uses it.

        Args:
            func: A Python function. Its source is sent via inspect.getsource().
            timeout_seconds: The time allowed for the call, in seconds.
            **kwargs: Arguments passed to the function.

        Returns:
            The return value of the function.

        Raises:
            RemoteExecutorTimeout: When the call does not finish in time.
            RemoteSourceUnavailableError: When the source of ``func``, or of the server that has to start, can't be
                loaded.
            RemoteExecutorError: On the errors of ``call``.
        """
        return self._call_function(func, kwargs, timeout_seconds)

    def _call_function(self, func: FunctionType, kwargs: dict[str, Any], timeout: float | None) -> Any:
        source = _function_source(func)
        code = f"{source}\nresult = {func.__name__}(**{kwargs!r})\n"
        return self.call("exec_python", code=code, timeout=timeout)

    def close(self):
        """Shut down the remote server and close the channel, once any call in progress has ended.

        A call in progress ends when its response is read or it runs out of time. The server's answer to the shutdown
        is waited for no longer than ``CONTROL_CALL_TIMEOUT_SECONDS``. A shutdown that fails drops the channel, which is
        then closed on another thread; once the server has answered, the connection is responsive and the channel is
        closed before this returns.
        """
        with self._lock:
            # Mark closed first and unconditionally: a crashed executor (channel
            # already nulled by a prior I/O failure) must still be treated as
            # explicitly closed so a later call() does not silently resurrect it.
            self._explicitly_closed = True
            if self._channel is None:
                return
            try:
                self.call("shutdown", timeout=CONTROL_CALL_TIMEOUT_SECONDS)
            except Exception:
                pass
            channel, self._channel = self._channel, None
            if channel is not None:
                with contextlib.suppress(Exception):
                    channel.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
