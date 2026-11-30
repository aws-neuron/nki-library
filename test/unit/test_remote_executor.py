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
"""Unit tests for RemoteExecutor."""

import functools
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import json
import marshal
import os
import py_compile
import shutil
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from types import FunctionType
from typing import cast
from unittest.mock import MagicMock, patch

import pytest
from packaging.version import Version

from test.unit.test_host_management import _cm_collector, _make_ssh_host
from test.utils import remote_executor
from test.utils.common_dataclasses import Platforms, ResolvedHost
from test.utils.core_lock import client as core_lock_client
from test.utils.core_lock.manager import CoreLockManager
from test.utils.host_communication import SshChannelOpenTimeout
from test.utils.host_management import HostManager
from test.utils.host_state import HostStateStore
from test.utils.remote_executor import (
    RemoteExecutor,
    RemoteExecutorError,
    RemoteExecutorTimeout,
    RemoteSourceUnavailableError,
    _function_source,
)

# A mis-stubbed channel can make _recv_line() loop forever accumulating data;
# bound every test so a regression fails fast instead of exhausting memory.
pytestmark = pytest.mark.timeout(60)


class FakeChannel:
    """Simulates a paramiko channel running the JSON-RPC server.

    A test can make the server stop answering (``stalled``), make the next ``recv`` raise (``interrupt``), or queue a
    line the client did not ask for (``inject``). A ``recv`` that finds nothing to read on a stalled channel acts as a
    real channel does: it raises ``TimeoutError`` once a timeout is set (at once, instead of after the timeout), and
    otherwise raises ``AssertionError``, since the client would wait forever. ``timeouts`` keeps every value passed to
    ``settimeout``.

    As on a real channel, the peer takes a request in parts: ``send`` takes at most ``part_bytes`` of the data it is
    given and returns how many bytes that was, and ``sendall`` calls ``send`` until all the data is taken. ``sends``
    keeps the size of every part. The server handles a request once its line is complete, by ``_serve``, which a
    subclass overrides to see each request: the executor sends a call that has a deadline by ``send``, so an override
    of ``sendall`` sees only the calls that have none.
    """

    def __init__(self):
        self._inbox = b""  # the start of a request line that the client has not finished sending
        self._outbox = b""  # responses to be read by client
        self._closed = False
        self.stalled = False
        self.interrupt: BaseException | None = None
        self.timeout: float | None = None  # the timeout the executor last set on the channel
        self.timeouts: list[float | None] = []
        self.part_bytes = 16 * 1024
        self.sends: list[int] = []

    def exec_command(self, cmd):
        pass

    def settimeout(self, seconds):
        self.timeout = seconds
        self.timeouts.append(seconds)

    def inject(self, line):
        self._outbox += (line + "\n").encode()

    def send(self, data):
        part = data[: self.part_bytes]
        self.sends.append(len(part))
        self._receive(part)
        return len(part)

    def sendall(self, data):
        while data:
            taken = self.send(data)
            assert taken, "send took no bytes, so sendall would never end"
            data = data[taken:]

    def _receive(self, data):
        self._inbox += data
        while b"\n" in self._inbox:
            line, self._inbox = self._inbox.split(b"\n", 1)
            self._serve(json.loads(line))

    def _serve(self, req):
        if self.stalled:
            return
        try:
            resp = self._handle(req)
        except Exception as e:
            resp = {"id": req.get("id"), "error": str(e)}
        self.inject(json.dumps(resp))

    def recv(self, bufsize):
        if self.interrupt is not None:
            interrupt, self.interrupt = self.interrupt, None
            raise interrupt
        if not self._outbox:
            if not self.stalled:
                return b""
            if self.timeout is None:
                raise AssertionError("recv would wait forever: no timeout is set")
            raise TimeoutError("timed out")
        chunk = self._outbox[:bufsize]
        self._outbox = self._outbox[bufsize:]
        return chunk

    def close(self):
        self._closed = True

    def _handle(self, req):
        rid = req["id"]
        method = req["method"]
        params = req.get("params", {})
        if method == "ping":
            return {"id": rid, "result": "ok"}
        if method == "shell":
            return {"id": rid, "result": {"returncode": 0, "stdout": "hello\n", "stderr": ""}}
        if method == "exec_python":
            env = {}
            exec(params["code"], env)
            return {"id": rid, "result": env.get("result")}
        if method == "shutdown":
            return {"id": rid, "result": "ok"}
        return {"id": rid, "error": f"unknown method: {method}"}


def _make_executor():
    """Create a RemoteExecutor with a fake channel (no SSH)."""
    client = MagicMock()
    channel = FakeChannel()
    client.is_active.return_value = True
    client.open_channel.return_value = channel
    return RemoteExecutor(client), channel


def _add(a, b):
    return a + b


def _get_pid():
    import os

    return os.getpid()


def _pair(timeout_seconds, func):
    return [timeout_seconds, func]


def _length(text):
    return len(text)


def _fail():
    raise ValueError("the remote function failed")


class _Interrupt(BaseException):
    """Stands in for the exception of a test timeout, which does not derive from ``Exception``."""


def _client_opening(*channels):
    """Create a client that opens the given channels in turn."""
    client = MagicMock()
    client.is_active.return_value = True
    client.open_channel.side_effect = list(channels)
    return client


def _executor_over(*channels):
    """Create a RemoteExecutor whose client opens the given channels in turn."""
    client = _client_opening(*channels)
    return RemoteExecutor(client), client


def _unstarted_executor_over(*channels):
    """Create a RemoteExecutor that has not started its server, over a client that opens the given channels in turn."""
    client = _client_opening(*channels)
    return RemoteExecutor(client, start=False), client


class _FakeClock:
    """A clock that moves only when a test moves it; a test uses it in place of the ``time`` module."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


class _TrickleLink(FakeChannel):
    """A channel whose peer takes 1 KiB of a request each time it is asked, after waiting ``wait_seconds`` of fake time
    for room to send. A wait that would be longer than the timeout set on the channel ends at the timeout, with
    ``TimeoutError``, as the wait for room in the send window of a real channel does."""

    def __init__(self, clock, *, wait_seconds):
        super().__init__()
        self._clock = clock
        self._wait_seconds = wait_seconds
        self.part_bytes = 1024

    def send(self, data):
        if self.timeout is not None and self.timeout < self._wait_seconds:
            self._clock.now += self.timeout
            raise TimeoutError("timed out")
        self._clock.now += self._wait_seconds
        return super().send(data)


class _ViewKeeper(FakeChannel):
    """A channel whose peer takes 1 KiB of a request each time it is asked. ``sources`` keeps, for every part it is
    given, the object that the part is a view of, or ``None`` when the part is a copy."""

    def __init__(self):
        super().__init__()
        self.part_bytes = 1024
        self.sources = []

    def send(self, data):
        self.sources.append(getattr(data, "obj", None))
        return super().send(data)


class _SlowToStart(FakeChannel):
    """A channel on the fake clock whose server takes ``start_seconds`` to answer its startup ping and then answers
    nothing. A wait for an answer that never comes lasts as long as the timeout that is set."""

    def __init__(self, clock, start_seconds):
        super().__init__()
        self._clock = clock
        self._start_seconds = start_seconds

    def _serve(self, req):
        if req["method"] == "ping":
            self._clock.now += self._start_seconds
        else:
            self.stalled = True
        super()._serve(req)

    def recv(self, bufsize):
        if self.stalled and not self._outbox:
            self._clock.now += self.timeout
        return super().recv(bufsize)


class _TickingChannel(FakeChannel):
    """A channel on the fake clock: every ``send`` takes ``send_seconds`` and every ``recv`` takes ``recv_seconds``,
    which a test can change.

    ``recvs`` counts the calls of ``recv``.
    """

    def __init__(self, clock, *, send_seconds=0, recv_seconds=0):
        super().__init__()
        self._clock = clock
        self.send_seconds = send_seconds
        self.recv_seconds = recv_seconds
        self.recvs = 0

    def send(self, data):
        self._clock.now += self.send_seconds
        return super().send(data)

    def recv(self, bufsize):
        self.recvs += 1
        self._clock.now += self.recv_seconds
        return super().recv(bufsize)


class TestRemoteExecutor:
    def test_ping(self):
        executor, _ = _make_executor()
        assert executor.call("ping") == "ok"
        executor.close()

    def test_shell(self):
        executor, _ = _make_executor()
        result = executor.call("shell", command="echo hello")
        assert result["returncode"] == 0
        assert "hello" in result["stdout"]
        executor.close()

    def test_exec_python(self):
        executor, _ = _make_executor()
        result = executor.call("exec_python", code="result = 1 + 2")
        assert result == 3
        executor.close()

    def test_call_function(self):
        executor, _ = _make_executor()
        assert executor.call_function(_add, a=3, b=4) == 7
        executor.close()

    def test_call_function_with_imports(self):
        executor, _ = _make_executor()
        result = executor.call_function(_get_pid)
        assert isinstance(result, int)
        executor.close()

    def test_remote_error_raises(self):
        executor, _ = _make_executor()
        with pytest.raises(RemoteExecutorError, match="division by zero"):
            executor.call("exec_python", code="result = 1 / 0")
        executor.close()

    def test_a_remote_error_keeps_the_channel_for_the_next_call(self):
        channel = FakeChannel()
        executor, client = _executor_over(channel)

        with pytest.raises(RemoteExecutorError, match="the remote function failed"):
            executor.call_function_with_timeout(_fail, 5)

        assert executor.call_function(_add, a=1, b=2) == 3
        assert client.open_channel.call_count == 1, "the answer was read in full, so the same channel serves the call"
        assert not channel._closed
        assert channel.timeout is None, "the next call is not bounded by the deadline of the call that failed"

    def test_close_is_idempotent(self):
        executor, _ = _make_executor()
        executor.close()
        executor.close()  # should not raise

    def test_call_after_close_raises(self):
        executor, _ = _make_executor()
        executor.close()
        with pytest.raises(RemoteExecutorError, match="closed"):
            executor.call("ping")

    def test_context_manager(self):
        executor, _ = _make_executor()
        with executor as ex:
            assert ex.call("ping") == "ok"
        # should be closed now
        with pytest.raises(RemoteExecutorError, match="closed"):
            executor.call("ping")

    def test_unknown_method_raises(self):
        executor, _ = _make_executor()
        with pytest.raises(RemoteExecutorError, match="unknown method"):
            executor.call("nonexistent")

    def test_call_reconnects_after_channel_crash(self):
        """A crashed channel (set to None by a prior I/O failure, NOT close()) is
        transparently re-established on the next call()."""
        client = MagicMock()
        client.is_active.return_value = True
        # First open_channel builds the initial channel (during __init__/_start);
        # the second is the fresh channel after the simulated crash.
        client.open_channel.side_effect = [FakeChannel(), FakeChannel()]
        executor = RemoteExecutor(client)
        assert executor.call("ping") == "ok"
        open_channel_calls_before = client.open_channel.call_count

        # Simulate a transient reset: prior call's I/O failure set _channel = None
        # WITHOUT an explicit close().
        executor._channel = None

        # Next call should self-heal by opening a fresh channel and serving the request.
        assert executor.call("ping") == "ok"
        assert client.open_channel.call_count > open_channel_calls_before

    def test_call_after_close_does_not_reconnect(self):
        """Regression: explicit close() keeps call() raising; no self-heal."""
        executor, _ = _make_executor()
        executor.close()
        with pytest.raises(RemoteExecutorError, match="closed"):
            executor.call("ping")

    def test_close_on_crashed_channel_marks_explicitly_closed(self):
        """A crashed executor (channel nulled by a prior I/O failure) that is then
        close()d must stay closed: a later call() raises and does NOT resurrect a
        session. Guards the contract that close() marks _explicitly_closed even when
        the channel was already gone."""
        client = MagicMock()
        client.is_active.return_value = True
        client.open_channel.side_effect = [FakeChannel(), FakeChannel()]
        executor = RemoteExecutor(client)
        open_channel_calls_after_init = client.open_channel.call_count

        # Simulate a transient reset (channel nulled), then dispose via close().
        executor._channel = None
        executor.close()

        with pytest.raises(RemoteExecutorError, match="closed"):
            executor.call("ping")
        # No fresh channel was opened -- the closed executor did not self-heal.
        assert client.open_channel.call_count == open_channel_calls_after_init

    def test_start_nulls_channel_when_ping_fails(self):
        """If the freshly opened channel's server answers ping with a non-\"ok\"
        payload, _start() must null the channel before raising so the NEXT call can
        re-heal cleanly rather than reusing a half-started (live socket, bad server)
        channel."""

        class _BadPingChannel(FakeChannel):
            def _handle(self, req):
                if req["method"] == "ping":
                    return {"id": req["id"], "result": "not-ok"}
                return super()._handle(req)

        client = MagicMock()
        client.is_active.return_value = True
        client.open_channel.return_value = _BadPingChannel()
        with pytest.raises(RemoteExecutorError, match="ping failed"):
            RemoteExecutor(client)


class _GatedChannel(FakeChannel):
    """A FakeChannel that can hold back the response to one request, and records how requests and responses alternate.

    Each request is labelled with its code, or with its method when it carries none. The response to the request
    labelled ``held`` is read only once ``release`` is set; ``held_sent`` is set when that request arrives. Like a
    paramiko channel, a receive waits for a held response no longer than the channel's timeout, then raises
    ``TimeoutError``. ``events`` records ``("send", label)`` as a request arrives and ``("read", label)`` once its
    response has been read in full; ``overlaps`` lists the requests that arrived while another request's response was
    still unread.
    """

    def __init__(self, held: str | None = None) -> None:
        super().__init__()
        self._held = held
        self.held_sent = threading.Event()
        self.release = threading.Event()
        self._unread: str | None = None
        self.events: list[tuple[str, str]] = []
        self.overlaps: list[str] = []

    def _serve(self, req):
        label = req.get("params", {}).get("code", req["method"])
        if self._unread is not None:
            self.overlaps.append(label)
        self._unread = label
        self.events.append(("send", label))
        super()._serve(req)
        if label == self._held:
            self.held_sent.set()

    def recv(self, bufsize):
        if self._unread is not None and self._unread == self._held:
            if not self.release.wait(timeout=30 if self.timeout is None else self.timeout):
                if self.timeout is None:
                    raise AssertionError("the held response was never released")
                raise TimeoutError("timed out")
        chunk = super().recv(bufsize)
        if not self._outbox and self._unread is not None:
            self.events.append(("read", self._unread))
            self._unread = None
        return chunk


class _DroppingChannel(FakeChannel):
    """A FakeChannel whose connection is lost once ``dropped`` is set: requests are then never answered."""

    def __init__(self):
        super().__init__()
        self.dropped = False

    def _serve(self, req):
        if not self.dropped:
            super()._serve(req)


class _SlowToCloseChannel(FakeChannel):
    """A FakeChannel whose ``close`` blocks until ``release`` is set, or for at most 5 seconds, as a paramiko channel's
    can while its connection is unresponsive. ``closing`` is set once ``close`` has been called."""

    def __init__(self):
        super().__init__()
        self.closing = threading.Event()
        self.release = threading.Event()

    def close(self):
        self.closing.set()
        self.release.wait(5)
        super().close()


def _closed_soon(channel: FakeChannel) -> bool:
    """Whether ``channel`` is closed within 5 seconds. An executor closes a channel it drops on another thread."""
    deadline = time.monotonic() + 5
    while not channel._closed:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True


def _executor_on(channel: FakeChannel) -> RemoteExecutor:
    """A RemoteExecutor whose every channel is ``channel`` (no SSH)."""
    client = MagicMock()
    client.is_active.return_value = True
    client.open_channel.return_value = channel
    return RemoteExecutor(client)


def _calling(executor: RemoteExecutor, code: str, results: dict[str, object]) -> threading.Thread:
    """A started thread that runs ``code`` on ``executor`` and stores its result in ``results`` under ``code``."""
    thread = threading.Thread(target=lambda: results.update({code: executor.call("exec_python", code=code)}))
    thread.start()
    return thread


def _wait_until_waiting_in(thread: threading.Thread, function: FunctionType) -> None:
    """Return once ``thread`` is inside ``function`` and runs nothing deeper, as when it waits for the executor's lock
    there; fail the test if that does not happen within 10 seconds."""
    deadline = time.monotonic() + 10
    while True:
        frame = sys._current_frames().get(thread.ident) if thread.ident is not None else None
        if frame is not None and frame.f_code is function.__code__:
            return
        if time.monotonic() > deadline:
            raise pytest.fail.Exception(f"{thread.name} never waited in {function.__qualname__}")
        time.sleep(0.001)


def _join_all(threads: list[threading.Thread]) -> list[threading.Thread]:
    """Join each of ``threads`` that was started for at most 10 seconds; return those still alive."""
    for thread in threads:
        if thread.ident is not None:
            thread.join(timeout=10)
    return [thread for thread in threads if thread.is_alive()]


class TestRemoteExecutorConcurrency:
    """Threads sharing one executor take turns on its single channel.

    Each contender is first seen waiting for the executor inside the call it made, so it is known to have reached the
    contested call while the other thread held the channel. Every held response is released, and every thread joined,
    however the test ends.
    """

    def test_a_call_waits_until_another_threads_call_has_read_its_response(self):
        channel = _GatedChannel(held="result = 'a'")
        executor = _executor_on(channel)
        results: dict[str, object] = {}
        threads: list[threading.Thread] = []

        try:
            threads.append(_calling(executor, "result = 'a'", results))
            assert channel.held_sent.wait(timeout=10)
            threads.append(_calling(executor, "result = 'b'", results))
            _wait_until_waiting_in(threads[1], RemoteExecutor.call)
            # The second call has sent nothing while the first one's response is held back.
            assert channel.events[-1] == ("send", "result = 'a'")
        finally:
            channel.release.set()
            still_running = _join_all(threads)

        assert still_running == []
        assert results == {"result = 'a'": "a", "result = 'b'": "b"}
        assert channel.overlaps == []
        assert channel.events[-4:] == [
            ("send", "result = 'a'"),
            ("read", "result = 'a'"),
            ("send", "result = 'b'"),
            ("read", "result = 'b'"),
        ]

    def test_close_waits_for_a_call_in_progress(self):
        channel = _GatedChannel(held="result = 'a'")
        executor = _executor_on(channel)
        results: dict[str, object] = {}
        threads: list[threading.Thread] = []

        try:
            threads.append(_calling(executor, "result = 'a'", results))
            assert channel.held_sent.wait(timeout=10)
            threads.append(threading.Thread(target=executor.close))
            threads[1].start()
            _wait_until_waiting_in(threads[1], RemoteExecutor.close)
            closed_before_the_response = channel._closed or ("send", "shutdown") in channel.events
        finally:
            channel.release.set()
            still_running = _join_all(threads)

        assert still_running == []
        assert not closed_before_the_response
        assert results == {"result = 'a'": "a"}
        assert channel.events[-4:] == [
            ("send", "result = 'a'"),
            ("read", "result = 'a'"),
            ("send", "shutdown"),
            ("read", "shutdown"),
        ]
        assert channel._closed

    def test_calls_in_an_exclusive_block_run_back_to_back(self):
        """Another thread's call waits until the block exits, even while the block is between two calls."""
        channel = _GatedChannel()
        executor = _executor_on(channel)
        results: dict[str, object] = {}
        threads: list[threading.Thread] = []

        try:
            with executor.exclusive():
                executor.call("exec_python", code="result = 1")
                threads.append(_calling(executor, "result = 'other'", results))
                _wait_until_waiting_in(threads[0], RemoteExecutor.call)
                executor.call("exec_python", code="result = 2")
        finally:
            still_running = _join_all(threads)

        assert still_running == []
        assert results == {"result = 'other'": "other"}
        assert [label for kind, label in channel.events if kind == "send"][-3:] == [
            "result = 1",
            "result = 2",
            "result = 'other'",
        ]

    def test_has_channel_tells_whether_a_channel_is_open_without_opening_one(self):
        client = MagicMock()
        client.is_active.return_value = True
        lost = _DroppingChannel()
        client.open_channel.side_effect = [lost, FakeChannel()]
        executor = RemoteExecutor(client)
        assert executor.has_channel is True

        lost.dropped = True
        with pytest.raises(RemoteExecutorError, match="closed unexpectedly"):
            executor.call("ping")
        assert executor.has_channel is False
        assert executor.has_channel is False
        assert client.open_channel.call_count == 1

        # The next call opens a channel again; only an explicit close leaves the executor without one for good.
        assert executor.call("ping") == "ok"
        assert executor.has_channel is True
        assert client.open_channel.call_count == 2
        executor.close()
        assert executor.has_channel is False


def _sent(channel: _GatedChannel) -> list[str]:
    """The label of every request ``channel`` received, in order."""
    return [label for kind, label in channel.events if kind == "send"]


class TestRemoteExecutorDeadline:
    """A call waits for its response no longer than its timeout; one that runs out of time is never sent again."""

    def test_a_call_unanswered_by_its_deadline_fails_and_is_not_sent_again(self):
        unanswered = _GatedChannel(held="result = 'a'")
        fresh = _GatedChannel()
        client = MagicMock()
        client.is_active.return_value = True
        client.open_channel.side_effect = [unanswered, fresh]
        executor = RemoteExecutor(client)

        try:
            started = time.monotonic()
            with pytest.raises(RemoteExecutorTimeout, match=r"within its 0\.2s deadline"):
                executor.call("exec_python", code="result = 'a'", timeout=0.2)
            waited = time.monotonic() - started
            channel_after_the_timeout = executor.has_channel
            # The next call opens a new channel and sends only its own request there.
            assert executor.call("exec_python", code="result = 'b'") == "b"
        finally:
            unanswered.release.set()

        assert 0.1 <= waited < 10
        assert channel_after_the_timeout is False
        assert _sent(unanswered) == ["ping", "result = 'a'"]
        assert _sent(fresh) == ["ping", "result = 'b'"]

    def test_a_call_whose_new_channel_never_answers_its_ping_fails_without_sending_its_request(self, monkeypatch):
        """A call made after a channel was lost opens a new one and pings it first; an unanswered ping fails the call
        once ``CONTROL_CALL_TIMEOUT_SECONDS`` have passed, and the call's own request is never sent."""
        monkeypatch.setattr(remote_executor, "CONTROL_CALL_TIMEOUT_SECONDS", 0.2)
        lost = _DroppingChannel()
        unanswered = _GatedChannel(held="ping")
        client = MagicMock()
        client.is_active.return_value = True
        client.open_channel.side_effect = [lost, unanswered]
        executor = RemoteExecutor(client)
        lost.dropped = True
        with pytest.raises(RemoteExecutorError, match="closed unexpectedly"):
            executor.call("ping")

        try:
            started = time.monotonic()
            with pytest.raises(RemoteExecutorTimeout, match=r"within its 0\.2s deadline"):
                executor.call("exec_python", code="result = 1", timeout=30)
            waited = time.monotonic() - started
        finally:
            unanswered.release.set()

        assert waited < 10
        assert _sent(unanswered) == ["ping"]
        assert executor.has_channel is False

    def test_close_waits_for_a_call_in_progress_no_longer_than_its_deadline(self):
        unanswered = _GatedChannel(held="result = 'a'")
        executor = _executor_on(unanswered)
        errors: list[Exception] = []

        def call_with_a_deadline() -> None:
            try:
                executor.call("exec_python", code="result = 'a'", timeout=0.5)
            except RemoteExecutorTimeout as e:
                errors.append(e)

        threads = [threading.Thread(target=call_with_a_deadline), threading.Thread(target=executor.close)]
        try:
            threads[0].start()
            assert unanswered.held_sent.wait(timeout=10)
            threads[1].start()
            # The held response is released only after both threads were given the time to end without it.
            still_running = _join_all(threads)
        finally:
            unanswered.release.set()
            _join_all(threads)

        assert still_running == []
        assert len(errors) == 1 and "deadline" in str(errors[0])
        with pytest.raises(RemoteExecutorError, match="closed"):
            executor.call("ping")
        # The timed-out call had already dropped the channel, so close() had nothing to shut down on it.
        assert _sent(unanswered) == ["ping", "result = 'a'"]

    def test_close_gives_up_on_a_server_that_does_not_answer_the_shutdown_and_closes_the_channel(self, monkeypatch):
        monkeypatch.setattr(remote_executor, "CONTROL_CALL_TIMEOUT_SECONDS", 0.2)
        silent = FakeChannel()
        executor = _executor_on(silent)
        silent.stalled = True

        executor.close()

        assert silent.timeout is not None and 0 < silent.timeout <= 0.2, "the shutdown waited for the control time"
        assert _closed_soon(silent)
        assert executor.has_channel is False
        with pytest.raises(RemoteExecutorError, match="closed"):
            executor.call("ping")


class _Clock:
    """A clock that reads ``t`` and moves only when a test moves it."""

    def __init__(self, start: float) -> None:
        self.t = start

    def time(self) -> float:
        return self.t


class TestRemoteExecutorDeadlineCoversTheWholeCall:
    """A call's deadline counts from when the call is made: waiting for another thread's call to end, and opening a new
    channel when the last one was lost, come out of it. A call whose deadline passes before its request is sent fails
    without sending it."""

    def test_a_call_with_no_time_left_fails_without_sending_its_request_and_keeps_the_channel(self):
        channel = _GatedChannel()
        executor = _executor_on(channel)

        with pytest.raises(RemoteExecutorTimeout, match="passed before it was sent; nothing was sent"):
            executor.call("exec_python", code="result = 1", timeout=0)

        assert _sent(channel) == ["ping"]
        assert executor.has_channel is True
        assert executor.call("exec_python", code="result = 2") == 2

    def test_a_call_that_waits_out_its_deadline_for_another_threads_call_fails_without_sending_its_request(self):
        channel = _GatedChannel(held="result = 'a'")
        executor = _executor_on(channel)
        results: dict[str, object] = {}
        threads: list[threading.Thread] = []
        # The other call's response comes, at the latest, once this call should long have failed.
        release_later = threading.Timer(3.0, channel.release.set)

        try:
            threads.append(_calling(executor, "result = 'a'", results))
            assert channel.held_sent.wait(timeout=10)
            release_later.start()
            started = time.monotonic()
            with pytest.raises(RemoteExecutorTimeout, match="nothing was sent"):
                executor.call("exec_python", code="result = 'b'", timeout=0.3)
            waited = time.monotonic() - started
        finally:
            release_later.cancel()
            channel.release.set()
            still_running = _join_all(threads)

        assert still_running == []
        assert 0.2 <= waited < 2.5
        assert results == {"result = 'a'": "a"}
        assert _sent(channel) == ["ping", "result = 'a'"]
        # Nothing was sent, so the channel the other call used is still the executor's.
        assert executor.has_channel is True

    def test_a_call_whose_new_channel_opens_only_after_its_deadline_sends_nothing_on_it(self, monkeypatch):
        """The call's channel was lost, and opening a new one takes longer than the call's deadline: the call fails
        without pinging the new channel or sending its request on it."""
        clock = _Clock(start=100.0)
        monkeypatch.setattr(remote_executor.time, "monotonic", clock.time)
        lost, late = _DroppingChannel(), _GatedChannel()
        channels = iter([lost, late])

        def open_channel(command: str, *, timeout: float | None = None) -> FakeChannel:
            channel = next(channels)
            if channel is late:
                clock.t += 2.0
            return channel

        client = MagicMock()
        client.is_active.return_value = True
        client.open_channel.side_effect = open_channel
        executor = RemoteExecutor(client)
        lost.dropped = True
        with pytest.raises(RemoteExecutorError, match="closed unexpectedly"):
            executor.call("ping")

        with pytest.raises(RemoteExecutorTimeout, match="nothing was sent"):
            executor.call("exec_python", code="result = 1", timeout=1.5)

        assert _sent(late) == []
        assert executor.has_channel is False

    def test_the_ping_of_a_new_channel_waits_only_for_what_is_left_of_the_calls_deadline(self, monkeypatch):
        """The call first waits for another thread's exclusive block to end, then finds its channel lost and opens a new
        one, whose ping is never answered: the ping waits for what is left of the call's deadline, not
        ``CONTROL_CALL_TIMEOUT_SECONDS``, and the call's request is never sent."""
        monkeypatch.setattr(remote_executor, "CONTROL_CALL_TIMEOUT_SECONDS", 10.0)
        lost = _DroppingChannel()
        unanswered = _GatedChannel(held="ping")
        client = MagicMock()
        client.is_active.return_value = True
        client.open_channel.side_effect = [lost, unanswered]
        executor = RemoteExecutor(client)
        lost.dropped = True
        with pytest.raises(RemoteExecutorError, match="closed unexpectedly"):
            executor.call("ping")
        holding = threading.Event()

        def hold_the_executor() -> None:
            with executor.exclusive():
                holding.set()
                time.sleep(0.5)

        holder = threading.Thread(target=hold_the_executor)
        try:
            holder.start()
            assert holding.wait(timeout=10)
            started = time.monotonic()
            with pytest.raises(RemoteExecutorTimeout, match="deadline"):
                executor.call("exec_python", code="result = 1", timeout=2.0)
            waited = time.monotonic() - started
        finally:
            unanswered.release.set()
            still_running = _join_all([holder])

        assert still_running == []
        assert 1.5 <= waited < 5.0
        assert _sent(unanswered) == ["ping"]
        assert unanswered.timeout is not None and unanswered.timeout < 2.0


class TestCallHardening:
    """A call can be bounded in time, and a channel whose state is in doubt is never reused."""

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(lambda channel: setattr(channel, "stalled", True), id="no-answer-within-the-deadline"),
            pytest.param(
                lambda channel: setattr(channel, "interrupt", ConnectionResetError("Connection reset by peer")),
                id="connection-lost",
            ),
        ],
    )
    def test_a_call_that_drops_its_channel_does_not_wait_for_the_channel_to_close(self, failure):
        """Closing a channel writes to its connection, which can block for as long as the connection is unresponsive.
        The call that drops the channel ends all the same, and the next call is not held up behind the close: it opens
        a new channel while the old one is still closing."""
        stuck, fresh = _SlowToCloseChannel(), FakeChannel()
        executor, client = _executor_over(stuck, fresh)
        failure(stuck)
        started = time.monotonic()
        try:
            with pytest.raises(RemoteExecutorError):
                executor.call_function_with_timeout(_add, 0.2, a=1, b=2)
            failed_after = time.monotonic() - started
            assert stuck.closing.wait(5), "the dropped channel is closed"
            result = executor.call_function_with_timeout(_add, 5, a=3, b=4)
            recovered_after = time.monotonic() - started
            still_closing = not stuck._closed
        finally:
            stuck.release.set()

        assert failed_after < 2, f"the call ended {failed_after:.1f}s after it was made"
        assert result == 7 and recovered_after < 2, f"the next call ended {recovered_after:.1f}s after the first"
        assert still_closing, "the next call ran while the dropped channel was still closing"
        assert client.open_channel.call_count == 2
        assert _closed_soon(stuck)

    def test_a_channel_that_opens_after_the_deadline_is_closed_without_holding_up_the_call(self):
        late = _SlowToCloseChannel()
        client = MagicMock()
        client.is_active.return_value = True

        def open_after_the_deadline(command, *, timeout=None):
            assert timeout is not None, "a call with a deadline bounds the opening of its channel"
            time.sleep(timeout + 0.05)
            return late

        client.open_channel.side_effect = open_after_the_deadline
        executor = RemoteExecutor(client, start=False)
        started = time.monotonic()
        try:
            with pytest.raises(RemoteExecutorTimeout, match="passed while its channel was opened"):
                executor.call_function_with_timeout(_add, 0.2, a=1, b=2)
            waited = time.monotonic() - started
            assert late.closing.wait(5), "the late channel is closed"
        finally:
            late.release.set()

        assert waited < 2, f"the call ended {waited:.1f}s after it was made"
        assert late.sends == [], "nothing was sent on the late channel"
        assert executor.has_channel is False

    def test_a_server_that_never_answers_times_out_and_the_next_call_rebuilds_the_channel(self):
        stuck, fresh = FakeChannel(), FakeChannel()
        executor, client = _executor_over(stuck, fresh)
        stuck.stalled = True

        with pytest.raises(RemoteExecutorTimeout, match=r"within its 5s deadline"):
            executor.call_function_with_timeout(_add, 5, a=1, b=2)

        assert _closed_soon(stuck), "the channel that did not answer is closed"
        assert executor.call_function(_add, a=3, b=4) == 7
        assert client.open_channel.call_count == 2

    def test_each_wait_of_a_call_with_a_deadline_gets_the_time_that_is_left_and_no_later_call_is_bounded(
        self, monkeypatch
    ):
        clock = _FakeClock()
        monkeypatch.setattr(remote_executor, "time", clock)
        channel = _TickingChannel(clock, send_seconds=2, recv_seconds=3)
        executor, _ = _executor_over(channel)
        startup = list(channel.timeouts)
        assert startup == [30, 28, None], "the ping of a new server waits for CONTROL_CALL_TIMEOUT_SECONDS at most"

        assert executor.call_function(_add, a=1, b=2) == 3
        assert channel.timeouts == startup, "a call without a deadline is not bounded"

        text = "x" * 40_000  # sent in several parts, which the 2 s each takes off the 30 s
        assert executor.call_function_with_timeout(_length, 30, text=text) == len(text)

        parts = len(channel.sends) - 2  # the other two sends are the startup ping and the call without a deadline
        assert parts >= 2
        left = [30 - 2 * sent for sent in range(parts)]  # a wait before each part, then one for the response
        assert channel.timeouts[len(startup) :] == [*left, 30 - 2 * parts, None], (
            "the last value frees the next call of the deadline"
        )

    def test_a_call_whose_deadline_passes_while_it_sends_does_not_wait_for_the_response(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(remote_executor, "time", clock)
        channel = _TickingChannel(clock)
        executor, _ = _executor_over(channel)
        channel.send_seconds = 31  # after the startup ping, which waits for CONTROL_CALL_TIMEOUT_SECONDS at most
        waits_for_startup = len(channel.timeouts)
        recvs_for_startup = channel.recvs

        with pytest.raises(RemoteExecutorTimeout, match=r"within its 30s deadline"):
            executor.call_function_with_timeout(_add, 30, a=1, b=2)

        assert channel.timeouts[waits_for_startup:] == [30], "a wait is never armed with no time left"
        assert channel.recvs == recvs_for_startup, "no wait for the response began"
        assert _closed_soon(channel)

    def test_the_deadline_cannot_collide_with_the_keywords_of_the_remote_function(self):
        executor, _ = _make_executor()

        assert executor.call_function_with_timeout(_pair, 5, timeout_seconds=1, func=2) == [1, 2]

    def test_an_interrupted_call_drops_the_channel_so_the_next_call_cannot_read_its_answer(self):
        interrupted, fresh = FakeChannel(), FakeChannel()
        executor, _ = _executor_over(interrupted, fresh)
        interrupted.interrupt = _Interrupt()

        with pytest.raises(_Interrupt):
            executor.call_function(_add, a=1, b=2)

        assert executor.call_function(_add, a=10, b=20) == 30
        assert _closed_soon(interrupted)

    @pytest.mark.parametrize(
        "line",
        [
            pytest.param('{"id": 99, "result": "the answer to an earlier request"}', id="answer-to-another-request"),
            pytest.param("output of the remote function", id="not-json"),
        ],
    )
    def test_a_line_that_is_not_the_response_is_rejected_and_the_channel_dropped(self, line):
        stale, fresh = FakeChannel(), FakeChannel()
        executor, _ = _executor_over(stale, fresh)
        stale.inject(line)

        with pytest.raises(RemoteExecutorError, match="not the response to request"):
            executor.call_function(_add, a=1, b=2)

        assert executor.call_function(_add, a=10, b=20) == 30
        assert _closed_soon(stale)


class TestOneDeadlinePerCall:
    """A bounded call spends one deadline on all it does: starting the server if it is not running, sending the request
    and waiting for the answer."""

    def test_an_executor_created_without_starting_starts_with_its_first_call(self):
        executor, client = _unstarted_executor_over(FakeChannel())

        assert client.open_channel.call_count == 0, "nothing is started before the first call"
        assert executor.call_function(_add, a=1, b=2) == 3
        assert client.open_channel.call_count == 1

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(lambda executor: executor.call_function_with_timeout(_add, 5, a=1, b=2), id="timeout_seconds"),
            pytest.param(lambda executor: executor.call_function(_add, timeout=5, a=1, b=2), id="timeout"),
            pytest.param(lambda executor: executor.call("exec_python", code="result = 3", timeout=5), id="call"),
        ],
    )
    def test_the_client_opens_the_channel_of_a_call_with_a_deadline_within_what_is_left_of_it(self, call):
        executor, client = _unstarted_executor_over(FakeChannel())

        call(executor)

        [opening] = client.open_channel.call_args_list
        assert 0 < opening.kwargs["timeout"] <= 5

    @pytest.mark.parametrize("start", [True, False], ids=["started_at_creation", "started_by_the_first_call"])
    def test_the_client_opens_a_channel_without_a_timeout_when_no_deadline_bounds_it(self, start):
        client = _client_opening(FakeChannel())
        executor = RemoteExecutor(client, start=start)

        executor.call_function(_add, a=1, b=2)

        [opening] = client.open_channel.call_args_list
        assert opening.kwargs == {}

    def test_a_server_that_never_answers_its_startup_ping_is_given_up_on_within_the_deadline(self):
        silent = FakeChannel()
        silent.stalled = True
        executor, _ = _unstarted_executor_over(silent)

        with pytest.raises(RemoteExecutorTimeout, match=r"within its 5s deadline"):
            executor.call_function_with_timeout(_add, 5, a=1, b=2)

        assert _closed_soon(silent), "the channel of the server that did not start is closed"

    def test_a_channel_that_is_not_ready_within_the_deadline_is_a_timeout_naming_the_deadline(self):
        executor, _ = _unstarted_executor_over(SshChannelOpenTimeout("Timed out waiting for the server"))

        with pytest.raises(RemoteExecutorTimeout, match=r"5s deadline passed while its channel was opened"):
            executor.call_function_with_timeout(_add, 5, a=1, b=2)

    def test_a_restarted_server_that_never_answers_its_startup_ping_is_given_up_on_within_the_deadline(self):
        stuck, silent = FakeChannel(), FakeChannel()
        executor, client = _executor_over(stuck, silent)
        stuck.stalled = True
        with pytest.raises(RemoteExecutorTimeout, match=r"within its 5s deadline"):  # the timeout drops the channel
            executor.call_function_with_timeout(_add, 5, a=1, b=2)
        silent.stalled = True  # the server that replaces it does not even answer its startup ping

        with pytest.raises(RemoteExecutorTimeout, match=r"within its 5s deadline"):
            executor.call_function_with_timeout(_add, 5, a=1, b=2)

        assert client.open_channel.call_count == 2
        assert _closed_soon(silent)

    def test_the_time_a_start_takes_is_not_left_to_the_request(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(remote_executor, "time", clock)
        executor, _ = _unstarted_executor_over(_SlowToStart(clock, start_seconds=3))
        started = clock.now

        with pytest.raises(RemoteExecutorTimeout, match=r"within its 5s deadline"):
            executor.call_function_with_timeout(_add, 5, a=1, b=2)

        assert clock.now - started == pytest.approx(5), "the start and the request share the 5 s"

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(
                lambda executor, text: executor.call_function_with_timeout(_length, 5, text=text), id="timeout_seconds"
            ),
            pytest.param(lambda executor, text: executor.call_function(_length, timeout=5, text=text), id="timeout"),
        ],
    )
    def test_a_request_that_the_peer_takes_a_few_bytes_at_a_time_cannot_outlast_the_deadline(self, monkeypatch, call):
        clock = _FakeClock()
        monkeypatch.setattr(remote_executor, "time", clock)
        link = _TrickleLink(clock, wait_seconds=1.5)
        executor, _ = _executor_over(link)
        started = clock.now
        text = "x" * 100_000  # about a hundred waits of 1.5 s, far past the 5 s

        with pytest.raises(RemoteExecutorTimeout, match=r"within its 5s deadline"):
            call(executor, text)

        assert clock.now - started == pytest.approx(5), "the send ended at the deadline, not when the data was sent"
        assert _closed_soon(link)

    def test_a_request_that_the_peer_takes_in_many_parts_is_not_copied_for_each_part(self):
        channel = _ViewKeeper()
        executor, _ = _executor_over(channel)
        sent_before = len(channel.sources)  # the startup ping
        text = "x" * 20_000  # about twenty parts

        assert executor.call_function_with_timeout(_length, 30, text=text) == len(text)

        sources = channel.sources[sent_before:]
        assert len(sources) >= 10
        assert sources[0] is not None, "a part is a view of the request, not a copy of what is left of it"
        assert all(source is sources[0] for source in sources), "every part is a view of the same request"

    def test_a_channel_that_takes_no_more_of_a_request_is_a_closed_channel(self):
        closed = FakeChannel()
        executor, _ = _executor_over(closed)
        closed.part_bytes = 0

        with pytest.raises(RemoteExecutorError, match="closed"):
            executor.call_function_with_timeout(_add, 5, a=1, b=2)

        assert _closed_soon(closed)


# --- Source loading when a .pyc names another tree (a stale shared cache) ---

STALE_SOURCE = """\
def stale_add(a, b):
    return a + b


def _server_main():
    return "stale server"
"""


class _NoSourceLoader(importlib.abc.Loader):
    """Executes ``code`` as the module, like pytest's assertion-rewriting hook running
    a cached rewritten .pyc: the loader has no ``get_source``, so linecache can't
    recover a source whose ``co_filename`` is gone."""

    def __init__(self, code):
        self._code = code

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        exec(self._code, module.__dict__)


def _load_compiled_elsewhere(monkeypatch, tmp_path, *, compiled_path, name="stale_helpers"):
    """Import ``tmp_path/<name>.py`` from code compiled as if from ``compiled_path``."""
    real_path = tmp_path / f"{name}.py"
    real_path.write_text(STALE_SOURCE)
    code = compile(STALE_SOURCE, str(compiled_path), "exec")
    loader = _NoSourceLoader(code)
    spec = importlib.util.spec_from_file_location(name, real_path, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    loader.exec_module(module)
    return module, real_path


@pytest.fixture
def deleted_tree_module(monkeypatch, tmp_path):
    """A module whose code names a file in a workspace that no longer exists."""
    module, _ = _load_compiled_elsewhere(
        monkeypatch, tmp_path, compiled_path=tmp_path / "deleted_ws" / "stale_helpers.py"
    )
    assert module.stale_add.__code__.co_filename.endswith("deleted_ws/stale_helpers.py")
    with pytest.raises(OSError, match="could not get source code"):
        inspect.getsource(module.stale_add)  # the failure the remote executor hit
    return module


class TestSourceLoading:
    def test_call_function_refuses_function_whose_pyc_names_deleted_tree(self, tmp_path, deleted_tree_module):
        executor, channel = _make_executor()
        sent = []
        channel.sendall = sent.append
        with pytest.raises(RemoteSourceUnavailableError) as exc_info:
            executor.call_function(deleted_tree_module.stale_add, a=3, b=4)
        message = str(exc_info.value)
        assert "deleted_ws/stale_helpers.py" in message
        assert str(tmp_path / "stale_helpers.py") in message
        assert sent == []

    def test_start_refuses_server_whose_pyc_names_deleted_tree(self, monkeypatch, deleted_tree_module):
        monkeypatch.setattr(remote_executor, "_server_main", deleted_tree_module._server_main)
        client = MagicMock()
        client.is_active.return_value = False
        client.open_channel.side_effect = AssertionError("the stale server's source was shipped")
        with pytest.raises(RemoteSourceUnavailableError, match="deleted_ws/stale_helpers.py"):
            RemoteExecutor(client)
        client.open_channel.assert_not_called()

    def test_pyc_naming_existing_tree_with_other_code_is_refused(self, monkeypatch, tmp_path):
        """The case inspect.getsource gets wrong: a stale co_filename that still exists, in
        another tree that holds other code. inspect returns that code; the executor must
        refuse rather than ship it."""
        other_tree = tmp_path / "other_ws"
        other_tree.mkdir()
        (other_tree / "stale_helpers.py").write_text(STALE_SOURCE.replace("a + b", "a - b"))
        module, _ = _load_compiled_elsewhere(monkeypatch, tmp_path, compiled_path=other_tree / "stale_helpers.py")
        assert "a - b" in inspect.getsource(module.stale_add)  # the other tree's code, silently
        executor, channel = _make_executor()
        sent = []
        channel.sendall = sent.append
        with pytest.raises(RemoteSourceUnavailableError, match="other_ws/stale_helpers.py"):
            executor.call_function(module.stale_add, a=3, b=4)
        assert sent == []

    def test_wrapper_around_function_from_other_tree_is_refused(self, monkeypatch, tmp_path):
        """A wrapper from a valid file around a function whose code names another tree:
        inspect.getsource unwraps it and would ship the other tree's code, so the check
        must look at the wrapped function too."""
        other_tree = tmp_path / "other_ws"
        other_tree.mkdir()
        (other_tree / "stale_helpers.py").write_text(STALE_SOURCE.replace("a + b", "a - b"))
        module, _ = _load_compiled_elsewhere(monkeypatch, tmp_path, compiled_path=other_tree / "stale_helpers.py")

        @functools.wraps(module.stale_add)
        def wrapper(*args, **kwargs):
            return module.stale_add(*args, **kwargs)

        with pytest.raises(RemoteSourceUnavailableError, match="other_ws/stale_helpers.py"):
            _function_source(cast(FunctionType, wrapper))

    def test_deleted_own_file_isnt_reported_as_another_tree(self, monkeypatch, tmp_path):
        """A module whose own file was deleted fails with inspect's reason, not the
        another-tree message naming one path twice."""
        path = tmp_path / "own_helpers.py"
        path.write_text(STALE_SOURCE)
        loader = _NoSourceLoader(compile(STALE_SOURCE, str(path), "exec"))
        spec = importlib.util.spec_from_file_location("own_helpers", path, loader=loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "own_helpers", module)
        loader.exec_module(module)
        path.unlink()
        with pytest.raises(RemoteSourceUnavailableError) as exc_info:
            _function_source(module.stale_add)
        assert "own_helpers.stale_add" in str(exc_info.value)
        assert "another tree" not in str(exc_info.value)
        assert "PYTHONPYCACHEPREFIX" not in str(exc_info.value)

    def test_copy_whose_original_is_unchanged_loads(self, monkeypatch, tmp_path):
        """A copied tree whose original is still there with the same bytes: inspect.getsource
        returns the right code, as on mainline, so it isn't refused."""
        original = tmp_path / "original_ws"
        original.mkdir()
        (original / "stale_helpers.py").write_text(STALE_SOURCE)
        module, _ = _load_compiled_elsewhere(monkeypatch, tmp_path, compiled_path=original / "stale_helpers.py")
        assert _function_source(module.stale_add) == "def stale_add(a, b):\n    return a + b\n"

    def test_missing_module_file_raises_local_error_naming_function(self, tmp_path, deleted_tree_module):
        (tmp_path / "stale_helpers.py").unlink()
        with pytest.raises(RemoteSourceUnavailableError) as exc_info:
            _function_source(deleted_tree_module.stale_add)
        message = str(exc_info.value)
        assert "stale_helpers.stale_add" in message
        assert "deleted_ws/stale_helpers.py" in message
        assert str(tmp_path / "stale_helpers.py") in message
        assert "PYTHONPYCACHEPREFIX" in message
        assert f"delete {str(tmp_path / '__pycache__')!r}" in message  # the folder that holds the stale .pyc
        assert not isinstance(exc_info.value, OSError)

    def test_unloadable_source_raises_before_sending(self, tmp_path, deleted_tree_module):
        executor, channel = _make_executor()
        (tmp_path / "stale_helpers.py").unlink()
        sent = []
        channel.sendall = sent.append
        with pytest.raises(RemoteSourceUnavailableError):
            executor.call_function(deleted_tree_module.stale_add, a=1, b=2)
        assert sent == []

    @pytest.mark.parametrize("func", [_add, _get_pid, remote_executor._server_main], ids=lambda f: f.__name__)
    def test_normally_loaded_source_matches_getsource(self, func):
        assert _function_source(func) == inspect.getsource(func)

    def test_wrapped_function_ships_wrapped_source(self):
        @functools.wraps(_add)
        def wrapper(*args, **kwargs):
            return _add(*args, **kwargs)

        assert _function_source(cast(FunctionType, wrapper)) == inspect.getsource(_add)

    def test_module_spec_without_location_still_detects_other_tree(self, tmp_path, deleted_tree_module):
        """A module whose spec has no location still has a __file__ that names the module's
        file, which the check uses."""
        deleted_tree_module.__spec__ = importlib.machinery.ModuleSpec("stale_helpers", loader=None)
        with pytest.raises(RemoteSourceUnavailableError) as exc_info:
            _function_source(deleted_tree_module.stale_add)
        assert str(tmp_path / "stale_helpers.py") in str(exc_info.value)

    def test_start_loads_source_before_connecting(self, monkeypatch, tmp_path, deleted_tree_module):
        (tmp_path / "stale_helpers.py").unlink()
        monkeypatch.setattr(remote_executor, "_server_main", deleted_tree_module._server_main)
        client = MagicMock()
        client.is_active.return_value = False
        with pytest.raises(RemoteSourceUnavailableError):
            RemoteExecutor(client)
        client.open.assert_not_called()
        client.open_channel.assert_not_called()

    def test_function_from_other_module_with_same_file_name_isnt_refused(self, monkeypatch, tmp_path):
        """A function whose __module__ names another module, whose file has the same name:
        its globals have no __file__, so it isn't checked and loads with inspect.getsource."""
        _load_compiled_elsewhere(monkeypatch, tmp_path, compiled_path=tmp_path / "deleted_ws" / "stale_helpers.py")
        own_dir = tmp_path / "own"
        own_dir.mkdir()
        own_file = own_dir / "stale_helpers.py"
        own_file.write_text(STALE_SOURCE.replace("a + b", "a - b"))
        namespace: dict = {"__name__": "own_helpers"}
        exec(compile(own_file.read_text(), str(own_file), "exec"), namespace)
        func = namespace["stale_add"]
        func.__module__ = "stale_helpers"
        assert _function_source(func) == inspect.getsource(func) == "def stale_add(a, b):\n    return a - b\n"

    @pytest.mark.parametrize("func", [len, functools.partial(_add, 1)], ids=["builtin", "partial"])
    def test_non_python_function_raises_typeerror_as_before(self, func):
        with pytest.raises(TypeError):
            inspect.getsource(func)
        with pytest.raises(TypeError):
            _function_source(func)

    def test_source_error_without_other_tree_has_no_stale_pyc_hint(self, monkeypatch):
        module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("generated_helpers", loader=None))
        monkeypatch.setitem(sys.modules, "generated_helpers", module)
        exec(compile("def generated():\n    return 1\n", "<generated>", "exec"), module.__dict__)
        with pytest.raises(RemoteSourceUnavailableError) as exc_info:
            _function_source(module.generated)
        assert "generated_helpers.generated" in str(exc_info.value)
        assert "PYTHONPYCACHEPREFIX" not in str(exc_info.value)

    def test_sourceless_module_error_has_no_stale_pyc_hint(self, monkeypatch, tmp_path):
        """A module imported from a .pyc alone has __file__ = the .pyc: not another tree's copy."""
        source_file = tmp_path / "sourceless_helpers.py"
        source_file.write_text("def sourceless():\n    return 1\n")
        pyc_file = tmp_path / "sourceless_helpers.pyc"
        py_compile.compile(str(source_file), cfile=str(pyc_file))
        source_file.unlink()
        loader = importlib.machinery.SourcelessFileLoader("sourceless_helpers", str(pyc_file))
        spec = importlib.util.spec_from_file_location("sourceless_helpers", pyc_file, loader=loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "sourceless_helpers", module)
        loader.exec_module(module)
        with pytest.raises(RemoteSourceUnavailableError) as exc_info:
            _function_source(module.sourceless)
        assert "sourceless_helpers.sourceless" in str(exc_info.value)
        assert "PYTHONPYCACHEPREFIX" not in str(exc_info.value)

    def test_source_loading_logs_nothing_and_keeps_no_module_state(self, caplog, deleted_tree_module):
        """Source loading keeps no module-level record of what it has seen or reported, and
        logs nothing: a stale path is reported once, by the error."""
        module_state = {
            name: value
            for name, value in vars(remote_executor).items()
            if isinstance(value, (set, dict, list)) and not name.startswith("__")
        }
        with caplog.at_level("DEBUG", logger=remote_executor.logger.name):
            for func in (deleted_tree_module.stale_add, deleted_tree_module._server_main):
                with pytest.raises(RemoteSourceUnavailableError):
                    _function_source(func)
        assert [r.getMessage() for r in caplog.records if r.name == remote_executor.logger.name] == []
        assert module_state == {}

    def test_pyc_naming_module_file_through_link_loads(self, caplog, monkeypatch, tmp_path):
        """A .pyc names the module's own file through a link, such as another workspace's
        link into the same shared package cache, while __file__ names it by another path:
        the same file, so it loads, with no "another tree" error."""
        (tmp_path / "env").mkdir()
        (tmp_path / "env" / "pkg").symlink_to(tmp_path, target_is_directory=True)
        module, real_path = _load_compiled_elsewhere(
            monkeypatch, tmp_path, compiled_path=tmp_path / "env" / "pkg" / "stale_helpers.py"
        )
        assert module.stale_add.__code__.co_filename != str(real_path)
        with caplog.at_level("WARNING", logger=remote_executor.logger.name):
            assert _function_source(module.stale_add) == "def stale_add(a, b):\n    return a + b\n"
        assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == []


class TestSourceErrorInCoreLockManager:
    """The lock manager wraps helper failures in a retryable LockAcquisitionError; a source
    fault must pass through unwrapped, or the poll loop turns it into an OSError."""

    @pytest.fixture
    def lock_manager(self, monkeypatch, tmp_path, deleted_tree_module):
        (tmp_path / "stale_helpers.py").unlink()
        monkeypatch.setattr(core_lock_client, "_remote_lock_operation", deleted_tree_module.stale_add)
        executor, _ = _make_executor()
        return CoreLockManager("host1", 8, _cm_collector(), executor=executor, host_locking_version=3)

    def test_acquire_raises_source_error_unwrapped(self, lock_manager):
        with pytest.raises(RemoteSourceUnavailableError):
            lock_manager.acquire(1, 1, ready=True)

    def test_probe_raises_source_error_unwrapped(self, lock_manager):
        with pytest.raises(RemoteSourceUnavailableError):
            lock_manager.probe(1, 1)


class TestSourceErrorInHostRetry:
    """An unloadable source is a local fault: the host retry path must not take it for
    a connection error, mark the host unavailable, or leave its claim held."""

    @pytest.fixture
    def manager(self, tmp_path, controller_environment):
        aliases = ["host1", "host2"]
        store = HostStateStore(tmp_path / "state")
        store.initialize([ResolvedHost(ssh_host=a, host_type=Platforms.TRN2) for a in aliases])
        store.set_physical_cores(dict.fromkeys(aliases, 64))
        hosts = {}

        def fake_ssh_host(alias, **_kwargs):
            hosts[alias] = MagicMock(get_host_id=MagicMock(return_value=alias), connection=MagicMock())
            return hosts[alias]

        with patch("test.utils.host_management.SshHost", side_effect=fake_ssh_host):
            manager = HostManager(
                state_store=store,
                neuron_installation_path="/opt/aws/neuron/bin",
                ssh_config_path="~/.ssh/config",
                testrun_uid="test-run",
                needs_local_host=False,
            )
            yield manager, hosts

    def _run_attempts(self, manager, body):
        with closing(
            manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=MagicMock(),
                collective_ranks=1,
                lnc_config=1,
                connection_failure_cap=2,
                backoff_seconds=0,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    body(host)

    def test_source_error_marks_no_host_and_releases_claim(self, manager, monkeypatch, tmp_path, deleted_tree_module):
        """The attempt's core allocation runs a real SshHost's poll loop, whose lock helper
        source can't be loaded."""
        manager, hosts = manager
        (tmp_path / "stale_helpers.py").unlink()
        monkeypatch.setattr(core_lock_client, "_remote_lock_operation", deleted_tree_module.stale_add)
        monkeypatch.setattr("test.utils.host_management.time.sleep", lambda _seconds: None)
        executor, _ = _make_executor()
        ssh_host = _make_ssh_host(tmp_path)
        monkeypatch.setattr(ssh_host, "_get_remote_executor", lambda: executor)
        monkeypatch.setattr(ssh_host, "get_instance_type", lambda: "trn2.48xlarge")
        attempted = []

        def body(host):
            attempted.append(host.get_host_id())
            assert {rec.work_queue_depth for rec in manager.state_store.read().hosts} != {0}  # claim held
            with ssh_host.get_core_allocation(collector=_cm_collector(), collective_ranks=1, lnc_config=1):
                pass

        with pytest.raises(RemoteSourceUnavailableError):
            self._run_attempts(manager, body)
        assert len(attempted) == 1  # no retry on another host: every host would fail the same way
        assert manager.get_failed_host_count() == 0
        assert {rec.work_queue_depth for rec in manager.state_store.read().hosts} == {0}
        hosts[attempted[0]].abandon_queue.assert_called_once()

    def test_oserror_in_same_place_marks_hosts_unavailable(self, manager):
        """Why the error must not be an OSError: the retry path counts that as a host fault."""
        manager, _ = manager

        def body(host):
            raise OSError("could not get source code")

        with pytest.raises(Exception, match="Connection error after 2 attempts"):
            self._run_attempts(manager, body)
        assert manager.get_failed_host_count() == 2


# --- End to end: pytest's rewritten .pyc in a package cache that workspaces share ---

# This tree's executor, under test (an installed nkilib may be another tree's).
_REMOTE_EXECUTOR_FILE = Path(__file__).resolve().parents[2] / "test" / "utils" / "remote_executor.py"
# A fake package name, so the nkilib installed in the test environment can't interfere.
_TESTING_PKG = "fake_nkilib_testing"
_DIST_INFO = "fake_nki_library-1.0.dist-info"

_WORKSPACE_TEST = f"""\
from unittest.mock import MagicMock

import pytest

import {_TESTING_PKG}.remote_executor as remote


class Shipped(Exception):
    pass


def test_executor_ships_its_server_source():
    client = MagicMock()
    client.open_channel.side_effect = Shipped
    with pytest.raises(Shipped):
        remote.RemoteExecutor(client)
    (command,), _ = client.open_channel.call_args
    assert "def _server_main" in command
"""

# Variables that would keep pytest from writing the rewritten .pyc beside its source,
# or from marking the fake plugin's package for rewriting.
_ENV_TO_CLEAR = (
    "PYTHONPYCACHEPREFIX",
    "PYTHONDONTWRITEBYTECODE",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
    "PYTEST_ADDOPTS",
    "PYTEST_PLUGINS",
    "COVERAGE_PROCESS_START",
)

# pytest 9.2.0 corrects a cached rewritten .pyc's co_filename to the path it loads the source
# by, as Python's own loader does (pytest-dev/pytest#14989). The child sessions run this
# session's interpreter and PYTHONPATH, so this session's pytest.
_PYTEST_CORRECTS_CACHED_PATHS = Version(pytest.__version__).release >= (9, 2)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _make_shared_cache(site_packages: Path) -> None:
    """A fake nkilib in a package cache that workspaces share: a testing package holding a
    copy of the real remote executor, a plugin registered as a pytest11 entry point, and a
    RECORD that lists the package, so pytest marks it for rewriting. The executor's imports
    from its package, host_communication's SshChannel, SshChannelOpenError and
    SshChannelOpenTimeout, are stubs."""
    package = site_packages / _TESTING_PKG
    package.mkdir(parents=True)
    _write(package / "__init__.py", "")
    shutil.copyfile(_REMOTE_EXECUTOR_FILE, package / "remote_executor.py")
    _write(
        package / "host_communication.py",
        "class SshChannel:\n    pass\n\n\nclass SshChannelOpenError(Exception):\n    pass\n\n\n"
        "class SshChannelOpenTimeout(SshChannelOpenError):\n    pass\n",
    )
    _write(package / "pytest_plugin.py", "from . import remote_executor  # noqa: F401\n")
    dist = site_packages / _DIST_INFO
    _write(dist / "METADATA", "Metadata-Version: 2.1\nName: fake-nki-library\nVersion: 1.0\n")
    _write(dist / "entry_points.txt", f"[pytest11]\n{_TESTING_PKG} = {_TESTING_PKG}.pytest_plugin\n")
    files = [
        *(
            f"{_TESTING_PKG}/{name}"
            for name in ("__init__.py", "remote_executor.py", "host_communication.py", "pytest_plugin.py")
        ),
        *(f"{_DIST_INFO}/{name}" for name in ("METADATA", "entry_points.txt", "RECORD")),
    ]
    _write(dist / "RECORD", "".join(f"{f},,\n" for f in files))


def _make_workspace(workspace: Path, cache_site_packages: Path) -> None:
    """A workspace whose env links each of the cache's folders, as a Brazil env does."""
    site_packages = workspace / "env" / "site-packages"
    site_packages.mkdir(parents=True)
    for name in (_TESTING_PKG, _DIST_INFO):
        (site_packages / name).symlink_to(cache_site_packages / name, target_is_directory=True)
    _write(workspace / "tests" / "test_workspace.py", _WORKSPACE_TEST)
    _write(workspace / "pytest.ini", "[pytest]\n")


def _workspace_executor_file(workspace: Path) -> str:
    """The executor's path as the workspace imports it, through its env's link."""
    return str(workspace / "env" / "site-packages" / _TESTING_PKG / "remote_executor.py")


def _installed_pytest_plugins() -> list[str]:
    """The pytest11 entry points of the test environment. The child session blocks them
    all: one may not start without the test environment's own pytest settings (such as
    a plugin that test/pytest.ini turns off), and the child, which writes bytecode beside
    its sources, must not rewrite other packages' modules."""
    return sorted({ep.name for ep in importlib.metadata.entry_points(group="pytest11")})


def _run_pytest(workspace: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in _ENV_TO_CLEAR}
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(workspace / "env" / "site-packages"), os.environ.get("PYTHONPATH")) if p
    )
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        *(arg for name in _installed_pytest_plugins() for arg in ("-p", f"no:{name}")),
        "-c",
        str(workspace / "pytest.ini"),
        "--rootdir",
        str(workspace),
        "tests/test_workspace.py",
    ]
    return subprocess.run(command, cwd=workspace, env=env, capture_output=True, text=True, timeout=120)


def _rewritten_pyc_filename(source: Path) -> str:
    """co_filename of the .pyc pytest's assertion rewriter cached beside ``source``."""
    (pyc,) = (source.parent / "__pycache__").glob(f"{source.stem}.*-pytest-*.pyc")
    return marshal.loads(pyc.read_bytes()[16:]).co_filename


@pytest.fixture
def shared_cache(tmp_path):
    cache_site_packages = tmp_path / "shared-pkg-cache" / "site-packages"
    _make_shared_cache(cache_site_packages)
    for name in ("ws_a", "ws_b"):
        _make_workspace(tmp_path / name, cache_site_packages)
    return cache_site_packages


# Each test runs one or two child pytest sessions, each bounded by _run_pytest's timeout.
@pytest.mark.timeout(300)
class TestSharedPackageCache:
    """The incident: pytest rewrites the modules of a package that a pytest11 entry point
    marks, and caches each .pyc beside its source with the path it imported the source by.
    Through workspace A's link into a shared package cache, that path names A, and every
    other workspace with the same cache loads that .pyc."""

    def test_second_workspace_loads_while_first_exists(self, tmp_path, shared_cache):
        """The .pyc names A's link to the same file B links to, so B ships the right code."""
        result = _run_pytest(tmp_path / "ws_a")
        assert result.returncode == 0, result.stdout + result.stderr
        ws_a_file = _workspace_executor_file(tmp_path / "ws_a")
        assert _rewritten_pyc_filename(shared_cache / _TESTING_PKG / "remote_executor.py") == ws_a_file
        result = _run_pytest(tmp_path / "ws_b")
        assert result.returncode == 0, result.stdout + result.stderr

    def test_second_workspace_after_first_is_deleted(self, tmp_path, shared_cache):
        """Once A is deleted, the .pyc B loads names a file that is gone. Before pytest 9.2.0,
        B fails at once with the local error naming both paths, not with inspect's OSError,
        which the host retry path takes for a host fault. From 9.2.0, pytest corrects the
        path as it loads the .pyc, so B ships its own source and passes: the guard has
        nothing to report. The .pyc on disk names A with either version."""
        result = _run_pytest(tmp_path / "ws_a")
        assert result.returncode == 0, result.stdout + result.stderr
        ws_a_file = _workspace_executor_file(tmp_path / "ws_a")
        assert _rewritten_pyc_filename(shared_cache / _TESTING_PKG / "remote_executor.py") == ws_a_file
        shutil.rmtree(tmp_path / "ws_a")
        result = _run_pytest(tmp_path / "ws_b")
        output = result.stdout + result.stderr
        assert "could not get source code" not in output
        if _PYTEST_CORRECTS_CACHED_PATHS:
            assert result.returncode == 0, output
            return
        assert result.returncode == 1, output  # the test failed; it wasn't a usage or collection error
        assert f"{_TESTING_PKG}.remote_executor.RemoteSourceUnavailableError" in output
        assert ws_a_file in output
        assert _workspace_executor_file(tmp_path / "ws_b") in output

    def test_session_ignores_test_environments_plugins(self, monkeypatch, tmp_path, shared_cache):
        """A plugin of the test environment that fails to load, as neuron-dice does
        without the settings test/pytest.ini gives it, doesn't reach the child session."""
        plugin_site = tmp_path / "plugin-site"
        _write(plugin_site / "broken_plugin.py", "raise ImportError('broken plugin loaded')\n")
        _write(
            plugin_site / "broken_plugin-1.0.dist-info" / "METADATA",
            "Metadata-Version: 2.1\nName: broken-plugin\nVersion: 1.0\n",
        )
        _write(plugin_site / "broken_plugin-1.0.dist-info" / "entry_points.txt", "[pytest11]\nbroken = broken_plugin\n")
        monkeypatch.syspath_prepend(str(plugin_site))
        monkeypatch.setenv(
            "PYTHONPATH", os.pathsep.join(p for p in (str(plugin_site), os.environ.get("PYTHONPATH")) if p)
        )
        assert "broken" in _installed_pytest_plugins()
        result = _run_pytest(tmp_path / "ws_a")
        assert result.returncode == 0, result.stdout + result.stderr
