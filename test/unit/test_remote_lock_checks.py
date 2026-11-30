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
"""The lock helper's rendezvous checks, run against a host's network as ``_FakeNet`` stands in for it, and the unlocked
entry point the lock client reaches them through.

No test opens a real socket or starts a real process: the checks take the network and the process starter as
arguments, and the detached listener's accept loop takes its listener and clock.
"""

import errno
import fcntl
import json
import os
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import pytest

from test.unit.test_host_management import (
    _FakeClock,
    _FakeNet,
    _helper_answering,
    _helper_without_the_checks,
    _HelperExecutor,
    _refused,
    _timed_out,
)
from test.utils.core_lock import client as core_lock_client
from test.utils.core_lock.client import CheckVerb
from test.utils.exceptions import LockHelperOutdatedError
from test.utils.remote_executor import RemoteExecutorError
from test.utils.scripts import remote_lock_scripts
from test.utils.scripts.remote_lock_scripts import (
    RENDEZVOUS_LISTEN_COMMAND,
    CheckOutcome,
    CheckResult,
    check_port_bindable,
    check_rendezvous_reachable,
    rendezvous_listen_cli,
    serve_rendezvous,
    start_rendezvous_listener,
)

_PORT = 61234

# Errors that need not recur: the resolver could not answer for the time being, or the host ran short of a resource.
_RESOLVER_UNAVAILABLE = socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
_RESOLVER_SYSTEM_ERROR = socket.gaierror(socket.EAI_SYSTEM, "System error")
_OUT_OF_DESCRIPTORS = OSError(errno.EMFILE, "Too many open files")
_SYSTEM_OUT_OF_DESCRIPTORS = OSError(errno.ENFILE, "Too many open files in system")
_OUT_OF_BUFFERS = OSError(errno.ENOBUFS, "No buffer space available")
_OUT_OF_MEMORY = OSError(errno.ENOMEM, "Cannot allocate memory")


@pytest.fixture
def helpers_file(tmp_path: Path) -> str:
    """The path of the deployed lock helper, in a lock directory of the test's own."""
    return str(tmp_path / "lock_helpers.py")


@pytest.fixture
def listener_children() -> Iterator[list[Any]]:
    """The listener processes the helper keeps, emptied for the test and once it is over."""
    children = remote_lock_scripts._listener_children
    children.clear()
    yield children
    children.clear()


class _Clock(_FakeClock):
    """A clock the checks read by calling it, starting at 500 s."""

    def __init__(self) -> None:
        super().__init__(start=500.0)

    def __call__(self) -> float:
        return self.t


class TestCheckResult:
    @pytest.mark.parametrize(
        "result",
        [
            CheckResult(CheckOutcome.OK),
            CheckResult(CheckOutcome.ADDRESS_NOT_ASSIGNABLE, "gaierror: [Errno -2] Name or service not known"),
            CheckResult(CheckOutcome.IN_USE, "OSError: [Errno 98] Address already in use"),
            CheckResult(CheckOutcome.CANNOT_CONNECT, "TimeoutError: timed out", timed_out=True),
            CheckResult(CheckOutcome.INCONCLUSIVE, "OSError: [Errno 24] Too many open files"),
        ],
        ids=lambda result: result.outcome.name,
    )
    def test_a_result_reads_back_as_it_was_sent(self, result: CheckResult) -> None:
        assert CheckResult.from_dict(json.loads(json.dumps(result.to_dict()))) == result


class TestCheckPortBindable:
    """The check binds the port on a throwaway socket of the address's family, without address reuse, and closes it."""

    def test_a_free_port_binds_and_nothing_is_left_open(self) -> None:
        net = _FakeNet()

        assert check_port_bindable("10.0.0.1", _PORT, net=net) == CheckResult(CheckOutcome.OK)

        (sock,) = net.sockets
        assert (sock.family, sock.bound, sock.closed) == (socket.AF_INET, ("10.0.0.1", _PORT), True)
        assert sock.options == {(socket.SOL_SOCKET, socket.SO_REUSEADDR): 0}

    def test_an_ipv6_literal_is_bound_as_recorded_on_an_ipv6_socket(self) -> None:
        net = _FakeNet()

        assert check_port_bindable("fd00::1", _PORT, net=net).outcome is CheckOutcome.OK
        assert [(sock.family, sock.bound) for sock in net.sockets] == [(socket.AF_INET6, ("fd00::1", _PORT))]

    @pytest.mark.parametrize(
        "net_of",
        [lambda: _FakeNet(held={_PORT}), lambda: _FakeNet(closing={_PORT})],
        ids=["another_socket_holds_it", "a_connection_still_closing_holds_it"],
    )
    def test_a_port_any_socket_holds_is_in_use(self, net_of: Callable[[], _FakeNet]) -> None:
        """Without address reuse even a connection still closing keeps the port from being bound."""
        net = net_of()
        assert check_port_bindable("10.0.0.1", _PORT, net=net) == CheckResult(
            CheckOutcome.IN_USE, "OSError: [Errno 98] Address already in use"
        )
        assert [sock.closed for sock in net.sockets] == [True]

    @pytest.mark.parametrize(
        ("net_of", "address", "detail"),
        [
            (
                lambda: _FakeNet(unassignable={"10.0.0.9"}),
                "10.0.0.9",
                "OSError: [Errno 99] Cannot assign requested address",
            ),
            (
                lambda: _FakeNet(unresolvable={"root.invalid"}),
                "root.invalid",
                "gaierror: [Errno -2] Name or service not known",
            ),
            (
                lambda: _FakeNet(unencodable={"root..peer"}),
                "root..peer",
                "UnicodeError: encoding with 'idna' codec failed",
            ),
            (
                lambda: _FakeNet(without_family={socket.AF_INET6}),
                "fd00::1",
                "OSError: [Errno 97] Address family not supported by protocol",
            ),
        ],
        ids=["not_the_hosts_address", "unresolvable_name", "name_that_cannot_be_encoded", "family_the_host_lacks"],
    )
    def test_an_address_no_port_can_ever_be_bound_on_is_not_assignable(
        self, net_of: Callable[[], _FakeNet], address: str, detail: str
    ) -> None:
        net = net_of()
        result = check_port_bindable(address, _PORT, net=net)

        assert result.outcome is CheckOutcome.ADDRESS_NOT_ASSIGNABLE
        assert result.detail.startswith(detail)
        assert all(sock.closed for sock in net.sockets)


class TestStartRendezvousListener:
    """The listener is bound and listening in the calling process before the call returns; the listening socket is then
    handed to a detached process running the deployed helper's ``rendezvous-listen``, and the caller closes its copy."""

    def test_a_listener_listens_before_it_is_handed_to_a_detached_helper_process(self, helpers_file: str) -> None:
        net = _FakeNet()

        result = start_rendezvous_listener(
            "10.0.0.1", _PORT, 3, 10, helpers_file, net=net, spawn=net.spawn, python="/usr/bin/python3"
        )

        assert result == CheckResult(CheckOutcome.OK)
        (listener,) = net.sockets
        assert (listener.bound, listener.backlog) == (("10.0.0.1", _PORT), 3)
        # Address reuse lets the listener bind while a connection of an earlier rendezvous is still closing.
        assert listener.options == {(socket.SOL_SOCKET, socket.SO_REUSEADDR): 1}
        (spawned,) = net.spawned
        assert spawned.argv == [
            "/usr/bin/python3",
            helpers_file,
            RENDEZVOUS_LISTEN_COMMAND,
            str(listener.fd),
            "3",
            "10",
        ]
        # Contract: the process inherits the listening socket and the log, in a session of its own, so it outlives
        # the call and the session that sent it, and holds none of the call's input or output open.
        options = dict(spawned.options)
        log = options.pop("stderr")
        assert options == {
            "pass_fds": (listener.fd,),
            "start_new_session": True,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "close_fds": True,
        }
        # Its error output is appended to a log beside the deployed helper, which this process opened for it and
        # closed once the process was started.
        assert (log.name, log.mode) == (os.path.join(os.path.dirname(helpers_file), "rendezvous_listener.log"), "a")
        assert spawned.log_open and log.closed
        # It was handed a socket already listening, which this process closed once the process was started.
        assert spawned.passed_open and spawned.passed_listening
        assert listener.closed

    def test_a_listener_process_that_ended_is_reaped_when_the_next_listener_starts(
        self, tmp_path: Path, listener_children: list[Any]
    ) -> None:
        """Each call loads the deployed helper afresh, and the listener processes it started are kept across the loads:
        before a listener is started, every earlier one is polled, which reaps one that has ended, and only those still
        running are kept. The first listener is still running when the second starts and has ended by the time the
        third does; the second has ended by then too."""
        deployed = tmp_path / "lock_helpers.py"
        shutil.copyfile(remote_lock_scripts.__file__, deployed)
        net = _FakeNet(running_polls=[1, 0, 5])

        answers = [
            core_lock_client._remote_helper_call(
                str(deployed),
                CheckVerb.START_RENDEZVOUS_LISTENER.value,
                ["10.0.0.1", port, 1, 10],
                {"net": net, "spawn": net.spawn, "helpers_file": str(deployed)},
            )
            for port in (_PORT, _PORT + 1, _PORT + 2)
        ]

        assert answers == [{"outcome": "OK", "detail": ""}] * 3
        first, second, third = (spawned.child for spawned in net.spawned)
        assert (first.polls, second.polls, third.polls) == (2, 1, 0)
        assert listener_children == [third]

    def test_a_port_taken_since_it_was_checked_is_in_use_and_nothing_is_started(self, helpers_file: str) -> None:
        net = _FakeNet(held={_PORT})

        result = start_rendezvous_listener("10.0.0.1", _PORT, 3, 10, helpers_file, net=net, spawn=net.spawn)

        assert result == CheckResult(CheckOutcome.IN_USE, "OSError: [Errno 98] Address already in use")
        assert net.spawned == []
        assert [sock.closed for sock in net.sockets] == [True]

    def test_a_port_held_only_by_connections_still_closing_can_be_listened_on(self, helpers_file: str) -> None:
        net = _FakeNet(closing={_PORT})

        listened = start_rendezvous_listener("10.0.0.1", _PORT, 3, 10, helpers_file, net=net, spawn=net.spawn)

        assert listened.outcome is CheckOutcome.OK
        assert len(net.spawned) == 1

    @pytest.mark.parametrize(
        ("net_of", "address", "detail"),
        [
            (lambda: _FakeNet(unassignable={"10.0.0.9"}), "10.0.0.9", "Cannot assign requested address"),
            (lambda: _FakeNet(unresolvable={"root.invalid"}), "root.invalid", "gaierror"),
            (lambda: _FakeNet(unencodable={"root..peer"}), "root..peer", "UnicodeError"),
            (lambda: _FakeNet(without_family={socket.AF_INET6}), "fd00::1", "Address family not supported"),
        ],
        ids=["not_the_hosts_address", "unresolvable_name", "name_that_cannot_be_encoded", "family_the_host_lacks"],
    )
    def test_an_address_the_host_cannot_listen_on_is_not_assignable_and_nothing_is_started(
        self, helpers_file: str, net_of: Callable[[], _FakeNet], address: str, detail: str
    ) -> None:
        net = net_of()
        result = start_rendezvous_listener(address, _PORT, 3, 10, helpers_file, net=net, spawn=net.spawn)

        assert result.outcome is CheckOutcome.ADDRESS_NOT_ASSIGNABLE
        assert detail in result.detail
        assert net.spawned == []
        assert all(sock.closed for sock in net.sockets)

    def test_a_process_that_cannot_be_started_raises_and_leaves_nothing_listening(self, helpers_file: str) -> None:
        """Not a fact about the address or the port: the error reaches the caller as a failed call."""
        net = _FakeNet()
        logs: list[Any] = []

        def cannot_start(argv: list[str], **options: Any) -> None:
            logs.append(options["stderr"])
            raise OSError(11, "Resource temporarily unavailable")

        with pytest.raises(OSError, match="Resource temporarily unavailable"):
            start_rendezvous_listener("10.0.0.1", _PORT, 3, 10, helpers_file, net=net, spawn=cannot_start)
        assert [sock.closed for sock in net.sockets] == [True]
        assert [log.closed for log in logs] == [True]


class _Peer:
    """An accepted connection whose other end closes it; records on ``events`` when it was read and closed."""

    def __init__(self, name: str, events: list[tuple[str, str]]) -> None:
        self._name = name
        self._events = events
        self.timeouts: list[float] = []

    def settimeout(self, seconds: float) -> None:
        self.timeouts.append(seconds)

    def recv(self, n: int) -> bytes:
        self._events.append(("read_end_of_stream", self._name))
        return b""

    def close(self) -> None:
        self._events.append(("closed", self._name))


class _ScriptedListener:
    """A listening socket whose accepts follow ``arrivals``: each the seconds until something arrives and what does, the
    address a connection comes from or the error the accept raises. An accept whose arrival would come after its timeout
    waits it out on ``clock`` and raises as a socket whose timeout expired; so does one after the arrivals are used
    up."""

    def __init__(self, clock: _Clock, arrivals: list[tuple[float, str | OSError]]) -> None:
        self._clock = clock
        self._arrivals = list(arrivals)
        self._timeout: float | None = None
        self.timeouts: list[float] = []
        self.events: list[tuple[str, str]] = []
        self.peers: list[_Peer] = []
        self.closed = False
        self.sighup_ignored_while_serving: list[bool] = []

    def settimeout(self, seconds: float) -> None:
        self._timeout = seconds
        self.timeouts.append(seconds)

    def accept(self) -> tuple[_Peer, tuple[str, int]]:
        self.sighup_ignored_while_serving.append(signal.getsignal(signal.SIGHUP) == signal.SIG_IGN)
        assert self._timeout is not None, "an accept is always bounded by the listener's time left"
        if not self._arrivals or self._arrivals[0][0] > self._timeout:
            self._clock.t += self._timeout
            raise TimeoutError("timed out")
        after, arrival = self._arrivals.pop(0)
        self._clock.t += after
        if isinstance(arrival, OSError):
            raise arrival
        self.peers.append(_Peer(f"{arrival}#{len(self.peers)}", self.events))
        return self.peers[-1], (arrival, 40000 + len(self.peers))

    def close(self) -> None:
        self.closed = True


class TestServeRendezvous:
    """The detached listener accepts until every peer it expects connected or its time is up, then closes."""

    def test_a_peer_that_connects_again_counts_once_and_the_listener_closes_once_every_peer_connected(self) -> None:
        clock = _Clock()
        listener = _ScriptedListener(clock, [(1.0, "10.0.0.2"), (0.5, "10.0.0.2"), (2.0, "10.0.0.3")])

        serve_rendezvous(listener, 2, 10, clock=clock)

        # 10.0.0.2 connected twice; the listener still waited for 10.0.0.3 and closed once it connected, 3.5 s in.
        assert [peer._name for peer in listener.peers] == ["10.0.0.2#0", "10.0.0.2#1", "10.0.0.3#2"]
        assert listener.closed and clock.t == 503.5
        # Each connection was closed only once its other end had closed it, leaving nothing on this side holding the
        # port.
        assert listener.events == [
            event
            for peer in ("10.0.0.2#0", "10.0.0.2#1", "10.0.0.3#2")
            for event in [("read_end_of_stream", peer), ("closed", peer)]
        ]
        assert all(0 < seconds <= 10 for peer in listener.peers for seconds in peer.timeouts)

    def test_a_listener_that_does_not_get_every_peer_closes_once_its_time_is_up(self) -> None:
        clock = _Clock()
        listener = _ScriptedListener(clock, [(1.0, "10.0.0.2")])

        serve_rendezvous(listener, 3, 10, clock=clock)

        assert listener.closed and clock.t == 510.0
        assert len(listener.peers) == 1
        # No accept waited past the listener's time.
        assert listener.timeouts == [10.0, 9.0]

    def test_a_listener_goes_on_accepting_after_connections_that_failed_before_they_were_accepted(self) -> None:
        """A connection its peer aborted, or one lost with the network, before it was accepted makes that accept fail;
        the listener goes on accepting and closes once every peer connected."""
        clock = _Clock()
        aborted = OSError(errno.ECONNABORTED, "Software caused connection abort")
        unreachable = OSError(errno.ENETUNREACH, "Network is unreachable")
        listener = _ScriptedListener(clock, [(1.0, aborted), (0.5, "10.0.0.2"), (1.0, unreachable), (0.5, "10.0.0.3")])

        serve_rendezvous(listener, 2, 10, clock=clock)

        assert [peer._name for peer in listener.peers] == ["10.0.0.2#0", "10.0.0.3#1"]
        assert listener.closed and clock.t == 503.0

    def test_a_listener_whose_accepts_keep_failing_still_closes_once_its_time_is_up(self) -> None:
        clock = _Clock()
        listener = _ScriptedListener(clock, [(3.0, OSError(errno.ENETDOWN, "Network is down"))] * 5)

        serve_rendezvous(listener, 1, 10, clock=clock)

        assert listener.closed and clock.t == 510.0
        assert listener.peers == []
        # Each accept after a failed one waited only for what was left of the listener's time.
        assert listener.timeouts == [10.0, 7.0, 4.0, 1.0]

    @pytest.mark.parametrize(
        "error",
        [_OUT_OF_DESCRIPTORS, OSError(errno.EBADF, "Bad file descriptor")],
        ids=["out_of_descriptors", "unexpected_error"],
    )
    def test_a_listener_that_cannot_accept_any_more_closes(self, error: OSError) -> None:
        """An accept that failed because this process is out of descriptors would fail again at once, and so may one
        that failed unexpectedly: the listener closes rather than trying again."""
        clock = _Clock()
        listener = _ScriptedListener(clock, [(0.0, error), (0.0, "10.0.0.2")])

        serve_rendezvous(listener, 1, 10, clock=clock)

        assert listener.closed and clock.t == 500.0
        assert listener.peers == []


class TestRendezvousListenCli:
    """``rendezvous-listen <fd> <peers> <lifetime>``: the detached process serves the socket it inherited."""

    def test_the_process_serves_the_socket_it_inherited_ignoring_hangups_and_exits(self) -> None:
        clock = _Clock()
        listener = _ScriptedListener(clock, [(0.0, "10.0.0.2")])
        net = _FakeNet()
        net.inherited[7] = listener
        exits: list[int] = []
        previous = signal.getsignal(signal.SIGHUP)
        try:
            rendezvous_listen_cli(["7", "1", "10"], net=net, exit_process=exits.append)
        finally:
            signal.signal(signal.SIGHUP, previous)

        # The session the listener was started from may end while it serves.
        assert listener.sighup_ignored_while_serving == [True]
        assert len(listener.peers) == 1 and listener.closed
        assert exits == [0]

    def test_running_the_helper_file_with_rendezvous_listen_serves_the_inherited_socket(self, monkeypatch) -> None:
        """The helper file is the program the listener's process runs: started with ``rendezvous-listen`` it serves the
        socket it inherited instead of running a lock verb. The socket module's constructor stands in for the
        inherited descriptor here, and the process's exit ends the run."""
        listener = _ScriptedListener(_Clock(), [])
        rebuilt: list[int | None] = []

        def inherited_socket(*args: Any, fileno: int | None = None, **kwargs: Any) -> _ScriptedListener:
            rebuilt.append(fileno)
            return listener

        class _Exited(Exception):
            pass

        def exit_process(code: int) -> None:
            raise _Exited(code)

        monkeypatch.setattr(sys, "argv", ["lock_helpers.py", RENDEZVOUS_LISTEN_COMMAND, "9", "2", "0"])
        previous = signal.getsignal(signal.SIGHUP)
        try:
            with (
                patch.object(socket, "socket", inherited_socket),
                patch.object(os, "_exit", exit_process),
                pytest.raises(_Exited) as exited,
            ):
                runpy.run_path(remote_lock_scripts.__file__, run_name="__main__")
        finally:
            signal.signal(signal.SIGHUP, previous)

        assert rebuilt == [9]
        assert listener.closed
        assert exited.value.args == (0,)


class TestCheckRendezvousReachable:
    """The check connects to the endpoint, trying each address the name resolves to in turn within the one time it is
    given, and closes the connection."""

    def test_each_address_is_tried_in_turn_until_a_connection_opens(self) -> None:
        net = _FakeNet(resolves={"root.peer": ["fd00::1", "10.0.0.1"]}, answers={"fd00::1": _refused()})

        assert check_rendezvous_reachable("root.peer", _PORT, 3.5, net=net, clock=_Clock()) == CheckResult(
            CheckOutcome.OK
        )
        assert net.connects == [("fd00::1", _PORT, 3.5), ("10.0.0.1", _PORT, 3.5)]
        assert [(sock.family, sock.closed) for sock in net.sockets] == [(socket.AF_INET6, True), (socket.AF_INET, True)]

    def test_the_checks_time_bounds_its_attempts_together(self) -> None:
        """The IPv6 attempt gets no answer in the whole of the check's time, so the IPv4 address is not tried, and the
        check says that it ran out of time."""
        clock = _Clock()
        net = _FakeNet(
            resolves={"root.peer": ["fd00::1", "10.0.0.1"]}, answers={"fd00::1": _timed_out()}, sleep=clock.sleep
        )

        assert check_rendezvous_reachable("root.peer", _PORT, 3.5, net=net, clock=clock) == CheckResult(
            CheckOutcome.CANNOT_CONNECT, "TimeoutError: timed out", timed_out=True
        )
        assert net.connects == [("fd00::1", _PORT, 3.5)]
        assert clock.t == 503.5

    def test_an_attempt_that_ran_out_of_time_is_reported_even_when_a_later_one_is_refused(self) -> None:
        """No attempt's wait takes any time here, so the IPv4 address is tried after the IPv6 attempt got no answer, and
        it is refused: the refusal is the detail, and the check still says that an attempt ran out of time."""
        net = _FakeNet(
            resolves={"root.peer": ["fd00::1", "10.0.0.1"]},
            answers={"fd00::1": _timed_out(), "10.0.0.1": _refused()},
        )

        assert check_rendezvous_reachable("root.peer", _PORT, 3.5, net=net, clock=_Clock()) == CheckResult(
            CheckOutcome.CANNOT_CONNECT, "ConnectionRefusedError: [Errno 111] Connection refused", timed_out=True
        )
        assert [address for address, _, _ in net.connects] == ["fd00::1", "10.0.0.1"]

    def test_a_refused_connection_cannot_connect(self) -> None:
        net = _FakeNet(cannot_connect=_refused())

        assert check_rendezvous_reachable("10.0.0.1", _PORT, 4, net=net, clock=_Clock()) == CheckResult(
            CheckOutcome.CANNOT_CONNECT, "ConnectionRefusedError: [Errno 111] Connection refused"
        )

    def test_a_connection_that_got_no_answer_in_time_cannot_connect_and_says_it_timed_out(self) -> None:
        net = _FakeNet(cannot_connect=_timed_out())

        assert check_rendezvous_reachable("10.0.0.1", _PORT, 4, net=net, clock=_Clock()) == CheckResult(
            CheckOutcome.CANNOT_CONNECT, "TimeoutError: timed out", timed_out=True
        )

    def test_a_check_given_no_time_tries_no_address_and_cannot_tell(self) -> None:
        net = _FakeNet()

        result = check_rendezvous_reachable("10.0.0.1", _PORT, 0, net=net, clock=_Clock())

        assert result.outcome is CheckOutcome.INCONCLUSIVE
        assert net.connects == []

    @pytest.mark.parametrize(
        ("net_of", "address", "detail"),
        [
            (lambda: _FakeNet(unresolvable={"root.invalid"}), "root.invalid", "gaierror"),
            (lambda: _FakeNet(unencodable={"root..peer"}), "root..peer", "UnicodeError"),
        ],
        ids=["unresolvable_name", "name_that_cannot_be_encoded"],
    )
    def test_a_name_the_host_cannot_resolve_is_not_assignable_and_not_tried(
        self, net_of: Callable[[], _FakeNet], address: str, detail: str
    ) -> None:
        net = net_of()
        result = check_rendezvous_reachable(address, _PORT, 4, net=net, clock=_Clock())

        assert result.outcome is CheckOutcome.ADDRESS_NOT_ASSIGNABLE
        assert detail in result.detail
        assert net.connects == []


# Each check, run on the network ``net`` of a host whose deployed helper is ``helpers_file``.
_CHECKS: dict[str, Callable[[_FakeNet, str], CheckResult]] = {
    "check_port_bindable": lambda net, helpers_file: check_port_bindable("10.0.0.1", _PORT, net=net),
    "start_rendezvous_listener": lambda net, helpers_file: start_rendezvous_listener(
        "10.0.0.1", _PORT, 3, 10, helpers_file, net=net, spawn=net.spawn
    ),
    "check_rendezvous_reachable": lambda net, helpers_file: check_rendezvous_reachable(
        "10.0.0.1", _PORT, 4, net=net, clock=_Clock()
    ),
}


class TestErrorsThatNeedNotRecur:
    """An error that says nothing about the address or the endpoint, since it need not happen again, leaves a check
    unable to tell: the resolver could not answer for the time being, or the host ran short of descriptors, buffers or
    memory."""

    @pytest.mark.parametrize(
        ("verb", "net_of", "detail"),
        [
            ("check_port_bindable", lambda: _FakeNet(errors={"getaddrinfo": _RESOLVER_UNAVAILABLE}), "Temporary"),
            ("check_port_bindable", lambda: _FakeNet(errors={"socket": _OUT_OF_DESCRIPTORS}), "Too many open files"),
            ("check_port_bindable", lambda: _FakeNet(errors={"bind": _OUT_OF_BUFFERS}), "No buffer space"),
            ("start_rendezvous_listener", lambda: _FakeNet(errors={"getaddrinfo": _RESOLVER_SYSTEM_ERROR}), "System"),
            ("start_rendezvous_listener", lambda: _FakeNet(errors={"socket": _SYSTEM_OUT_OF_DESCRIPTORS}), "in system"),
            (
                "check_rendezvous_reachable",
                lambda: _FakeNet(errors={"getaddrinfo": _RESOLVER_UNAVAILABLE}),
                "Temporary",
            ),
            ("check_rendezvous_reachable", lambda: _FakeNet(errors={"socket": _OUT_OF_MEMORY}), "Cannot allocate"),
            ("check_rendezvous_reachable", lambda: _FakeNet(cannot_connect=_OUT_OF_BUFFERS), "No buffer space"),
        ],
        ids=[
            "port_check_resolver_unavailable",
            "port_check_out_of_descriptors",
            "port_check_bind_out_of_buffers",
            "listener_resolver_system_error",
            "listener_system_out_of_descriptors",
            "connection_check_resolver_unavailable",
            "connection_check_out_of_memory",
            "connection_attempt_out_of_buffers",
        ],
    )
    def test_an_error_that_need_not_recur_leaves_the_check_unable_to_tell(
        self, helpers_file: str, verb: str, net_of: Callable[[], _FakeNet], detail: str
    ) -> None:
        net = net_of()

        result = _CHECKS[verb](net, helpers_file)

        assert result.outcome is CheckOutcome.INCONCLUSIVE
        assert detail in result.detail
        assert net.spawned == []
        assert all(sock.closed for sock in net.sockets)


class TestRemoteHelperCall:
    """The lock client's unlocked entry point runs one of the deployed helper's rendezvous checks without taking the
    file lock, and nothing else."""

    @staticmethod
    def _deployed(tmp_path: Path, source: str | None = None) -> Path:
        """The deployed helper in ``tmp_path``: ``source``, or by default the real one."""
        helpers_file = tmp_path / "lock_helpers.py"
        if source is None:
            shutil.copyfile(remote_lock_scripts.__file__, helpers_file)
        else:
            helpers_file.write_text(source)
        return helpers_file

    def test_a_check_runs_while_another_caller_holds_the_file_lock(self, tmp_path: Path) -> None:
        helpers_file = self._deployed(tmp_path)
        lock_file = tmp_path / "atomic_lock"
        lock_file.write_text("")
        net = _FakeNet()

        with open(lock_file) as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            started = time.monotonic()
            answer = core_lock_client._remote_helper_call(
                str(helpers_file), "check_port_bindable", ["10.0.0.1", _PORT], {"net": net}
            )
            took = time.monotonic() - started

        assert answer == {"outcome": "OK", "detail": ""}
        # A call that waited for the file lock would have waited for its holder, up to 30 s.
        assert took < 5
        assert lock_file.read_text() == ""
        assert net.binds == [("10.0.0.1", _PORT)]

    def test_only_the_rendezvous_checks_run_without_the_file_lock(
        self, tmp_path: Path, listener_children: list[Any]
    ) -> None:
        """Each rendezvous check runs; a verb that is not one of them, such as one that changes the lock state, is
        refused before anything runs."""
        helpers_file = self._deployed(tmp_path)
        locks_json = tmp_path / "locks.json"
        locks_json.write_text(json.dumps({"version": 3, "physical_neuron_cores_lock_timeout": {}}))
        before = locks_json.read_text()
        net = _FakeNet()
        calls = {
            CheckVerb.CHECK_PORT_BINDABLE: (["10.0.0.1", _PORT], {"net": net}),
            CheckVerb.START_RENDEZVOUS_LISTENER: (
                ["10.0.0.1", _PORT + 1, 1, 10],
                {"net": net, "spawn": net.spawn, "helpers_file": str(helpers_file)},
            ),
            CheckVerb.CHECK_RENDEZVOUS_REACHABLE: (["10.0.0.1", _PORT, 4], {"net": net}),
        }

        answers = [
            core_lock_client._remote_helper_call(str(helpers_file), verb.value, *calls[verb]) for verb in CheckVerb
        ]
        refused = core_lock_client._remote_helper_call(str(helpers_file), "drain", [str(locks_json), 60, 7])

        assert answers == [{"outcome": "OK", "detail": ""}] * 3
        assert refused == {"error": "not_a_check_verb", "verb": "drain"}
        assert locks_json.read_text() == before

    def test_a_check_the_deployed_helper_lacks_is_reported_rather_than_raised(self, tmp_path: Path) -> None:
        """A helper of this client's version deployed before the checks were added to it has no such verb."""
        helpers_file = self._deployed(tmp_path, _helper_without_the_checks())

        answer = core_lock_client._remote_helper_call(
            str(helpers_file), "check_port_bindable", ["10.0.0.1", _PORT], {"net": _FakeNet()}
        )

        assert answer == {"error": "unknown_verb", "verb": "check_port_bindable"}

    def test_run_check_sends_the_verb_to_the_deployed_helper_under_the_given_deadline(self, tmp_path: Path) -> None:
        helpers_file = self._deployed(tmp_path)
        net = _FakeNet(cannot_connect=_refused())
        executor = _HelperExecutor(
            str(helpers_file), str(tmp_path / "atomic_lock"), str(tmp_path / "locks.json"), net=net
        )
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            result = core_lock_client.run_check(
                executor,
                CheckVerb.CHECK_RENDEZVOUS_REACHABLE,
                "10.0.0.1",
                _PORT,
                2.5,
                host_id="fakehost",
                rpc_timeout_seconds=3.5,
            )

        assert result == CheckResult(
            CheckOutcome.CANNOT_CONNECT, "ConnectionRefusedError: [Errno 111] Connection refused"
        )
        # Contract: the RPC deadline is the caller's, and the call names the verb and its arguments, among them the
        # check's own time.
        assert [(check.verb, check.args, check.timeout) for check in net.checks] == [
            ("check_rendezvous_reachable", ("10.0.0.1", _PORT, 2.5), 3.5)
        ]
        assert net.connects == [("10.0.0.1", _PORT, 2.5)]
        assert executor.calls == 0
        assert not (tmp_path / "locks.json").exists()

    def test_run_check_on_a_host_whose_helper_lacks_the_check_says_it_must_be_redeployed(self, tmp_path: Path) -> None:
        helpers_file = self._deployed(tmp_path, _helper_without_the_checks())
        executor = _HelperExecutor(str(helpers_file), str(tmp_path / "atomic_lock"), str(tmp_path / "locks.json"))

        with pytest.raises(LockHelperOutdatedError) as raised:
            core_lock_client.run_check(
                executor, CheckVerb.CHECK_PORT_BINDABLE, "10.0.0.1", _PORT, host_id="fakehost", rpc_timeout_seconds=5
            )

        assert (raised.value.host_id, raised.value.verb) == ("fakehost", "check_port_bindable")
        assert "must be redeployed" in str(raised.value)
        assert core_lock_client.REMOTE_LOCK_HELPERS in str(raised.value)

    @pytest.mark.parametrize(
        "answer",
        [{"outcome": "FILTERED", "detail": ""}, {"detail": "no outcome"}, "OK", None],
        ids=["outcome_this_client_does_not_know", "no_outcome", "not_a_mapping", "nothing"],
    )
    def test_run_check_raises_an_answer_it_cannot_read_as_a_call_that_failed(self, tmp_path: Path, answer) -> None:
        """Such an answer says nothing this client can use, as a check that got no answer does."""
        helpers_file = self._deployed(tmp_path, _helper_answering(answer))
        executor = _HelperExecutor(str(helpers_file), str(tmp_path / "atomic_lock"), str(tmp_path / "locks.json"))

        with pytest.raises(RemoteExecutorError, match="cannot be read"):
            core_lock_client.run_check(
                executor, CheckVerb.CHECK_PORT_BINDABLE, "10.0.0.1", _PORT, host_id="fakehost", rpc_timeout_seconds=5
            )
