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
"""Tests for the trn-lockd command-line client."""

import json
import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from ..utils.scripts.remote_lock_scripts import LockStatus
from ..utils.scripts.trn_lock_cli import (
    _ERROR_EXIT_CODES,
    ExitCode,
    _split,
    main,
)
from ..utils.scripts.trn_lockd import (
    Command,
    DaemonConfig,
    ErrorCode,
    LockDaemonServer,
    LockService,
    Request,
    prepare_state_dir,
)


@pytest.fixture
def socket_path() -> Iterator[str]:
    root = Path(tempfile.mkdtemp(prefix="trnlockcli", dir="/tmp"))
    state_dir = root / "state"
    prepare_state_dir(str(state_dir))
    path = str(root / "lockd.sock")
    # The test process is never an administrator, even when the suite runs as root.
    config = DaemonConfig(state_dir=str(state_dir), total_cores=8, admin_uids=frozenset({os.getuid() + 1}))
    srv = LockDaemonServer(path, LockService(config))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield path
    finally:
        srv.shutdown()
        srv.close()
        shutil.rmtree(root, ignore_errors=True)


@dataclass(frozen=True)
class _CliRun:
    """Exit code and decoded stdout of one CLI invocation."""

    code: int
    response: dict[str, Any]


def _run(capsys: pytest.CaptureFixture[str], socket_path: str, *argv: str) -> _CliRun:
    code = main(["--socket", socket_path, *argv])
    out = capsys.readouterr().out
    return _CliRun(code, json.loads(out))


class TestBuildRequest:
    def test_poll_flags_and_optional_args(self) -> None:
        assert _split(["poll", "8", "2", "60", "e0", "--ready", "--caller-id", "gw0"]).request == Request(
            Command.POLL,
            {
                "total_cores": 8,
                "num_physical": 2,
                "timeout_seconds": 60,
                "entry_id": "e0",
                "ready": True,
                "lnc_config": 2,
                "hold": False,
                "caller_id": "gw0",
            },
        )

    def test_poll_all_options(self) -> None:
        req = _split(["poll", "8", "2", "60", "e0", "--lnc-config", "1", "--hold", "--hold-cap-seconds", "9"]).request
        assert req.args["lnc_config"] == 1
        assert req.args["hold"] is True
        assert req.args["hold_cap_seconds"] == 9
        assert req.args["ready"] is False

    @pytest.mark.parametrize(
        "argv, expected",
        [
            (["ping"], Request(Command.PING)),
            (
                ["probe", "8", "1", "60"],
                Request(Command.PROBE, {"total_cores": 8, "num_physical": 1, "timeout_seconds": 60}),
            ),
            (["dequeue", "8", "e0"], Request(Command.DEQUEUE, {"total_cores": 8, "entry_id": "e0"})),
            (
                ["release", "0", "1", "--entry-id", "e0", "--expected-expiry", "5"],
                Request(Command.RELEASE, {"core_ids": [0, 1], "entry_id": "e0", "expected_expiry": 5}),
            ),
            (
                ["release", "0", "--entry-id", "e0", "--no-clean-exit"],
                Request(Command.RELEASE, {"core_ids": [0], "entry_id": "e0", "clean_exit": False}),
            ),
            (["drain", "30"], Request(Command.DRAIN, {"timeout_seconds": 30})),
            (["undrain"], Request(Command.UNDRAIN)),
            (["check-draining"], Request(Command.IS_HOST_DRAINING)),
            (["check-cores", "4", "5"], Request(Command.CHECK_CORES, {"core_ids": [4, 5]})),
            (
                ["check-cores", "4", "--min-remaining-seconds", "9"],
                Request(Command.CHECK_CORES, {"core_ids": [4], "min_remaining_seconds": 9}),
            ),
        ],
    )
    def test_other_commands(self, argv: list[str], expected: Request) -> None:
        assert _split(argv).request == expected


class TestMain:
    def test_ping(self, capsys: pytest.CaptureFixture[str], socket_path: str) -> None:
        run = _run(capsys, socket_path, "ping")
        assert run.code == 0
        assert set(run.response) == {"result"} and "protocol_version" in run.response["result"]

    def test_poll_exit_codes_follow_lock_status(self, capsys: pytest.CaptureFixture[str], socket_path: str) -> None:
        run = _run(capsys, socket_path, "poll", "8", "2", "60", "e0", "--ready")
        assert run.code == LockStatus.IN_QUEUE.exit_code
        assert run.response["result"]["status"] == "IN_QUEUE"
        run = _run(capsys, socket_path, "poll", "8", "2", "60", "e0", "--ready")
        assert run.code == LockStatus.ALLOCATED.exit_code
        cores = [str(c) for c in run.response["result"]["cores"]]
        assert _run(capsys, socket_path, "release", *cores, "--entry-id", "e0").code == LockStatus.RELEASED.exit_code

    def test_release_requires_entry_id(self) -> None:
        with pytest.raises(SystemExit):
            _split(["release", "0"])

    def test_denied(self, capsys: pytest.CaptureFixture[str], socket_path: str) -> None:
        run = _run(capsys, socket_path, "drain", "30")
        assert run.code == ExitCode.DENIED
        assert run.response["error"]["code"] == "denied"

    def test_bad_request(self, capsys: pytest.CaptureFixture[str], socket_path: str) -> None:
        run = _run(capsys, socket_path, "probe", "0", "1", "60")
        assert run.code == ExitCode.BAD_REQUEST
        assert run.response["error"]["code"] == "bad_request"

    def test_unreachable(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["--socket", "/tmp/definitely-not-a-trn-lockd.sock", "ping"]) == ExitCode.UNREACHABLE
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "lock daemon" in captured.err

    def test_every_error_code_has_an_exit_code(self) -> None:
        assert set(_ERROR_EXIT_CODES) == set(ErrorCode)


class FakeDaemon:
    """A socket that reads one request line on each connection and answers the n-th one with
    ``replies[n]`` verbatim, or the last of them once they run out; an empty reply closes the
    connection unanswered.

    ``byte_delay`` sends a reply a byte at a time, and ``hold_seconds`` keeps each connection open
    that long after its reply. ``requests`` holds the request lines read.
    """

    def __init__(self, path: str, *replies: bytes, byte_delay: float = 0, hold_seconds: float = 0) -> None:
        self.requests: list[bytes] = []
        self._replies = replies
        self._byte_delay = byte_delay
        self._hold_seconds = hold_seconds
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(path)
        self._listener.listen(16)
        self._listener.settimeout(0.05)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(5)
                self.requests.append(conn.makefile("rb").readline())
                reply = self._replies[min(len(self.requests), len(self._replies)) - 1]
                try:
                    for chunk in [bytes([byte]) for byte in reply] if self._byte_delay else [reply]:
                        conn.sendall(chunk)
                        time.sleep(self._byte_delay)
                    time.sleep(self._hold_seconds)
                except OSError:
                    pass

    def close(self) -> None:
        self._stop.set()
        self._thread.join(15)
        self._listener.close()

    def __enter__(self) -> "FakeDaemon":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class TestReplies:
    """Exit codes for what a daemon might answer."""

    @pytest.fixture
    def path(self) -> Iterator[str]:
        root = Path(tempfile.mkdtemp(prefix="trnclireply", dir="/tmp"))
        try:
            yield str(root / "fake.sock")
        finally:
            shutil.rmtree(root, ignore_errors=True)

    @pytest.mark.parametrize(
        "command, raw, code",
        [
            (["poll", "8", "2", "60", "e0"], b'{"error": {"code": "internal", "message": "x"}}\n', ExitCode.INTERNAL),
            (["poll", "8", "2", "60", "e0"], b'{"error": {"code": "denied", "message": "x"}}\n', ExitCode.DENIED),
            (["poll", "8", "2", "60", "e0"], b'{"error": {"code": 7}}\n', ExitCode.PROTOCOL),
            (["poll", "8", "2", "60", "e0"], b'{"error": {"code": "internl", "message": "x"}}\n', ExitCode.PROTOCOL),
            (["poll", "8", "2", "60", "e0"], b'{"result": {"status": []}}\n', ExitCode.PROTOCOL),
            (["ping"], b'{"result": {}}\n', ExitCode.PROTOCOL),
            (["check-cores", "0"], b'{"result": {"unlocked": []}}\n', ExitCode.PROTOCOL),
            (["ping"], b"[1, 2]\n", ExitCode.PROTOCOL),
            (["ping"], b"not json\n", ExitCode.PROTOCOL),
            (["ping"], b"", ExitCode.UNREACHABLE),
            (["ping"], b'{"result": {}}', ExitCode.UNREACHABLE),
        ],
    )
    def test_exit_code(
        self, capsys: pytest.CaptureFixture[str], path: str, command: list[str], raw: bytes, code: int
    ) -> None:
        with FakeDaemon(path, raw):
            assert main(["--socket", path, *command]) == code
        capsys.readouterr()

    def test_a_request_the_daemon_did_not_take_is_sent_again(
        self, capsys: pytest.CaptureFixture[str], path: str
    ) -> None:
        busy = b'{"error": {"code": "internal", "message": "too many connections"}}\n'
        with FakeDaemon(path, busy, b'{"result": {"status": "UNDRAINED"}}\n') as daemon:
            assert main(["--socket", path, "check-draining"]) == LockStatus.UNDRAINED.exit_code
        assert len(daemon.requests) == 2
        assert json.loads(capsys.readouterr().out) == {"result": {"status": "UNDRAINED"}}

    def test_a_reply_that_trickles_in_past_the_timeout(self, capsys: pytest.CaptureFixture[str], path: str) -> None:
        with FakeDaemon(path, b'{"result": {"protocol_version": 1}}\n', byte_delay=0.2):
            started = time.monotonic()
            assert main(["--socket", path, "--timeout", "1", "ping"]) == ExitCode.UNREACHABLE
            assert time.monotonic() - started < 3
        assert "timed out" in capsys.readouterr().err
