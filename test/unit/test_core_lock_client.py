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
"""Unit + no-hardware integration tests for the poll/probe/dequeue client wrappers."""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import tempfile
import threading
import time
from unittest.mock import MagicMock

import pytest

from test.unit.test_core_lock_backends import InProcessExecutor
from test.unit.test_remote_executor import FakeChannel
from test.utils.core_lock import client as core_lock_client
from test.utils.core_lock.client import dequeue, poll, probe
from test.utils.remote_executor import RemoteExecutor, RemoteExecutorError
from test.utils.scripts import remote_lock_scripts
from test.utils.scripts.remote_lock_scripts import LockStatus

# Common request parameters used across the wrapper tests.
TOTAL_CORES = 16
NUM_PHYSICAL = 4
TIMEOUT = 60
VERSION = 3
LNC_CONFIG = 2


class TestClientIsCopiedWithTheHelperAlone:
    """The client file is copied into another package together with the helper's file and nothing else of this
    package, so at module level it may import from this package only through ``scripts/``, and the errors it raises
    are the helper's."""

    def test_module_level_imports_from_this_package_come_only_from_the_helper(self) -> None:
        module = ast.parse(inspect.getsource(core_lock_client))

        relative_imports = sorted(
            {
                node.module or ""
                for node in module.body
                if isinstance(node, ast.ImportFrom) and node.level  # a module-level `from .x import y`
            }
        )

        assert relative_imports == ["scripts.remote_lock_scripts"]

    def test_the_outdated_helper_error_is_the_helpers_own(self) -> None:
        from test.utils import exceptions  # noqa: PLC0415

        assert core_lock_client.LockHelperOutdatedError is remote_lock_scripts.LockHelperOutdatedError
        assert exceptions.LockHelperOutdatedError is remote_lock_scripts.LockHelperOutdatedError


# =============================================================================
# Unit tests: MagicMock executor returning canned response dicts. Verify the
# client maps response -> LockResult (including position/worst_case_eta and the
# IN_QUEUE/DRAINING/ALLOCATED statuses).
# =============================================================================


class TestPollWrapperUnit:
    """Unit tests for poll() response -> LockResult mapping."""

    def test_poll_in_queue_carries_position_and_eta(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {
            "status": "IN_QUEUE",
            "position": 3,
            "worst_case_eta": 1234567890,
        }
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
        assert result.status == LockStatus.IN_QUEUE
        assert result.position == 3
        assert result.worst_case_eta == 1234567890
        assert result.cores is None

    def test_poll_allocated_carries_cores(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {
            "status": "ALLOCATED",
            "cores": [0, 1, 2, 3],
            "expiry": 999,
        }
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", True, LNC_CONFIG)
        assert result.status == LockStatus.ALLOCATED
        assert result.cores == [0, 1, 2, 3]
        assert result.expiry == 999
        # Back-compatible: absent position/eta parse as None.
        assert result.position is None
        assert result.worst_case_eta is None

    def test_poll_draining_status(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {
            "status": "DRAINING",
            "position": 0,
            "worst_case_eta": 42,
        }
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", True, LNC_CONFIG)
        assert result.status == LockStatus.DRAINING
        assert result.position == 0
        assert result.worst_case_eta == 42

    def test_poll_maps_bumped_flag(self) -> None:
        """The additive bumped flag round-trips through the response -> LockResult mapping."""
        executor = MagicMock()
        executor.call_function.return_value = {
            "status": "IN_QUEUE",
            "position": 0,
            "worst_case_eta": 1,
            "bumped": True,
        }
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
        assert result.bumped is True

    def test_poll_bumped_defaults_false_when_absent(self) -> None:
        """A response without bumped (older helper) maps to bumped=False."""
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "worst_case_eta": 1}
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
        assert result.bumped is False

    def test_poll_maps_re_enqueued_flag(self) -> None:
        """The additive re_enqueued flag round-trips through the response -> LockResult mapping."""
        executor = MagicMock()
        executor.call_function.return_value = {
            "status": "IN_QUEUE",
            "position": 3,
            "worst_case_eta": 1,
            "re_enqueued": True,
        }
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
        assert result.re_enqueued is True

    def test_poll_re_enqueued_defaults_false_when_absent(self) -> None:
        """A response without re_enqueued (older helper) maps to re_enqueued=False."""
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "worst_case_eta": 1}
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
        assert result.re_enqueued is False

    def test_poll_forwards_expected_args(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "worst_case_eta": 1}
        poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-9", True, LNC_CONFIG, caller_id="gw1:test")
        _, kwargs = executor.call_function.call_args
        assert kwargs["command"] == "poll"
        assert kwargs["args"] == [
            core_lock_client.REMOTE_LOCKS_JSON,
            TOTAL_CORES,
            NUM_PHYSICAL,
            TIMEOUT,
            VERSION,
            "entry-9",
            True,
            LNC_CONFIG,
        ]
        assert kwargs["kwargs"] == {"caller_id": "gw1:test"}

    def test_poll_hold_false_sends_no_hold_kwarg(self) -> None:
        """hold=False leaves the wire call unchanged so older deployed helpers still accept it."""
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "worst_case_eta": 1}
        poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-9", False, LNC_CONFIG, hold=False)
        _, kwargs = executor.call_function.call_args
        assert kwargs["kwargs"] == {"caller_id": None}

    def test_poll_hold_with_cap_sends_hold_cap_kwarg(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "worst_case_eta": 1}
        poll(
            executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-9", False, LNC_CONFIG, "gw1",
            hold=True, hold_cap_seconds=300,
        )  # fmt: skip
        _, kwargs = executor.call_function.call_args
        assert kwargs["kwargs"] == {"caller_id": "gw1", "hold": True, "hold_cap_seconds": 300}

    def test_poll_cap_without_hold_is_not_sent(self) -> None:
        """A cap is meaningless without hold, so a non-held call stays unchanged on the wire."""
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "worst_case_eta": 1}
        poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-9", False, LNC_CONFIG, hold_cap_seconds=300)
        _, kwargs = executor.call_function.call_args
        assert kwargs["kwargs"] == {"caller_id": None}

    def test_poll_hold_without_cap_sends_no_cap(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "worst_case_eta": 1}
        poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-9", False, LNC_CONFIG, hold=True)
        _, kwargs = executor.call_function.call_args
        assert "hold_cap_seconds" not in kwargs["kwargs"]

    def test_poll_maps_assembled_flag(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0, "assembled": True}
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
        assert result.assembled is True

    def test_poll_assembled_defaults_false_when_absent(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "position": 0}
        result = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
        assert result.assembled is False


class TestRemoteLockOperationResult:
    """The result dict built on the host from the deployed helper's LockResult."""

    def _run(self, tmp_path, helper_source: str) -> dict:
        helpers_file = tmp_path / "lock_helpers.py"
        helpers_file.write_text(helper_source)
        return core_lock_client._remote_lock_operation(
            str(tmp_path / "atomic_lock"), str(helpers_file), "poll", [], None, flock_timeout=1
        )

    def test_reports_assembled_from_helper(self, tmp_path) -> None:
        source = (
            "from test.utils.scripts.remote_lock_scripts import LockResult, LockStatus\n"
            "def poll():\n"
            "    return LockResult(status=LockStatus.IN_QUEUE, assembled=True)\n"
        )
        assert self._run(tmp_path, source)["assembled"] is True

    def test_tolerates_helper_result_without_assembled(self, tmp_path) -> None:
        """An older deployed helper's LockResult has no ``assembled`` field."""
        source = (
            "import enum\n"
            "class _Status(enum.Enum):\n"
            "    IN_QUEUE = 'IN_QUEUE'\n"
            "class _OldResult:\n"
            "    status = _Status.IN_QUEUE\n"
            "    cores = message = expiry = max_lock_expiry = position = worst_case_eta = None\n"
            "    bumped = re_enqueued = False\n"
            "    should_reset_cores = True\n"
            "def poll():\n"
            "    return _OldResult()\n"
        )
        result = self._run(tmp_path, source)
        assert result["status"] == "IN_QUEUE"
        assert result["assembled"] is False


class TestDequeueWrapperUnit:
    """Unit tests for dequeue() response -> LockResult mapping."""

    def test_dequeue_released(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "RELEASED"}
        result = dequeue(executor, TOTAL_CORES, VERSION, "entry-1")
        assert result.status == LockStatus.RELEASED

    def test_dequeue_forwards_expected_args(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "RELEASED"}
        dequeue(executor, TOTAL_CORES, VERSION, "entry-2", caller_id="gw2:test")
        _, kwargs = executor.call_function.call_args
        assert kwargs["command"] == "dequeue"
        assert kwargs["args"] == [core_lock_client.REMOTE_LOCKS_JSON, TOTAL_CORES, VERSION, "entry-2"]
        assert kwargs["kwargs"] == {"caller_id": "gw2:test"}


class TestReleaseWrapperUnit:
    """Unit tests for the release() request and its response -> LockResult mapping."""

    def test_release_sends_its_entry_id_only_when_given(self) -> None:
        """A release without an entry id leaves it off the wire, so a helper that does not accept one still takes
        the release; the cores the helper reports it unlocked come back in the result."""
        executor = MagicMock()
        executor.call_function.return_value = {"status": "RELEASED", "cores": [0, 1]}

        result = core_lock_client.release(
            executor, [0, 1, 2, 3], VERSION, caller_id="gw1", expected_expiry=1050, entry_id="entry-a"
        )
        _, with_entry = executor.call_function.call_args
        core_lock_client.release(executor, [0, 1, 2, 3], VERSION, caller_id="gw1", expected_expiry=1050)
        _, without_entry = executor.call_function.call_args

        assert with_entry["command"] == "release"
        assert with_entry["args"] == [core_lock_client.REMOTE_LOCKS_JSON, [0, 1, 2, 3], VERSION]
        assert with_entry["kwargs"] == {"caller_id": "gw1", "expected_expiry": 1050, "entry_id": "entry-a"}
        assert without_entry["kwargs"] == {"caller_id": "gw1", "expected_expiry": 1050}
        assert (result.status, result.cores) == (LockStatus.RELEASED, [0, 1])


class TestProbeWrapperUnit:
    """Unit tests for probe() response -> LockResult mapping."""

    def test_probe_in_queue_carries_eta(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {
            "status": "IN_QUEUE",
            "worst_case_eta": 1234567890,
        }
        result = probe(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION)
        assert result.status == LockStatus.IN_QUEUE
        assert result.worst_case_eta == 1234567890

    def test_probe_draining_status(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {
            "status": "DRAINING",
            "worst_case_eta": 42,
        }
        result = probe(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION)
        assert result.status == LockStatus.DRAINING
        assert result.worst_case_eta == 42

    def test_probe_forwards_expected_args(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {"status": "IN_QUEUE", "worst_case_eta": 1}
        probe(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION)
        _, kwargs = executor.call_function.call_args
        assert kwargs["command"] == "probe"
        assert kwargs["args"] == [
            core_lock_client.REMOTE_LOCKS_JSON,
            TOTAL_CORES,
            NUM_PHYSICAL,
            TIMEOUT,
            VERSION,
        ]
        assert not kwargs["kwargs"]


# =============================================================================
# Integration test (no hardware): a fake executor whose call_function actually
# invokes the real remote helper verb against a temp locks.json, exercising the
# client -> remote-helper boundary (_remote_lock_operation round-trip) without
# any SSH. Proves the wire serialization round-trips position/status correctly.
# =============================================================================


class _FakeExecutor:
    """Fake RemoteExecutor that runs the deployed helper locally.

    Mirrors how RemoteExecutor.call_function is invoked by the client: the
    client passes ``_remote_lock_operation`` plus its kwargs. We redirect the
    remote file paths (helpers_file / locks_file) to local temp paths and run
    the *real* ``_remote_lock_operation`` so the helper module is genuinely
    loaded and the result dict is built exactly as on a remote host.
    """

    def __init__(self, helpers_file: str, lock_file: str, locks_json: str) -> None:
        self._helpers_file = helpers_file
        self._lock_file = lock_file
        self._locks_json = locks_json

    def call_function(self, func, *, timeout: float | None = None, **kwargs):
        kwargs = dict(kwargs)
        kwargs["helpers_file"] = self._helpers_file
        kwargs["lock_file"] = self._lock_file
        # args[0] is the remote locks.json path; redirect to the temp file.
        args = list(kwargs["args"])
        args[0] = self._locks_json
        kwargs["args"] = args
        return func(**kwargs)


def test_poll_round_trip_enqueue_then_allocate(tmp_path) -> None:
    """Client poll(ready=False) enqueues; a later poll(ready=True) -> ALLOCATED.

    Uses the real helper file on disk loaded by _remote_lock_operation, proving
    the client<->remote-helper wire round-trip works without SSH.
    """
    helpers_file = str(remote_lock_scripts.__file__)
    lock_file = str(tmp_path / "atomic_lock")
    locks_json = str(tmp_path / "locks.json")
    executor = _FakeExecutor(helpers_file, lock_file, locks_json)

    # First poll: not ready -> should enqueue and report IN_QUEUE at head.
    r1 = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", False, LNC_CONFIG)
    assert r1.status == LockStatus.IN_QUEUE
    assert r1.position == 0
    assert r1.worst_case_eta is not None

    # Second poll: ready -> head with an open window commits and gets cores.
    r2 = poll(executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", True, LNC_CONFIG)
    assert r2.status == LockStatus.ALLOCATED
    assert r2.cores is not None
    assert len(r2.cores) == NUM_PHYSICAL


class _UnansweredLockHelperCalls(FakeChannel):
    """A remote executor's channel whose server answers its ping but never a lock helper call. Like a paramiko
    channel, a receive waits for an answer no longer than the channel's timeout, then raises ``TimeoutError``."""

    def _serve(self, req):
        if req["method"] != "exec_python":
            super()._serve(req)

    def recv(self, bufsize):
        if not self._outbox:
            threading.Event().wait(10 if self.timeout is None else self.timeout)
            raise TimeoutError("timed out")
        return super().recv(bufsize)


class TestLockHelperCallDeadline:
    """A lock helper call the host never answers fails once ``LOCK_RPC_TIMEOUT_SECONDS`` have passed, and the
    executor drops the channel it was sent on."""

    @pytest.mark.parametrize(
        "lock_call",
        [
            pytest.param(
                lambda executor: poll(
                    executor, TOTAL_CORES, NUM_PHYSICAL, TIMEOUT, VERSION, "entry-1", True, LNC_CONFIG
                ),
                id="a_lock_verb",
            ),
            pytest.param(core_lock_client.initialize_and_deploy, id="the_helper_deploy"),
        ],
    )
    def test_fails_at_the_deadline(self, monkeypatch, lock_call) -> None:
        monkeypatch.setattr(core_lock_client, "LOCK_RPC_TIMEOUT_SECONDS", 0.2)
        client = MagicMock()
        client.is_active.return_value = True
        client.open_channel.return_value = _UnansweredLockHelperCalls()
        executor = RemoteExecutor(client)

        started = time.monotonic()
        with pytest.raises(RemoteExecutorError, match=r"within its 0\.2s deadline"):
            lock_call(executor)

        assert time.monotonic() - started < 5
        assert executor.has_channel is False


# =============================================================================
# Drift guard + recreate-warning tests.
# The version files the client creates (through the remote initializer and the
# fabric recreate path) record this client's version in the legacy lock mode, so
# creating one never declares a host locked through trn-lockd.
# =============================================================================

CREATED_VERSION_FILE = {
    core_lock_client.MIN_CLIENT_VERSION_KEY: core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION,
    core_lock_client.LOCK_MODE_KEY: core_lock_client.LockMode.LEGACY.value,
}


class TestProtocolVersionDriftGuard:
    """Build-time guard: the file the remote initializer writes names this client's version, in the legacy mode."""

    def test_remote_initialize_default_derives_from_constant(self) -> None:
        """Capture the default_version_json passed into _remote_initialize, and what initialize_and_deploy returns
        when it is written, so that the created file and the constant cannot drift."""
        captured: dict = {}

        def fake_call_function(fn, **kwargs):
            captured.update(kwargs)
            # Mimic _remote_initialize returning the parsed default when no file exists.
            return json.loads(kwargs["default_version_json"])

        executor = MagicMock()
        executor.call_function.side_effect = fake_call_function

        returned = core_lock_client.initialize_and_deploy(executor)

        assert json.loads(captured["default_version_json"]) == CREATED_VERSION_FILE
        assert returned == core_lock_client.HostLockConfig(
            version=core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION, mode=core_lock_client.LockMode.LEGACY
        )


class TestGetHostLockingVersionRecreateWarns:
    """The silent-regression recreate path must be observable (logging.warning)."""

    def test_recreate_when_file_missing_warns_and_returns_constant(self, caplog) -> None:
        mock_conn = MagicMock()
        mock_conn.host = "test-host"

        # First call: test -f (file missing). Second: mkdir && echo (write).
        test_result = MagicMock()
        test_result.ok = False
        write_result = MagicMock()
        write_result.failed = False
        mock_conn.run.side_effect = [test_result, write_result]

        with caplog.at_level(logging.WARNING, logger=core_lock_client.logger.name):
            version = core_lock_client.get_host_locking_version(mock_conn)

        assert version == core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION
        assert f"echo '{json.dumps(CREATED_VERSION_FILE)}'" in mock_conn.run.call_args_list[-1].args[0]
        assert any(
            "Recreating infra_version.json" in rec.message and rec.levelno == logging.WARNING for rec in caplog.records
        )

    def test_recreate_when_key_missing_warns_and_returns_constant(self, caplog) -> None:
        mock_conn = MagicMock()
        mock_conn.host = "test-host"

        # File exists but lacks the version key -> recreate with the default.
        test_result = MagicMock()
        test_result.ok = True
        cat_result = MagicMock()
        cat_result.failed = False
        cat_result.stdout = json.dumps({"someOtherKey": 123})
        write_result = MagicMock()
        write_result.failed = False
        mock_conn.run.side_effect = [test_result, cat_result, write_result]

        with caplog.at_level(logging.WARNING, logger=core_lock_client.logger.name):
            version = core_lock_client.get_host_locking_version(mock_conn)

        assert version == core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION
        assert any(
            "Recreating infra_version.json" in rec.message and rec.levelno == logging.WARNING for rec in caplog.records
        )

    def test_recreate_when_json_corrupted_warns_and_returns_constant(self, caplog) -> None:
        mock_conn = MagicMock()
        mock_conn.host = "test-host"

        # File exists but contains corrupted JSON -> recreate with the default.
        test_result = MagicMock()
        test_result.ok = True
        cat_result = MagicMock()
        cat_result.failed = False
        cat_result.stdout = "not valid json {{{"
        write_result = MagicMock()
        write_result.failed = False
        mock_conn.run.side_effect = [test_result, cat_result, write_result]

        with caplog.at_level(logging.WARNING, logger=core_lock_client.logger.name):
            version = core_lock_client.get_host_locking_version(mock_conn)

        assert version == core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION
        assert any(
            "Recreating infra_version.json" in rec.message and rec.levelno == logging.WARNING for rec in caplog.records
        )


class TestHostLockConfig:
    """What a host's infra_version.json says: the version a client must support, and the lock mode."""

    KEY = core_lock_client.MIN_CLIENT_VERSION_KEY
    MODE = core_lock_client.LOCK_MODE_KEY
    OWN = core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION

    @pytest.mark.parametrize(
        ("data", "version", "mode"),
        [
            pytest.param({KEY: 8}, 8, core_lock_client.LockMode.LEGACY, id="no_mode_is_legacy"),
            pytest.param({KEY: 9, MODE: "legacy"}, 9, core_lock_client.LockMode.LEGACY, id="legacy"),
            pytest.param({KEY: 9, MODE: "trn-lockd"}, 9, core_lock_client.LockMode.TRN_LOCKD, id="trn_lockd"),
            pytest.param({MODE: "trn-lockd"}, OWN, core_lock_client.LockMode.TRN_LOCKD, id="no_version_is_own"),
            pytest.param({KEY: "9"}, OWN, core_lock_client.LockMode.LEGACY, id="version_not_an_integer"),
            pytest.param({KEY: True}, OWN, core_lock_client.LockMode.LEGACY, id="version_a_boolean"),
            pytest.param([9], OWN, core_lock_client.LockMode.LEGACY, id="not_an_object"),
        ],
    )
    def test_parses_the_version_and_mode(self, data, version, mode) -> None:
        assert core_lock_client.HostLockConfig.parse(data) == core_lock_client.HostLockConfig(
            version=version, mode=mode
        )

    @pytest.mark.parametrize("mode", ["trn-lockd-v2", None, 1])
    def test_an_unknown_mode_is_refused(self, mode) -> None:
        with pytest.raises(core_lock_client.UnsupportedLockModeError, match="Please update your client"):
            core_lock_client.HostLockConfig.parse({self.KEY: 9, self.MODE: mode})


class TestReadHostLockConfig:
    """The host's lock config is read without creating or changing anything on the host."""

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            pytest.param(None, None, id="missing"),
            pytest.param("not valid json {{{", None, id="corrupted"),
            pytest.param(json.dumps({"someOtherKey": 9}), {"someOtherKey": 9}, id="any_json"),
        ],
    )
    def test_reads_the_file_and_changes_nothing(self, tmp_path, content, expected) -> None:
        version_file = tmp_path / "infra_version.json"
        if content is not None:
            version_file.write_text(content)

        data = core_lock_client._remote_read_version_file(str(version_file))

        assert data == expected
        assert sorted(p.name for p in tmp_path.iterdir()) == ([] if content is None else ["infra_version.json"])
        if content is not None:
            assert version_file.read_text() == content

    def test_is_sent_for_the_hosts_version_file_and_parsed(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = {
            core_lock_client.MIN_CLIENT_VERSION_KEY: 9,
            core_lock_client.LOCK_MODE_KEY: "trn-lockd",
        }

        config = core_lock_client.read_host_lock_config(executor)

        assert config == core_lock_client.HostLockConfig(version=9, mode=core_lock_client.LockMode.TRN_LOCKD)
        executor.call_function.assert_called_once_with(
            core_lock_client._remote_read_version_file,
            timeout=core_lock_client.LOCK_RPC_TIMEOUT_SECONDS,
            version_file=core_lock_client.REMOTE_VERSION_JSON,
        )

    def test_none_without_a_readable_file(self) -> None:
        executor = MagicMock()
        executor.call_function.return_value = None

        assert core_lock_client.read_host_lock_config(executor) is None

    def test_runs_as_shipped(self, tmp_path) -> None:
        # The remote executor ships only the function's own source.
        version_file = tmp_path / "infra_version.json"
        version_file.write_text(json.dumps(CREATED_VERSION_FILE))

        data = InProcessExecutor().call_function(
            core_lock_client._remote_read_version_file, version_file=str(version_file)
        )

        assert data == CREATED_VERSION_FILE


class TestRemoteInitializeDeployVersionGate:
    """Version-gated helper deploy: a stale client must not downgrade a newer
    deployed lock_helpers.py (finding F7)."""

    @staticmethod
    def _call(tmpdir, helpers_content, existing_helper=None):
        lock_dir = os.path.join(tmpdir, "lockdir")
        lock_file = os.path.join(lock_dir, "lock")
        version_file = os.path.join(lock_dir, "infra_version.json")
        helpers_file = os.path.join(lock_dir, "lock_helpers.py")
        os.makedirs(lock_dir, exist_ok=True)
        if existing_helper is not None:
            with open(helpers_file, "w") as f:
                f.write(existing_helper)
        default_version_json = json.dumps({core_lock_client.MIN_CLIENT_VERSION_KEY: 3})
        core_lock_client._remote_initialize(
            lock_dir,
            lock_file,
            version_file,
            helpers_file,
            default_version_json,
            helpers_content,
        )
        with open(helpers_file) as f:
            return f.read()

    def test_newer_deployed_helper_not_downgraded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deployed = "SCRIPT_VERSION = 99\n# deployed newer\n"
            client = "SCRIPT_VERSION = 2\n# stale client\n"
            result = self._call(tmp, client, existing_helper=deployed)
            assert result == deployed  # preserved, not downgraded

    def test_equal_deployed_helper_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deployed = "SCRIPT_VERSION = 5\n# deployed\n"
            client = "SCRIPT_VERSION = 5\n# client different body\n"
            result = self._call(tmp, client, existing_helper=deployed)
            assert result == deployed  # equal => preserved

    def test_lower_deployed_helper_upgraded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deployed = "SCRIPT_VERSION = 1\n# old\n"
            client = "SCRIPT_VERSION = 7\n# new client\n"
            result = self._call(tmp, client, existing_helper=deployed)
            assert result == client  # strictly-newer client upgrades

    def test_absent_deployed_helper_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = "SCRIPT_VERSION = 2\n# first deploy\n"
            result = self._call(tmp, client, existing_helper=None)
            assert result == client  # first deploy

    def test_malformed_deployed_helper_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            deployed = "this file has no version marker at all\n"
            client = "SCRIPT_VERSION = 2\n# client\n"
            result = self._call(tmp, client, existing_helper=deployed)
            assert result == client  # unparseable deployed => write


class TestScriptVersionBumpGuard:
    """Guard so future verb additions don't forget to bump SCRIPT_VERSION."""

    def test_script_version_was_bumped_past_one(self) -> None:
        assert remote_lock_scripts.SCRIPT_VERSION > 1

    def test_script_version_bumped_with_the_trn_lockd_protocol(self) -> None:
        # Version 9 is the first locking protocol whose clients lock a host through its trn-lockd when the host's
        # infra_version.json names that lock mode; the helper keeps version 8's verbs, with each locked core recording
        # the queue entry whose commit locked it, which a release names. Version 7 carried the per-entry hold window
        # and the per-SEngine reset rule with release-staged lnc history.
        assert remote_lock_scripts.SCRIPT_VERSION == 9

    def test_the_locking_protocol_requires_the_helper_that_releases_by_entry_id(self) -> None:
        # The protocol version is the version of the deployed helper it needs: one that records each lock's queue
        # entry, which the lock client's releases name, and has the rendezvous check verbs the lock client calls.
        assert core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION == 9
        assert core_lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION == remote_lock_scripts.SCRIPT_VERSION


class TestRemoteInitializeStaleRedeployIntegration:
    """No-hardware integration: a stale client redeploy must preserve the real
    newer deployed helper so its queue verbs (poll) remain callable (F7)."""

    def test_stale_redeploy_keeps_poll_verb_present(self) -> None:
        import importlib.util
        import sys

        real_helper = core_lock_client._LOCAL_LOCK_HELPERS_PATH
        real_source = real_helper.read_text()
        # Simulate a deployed helper that is NEWER than this stale client.
        newer_deployed = real_source.replace(
            f"SCRIPT_VERSION = {remote_lock_scripts.SCRIPT_VERSION}", "SCRIPT_VERSION = 999", 1
        )
        stale_client = "SCRIPT_VERSION = 1\n# stale client, lacks queue verbs\n"

        with tempfile.TemporaryDirectory() as tmp:
            lock_dir = os.path.join(tmp, "lockdir")
            lock_file = os.path.join(lock_dir, "lock")
            version_file = os.path.join(lock_dir, "infra_version.json")
            helpers_file = os.path.join(lock_dir, "lock_helpers.py")
            os.makedirs(lock_dir, exist_ok=True)
            with open(helpers_file, "w") as f:
                f.write(newer_deployed)

            core_lock_client._remote_initialize(
                lock_dir,
                lock_file,
                version_file,
                helpers_file,
                json.dumps({core_lock_client.MIN_CLIENT_VERSION_KEY: 3}),
                stale_client,
            )

            # The preserved deployed helper must still expose the poll verb.
            spec = importlib.util.spec_from_file_location("deployed_helper", helpers_file)
            assert spec is not None, "the preserved helper file must be loadable as a module"
            loader = spec.loader
            assert loader is not None, "a file-based module spec has a loader"
            module_name = spec.name
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                loader.exec_module(module)
                assert hasattr(module, "poll") and callable(module.poll)
                assert module.SCRIPT_VERSION == 999
            finally:
                sys.modules.pop(module_name, None)
