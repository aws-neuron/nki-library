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
"""Tests for trn-lockd, the host-local core-lock daemon."""

import errno
import functools
import gc
import inspect
import json
import logging
import os
import random
import re
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import typing
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from ..utils import hold_budget
from ..utils.scripts import remote_lock_scripts as lock_scripts
from ..utils.scripts import trn_lockd
from ..utils.scripts.remote_lock_scripts import SCRIPT_VERSION, LockResult, LockStatus, load_state
from ..utils.scripts.trn_lock_cli import request
from ..utils.scripts.trn_lockd import (
    LOCKS_FILE_NAME,
    PROTOCOL_VERSION,
    CheckCoresResult,
    Command,
    DaemonConfig,
    ErrorCode,
    InstanceLockError,
    LockDaemonServer,
    LockService,
    MalformedReplyError,
    PeerCredentials,
    PingResult,
    Reply,
    ReplyError,
    Request,
    SocketInUseError,
    StateDirError,
    acquire_instance_lock,
    parse_args,
    parse_lock_result,
    parse_reply,
    prepare_state_dir,
    reply_to_json,
    result_parser,
)
from .fake_clock import FakeClock

TOTAL_CORES = 8
LOCK_VERSION = 5
TIMEOUT = 60
USER = PeerCredentials(pid=4242, uid=5001, gid=5001)
ROOT = PeerCredentials(pid=1, uid=0, gid=0)


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A short path under /tmp: Unix socket paths are limited to ~108 bytes."""
    path = Path(tempfile.mkdtemp(prefix="trnlockd", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def config(short_dir: Path) -> DaemonConfig:
    state_dir = short_dir / "state"
    prepare_state_dir(str(state_dir))
    return DaemonConfig(state_dir=str(state_dir), total_cores=TOTAL_CORES, lock_version=LOCK_VERSION)


@pytest.fixture
def service(config: DaemonConfig) -> LockService:
    return LockService(config)


def _start(server: LockDaemonServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


@pytest.fixture
def server(config: DaemonConfig, short_dir: Path) -> Iterator[LockDaemonServer]:
    srv = LockDaemonServer(str(short_dir / "lockd.sock"), LockService(config))
    _start(srv)
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.close()


def _result(reply: Reply | dict[str, Any]) -> LockResult:
    """The LockResult of a reply from ``LockService.handle``, or of one read from the socket."""
    if isinstance(reply, dict):
        assert set(reply) == {"result"}, reply
        return LockResult.from_json(json.dumps(reply["result"]))
    assert isinstance(reply, LockResult), reply
    return reply


def _error_code(reply: Reply | dict[str, Any]) -> ErrorCode:
    """The error code of a reply from ``LockService.handle``, or of one read from the socket."""
    if isinstance(reply, dict):
        assert set(reply) == {"error"} and set(reply["error"]) == {"code", "message"}, reply
        return ErrorCode(reply["error"]["code"])
    assert isinstance(reply, ReplyError), reply
    return reply.code


def _ask(path: str, command: Command, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """One request over the socket, sent as the command-line client and the guards send it."""
    return request(path, Request(command, args or {}))


def _poll_args(entry_id: str, num_physical: int = 2, ready: bool = True, **extra: Any) -> dict[str, Any]:
    return {
        "total_cores": TOTAL_CORES,
        "num_physical": num_physical,
        "timeout_seconds": TIMEOUT,
        "entry_id": entry_id,
        "ready": ready,
        "lnc_config": 2 if num_physical % 2 == 0 else 1,
        **extra,
    }


@dataclass(frozen=True)
class _Granted:
    """Cores committed to an entry, and the grant's expiry."""

    cores: list[int]
    expiry: int


def _grant(service: LockService, entry_id: str, num_physical: int = 2) -> _Granted:
    for _ in range(5):
        result = _result(service.handle({"command": "poll", "args": _poll_args(entry_id, num_physical)}, USER))
        if result.status == LockStatus.ALLOCATED:
            assert result.cores is not None and result.expiry is not None
            return _Granted(result.cores, result.expiry)
    raise AssertionError(f"{entry_id} was not granted cores")


class TestRequests:
    def test_round_trip(self) -> None:
        sent = Request(Command.POLL, _poll_args("e0"))
        assert Request.parse(json.loads(sent.to_json())) == sent

    @pytest.mark.parametrize("raw", [{"command": "undrain"}, {"command": "undrain", "args": None}])
    def test_args_may_be_left_out(self, raw: dict[str, Any]) -> None:
        assert Request.parse(raw) == Request(Command.UNDRAIN)

    def test_every_command_is_served(self) -> None:
        assert set(Command) == {Command.PING, Command.CHECK_CORES} | set(trn_lockd.LOCK_COMMANDS)


class TestReplies:
    """``reply_to_json`` writes a reply and ``parse_reply`` reads it back."""

    def test_wire_form(self) -> None:
        assert json.loads(reply_to_json(CheckCoresResult(unlocked=[1], expiring=[]))) == {
            "result": {"unlocked": [1], "expiring": []}
        }
        assert json.loads(reply_to_json(LockResult(status=LockStatus.RELEASED))) == {"result": {"status": "RELEASED"}}
        assert json.loads(reply_to_json(ReplyError(ErrorCode.DENIED, "no"))) == {
            "error": {"code": "denied", "message": "no"}
        }

    def test_the_daemons_replies_read_back(self, service: LockService) -> None:
        grant = _grant(service, "e0")
        args: dict[Command, dict[str, Any]] = {
            Command.PING: {},
            Command.CHECK_CORES: {"core_ids": grant.cores},
            Command.POLL: _poll_args("e1"),
            Command.PROBE: {"total_cores": TOTAL_CORES, "num_physical": 2, "timeout_seconds": TIMEOUT},
            Command.DEQUEUE: {"total_cores": TOTAL_CORES, "entry_id": "e1"},
            Command.RELEASE: {"core_ids": grant.cores, "entry_id": "e0", "expected_expiry": grant.expiry},
            Command.IS_HOST_DRAINING: {},
            Command.DRAIN: {"timeout_seconds": 30},
            Command.UNDRAIN: {},
        }
        assert set(args) == set(Command)
        for command, command_args in args.items():
            reply = service.handle({"command": command.value, "args": command_args}, ROOT)
            assert not isinstance(reply, ReplyError), (command, reply)
            assert parse_reply(json.loads(reply_to_json(reply)), result_parser(command)) == reply, command
        refused = ReplyError(ErrorCode.INTERNAL, "too many connections")
        assert parse_reply(json.loads(reply_to_json(refused)), parse_lock_result) == refused

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            [],
            {},
            {"result": {"status": "RELEASED"}, "error": {"code": "internal", "message": "x"}},
            {"error": "internal"},
            {"error": {"message": "no code"}},
            {"error": {"code": "internal"}},
            {"error": {"code": "internl", "message": "a misspelt code is not taken for a refusal"}},
            {"result": "RELEASED"},
            {"result": {"status": "NOT_A_STATUS"}},
            {"result": {"status": []}},
            {"result": {"status": "ALLOCATED", "cores": "0-3", "expiry": "soon"}},
            {"result": {"status": "ALLOCATED", "cores": [0, "1"]}},
            {"result": {"status": "RELEASED", "bumped": 1}},
        ],
    )
    def test_malformed_lock_replies(self, raw: Any) -> None:
        with pytest.raises(MalformedReplyError):
            parse_reply(raw, parse_lock_result)

    @pytest.mark.parametrize(
        "command, result",
        [
            (Command.PING, {}),
            (Command.PING, {"protocol_version": "1", "script_version": 8, "lock_version": 8}),
            (Command.PING, {"protocol_version": True, "script_version": 8, "lock_version": 8}),
            (Command.CHECK_CORES, {"unlocked": []}),
            (Command.CHECK_CORES, {"unlocked": [], "expiring": None}),
            (Command.CHECK_CORES, {"unlocked": ["0"], "expiring": []}),
        ],
    )
    def test_malformed_results(self, command: Command, result: Any) -> None:
        with pytest.raises(MalformedReplyError):
            parse_reply({"result": result}, result_parser(command))

    def test_fields_a_newer_daemon_adds_are_ignored(self) -> None:
        lock = {"status": "RELEASED", "cores": [0], "a_later_field": {"x": 1}}
        assert parse_reply({"result": lock}, parse_lock_result) == LockResult(status=LockStatus.RELEASED, cores=[0])
        ping = {"protocol_version": 1, "script_version": 8, "lock_version": 8, "later": 1}
        assert parse_reply({"result": ping}, PingResult.parse) == PingResult(1, 8, 8)


class TestPing:
    def test_reports_versions(self, service: LockService) -> None:
        assert service.handle({"command": "ping"}, USER) == PingResult(
            protocol_version=PROTOCOL_VERSION, script_version=SCRIPT_VERSION, lock_version=LOCK_VERSION
        )


class TestDispatch:
    def test_poll_commit_release_cycle(self, service: LockService, config: DaemonConfig) -> None:
        assert (
            _result(service.handle({"command": "poll", "args": _poll_args("e0")}, USER)).status == LockStatus.IN_QUEUE
        )
        grant = _result(service.handle({"command": "poll", "args": _poll_args("e0")}, USER))
        assert grant.status == LockStatus.ALLOCATED and grant.cores is not None
        locks_file = os.path.join(config.state_dir, LOCKS_FILE_NAME)
        assert load_state(locks_file, LOCK_VERSION).get_locked_cores(int(time.time())) != []

        released = service.handle(
            {
                "command": "release",
                "args": {"core_ids": grant.cores, "entry_id": "e0", "expected_expiry": grant.expiry},
            },
            USER,
        )
        assert _result(released).status == LockStatus.RELEASED
        assert load_state(locks_file, LOCK_VERSION).get_locked_cores(int(time.time())) == []

    @pytest.mark.parametrize("clean_exit", [True, False])
    def test_release_passes_clean_exit(
        self, service: LockService, monkeypatch: pytest.MonkeyPatch, clean_exit: bool
    ) -> None:
        grant = _grant(service, "e0")
        seen: list[bool] = []
        original = trn_lockd.LOCK_COMMANDS[Command.RELEASE]

        @functools.wraps(original.fn)
        def spy(*args: Any, **kwargs: Any) -> LockResult:
            seen.append(kwargs["clean_exit"])
            return original.fn(*args, **kwargs)

        monkeypatch.setitem(trn_lockd.LOCK_COMMANDS, Command.RELEASE, replace(original, fn=spy))
        args = {"core_ids": grant.cores, "entry_id": "e0", "expected_expiry": grant.expiry, "clean_exit": clean_exit}
        assert _result(service.handle({"command": "release", "args": args}, USER)).status == LockStatus.RELEASED
        assert seen == [clean_exit]
        # A clean run's LNC config joins the cores' history; a failed run's is dropped.
        history = load_state(service.config.locks_file, LOCK_VERSION).last_lnc_config_per_core
        assert {core: history.get(core) for core in grant.cores} == dict.fromkeys(
            grant.cores, 2 if clean_exit else None
        )

    def test_state_and_events_stay_in_state_dir(self, service: LockService, config: DaemonConfig) -> None:
        service.handle({"command": "poll", "args": _poll_args("e0")}, USER)
        names = sorted(os.listdir(config.state_dir))
        assert LOCKS_FILE_NAME in names
        assert any(name.startswith(lock_scripts.EVENTS_LOG_PREFIX) for name in names)

    def test_command_exception_is_an_internal_error(
        self, service: LockService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = trn_lockd.LOCK_COMMANDS[Command.POLL]

        @functools.wraps(original.fn)
        def boom(*_args: Any, **_kwargs: Any) -> LockResult:
            raise RuntimeError("disk full")

        monkeypatch.setitem(trn_lockd.LOCK_COMMANDS, Command.POLL, replace(original, fn=boom))
        response = service.handle({"command": "poll", "args": _poll_args("e0")}, USER)
        assert response == ReplyError(ErrorCode.INTERNAL, "poll failed on the host; the trn-lockd log has the details")


class TestReleaseOwnership:
    @staticmethod
    def _release(service: LockService, cores: list[int], entry_id: str, peer: PeerCredentials = USER, **extra: Any):
        args = {"core_ids": cores, "entry_id": entry_id, **extra}
        return _result(service.handle({"command": "release", "args": args}, peer))

    @staticmethod
    def _still_locked(service: LockService, cores: list[int]) -> list[int]:
        result = service.handle({"command": "check_cores", "args": {"core_ids": cores}}, USER)
        assert isinstance(result, CheckCoresResult)
        return sorted(c for c in cores if c not in result.unlocked)

    def test_owner_releases(self, service: LockService) -> None:
        grant = _grant(service, "e0")
        assert self._release(service, grant.cores, "e0", expected_expiry=grant.expiry) == LockResult(
            status=LockStatus.RELEASED, cores=grant.cores
        )
        assert self._still_locked(service, grant.cores) == []

    def test_other_entry_cannot_release(self, service: LockService, caplog: pytest.LogCaptureFixture) -> None:
        grant = _grant(service, "e0")
        with caplog.at_level(logging.WARNING):
            result = self._release(service, grant.cores, "intruder")
        assert result == LockResult(
            status=LockStatus.RELEASED, cores=[], message=f"not released, not held by this entry: {grant.cores}"
        )
        assert self._still_locked(service, grant.cores) == sorted(grant.cores)
        assert (
            f"uid={USER.uid} pid={USER.pid} skipped cores: not released, not held by this entry: {grant.cores}"
            in caplog.text
        )

    def test_root_is_not_exempt(self, service: LockService) -> None:
        grant = _grant(service, "e0")
        self._release(service, grant.cores, "intruder", peer=ROOT)
        assert self._still_locked(service, grant.cores) == sorted(grant.cores)

    def test_wrong_expected_expiry_releases_nothing(self, service: LockService) -> None:
        grant = _grant(service, "e0")
        wrong = self._release(service, grant.cores, "e0", expected_expiry=grant.expiry + 1)
        assert wrong.message == f"not released, held by this entry under another expiry: {sorted(grant.cores)}"
        assert self._still_locked(service, grant.cores) == sorted(grant.cores)
        self._release(service, grant.cores, "e0", expected_expiry=grant.expiry)
        assert self._still_locked(service, grant.cores) == []

    def test_ownership_survives_a_restart(self, config: DaemonConfig) -> None:
        grant = _grant(LockService(config), "e0")
        restarted = LockService(config)
        self._release(restarted, grant.cores, "e0")
        assert self._still_locked(restarted, grant.cores) == []

    def test_replies_never_reveal_an_entry_id(self, service: LockService) -> None:
        _grant(service, "secret-entry")
        probe = {"total_cores": TOTAL_CORES, "num_physical": 2, "timeout_seconds": TIMEOUT}
        requests = [
            {"command": "ping"},
            {"command": "probe", "args": probe},
            {"command": "is_host_draining"},
            {"command": "check_cores", "args": {"core_ids": list(range(TOTAL_CORES))}},
            {"command": "poll", "args": _poll_args("other")},
            {"command": "poll", "args": _poll_args("other")},
            {"command": "release", "args": {"core_ids": list(range(TOTAL_CORES)), "entry_id": "other"}},
        ]
        for req in requests:
            assert "secret-entry" not in reply_to_json(service.handle(req, USER)), req


def _type_name(annotation: Any) -> str:
    return annotation.__name__ if isinstance(annotation, type) else repr(annotation)


def _exposed(fn: Any) -> dict[str, str]:
    hints = typing.get_type_hints(fn)
    params = inspect.signature(fn).parameters
    return {name: _type_name(hints[name]) for name in params if name not in trn_lockd.DAEMON_ARGUMENTS}


class TestExposedArguments:
    """Every argument a client can set. A change to the lock functions changes this, so it gets looked at."""

    EXPOSED = {
        "poll": {
            "total_cores": "int",
            "num_physical": "int",
            "timeout_seconds": "int",
            "entry_id": "str",
            "ready": "bool",
            "lnc_config": "int",
            "caller_id": "str | None",
            "hold": "bool",
            "hold_cap_seconds": "int | None",
        },
        "probe": {"total_cores": "int", "num_physical": "int", "timeout_seconds": "int"},
        "dequeue": {"total_cores": "int", "entry_id": "str", "caller_id": "str | None"},
        "release": {
            "core_ids": "list[int]",
            "caller_id": "str | None",
            "expected_expiry": "int | None",
            "clean_exit": "bool",
            "entry_id": "str | None",
        },
        "is_host_draining": {},
        "drain": {"timeout_seconds": "int"},
        "undrain": {},
        "ping": {},
        "check_cores": {"core_ids": "list[int]", "min_remaining_seconds": "int"},
    }

    @staticmethod
    def _functions(service: LockService) -> dict[str, Any]:
        """Each command's function: the lock function, or the service's own method."""
        functions: dict[str, Any] = {command.value: lock.fn for command, lock in trn_lockd.LOCK_COMMANDS.items()}
        return {**functions, "ping": service.ping, "check_cores": service.check_cores}

    def test_snapshot(self, service: LockService) -> None:
        exposed = {name: _exposed(fn) for name, fn in self._functions(service).items()}
        # If this fails, the lock code's parameters changed: check that clients may set the new ones,
        # give each a rule in trn_lockd.argument_rules, then update EXPOSED.
        assert exposed == self.EXPOSED

    def test_rules_match_the_annotations(self, service: LockService) -> None:
        # A rule's kind is the parameter's type, and null is accepted exactly where the annotation allows None.
        rules = trn_lockd.argument_rules(60, TOTAL_CORES)
        type_names: dict[type, str] = {int: "int", str: "str", bool: "bool", list: "list[int]"}
        for name, fn in self._functions(service).items():
            lock = trn_lockd.LOCK_COMMANDS.get(Command(name))
            overrides = lock.rules if lock is not None else {}
            params = inspect.signature(fn).parameters
            for param, annotation in _exposed(fn).items():
                rule = overrides.get(param, rules.get(param))
                assert rule is not None, (name, param)
                nullable = " | None" if params[param].default is None else ""
                assert type_names[rule.kind] + nullable == annotation, (name, param)

    def test_required_and_rules_name_real_parameters(self, service: LockService) -> None:
        for command, lock in trn_lockd.LOCK_COMMANDS.items():
            assert lock.required <= set(_exposed(lock.fn)), command
            assert set(lock.rules) <= set(_exposed(lock.fn)), command
        every = {param for fn in self._functions(service).values() for param in _exposed(fn)}
        assert set(trn_lockd.argument_rules(60, TOTAL_CORES)) == every


class TestBindArguments:
    @staticmethod
    def _fn(count: int, ratio: float = 0.5, label: str | None = None) -> None: ...

    _params = trn_lockd._client_parameters(_fn)

    RULES = {
        "count": trn_lockd.ArgumentRule(int, "an integer in [0, 9]", lambda value: 0 <= value <= 9),
        "label": trn_lockd.ArgumentRule(str, "a string"),
    }

    def test_a_parameter_without_a_rule_is_refused(self) -> None:
        with pytest.raises(trn_lockd.RequestError, match="ratio is not accepted from clients"):
            trn_lockd.bind_arguments(self._params, {"count": 1, "ratio": 0.1}, self.RULES)

    def test_an_omitted_parameter_needs_no_rule(self) -> None:
        assert trn_lockd.bind_arguments(self._params, {"count": 1}, self.RULES) == {"count": 1}

    def test_required_by_the_daemon(self) -> None:
        with pytest.raises(trn_lockd.RequestError, match="missing argument: label"):
            trn_lockd.bind_arguments(self._params, {"count": 1, "label": None}, self.RULES, frozenset({"label"}))

    def test_null_stands_for_an_omitted_argument(self) -> None:
        assert trn_lockd.bind_arguments(self._params, {"count": 3, "label": None}, self.RULES) == {"count": 3}
        with pytest.raises(trn_lockd.RequestError) as not_nullable:
            trn_lockd.bind_arguments(self._params, {"count": None}, self.RULES)
        assert not_nullable.value.message == "count must be an integer in [0, 9]"
        with pytest.raises(trn_lockd.RequestError) as nullable:
            trn_lockd.bind_arguments(self._params, {"count": 3, "label": 5}, self.RULES)
        assert nullable.value.message == "label must be a string or null"


class TestValidation:
    @pytest.mark.parametrize(
        "request_obj",
        [
            [],
            "poll",
            {"command": "nope"},
            {"command": "poll", "args": []},
            {"command": "poll", "args": _poll_args("e0"), "extra": 1},
            {"command": "poll", "args": _poll_args("e0", locks_file="/etc/passwd")},
            {"command": "poll", "args": _poll_args("e0", version=99)},
            {"command": "poll", "args": _poll_args("e0", unknown=1)},
            {"command": "poll", "args": {**_poll_args("e0"), "total_cores": True}},
            {"command": "poll", "args": {**_poll_args("e0"), "total_cores": "8"}},
            {"command": "poll", "args": {**_poll_args("e0"), "total_cores": 0}},
            {"command": "poll", "args": {**_poll_args("e0"), "total_cores": TOTAL_CORES + 1}},
            {"command": "poll", "args": {**_poll_args("e0"), "num_physical": TOTAL_CORES + 1}},
            {"command": "poll", "args": {**_poll_args("e0"), "timeout_seconds": 10**9}},
            {"command": "poll", "args": {**_poll_args("e0"), "ready": 1}},
            {"command": "poll", "args": {**_poll_args("e0"), "lnc_config": 3}},
            {"command": "poll", "args": {**_poll_args("e0"), "entry_id": ""}},
            {"command": "poll", "args": {**_poll_args("e0"), "entry_id": "x" * 1000}},
            {"command": "poll", "args": {k: v for k, v in _poll_args("e0").items() if k != "entry_id"}},
            {"command": "release", "args": {"core_ids": [0]}},
            {"command": "release", "args": {"core_ids": [0], "entry_id": ""}},
            {"command": "release", "args": {"core_ids": [0], "entry_id": "e0", "clean_exit": "no"}},
        ],
    )
    def test_rejects_bad_requests(self, service: LockService, config: DaemonConfig, request_obj: Any) -> None:
        response = service.handle(request_obj, ROOT)
        assert _error_code(response) == ErrorCode.BAD_REQUEST
        assert not os.path.exists(os.path.join(config.state_dir, LOCKS_FILE_NAME))

    @pytest.mark.parametrize("core_ids", [[], [-1], ["0"], [True], [TOTAL_CORES]])
    def test_release_core_ids_are_checked(self, service: LockService, core_ids: list[Any]) -> None:
        reply = service.handle({"command": "release", "args": {"core_ids": core_ids, "entry_id": "e0"}}, USER)
        assert reply == ReplyError(
            ErrorCode.BAD_REQUEST, f"core_ids must be a non-empty list of core ids below {TOTAL_CORES}"
        )

    def test_hold_cap_has_its_own_bound(self, config: DaemonConfig) -> None:
        # A hold cap is how long a held entry keeps cores set aside, not a lock, so max_hold_seconds does not bound it.
        svc = LockService(replace(config, max_hold_seconds=100))
        ok = svc.handle({"command": "poll", "args": _poll_args("e0", timeout_seconds=100, hold_cap_seconds=101)}, USER)
        assert isinstance(ok, LockResult)
        too_long = _poll_args("e1", hold_cap_seconds=trn_lockd.MAX_HOLD_CAP_SECONDS + 1)
        assert _error_code(svc.handle({"command": "poll", "args": too_long}, USER)) == ErrorCode.BAD_REQUEST
        assert (
            _error_code(svc.handle({"command": "poll", "args": _poll_args("e2", timeout_seconds=101)}, USER))
            == ErrorCode.BAD_REQUEST
        )

    def test_caller_id_fits_the_harness_labels(self, service: LockService) -> None:
        # The harness's caller_id is "<32-character entry id>:<test name>", and test names run to hundreds of characters.
        label = "0" * 32 + ":" + "test_attention_block_tkg[" + "x" * 350 + "]"
        assert isinstance(
            service.handle({"command": "poll", "args": _poll_args("e0", caller_id=label)}, USER), LockResult
        )
        too_long = _poll_args("e1", caller_id="x" * (trn_lockd.MAX_CALLER_ID_LENGTH + 1))
        assert _error_code(service.handle({"command": "poll", "args": too_long}, USER)) == ErrorCode.BAD_REQUEST

    def test_whole_logical_cores(self, service: LockService) -> None:
        reply = service.handle({"command": "poll", "args": _poll_args("e0", num_physical=3, lnc_config=2)}, USER)
        assert reply == ReplyError(ErrorCode.BAD_REQUEST, "num_physical must be a multiple of lnc_config")

    def test_only_the_hosts_core_count_is_accepted(self, config: DaemonConfig) -> None:
        # The lock code places every waiter by the count a request carries, so one request with a
        # larger count would have other sessions granted cores the host does not have.
        svc = LockService(replace(config, total_cores=4))

        def poll(entry_id: str, total_cores: int, num_physical: int) -> Reply:
            args = {**_poll_args(entry_id, num_physical), "total_cores": total_cores}
            return svc.handle({"command": "poll", "args": args}, USER)

        holder = next(r for r in (poll("holder", 4, 4) for _ in range(5)) if _result(r).status == LockStatus.ALLOCATED)
        assert _result(holder).cores == [0, 1, 2, 3]
        assert _result(poll("waiter", 4, 2)).status == LockStatus.IN_QUEUE
        assert poll("other", 4096, 2) == ReplyError(
            ErrorCode.BAD_REQUEST, "total_cores must be 4, this host's number of physical cores"
        )
        assert _result(poll("waiter", 4, 2)).status == LockStatus.IN_QUEUE

    def test_drain_has_its_own_bound(self, config: DaemonConfig) -> None:
        # A drain waits for current holders, so it may outlast any one hold.
        svc = LockService(replace(config, max_hold_seconds=100))
        week = svc.handle({"command": "drain", "args": {"timeout_seconds": trn_lockd.MAX_DRAIN_SECONDS}}, ROOT)
        assert _result(week).status == LockStatus.DRAINED
        too_long = svc.handle({"command": "drain", "args": {"timeout_seconds": trn_lockd.MAX_DRAIN_SECONDS + 1}}, ROOT)
        assert _error_code(too_long) == ErrorCode.BAD_REQUEST


class TestAdmin:
    @pytest.mark.parametrize("command, args", [("drain", {"timeout_seconds": 30}), ("undrain", {})])
    def test_non_admin_denied(self, service: LockService, config: DaemonConfig, command: str, args: dict) -> None:
        response = service.handle({"command": command, "args": args}, USER)
        assert response == ReplyError(ErrorCode.DENIED, f"{command} requires an administrator")
        assert not os.path.exists(os.path.join(config.state_dir, LOCKS_FILE_NAME))

    def test_root_is_admin_by_default(self, service: LockService) -> None:
        assert _result(service.handle({"command": "drain", "args": {"timeout_seconds": 30}}, ROOT)).status == (
            LockStatus.DRAINED
        )
        assert _result(service.handle({"command": "is_host_draining"}, USER)).status == LockStatus.DRAINING
        assert _result(service.handle({"command": "undrain"}, ROOT)).status == LockStatus.UNDRAINED

    def test_admin_by_uid(self, config: DaemonConfig) -> None:
        svc = LockService(replace(config, admin_uids=frozenset({USER.uid})))
        assert isinstance(svc.handle({"command": "undrain"}, USER), LockResult)
        assert _error_code(svc.handle({"command": "undrain"}, ROOT)) == ErrorCode.DENIED

    def test_admin_by_group(self, config: DaemonConfig) -> None:
        svc = LockService(replace(config, admin_gids=frozenset({USER.gid})))
        assert isinstance(svc.handle({"command": "undrain"}, USER), LockResult)


@dataclass(frozen=True)
class _TraceStep:
    """One step of a replayed trace: seconds to advance the clock, the request, and who sends it."""

    advance_seconds: int
    request: dict[str, Any]
    peer: PeerCredentials


def _trace_requests(seed: int) -> list[_TraceStep]:
    """A seeded mixed-command trace with clock steps; releases reference earlier grants by entry."""
    rng = random.Random(seed)
    trace = []
    for _ in range(120):
        step = rng.randint(0, 20)
        op = rng.choices(["poll", "dequeue", "release", "probe", "drain", "undrain", "check"], [10, 1, 3, 2, 1, 1, 1])[
            0
        ]
        entry = f"e{rng.randrange(4)}"
        if op == "poll":
            lnc_config = rng.choice([1, 2])
            args = _poll_args(
                entry,
                num_physical=lnc_config * rng.choice([1, 2]),
                ready=rng.random() < 0.8,
                lnc_config=lnc_config,
                caller_id=entry,
                hold=rng.random() < 0.2,
            )
            trace.append(_TraceStep(step, {"command": "poll", "args": args}, USER))
        elif op == "dequeue":
            trace.append(
                _TraceStep(step, {"command": "dequeue", "args": {"total_cores": TOTAL_CORES, "entry_id": entry}}, USER)
            )
        elif op == "release":
            trace.append(_TraceStep(step, {"command": "release", "args": {"entry": entry}}, USER))
        elif op == "probe":
            args = {"total_cores": TOTAL_CORES, "num_physical": rng.choice([1, 2, 4]), "timeout_seconds": TIMEOUT}
            trace.append(_TraceStep(step, {"command": "probe", "args": args}, USER))
        elif op == "drain":
            trace.append(_TraceStep(step, {"command": "drain", "args": {"timeout_seconds": rng.randint(5, 40)}}, ROOT))
        elif op == "undrain":
            trace.append(_TraceStep(step, {"command": "undrain"}, ROOT))
        else:
            trace.append(_TraceStep(step, {"command": "is_host_draining"}, USER))
    return trace


def _direct(locks_file: str, req: dict[str, Any]) -> LockResult:
    args = dict(req.get("args", {}))
    command = req["command"]
    if command == "poll":
        return lock_scripts.poll(
            locks_file,
            args["total_cores"],
            args["num_physical"],
            args["timeout_seconds"],
            LOCK_VERSION,
            args["entry_id"],
            args["ready"],
            args["lnc_config"],
            caller_id=args["caller_id"],
            hold=args["hold"],
        )
    if command == "dequeue":
        return lock_scripts.dequeue(locks_file, args["total_cores"], LOCK_VERSION, args["entry_id"])
    if command == "release":
        return lock_scripts.release(locks_file, args["core_ids"], LOCK_VERSION, expected_expiry=args["expected_expiry"])
    if command == "probe":
        return lock_scripts.probe(
            locks_file, args["total_cores"], args["num_physical"], args["timeout_seconds"], LOCK_VERSION
        )
    if command == "drain":
        return lock_scripts.drain(locks_file, args["timeout_seconds"], LOCK_VERSION)
    if command == "undrain":
        return lock_scripts.undrain(locks_file, LOCK_VERSION)
    return lock_scripts.is_host_draining(locks_file, LOCK_VERSION)


def _replay(seed: int, monkeypatch: pytest.MonkeyPatch, execute: Any) -> list[str]:
    random.seed(seed)  # placement shuffles equal candidates with the global RNG
    now = [1_700_000_000]
    monkeypatch.setattr(time, "time", lambda: float(now[0]))
    held: dict[str, LockResult] = {}
    out = []
    for trace_step in _trace_requests(seed):
        now[0] += trace_step.advance_seconds
        req, peer = trace_step.request, trace_step.peer
        if req["command"] == "release":
            grant = held.pop(req["args"]["entry"], None)
            if grant is None:
                continue
            release_req: dict[str, Any] = {
                "command": "release",
                "args": {"core_ids": grant.cores, "entry_id": req["args"]["entry"], "expected_expiry": grant.expiry},
            }
            req = release_req
        result = execute(req, peer)
        if req["command"] == "poll" and result.status == LockStatus.ALLOCATED:
            held[req["args"]["entry_id"]] = result
        if req["command"] == "release":
            # The daemon explains skipped cores in the message; the direct call skips them silently.
            result = replace(result, message=None)
        out.append(result.to_json())
    return out


@pytest.mark.parametrize("seed", range(6))
def test_daemon_matches_direct_calls(
    config: DaemonConfig, short_dir: Path, monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    direct_file = str(short_dir / "direct.json")
    service = LockService(config)

    def via_daemon(req: dict[str, Any], peer: PeerCredentials) -> LockResult:
        return _result(service.handle(req, peer))

    def via_direct_calls(req: dict[str, Any], _peer: PeerCredentials) -> LockResult:
        full = dict(req)
        if req["command"] == "poll":
            full["args"] = {"lnc_config": 2, "caller_id": None, "hold": False, **req["args"]}
        return _direct(direct_file, full)

    daemon_results = _replay(seed, monkeypatch, via_daemon)
    direct_results = _replay(seed, monkeypatch, via_direct_calls)
    assert daemon_results == direct_results
    daemon_state = load_state(os.path.join(config.state_dir, LOCKS_FILE_NAME), LOCK_VERSION)
    assert daemon_state.to_dict() == load_state(direct_file, LOCK_VERSION).to_dict()
    assert any('"ALLOCATED"' in r for r in daemon_results), "trace should exercise commits"


class _TrickleConnection:
    """A connection on which a client's bytes arrive one at a time, ``interval`` seconds apart on ``clock``.

    ``recv`` waits on the clock for the next byte: it returns the byte if it arrives within the timeout last set, and
    otherwise moves the clock to the end of that timeout and raises ``TimeoutError``, as a socket does. Once every byte
    has arrived, ``recv`` returns ``b""``, as when the client has closed, and a further ``recv`` fails the test rather
    than let a handler that keeps reading hang it. Records the timeouts set and the bytes sent.
    """

    def __init__(self, data: bytes, clock: FakeClock, interval: float) -> None:
        self._data = data
        self._clock = clock
        self._interval = interval
        self._timeout: float | None = None
        self._closed_reads = 0
        self.timeouts: list[float | None] = []
        self.sent: list[bytes] = []

    def settimeout(self, seconds: float | None) -> None:
        self._timeout = seconds
        self.timeouts.append(seconds)

    def recv(self, size: int) -> bytes:
        if not self._data:
            self._closed_reads += 1
            assert self._closed_reads == 1, "the handler read again after the client had closed"
            return b""
        if self._timeout is not None and self._interval > self._timeout:
            self._clock.advance(self._timeout)
            raise TimeoutError("timed out")
        self._clock.advance(self._interval)
        byte, self._data = self._data[:1], self._data[1:]
        return byte

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)


@dataclass(frozen=True)
class _ServerStandIn:
    """What a request handler reads from its server."""

    connection_timeout: float
    service: LockService


@pytest.fixture
def daemon_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """A FakeClock that trn-lockd reads the time from, with every connection reporting this process as its peer."""
    clock = FakeClock()
    monkeypatch.setattr(trn_lockd, "time", clock)
    peer = PeerCredentials(pid=os.getpid(), uid=os.getuid(), gid=os.getgid())
    monkeypatch.setattr(trn_lockd, "peer_credentials", lambda conn: peer)
    return clock


def _serve(conn: _TrickleConnection, service: LockService, connection_timeout: float) -> None:
    """Serve ``conn`` as the server's request handler does, until the connection ends."""
    handler: Any = object.__new__(trn_lockd._Handler)
    handler.request = conn
    handler.server = _ServerStandIn(connection_timeout, service)
    handler._pending = bytearray()
    handler.handle()


class TestRequestLineDeadline:
    """One deadline covers each request line, however its bytes arrive; on a fake clock, with no sockets."""

    PING_LINE = json.dumps({"command": "ping"}).encode() + b"\n"

    @pytest.mark.parametrize(
        ("interval", "timeouts"),
        [
            pytest.param(0.15, [0.5, 0.35, 0.2, 0.05], id="a_read_times_out_at_the_deadline"),
            pytest.param(0.125, [0.5, 0.375, 0.25, 0.125], id="the_deadline_passes_between_reads"),
        ],
    )
    def test_a_line_sent_too_slowly_is_cut_off(
        self, config: DaemonConfig, daemon_clock: FakeClock, interval: float, timeouts: list[float]
    ) -> None:
        conn = _TrickleConnection(self.PING_LINE, daemon_clock, interval)

        _serve(conn, LockService(config), connection_timeout=0.5)

        assert conn.sent == [], "no reply once the deadline has passed"
        # Each read waits only for what is left of the line's deadline, and none starts once it has passed, so sending
        # a byte at a time cannot extend it.
        assert conn.timeouts == pytest.approx(timeouts)

    def test_a_line_sent_in_time_is_served(self, config: DaemonConfig, daemon_clock: FakeClock) -> None:
        conn = _TrickleConnection(self.PING_LINE, daemon_clock, interval=0.01)

        _serve(conn, LockService(config), connection_timeout=0.5)

        (reply,) = conn.sent
        assert json.loads(reply)["result"]["protocol_version"] == PROTOCOL_VERSION


class TestSocketServer:
    def test_round_trip_and_peer_credentials(self, config: DaemonConfig, short_dir: Path) -> None:
        seen: list[PeerCredentials] = []

        class Recording(LockService):
            def handle(self, raw: Any, peer: PeerCredentials) -> Reply:
                seen.append(peer)
                return super().handle(raw, peer)

        srv = LockDaemonServer(str(short_dir / "rec.sock"), Recording(config))
        _start(srv)
        try:
            response = _ask(str(short_dir / "rec.sock"), Command.PING)
        finally:
            srv.shutdown()
            srv.close()
        assert "result" in response
        assert seen == [PeerCredentials(pid=os.getpid(), uid=os.getuid(), gid=os.getgid())]

    def test_socket_mode(self, server: LockDaemonServer) -> None:
        assert stat.S_IMODE(os.stat(server.socket_path).st_mode) == 0o660

    def test_multiple_requests_per_connection_and_bad_json(self, server: LockDaemonServer) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(5)
            sock.connect(server.socket_path)
            reader = sock.makefile("rb")
            sock.sendall(b"not json\n")
            assert _error_code(json.loads(reader.readline())) == ErrorCode.BAD_REQUEST
            sock.sendall(json.dumps({"command": "ping"}).encode() + b"\n")
            assert "result" in json.loads(reader.readline())

    def test_oversized_request_closes_connection(self, server: LockDaemonServer) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(5)
            sock.connect(server.socket_path)
            reader = sock.makefile("rb")
            sock.sendall(b"x" * (trn_lockd.MAX_REQUEST_BYTES + 10) + b"\n")
            assert _error_code(json.loads(reader.readline())) == ErrorCode.BAD_REQUEST
            assert reader.readline() == b""

    def test_deeply_nested_json_is_a_bad_request(self, server: LockDaemonServer) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(5)
            sock.connect(server.socket_path)
            reader = sock.makefile("rb")
            sock.sendall(b"[" * 60_000 + b"\n")  # within the size limit, deeper than the decoder follows
            assert _error_code(json.loads(reader.readline())) == ErrorCode.BAD_REQUEST
            sock.sendall(json.dumps({"command": "ping"}).encode() + b"\n")
            assert "result" in json.loads(reader.readline())

    def test_an_unfinished_line_is_not_served(self, server: LockDaemonServer, config: DaemonConfig) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(5)
            sock.connect(server.socket_path)
            sock.sendall(json.dumps({"command": "poll", "args": _poll_args("e0")}).encode())
            sock.shutdown(socket.SHUT_WR)
            assert sock.recv(1024) == b""
        assert not os.path.exists(os.path.join(config.state_dir, LOCKS_FILE_NAME))

    def test_a_burst_of_connections_waits_to_be_accepted(self, config: DaemonConfig, short_dir: Path) -> None:
        # Nothing accepts here, so every connection stays queued; a full queue fails at once with EAGAIN.
        path = str(short_dir / "burst.sock")
        srv = LockDaemonServer(path, LockService(config))
        clients = [socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) for _ in range(2 * trn_lockd.MAX_CONNECTIONS)]
        connected = 0
        try:
            for sock in clients:
                sock.settimeout(1)
                sock.connect(path)
                connected += 1
            assert connected == len(clients)
        finally:
            for sock in clients:
                sock.close()
            srv.close()

    def test_connections_beyond_the_cap_are_refused(self, config: DaemonConfig, short_dir: Path) -> None:
        path = str(short_dir / "cap.sock")
        srv = LockDaemonServer(path, LockService(config), max_connections=2)
        _start(srv)
        held = [socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) for _ in range(2)]
        try:
            for sock in held:
                sock.connect(path)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as extra:
                extra.settimeout(5)
                extra.connect(path)
                refused = json.loads(extra.makefile("rb").readline())
            assert refused == {"error": {"code": "internal", "message": "too many connections"}}
            held[0].close()
            response: dict[str, Any] = {}
            for _ in range(50):  # the slot frees once that connection's thread ends
                response = _ask(path, Command.PING)
                if "result" in response:
                    break
                time.sleep(0.05)
            assert "result" in response
        finally:
            for sock in held:
                sock.close()
            srv.shutdown()
            srv.close()

    def test_concurrent_clients_get_disjoint_cores(self, server: LockDaemonServer) -> None:
        grants: dict[str, LockResult] = {}
        errors: list[BaseException] = []

        def client(entry: str) -> None:
            try:
                for _ in range(50):
                    result = _result(_ask(server.socket_path, Command.POLL, _poll_args(entry, num_physical=1)))
                    if result.status == LockStatus.ALLOCATED:
                        grants[entry] = result
                        return
                raise AssertionError(f"{entry} never allocated")
            except BaseException as exc:  # surfaced to the main thread below
                errors.append(exc)

        threads = [threading.Thread(target=client, args=(f"c{i}",)) for i in range(TOTAL_CORES)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert errors == []
        cores = [c for g in grants.values() for c in (g.cores or [])]
        assert sorted(cores) == list(range(TOTAL_CORES))

    def test_state_survives_restart(self, config: DaemonConfig, short_dir: Path) -> None:
        path = str(short_dir / "restart.sock")
        first = LockDaemonServer(path, LockService(config))
        _start(first)
        _ask(path, Command.POLL, _poll_args("e0"))
        grant = _result(_ask(path, Command.POLL, _poll_args("e0")))
        assert grant.cores is not None
        first.shutdown()
        first.close()
        assert not os.path.exists(path)

        second = LockDaemonServer(path, LockService(config))
        _start(second)
        try:
            probe = {"total_cores": TOTAL_CORES, "num_physical": TOTAL_CORES, "timeout_seconds": TIMEOUT}
            eta = _result(_ask(path, Command.PROBE, probe)).worst_case_eta
            assert eta is not None and eta > 0, "cores locked before the restart are still held"
            args = {"core_ids": grant.cores, "entry_id": "e0", "expected_expiry": grant.expiry}
            assert _result(_ask(path, Command.RELEASE, args)).status == LockStatus.RELEASED
            reply = _ask(path, Command.CHECK_CORES, {"core_ids": grant.cores})
            assert reply["result"]["unlocked"] == sorted(grant.cores), "ownership survived the restart"
        finally:
            second.shutdown()
            second.close()


class TestStartupSafety:
    def test_prepare_creates_private_dir(self, short_dir: Path) -> None:
        path = short_dir / "new"
        prepare_state_dir(str(path))
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o700

    @pytest.mark.parametrize("mode", [0o770, 0o707, 0o755])
    def test_prepare_rejects_shared_dir(self, short_dir: Path, mode: int) -> None:
        path = short_dir / "shared"
        path.mkdir()
        os.chmod(path, mode)
        with pytest.raises(StateDirError):
            prepare_state_dir(str(path))

    def test_second_instance_refused(self, config: DaemonConfig) -> None:
        held = acquire_instance_lock(config.state_dir)
        try:
            with pytest.raises(InstanceLockError):
                acquire_instance_lock(config.state_dir)
        finally:
            held.close()

    def test_stale_socket_replaced(self, config: DaemonConfig, short_dir: Path) -> None:
        path = str(short_dir / "stale.sock")
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(path)
        stale.close()  # leaves the socket file with nobody listening
        srv = LockDaemonServer(path, LockService(config))
        _start(srv)
        try:
            assert "result" in _ask(path, Command.PING)
        finally:
            srv.shutdown()
            srv.close()

    def test_live_socket_not_stolen(self, server: LockDaemonServer, config: DaemonConfig) -> None:
        with pytest.raises(SocketInUseError):
            LockDaemonServer(server.socket_path, LockService(config))

    def test_non_socket_path_not_removed(self, config: DaemonConfig, short_dir: Path) -> None:
        path = short_dir / "regular"
        path.write_text("keep me")
        with pytest.raises(SocketInUseError):
            LockDaemonServer(str(path), LockService(config))
        assert path.read_text() == "keep me"


class TestParseArgs:
    def test_max_hold_default_is_the_harness_budget(self) -> None:
        # A hold the harness lets a test declare must not be refused by the daemon.
        assert trn_lockd.DEFAULT_MAX_HOLD_SECONDS == hold_budget.MAX_HOLD_BUDGET_SECONDS

    @pytest.mark.parametrize("argv", [[], ["--total-cores=0"], ["--total-cores=4097"], ["--total-cores=x"]])
    def test_the_host_core_count_is_required(self, argv: list[str]) -> None:
        with pytest.raises(SystemExit):
            parse_args(argv)

    def test_core_count_is_checked_in_the_config(self) -> None:
        with pytest.raises(ValueError, match="total_cores must be an integer"):
            DaemonConfig(state_dir="/x", total_cores=True)

    def test_max_hold_must_allow_a_hold(self) -> None:
        with pytest.raises(ValueError, match="max_hold_seconds must be a positive integer"):
            DaemonConfig(state_dir="/x", total_cores=8, max_hold_seconds=0)
        with pytest.raises(SystemExit):
            parse_args(["--total-cores=8", "--max-hold-seconds=0"])

    def test_defaults(self) -> None:
        parsed = parse_args(["--total-cores=8"])
        cfg, opts = parsed.config, parsed.server
        assert cfg.total_cores == 8
        assert cfg.state_dir == trn_lockd.DEFAULT_STATE_DIR
        assert cfg.admin_uids == frozenset({0})
        assert cfg.admin_gids == frozenset()
        assert opts.socket_path == trn_lockd.DEFAULT_SOCKET_PATH
        assert opts.socket_mode == 0o660
        assert opts.socket_gid is None

    def test_overrides(self) -> None:
        group = os.getgid()
        parsed = parse_args(
            [
                "--total-cores=16",
                "--state-dir=/x",
                "--socket=/y.sock",
                "--lock-version=7",
                "--admin-uid=10",
                "--admin-uid=11",
                f"--admin-gid={group}",
                f"--socket-gid={group}",
                "--socket-mode=600",
                "--max-hold-seconds=120",
            ]
        )
        cfg, opts = parsed.config, parsed.server
        assert cfg == DaemonConfig(
            state_dir="/x",
            total_cores=16,
            lock_version=7,
            admin_uids=frozenset({10, 11}),
            admin_gids=frozenset({group}),
            max_hold_seconds=120,
        )
        assert (opts.socket_path, opts.socket_mode, opts.socket_gid) == ("/y.sock", 0o600, group)


class TestCheckCores:
    def _grant(self, service: LockService, num_physical: int = 2, timeout_seconds: int = TIMEOUT) -> list[int]:
        args = _poll_args("cc", num_physical=num_physical, timeout_seconds=timeout_seconds)
        service.handle({"command": "poll", "args": args}, USER)
        grant = _result(service.handle({"command": "poll", "args": args}, USER))
        assert grant.cores is not None
        return grant.cores

    def test_reports_unlocked_and_expiring(self, service: LockService) -> None:
        held = self._grant(service)
        free = [c for c in range(TOTAL_CORES) if c not in held][:2]
        reply = service.handle({"command": "check_cores", "args": {"core_ids": held + free}}, USER)
        assert reply == CheckCoresResult(unlocked=sorted(free), expiring=[])
        reply = service.handle(
            {"command": "check_cores", "args": {"core_ids": held, "min_remaining_seconds": TIMEOUT * 10}}, USER
        )
        assert reply == CheckCoresResult(unlocked=[], expiring=sorted(held))

    def test_read_only_and_open_to_non_admins(self, service: LockService, config: DaemonConfig) -> None:
        reply = service.handle({"command": "check_cores", "args": {"core_ids": [0]}}, USER)
        assert isinstance(reply, CheckCoresResult)
        assert not os.path.exists(os.path.join(config.state_dir, LOCKS_FILE_NAME))
        held = self._grant(service)
        before = Path(config.locks_file).read_bytes()
        reply = service.handle({"command": "check_cores", "args": {"core_ids": held}}, USER)
        assert reply == CheckCoresResult(unlocked=[], expiring=[])
        assert Path(config.locks_file).read_bytes() == before

    def test_boundaries(self, service: LockService, config: DaemonConfig, monkeypatch: pytest.MonkeyPatch) -> None:
        now = 1_000_000
        state = lock_scripts.LockState.empty(LOCK_VERSION)
        state.physical_neuron_cores_lock_timeout.update({"0": now, "1": now + 5, "2": now + 4})
        lock_scripts.save_state(config.locks_file, state)
        monkeypatch.setattr(trn_lockd.time, "time", lambda: now)
        reply = service.handle(
            {"command": "check_cores", "args": {"core_ids": [0, 1, 2], "min_remaining_seconds": 5}}, USER
        )
        # Expiring now is unlocked; exactly the minimum left is enough.
        assert reply == CheckCoresResult(unlocked=[0], expiring=[2])

    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"core_ids": []},
            {"core_ids": [TOTAL_CORES]},
            {"core_ids": [0], "min_remaining_seconds": -1},
            {"core_ids": [0], "min_remaining_seconds": 10**9},
            {"core_ids": [0], "extra": 1},
        ],
    )
    def test_rejects_bad_arguments(self, service: LockService, args: dict) -> None:
        assert _error_code(service.handle({"command": "check_cores", "args": args}, USER)) == ErrorCode.BAD_REQUEST


class TestStateChanges:
    """Each change is made on a copy of the lock state, which then replaces it whole."""

    def test_a_write_cut_short_leaves_the_state_as_it_was(
        self, service: LockService, config: DaemonConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        held = _grant(service, "e0")
        before = Path(config.locks_file).read_bytes()
        original = trn_lockd.LOCK_COMMANDS[Command.POLL]

        @functools.wraps(original.fn)
        def torn(locks_file: str, **_kwargs: Any) -> LockResult:
            with open(locks_file, "w") as f:
                f.write('{"version"')
            raise RuntimeError("stopped in the middle of the write")

        monkeypatch.setitem(trn_lockd.LOCK_COMMANDS, Command.POLL, replace(original, fn=torn))
        assert _error_code(service.handle({"command": "poll", "args": _poll_args("e1")}, USER)) == ErrorCode.INTERNAL
        assert Path(config.locks_file).read_bytes() == before
        assert service.check_cores(held.cores) == CheckCoresResult(unlocked=[], expiring=[])

    def test_the_lock_code_writes_the_copy(
        self, service: LockService, config: DaemonConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        written: list[str] = []
        original = trn_lockd.LOCK_COMMANDS[Command.POLL]

        @functools.wraps(original.fn)
        def spy(locks_file: str, **kwargs: Any) -> LockResult:
            written.append(locks_file)
            return original.fn(locks_file=locks_file, **kwargs)

        monkeypatch.setitem(trn_lockd.LOCK_COMMANDS, Command.POLL, replace(original, fn=spy))
        service.handle({"command": "poll", "args": _poll_args("e0")}, USER)
        assert written == [config.scratch_locks_file]
        assert not os.path.exists(config.scratch_locks_file), "renamed over the state file"
        assert [entry.entry_id for entry in load_state(config.locks_file, LOCK_VERSION).queue] == ["e0"]


class TestReadOnlyCommands:
    """probe and is_host_draining never write the lock state, so they read the state file itself."""

    PROBE = {"command": "probe", "args": {"total_cores": TOTAL_CORES, "num_physical": 2, "timeout_seconds": TIMEOUT}}

    def test_they_leave_the_state_file_alone(self, service: LockService, config: DaemonConfig) -> None:
        _grant(service, "e0")
        before = os.stat(config.locks_file)
        assert _result(service.handle(self.PROBE, USER)).status == LockStatus.IN_QUEUE
        assert _result(service.handle({"command": "is_host_draining"}, USER)).status == LockStatus.UNDRAINED
        after = os.stat(config.locks_file)
        assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns), "not replaced by a copy"
        assert not os.path.exists(config.scratch_locks_file)

    def test_the_lock_code_never_writes_from_them(self, service: LockService, monkeypatch: pytest.MonkeyPatch) -> None:
        read_only = {command for command, lock in trn_lockd.LOCK_COMMANDS.items() if lock.read_only}
        assert read_only == {Command.PROBE, Command.IS_HOST_DRAINING}
        _grant(service, "e0")

        def refuse(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("a read-only command wrote")

        monkeypatch.setattr(lock_scripts, "save_state", refuse)
        monkeypatch.setattr(lock_scripts, "append_event", refuse)
        assert _result(service.handle(self.PROBE, USER)).status == LockStatus.IN_QUEUE
        assert _result(service.handle({"command": "is_host_draining"}, USER)).status == LockStatus.UNDRAINED


class TestReboot:
    """Core locks and the queue do not outlive the boot they were taken in; a drain does."""

    @staticmethod
    def _hold_and_queue(service: LockService) -> _Granted:
        held = _grant(service, "held", num_physical=TOTAL_CORES)
        waiting = service.handle({"command": "poll", "args": _poll_args("waiting")}, USER)
        assert _result(waiting).status == LockStatus.IN_QUEUE
        return held

    @staticmethod
    def _recorded(config: DaemonConfig) -> str:
        return Path(config.state_dir, trn_lockd.BOOT_ID_FILE_NAME).read_text()

    def test_the_first_start_records_the_boot(self, config: DaemonConfig) -> None:
        assert trn_lockd.forget_locks_from_earlier_boots(config, "boot-a") is False
        assert self._recorded(config) == "boot-a\n"

    def test_a_restart_in_the_same_boot_keeps_everything(self, config: DaemonConfig, service: LockService) -> None:
        trn_lockd.forget_locks_from_earlier_boots(config, "boot-a")
        held = self._hold_and_queue(service)
        assert trn_lockd.forget_locks_from_earlier_boots(config, "boot-a") is False
        assert LockService(config).check_cores(held.cores).unlocked == []
        assert [entry.entry_id for entry in load_state(config.locks_file, LOCK_VERSION).queue] == ["waiting"]

    def test_a_new_boot_drops_locks_and_queue_and_keeps_a_drain(
        self, config: DaemonConfig, service: LockService
    ) -> None:
        trn_lockd.forget_locks_from_earlier_boots(config, "boot-a")
        held = self._hold_and_queue(service)
        drained = service.handle({"command": "drain", "args": {"timeout_seconds": 600}}, ROOT)
        assert _result(drained).status == LockStatus.DRAINED
        assert trn_lockd.forget_locks_from_earlier_boots(config, "boot-b") is True
        restarted = LockService(config)
        assert restarted.check_cores(held.cores).unlocked == sorted(held.cores)
        state = load_state(config.locks_file, LOCK_VERSION)
        assert (state.queue, state.physical_neuron_cores_lock_owner) == ([], {})
        assert _result(restarted.handle({"command": "is_host_draining"}, USER)).status == LockStatus.DRAINING
        assert self._recorded(config) == "boot-b\n"

    def test_a_state_without_a_recorded_boot_is_kept(self, config: DaemonConfig, service: LockService) -> None:
        held = self._hold_and_queue(service)
        assert trn_lockd.forget_locks_from_earlier_boots(config, "boot-b") is False
        assert LockService(config).check_cores(held.cores).unlocked == []

    def test_the_boot_id_is_the_kernels(self) -> None:
        assert re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", trn_lockd.read_boot_id())


class TestStopping:
    """close() finishes the requests in flight, and idle connections do not hold it up."""

    def test_a_request_in_flight_is_answered(
        self, config: DaemonConfig, short_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        entered, proceed = threading.Event(), threading.Event()
        original = trn_lockd.LOCK_COMMANDS[Command.PROBE]

        @functools.wraps(original.fn)
        def slow(**kwargs: Any) -> LockResult:
            entered.set()
            proceed.wait(10)
            return original.fn(**kwargs)

        monkeypatch.setitem(trn_lockd.LOCK_COMMANDS, Command.PROBE, replace(original, fn=slow))
        path = str(short_dir / "stop.sock")
        srv = LockDaemonServer(path, LockService(config))
        _start(srv)
        replies: list[dict[str, Any]] = []
        probe = {"total_cores": TOTAL_CORES, "num_physical": 1, "timeout_seconds": TIMEOUT}
        client = threading.Thread(target=lambda: replies.append(_ask(path, Command.PROBE, probe)))
        client.start()
        assert entered.wait(5)
        srv.shutdown()
        closer = threading.Thread(target=srv.close)
        closer.start()
        closer.join(0.5)
        assert closer.is_alive(), "close() waits for the request in flight"
        proceed.set()
        closer.join(5)
        client.join(5)
        assert not closer.is_alive()
        assert _result(replies[0]).status == LockStatus.IN_QUEUE

    def test_an_idle_connection_does_not_hold_up_close(self, config: DaemonConfig, short_dir: Path) -> None:
        path = str(short_dir / "idle.sock")
        srv = LockDaemonServer(path, LockService(config))
        _start(srv)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as idle:
            idle.connect(path)
            assert "result" in _ask(path, Command.PING), "the idle connection was accepted before this one"
            srv.shutdown()
            started = time.monotonic()
            srv.close()
            assert time.monotonic() - started < 2


# The daemon as a host runs it. With TRN_LOCKD_TEST_SLOW_WRITE set to a path, each write of the lock
# state stops after its first bytes, creates that file and waits a second before finishing, so a
# signal can arrive in the middle of the write.
_DAEMON_PROCESS = """
import json, os, sys, time
from test.utils.scripts import remote_lock_scripts, trn_lockd
marker = os.environ.get("TRN_LOCKD_TEST_SLOW_WRITE")
if marker:
    def save_state(locks_file, state):
        data = json.dumps(state.to_dict())
        with open(locks_file, "w") as f:
            f.write(data[:10])
            f.flush()
            open(marker, "w").close()
            time.sleep(1)
            f.write(data[10:])
    remote_lock_scripts.save_state = save_state
sys.exit(trn_lockd.main(sys.argv[1:]))
"""
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class _DaemonProcess:
    process: subprocess.Popen[bytes]
    socket_path: str
    locks_file: str
    log: Path


def _wait_for(condition: Any, what: str, seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def _spawn(short_dir: Path, name: str, slow_write: Path | None = None) -> _DaemonProcess:
    state_dir, socket_path, log = short_dir / f"{name}-state", short_dir / f"{name}.sock", short_dir / f"{name}.log"
    env = dict(os.environ)
    if slow_write is not None:
        env["TRN_LOCKD_TEST_SLOW_WRITE"] = str(slow_write)
    with open(log, "wb") as out:
        process = subprocess.Popen(
            [sys.executable, "-c", _DAEMON_PROCESS, f"--total-cores={TOTAL_CORES}"]
            + [f"--state-dir={state_dir}", f"--socket={socket_path}"],
            cwd=_REPO_ROOT,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    daemon = _DaemonProcess(process, str(socket_path), str(state_dir / LOCKS_FILE_NAME), log)
    _wait_for(lambda: socket_path.exists() or process.poll() is not None, "the daemon's socket")
    assert process.poll() is None, log.read_text()
    return daemon


def _stop(daemon: _DaemonProcess) -> None:
    if daemon.process.poll() is None:
        daemon.process.kill()
        daemon.process.wait()


class TestDaemonProcess:
    """The daemon run as a process, stopped by signals."""

    def test_sigterm_finishes_the_request_in_flight(self, short_dir: Path) -> None:
        writing = short_dir / "writing"
        daemon = _spawn(short_dir, "term", slow_write=writing)
        replies: list[dict[str, Any]] = []
        try:
            client = threading.Thread(
                target=lambda: replies.append(_ask(daemon.socket_path, Command.POLL, _poll_args("e0")))
            )
            client.start()
            _wait_for(writing.exists, "the write to start")
            daemon.process.send_signal(signal.SIGTERM)
            assert daemon.process.wait(10) == 0, daemon.log.read_text()
            client.join(5)
        finally:
            _stop(daemon)
        assert _result(replies[0]).status == LockStatus.IN_QUEUE
        assert [entry.entry_id for entry in load_state(daemon.locks_file, LOCK_VERSION).queue] == ["e0"]

    def test_a_kill_in_the_middle_of_a_write_leaves_the_previous_state(self, short_dir: Path) -> None:
        writing = short_dir / "writing"
        daemon = _spawn(short_dir, "kill", slow_write=writing)
        try:
            assert _result(_ask(daemon.socket_path, Command.POLL, _poll_args("e0"))).status == LockStatus.IN_QUEUE
            before = Path(daemon.locks_file).read_bytes()
            writing.unlink()
            unanswered: list[OSError] = []

            def second_poll() -> None:
                try:
                    _ask(daemon.socket_path, Command.POLL, _poll_args("e1"))
                except OSError as e:
                    unanswered.append(e)

            client = threading.Thread(target=second_poll)
            client.start()
            _wait_for(writing.exists, "the second write to start")
            daemon.process.kill()
            daemon.process.wait(10)
            client.join(5)
        finally:
            _stop(daemon)
        assert unanswered, "the killed daemon never answered the second poll"
        assert Path(daemon.locks_file).read_bytes() == before
        assert [entry.entry_id for entry in load_state(daemon.locks_file, LOCK_VERSION).queue] == ["e0"]

    def test_sigterm_taken_by_another_thread_stops_the_daemon(self, short_dir: Path) -> None:
        # kill() with a thread's id hands the signal to that thread unless it blocks it. A Python
        # handler would then only note the signal there, while the main thread slept on.
        daemon = _spawn(short_dir, "thread")
        try:
            assert "result" in _ask(daemon.socket_path, Command.PING)
            pid = daemon.process.pid
            others = [int(task) for task in os.listdir(f"/proc/{pid}/task") if int(task) != pid]
            assert others, "the serving thread is running"
            os.kill(others[0], signal.SIGTERM)
            try:
                code = daemon.process.wait(5)
            except subprocess.TimeoutExpired:
                code = None
            assert code == 0, "still running 5 s after SIGTERM"
        finally:
            _stop(daemon)


class TestAdminGroups:
    """Admin by group: the peer's primary group, or a group the user database gives its user."""

    ADMIN_GID = 4242

    def _service(self, config: DaemonConfig, lookup: Any = None) -> LockService:
        admins = replace(config, admin_uids=frozenset(), admin_gids=frozenset({self.ADMIN_GID}))
        return LockService(admins, group_lookup=lookup)

    def test_a_supplementary_group_grants(self, config: DaemonConfig) -> None:
        assert self._service(config, lambda uid, gid: [gid, self.ADMIN_GID]).is_admin(USER)

    def test_other_groups_do_not(self, config: DaemonConfig) -> None:
        svc = self._service(config, lambda uid, gid: [gid, 1, 2])
        assert not svc.is_admin(USER)
        assert _error_code(svc.handle({"command": "drain", "args": {"timeout_seconds": 30}}, USER)) == ErrorCode.DENIED

    def test_a_failed_lookup_leaves_the_primary_group(self, config: DaemonConfig) -> None:
        def broken(uid: int, gid: int) -> list[int]:
            raise KeyError(uid)

        svc = self._service(config, broken)
        assert not svc.is_admin(USER)
        assert svc.is_admin(replace(USER, gid=self.ADMIN_GID))

    def test_an_unknown_uid(self, config: DaemonConfig) -> None:
        # The default lookup: a uid with no user entry is judged on its primary group.
        assert not self._service(config).is_admin(PeerCredentials(pid=1, uid=2**31 + 7, gid=1))

    def test_a_slow_lookup_is_cut_short(self, config: DaemonConfig, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(trn_lockd, "GROUP_LOOKUP_TIMEOUT_SECONDS", 0.2)
        done = threading.Event()

        def slow(uid: int, gid: int) -> list[int]:
            done.wait(5)
            return [self.ADMIN_GID]

        svc = self._service(config, slow)
        started = time.monotonic()
        try:
            assert not svc.is_admin(USER)
            assert time.monotonic() - started < 2
        finally:
            done.set()


class TestFailurePaths:
    def test_a_file_as_the_state_dir(self, short_dir: Path) -> None:
        path = short_dir / "file"
        path.write_text("")
        with pytest.raises(StateDirError, match="is not a directory"):
            prepare_state_dir(str(path))

    def test_a_busy_socket_is_in_use(self, short_dir: Path) -> None:
        # A daemon whose backlog is full does not answer; it must not be taken for a stale socket.
        path = str(short_dir / "busy.sock")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(path)
        listener.listen(0)
        queued: list[socket.socket] = []
        try:
            while len(queued) < 64:
                client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                client.setblocking(False)
                try:
                    client.connect(path)
                except BlockingIOError:
                    client.close()
                    break
                queued.append(client)
            started = time.monotonic()
            with pytest.raises(SocketInUseError, match="did not accept a connection"):
                trn_lockd._clear_stale_socket(path)
            assert time.monotonic() - started < trn_lockd.STALE_SOCKET_PROBE_SECONDS + 1
        finally:
            for client in queued:
                client.close()
            listener.close()

    def test_a_socket_that_cannot_be_probed(self, short_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = str(short_dir / "stale.sock")
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(path)
        stale.close()

        class NoAccess:
            def __init__(self, *_args: Any) -> None: ...

            def settimeout(self, _seconds: float) -> None: ...

            def connect(self, _path: str) -> None:
                raise PermissionError(errno.EACCES, "Permission denied")

            def close(self) -> None: ...

        monkeypatch.setattr(trn_lockd.socket, "socket", NoAccess)
        with pytest.raises(SocketInUseError, match="cannot probe existing socket"):
            trn_lockd._clear_stale_socket(path)
        assert os.path.exists(path), "kept"

    def test_a_failed_chmod_removes_the_socket(
        self, config: DaemonConfig, short_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = str(short_dir / "mode.sock")

        def refuse(*_args: Any, **_kwargs: Any) -> None:
            raise PermissionError(errno.EPERM, "Operation not permitted")

        monkeypatch.setattr(trn_lockd.os, "chmod", refuse)
        with pytest.raises(PermissionError):
            LockDaemonServer(path, LockService(config))
        assert not os.path.exists(path)

    def test_unreadable_peer_credentials_close_the_connection(
        self, server: LockDaemonServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unreadable(_conn: socket.socket) -> PeerCredentials:
            raise OSError(errno.EBADF, "Bad file descriptor")

        monkeypatch.setattr(trn_lockd, "peer_credentials", unreadable)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(5)
            sock.connect(server.socket_path)
            sock.sendall(json.dumps({"command": "ping"}).encode() + b"\n")
            try:
                answer = sock.recv(1024)
            except ConnectionResetError:
                # Closed with the request still unread, which the kernel reports as a reset.
                answer = b""
            assert answer == b""

    def test_a_service_that_served_requests_can_be_collected(self, config: DaemonConfig) -> None:
        # Nothing module-wide may keep a reference to it, such as a cache keyed on its bound methods.
        svc = LockService(config)
        assert isinstance(svc.handle({"command": "ping"}, USER), PingResult)
        assert isinstance(svc.handle({"command": "check_cores", "args": {"core_ids": [0]}}, USER), CheckCoresResult)
        assert isinstance(svc.handle({"command": "is_host_draining"}, USER), LockResult)
        gone = weakref.ref(svc)
        del svc
        gc.collect()
        assert gone() is None

    def test_an_unexpected_error_is_internal(self, service: LockService, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("bug")

        monkeypatch.setattr(trn_lockd, "bind_arguments", broken)
        assert service.handle({"command": "ping"}, USER) == ReplyError(ErrorCode.INTERNAL, "internal error")

    def test_peer_ids_are_unsigned(self) -> None:
        raw = struct.pack(trn_lockd._UCRED_FORMAT, 7, 2**31 + 5, 2**32 - 2)
        assert struct.calcsize(trn_lockd._UCRED_FORMAT) == 12
        assert struct.unpack(trn_lockd._UCRED_FORMAT, raw) == (7, 2**31 + 5, 2**32 - 2)

    def test_a_failure_after_the_save_changes_nothing(
        self, service: LockService, config: DaemonConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The lock code saves the state, then appends to the events log, which a full disk can fail.
        original = trn_lockd.LOCK_COMMANDS[Command.POLL]

        @functools.wraps(original.fn)
        def save_then_fail(**kwargs: Any) -> LockResult:
            original.fn(**kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setitem(trn_lockd.LOCK_COMMANDS, Command.POLL, replace(original, fn=save_then_fail))
        for _ in range(2):
            assert (
                _error_code(service.handle({"command": "poll", "args": _poll_args("e0")}, USER)) == ErrorCode.INTERNAL
            )
        assert not os.path.exists(config.locks_file), "no state change was kept"
        monkeypatch.undo()
        grant = _grant(service, "e0")
        locked = set(range(TOTAL_CORES)) - set(service.check_cores(list(range(TOTAL_CORES))).unlocked)
        assert locked == set(grant.cores), "no cores are left locked by the failed attempts"
