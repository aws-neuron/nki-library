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
"""trn-lockd: host-local core-lock daemon for Trainium instances.

Owns the core-lock state and serves lock requests from test sessions over a
Unix domain socket, so sessions never read or write the state file or the lock
implementation directly. The lock semantics are exactly those of the functions
in ``remote_lock_scripts``; this module only adds transport, request validation
and an administrator check for host-wide operations.

Wire protocol: one JSON object per line in each direction.

Request::

    {"command": "<command>", "args": {...}}

Response, exactly one of::

    {"result": {...}}                                  # success; the content depends on the command
    {"error": {"code": "...", "message": "..."}}       # failure; code is an ErrorCode

For the lock commands ``result`` is a LockResult as produced by ``LockResult.to_json()``; for
``ping`` it is the daemon's versions and for ``check_cores`` the cores that are not held.
``Request`` and the reply types below name both ends of the protocol: the daemon writes replies
with ``reply_to_json``, and its clients read them with ``parse_reply``.

Grants have owners: the lock state records the ``entry_id`` each core was committed under, and
``release`` must name an ``entry_id``. It frees only the listed cores still locked under it, and
skips and logs the others. The ``entry_id`` is what proves ownership, so no reply ever contains
another entry's id.

The lock state file is only ever replaced whole, so a daemon killed at any point leaves the
previous state or the new one. Core locks and the queue are dropped when the host has rebooted
since the state was last served, and a drain is kept. On SIGTERM or SIGINT the daemon stops
accepting connections and finishes the requests in flight before it exits.

Run as a module so the sibling ``remote_lock_scripts`` resolves::

    python3 -m <package>.trn_lockd --total-cores <physical cores> --state-dir /var/lib/trn-lockd \\
        --socket /run/trn-lockd/lockd.sock
"""

import argparse
import fcntl
import functools
import inspect
import json
import logging
import os
import pwd
import shutil
import signal
import socket
import socketserver
import stat
import struct
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import IO, Any, Callable, TypeVar, cast

from . import remote_lock_scripts as lock_scripts

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
DEFAULT_SOCKET_PATH = "/run/trn-lockd/lockd.sock"
DEFAULT_STATE_DIR = "/var/lib/trn-lockd"
# The version the daemon stamps on its lock state: that of the lock code it runs.
DEFAULT_LOCK_VERSION = lock_scripts.SCRIPT_VERSION
# Equal to the harness's longest hold budget (hold_budget.MAX_HOLD_BUDGET_SECONDS); a unit test checks it.
DEFAULT_MAX_HOLD_SECONDS = 3600
LOCKS_FILE_NAME = "locks.json"
# Each change to the lock state is made on this copy, which is then renamed over LOCKS_FILE_NAME.
SCRATCH_LOCKS_FILE_NAME = "locks.json.new"
INSTANCE_LOCK_NAME = "lockd.lock"
# The boot in which the lock state was last served, beside it; see forget_locks_from_earlier_boots.
BOOT_ID_FILE_NAME = "boot_id"
BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
STOP_SIGNALS = frozenset({signal.SIGTERM, signal.SIGINT})

MAX_REQUEST_BYTES = 64 * 1024
# Each read or write on a connection gives up after this long, and a whole request line must
# arrive within it, however slowly its bytes come.
CONNECTION_TIMEOUT_SECONDS = 30
# Each connection is served by its own thread, so connections beyond this many are refused.
MAX_CONNECTIONS = 64
# Connections waiting to be accepted. A client whose socket has a timeout gets EAGAIN at once when
# this queue is full, so it must hold a burst of clients connecting together.
LISTEN_BACKLOG = 256
MAX_TOTAL_CORES = 4096
MAX_ID_LENGTH = 256
# caller_id is only a label for the events log; the harness's runs to several hundred characters.
MAX_CALLER_ID_LENGTH = 4096
MAX_DRAIN_SECONDS = 7 * 24 * 3600
# How long a held entry may keep cores set aside: not a lock, so not bounded by max_hold_seconds.
# The harness derives it from its host-rotation patience.
MAX_HOLD_CAP_SECONDS = 24 * 3600
# The user database can reach a network directory service; a lookup must not hold a connection.
GROUP_LOOKUP_TIMEOUT_SECONDS = 2.0
# The probe of an existing socket gives up after this; a socket that is busy or slow is in use, never stale.
STALE_SOCKET_PROBE_SECONDS = 1.0


# str mix-ins rather than StrEnum, which needs Python 3.11.
class ErrorCode(str, Enum):
    """Why a request failed: the ``code`` of an error reply."""

    # The request is malformed, or an argument is unknown, missing or refused by its rule.
    BAD_REQUEST = "bad_request"
    # The command needs an administrator.
    DENIED = "denied"
    # The daemon could not serve the request, as with too many connections or a lock function that
    # failed. A client may send it again.
    INTERNAL = "internal"


class Command(str, Enum):
    """The commands trn-lockd serves: its own ``ping`` and ``check_cores``, and those in ``LOCK_COMMANDS``."""

    PING = "ping"
    CHECK_CORES = "check_cores"
    POLL = "poll"
    PROBE = "probe"
    DEQUEUE = "dequeue"
    RELEASE = "release"
    IS_HOST_DRAINING = "is_host_draining"
    DRAIN = "drain"
    UNDRAIN = "undrain"


class RequestError(Exception):
    """A request that cannot be served; it becomes an error reply with ``code`` and ``message``."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class MalformedReplyError(ValueError):
    """A reply that is not one of the forms in this module, as from a daemon with a bug."""


class StateDirError(Exception):
    """The state directory is missing, not ours, or reachable by other users."""


class InstanceLockError(Exception):
    """Another daemon already owns this state directory."""


class SocketInUseError(Exception):
    """The socket path is served by a live daemon or is not a socket."""


@dataclass(frozen=True)
class PeerCredentials:
    """Kernel-reported identity of the process on the other end of a connection.

    Comes from the kernel, not from anything the client sends, so a client cannot claim to
    be another user. ``uid`` and ``gid`` are the client's effective user and primary group
    IDs; supplementary groups are not included.
    """

    pid: int
    uid: int
    gid: int


# Layout of the kernel's ``struct ucred`` returned by ``SO_PEERCRED``:
#     struct ucred { pid_t pid; uid_t uid; gid_t gid; };
# three native 32-bit values (12 bytes) in that order: pid_t is a signed int, uid_t and gid_t
# are unsigned, hence the ``struct`` format "iII". Native byte order is correct because the
# bytes come straight from the local kernel.
_UCRED_FORMAT = "iII"


def peer_credentials(sock: socket.socket) -> PeerCredentials:
    """Return the identity of the process that connected to ``sock`` (Linux only).

    When a client calls ``connect()`` on a Unix domain socket, the kernel records that
    process's pid, effective uid and effective gid on the connection. ``SO_PEERCRED`` reads
    that record back on the accepting side as raw ``struct ucred`` bytes, unpacked here.

    The values are captured at ``connect()`` time: a client that later changes user, or
    passes the connected socket to another process, still reports who connected. In a
    container the IDs are those of the daemon's own user and pid namespaces.
    """
    raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize(_UCRED_FORMAT))
    pid, uid, gid = struct.unpack(_UCRED_FORMAT, raw)
    return PeerCredentials(pid=pid, uid=uid, gid=gid)


@dataclass(frozen=True)
class DaemonConfig:
    """Daemon policy and storage location."""

    state_dir: str
    # Physical cores on this host. The lock code places every waiter by the count a request carries,
    # so only requests that carry this one are accepted.
    total_cores: int
    lock_version: int = DEFAULT_LOCK_VERSION
    admin_uids: frozenset[int] = frozenset({0})
    admin_gids: frozenset[int] = frozenset()
    max_hold_seconds: int = DEFAULT_MAX_HOLD_SECONDS

    def __post_init__(self) -> None:
        if type(self.total_cores) is not int or not 1 <= self.total_cores <= MAX_TOTAL_CORES:
            raise ValueError(f"total_cores must be an integer in [1, {MAX_TOTAL_CORES}]")
        if type(self.max_hold_seconds) is not int or self.max_hold_seconds < 1:
            raise ValueError("max_hold_seconds must be a positive integer")

    @property
    def locks_file(self) -> str:
        return os.path.join(self.state_dir, LOCKS_FILE_NAME)

    @property
    def scratch_locks_file(self) -> str:
        return os.path.join(self.state_dir, SCRATCH_LOCKS_FILE_NAME)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Request:
    """One request: a command and its arguments, by parameter name."""

    command: Command
    args: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        """The request line sent on the socket, without its newline."""
        return json.dumps({"command": self.command.value, "args": dict(self.args)})

    @classmethod
    def parse(cls, raw: Any) -> "Request":
        """The request a decoded request line describes; raises ``RequestError`` (``bad_request``) if it is not one.

        ``args`` may be left out, or null, for a command without arguments.
        """
        if not isinstance(raw, dict):
            raise RequestError(ErrorCode.BAD_REQUEST, "request must be a JSON object")
        extra = sorted(set(raw) - {"command", "args"})
        if extra:
            raise RequestError(ErrorCode.BAD_REQUEST, f"unexpected fields: {', '.join(extra)}")
        try:
            command = Command(raw.get("command"))
        except ValueError:
            raise RequestError(ErrorCode.BAD_REQUEST, f"unknown command: {raw.get('command')!r}") from None
        args = raw.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise RequestError(ErrorCode.BAD_REQUEST, "args must be a JSON object")
        return cls(command, args)


# Lock function parameters the daemon supplies itself. A request may not name them.
DAEMON_ARGUMENTS = frozenset({"locks_file", "version"})


@dataclass(frozen=True)
class ArgumentRule:
    """What a client may send for one parameter: a JSON value of type ``kind`` that meets ``condition``."""

    kind: type
    description: str
    condition: Callable[[Any], bool] = lambda value: True

    def accepts(self, value: Any) -> bool:
        # The exact type, so true and false never pass as integers.
        return type(value) is self.kind and self.condition(value)


def _integer(low: int, high: int) -> ArgumentRule:
    return ArgumentRule(int, f"an integer in [{low}, {high}]", lambda value: low <= value <= high)


_TEXT = ArgumentRule(str, f"a string of 1..{MAX_ID_LENGTH} characters", lambda value: 1 <= len(value) <= MAX_ID_LENGTH)
_LABEL = ArgumentRule(
    str, f"a string of 1..{MAX_CALLER_ID_LENGTH} characters", lambda value: 1 <= len(value) <= MAX_CALLER_ID_LENGTH
)
_FLAG = ArgumentRule(bool, "a boolean")


def argument_rules(max_hold_seconds: int, total_cores: int) -> dict[str, ArgumentRule]:
    """The rule for each parameter a client may set, by name, on a host with ``total_cores`` physical cores.

    A parameter without a rule is refused, so a new parameter in the lock code needs one here
    before clients can use it.
    """
    return {
        "total_cores": ArgumentRule(
            int, f"{total_cores}, this host's number of physical cores", lambda value: value == total_cores
        ),
        "num_physical": _integer(1, total_cores),
        "timeout_seconds": _integer(1, max_hold_seconds),
        "hold_cap_seconds": _integer(1, MAX_HOLD_CAP_SECONDS),
        "lnc_config": _integer(1, 2),
        "expected_expiry": _integer(0, 2**62),
        "min_remaining_seconds": _integer(0, max_hold_seconds),
        "entry_id": _TEXT,
        "caller_id": _LABEL,
        "ready": _FLAG,
        "hold": _FLAG,
        "clean_exit": _FLAG,
        "core_ids": ArgumentRule(
            list,
            f"a non-empty list of core ids below {total_cores}",
            lambda value: (
                1 <= len(value) <= total_cores and all(type(core) is int and 0 <= core < total_cores for core in value)
            ),
        ),
    }


@dataclass(frozen=True)
class _LockCommand:
    """A lock command: the remote_lock_scripts function it calls, and who may call it.

    A request's arguments are that function's own parameters, except ``DAEMON_ARGUMENTS``, which
    the daemon supplies. Each is checked with its rule from ``argument_rules``.
    """

    fn: Callable[..., lock_scripts.LockResult]
    admin: bool = False
    # Parameters the daemon requires although the function does not.
    required: frozenset[str] = frozenset()
    # Rules for this command that differ from argument_rules().
    rules: Mapping[str, ArgumentRule] = field(default_factory=dict)
    # The function never writes the lock state, so it reads the state file itself rather than a copy.
    read_only: bool = False

    @functools.cached_property
    def parameters(self) -> Mapping[str, inspect.Parameter]:
        """The parameters of ``fn`` that a request may name, inspected on first use."""
        return _client_parameters(self.fn)


def _report_skipped(
    core_ids: list[int],
    entry_id: str,
    result: lock_scripts.LockResult,
    state: lock_scripts.LockState,
    peer: PeerCredentials,
) -> lock_scripts.LockResult:
    """Name the ``core_ids`` a release by ``entry_id`` left locked, and why: held by another entry, or
    by this one under another expiry. ``state`` is the lock state the release left."""
    skipped = sorted(set(core_ids) - set(result.cores or []))
    if not skipped:
        return result
    owners = state.physical_neuron_cores_lock_owner
    other_expiry = [core for core in skipped if owners.get(str(core)) == entry_id]
    not_held = [core for core in skipped if core not in other_expiry]
    reasons = []
    if not_held:
        reasons.append(f"not held by this entry: {not_held}")
    if other_expiry:
        reasons.append(f"held by this entry under another expiry: {other_expiry}")
    message = "not released, " + ", and ".join(reasons)
    logger.warning("release from uid=%d pid=%d skipped cores: %s", peer.uid, peer.pid, message)
    return replace(result, message=message)


LOCK_COMMANDS: dict[Command, _LockCommand] = {
    Command.POLL: _LockCommand(lock_scripts.poll),
    Command.PROBE: _LockCommand(lock_scripts.probe, read_only=True),
    Command.DEQUEUE: _LockCommand(lock_scripts.dequeue),
    Command.RELEASE: _LockCommand(lock_scripts.release, required=frozenset({"entry_id"})),
    Command.IS_HOST_DRAINING: _LockCommand(lock_scripts.is_host_draining, read_only=True),
    Command.DRAIN: _LockCommand(
        lock_scripts.drain, admin=True, rules={"timeout_seconds": _integer(1, MAX_DRAIN_SECONDS)}
    ),
    Command.UNDRAIN: _LockCommand(lock_scripts.undrain, admin=True),
}


def _client_parameters(fn: Callable[..., Any]) -> Mapping[str, inspect.Parameter]:
    """``fn``'s parameters that a request may name: all but ``DAEMON_ARGUMENTS``."""
    return {name: p for name, p in inspect.signature(fn).parameters.items() if name not in DAEMON_ARGUMENTS}


def bind_arguments(
    params: Mapping[str, inspect.Parameter],
    raw: Mapping[str, Any],
    rules: Mapping[str, ArgumentRule],
    required: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Check a request's ``args`` against ``params``, a function's parameters that a request may
    name (see ``_client_parameters``), and return them as keyword arguments.

    ``null`` stands for an omitted argument where the parameter defaults to None. Raises
    ``RequestError`` (``bad_request``) for an unknown or daemon-supplied argument, a missing one,
    a parameter without a rule, or a value its rule rejects.
    """
    unexpected = sorted(set(raw) - set(params))
    if unexpected:
        raise RequestError(ErrorCode.BAD_REQUEST, f"unexpected arguments: {', '.join(unexpected)}")
    arguments: dict[str, Any] = {}
    for name, param in params.items():
        value = raw.get(name)
        nullable = param.default is None and name not in required
        if name not in raw or (value is None and param.default is None):
            if name in required or param.default is param.empty:
                raise RequestError(ErrorCode.BAD_REQUEST, f"missing argument: {name}")
            continue
        rule = rules.get(name)
        if rule is None:
            raise RequestError(ErrorCode.BAD_REQUEST, f"{name} is not accepted from clients")
        if not rule.accepts(value):
            message = f"{name} must be {rule.description}" + (" or null" if nullable else "")
            raise RequestError(ErrorCode.BAD_REQUEST, message)
        arguments[name] = value
    return arguments


# ---------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PingResult:
    """The result of ``ping``: the daemon's versions."""

    protocol_version: int
    script_version: int
    lock_version: int

    @classmethod
    def parse(cls, raw: Any) -> "PingResult":
        """The ping result in a reply; raises ``MalformedReplyError`` for anything else."""
        names = ("protocol_version", "script_version", "lock_version")
        if not isinstance(raw, dict) or not all(type(raw.get(name)) is int for name in names):
            raise MalformedReplyError(f"not a ping result: {raw!r}")
        return cls(raw["protocol_version"], raw["script_version"], raw["lock_version"])


@dataclass(frozen=True)
class CheckCoresResult:
    """The result of ``check_cores``: cores not locked, and locked cores with too little time left."""

    unlocked: list[int]
    expiring: list[int]

    @classmethod
    def parse(cls, raw: Any) -> "CheckCoresResult":
        """The check_cores result in a reply; raises ``MalformedReplyError`` for anything else."""
        if not isinstance(raw, dict) or not all(_is_core_list(raw.get(name)) for name in ("unlocked", "expiring")):
            raise MalformedReplyError(f"not a check_cores result: {raw!r}")
        return cls(unlocked=raw["unlocked"], expiring=raw["expiring"])


@dataclass(frozen=True)
class ReplyError:
    """Why a request failed."""

    code: ErrorCode
    message: str


Result = lock_scripts.LockResult | PingResult | CheckCoresResult
# A reply carries either a result or an error.
Reply = Result | ReplyError


def reply_to_json(reply: Reply) -> str:
    """The reply line sent on the socket, without its newline."""
    if isinstance(reply, ReplyError):
        return json.dumps({"error": {"code": reply.code.value, "message": reply.message}})
    if isinstance(reply, lock_scripts.LockResult):
        # The same form the legacy helper returns.
        return json.dumps({"result": json.loads(reply.to_json())})
    return json.dumps({"result": asdict(reply)})


# The JSON type of each optional field of a LockResult in a reply; each may also be null.
_LOCK_RESULT_FIELDS: dict[str, type] = {
    "cores": list,
    "message": str,
    "expiry": int,
    "max_lock_expiry": int,
    "position": int,
    "worst_case_eta": int,
    "bumped": bool,
    "re_enqueued": bool,
    "assembled": bool,
    "should_reset_cores": bool,
}


def _is_core_list(value: Any) -> bool:
    return isinstance(value, list) and all(type(core) is int for core in value)


def parse_lock_result(raw: Any) -> lock_scripts.LockResult:
    """The LockResult in a reply to a lock command; raises ``MalformedReplyError`` for anything else.

    Fields this client does not know are left out: a newer daemon may send them.
    """
    status = raw.get("status") if isinstance(raw, dict) else None
    if not isinstance(status, str) or status not in lock_scripts.LockStatus.__members__:
        raise MalformedReplyError(f"not a lock result: {raw!r}")
    for name, kind in _LOCK_RESULT_FIELDS.items():
        value = raw.get(name)
        if value is not None and type(value) is not kind:
            raise MalformedReplyError(f"lock result field {name} is not a {kind.__name__}: {value!r}")
    if raw.get("cores") is not None and not _is_core_list(raw["cores"]):
        raise MalformedReplyError(f"lock result cores are not core ids: {raw['cores']!r}")
    return lock_scripts.LockResult.from_json(json.dumps(raw))


_T = TypeVar("_T")


def parse_reply(raw: Any, parse_result: Callable[[Any], _T]) -> _T | ReplyError:
    """The result, read with ``parse_result``, or the error in a decoded reply line.

    Raises ``MalformedReplyError`` unless ``raw`` has exactly one of ``result`` and ``error``, and
    that one is well formed: ``parse_result`` accepts the result, or the error has a message and
    one of the ``ErrorCode`` codes.
    """
    if not isinstance(raw, dict) or ("result" in raw) == ("error" in raw):
        raise MalformedReplyError(f"not a trn-lockd reply: {raw!r}")
    if "result" in raw:
        return parse_result(raw["result"])
    error = raw["error"]
    if not isinstance(error, dict) or not isinstance(error.get("message"), str):
        raise MalformedReplyError(f"not a trn-lockd error: {error!r}")
    try:
        code = ErrorCode(error.get("code"))
    except ValueError:
        raise MalformedReplyError(f"unknown error code: {error.get('code')!r}") from None
    return ReplyError(code, error["message"])


def result_parser(command: Command) -> Callable[[Any], Result]:
    """How the result of ``command`` is read from a reply."""
    if command is Command.PING:
        return PingResult.parse
    if command is Command.CHECK_CORES:
        return CheckCoresResult.parse
    return parse_lock_result


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


def supplementary_groups(uid: int, gid: int) -> list[int]:
    """The groups the user database gives ``uid``'s user, with ``gid``; raises ``KeyError`` for an unknown uid."""
    return os.getgrouplist(pwd.getpwuid(uid).pw_name, gid)


class LockService:
    """Validates requests and runs them one at a time against the functions in ``remote_lock_scripts``."""

    def __init__(self, config: DaemonConfig, group_lookup: Callable[[int, int], list[int]] | None = None) -> None:
        self.config = config
        self._group_lookup = group_lookup or supplementary_groups
        self._mutex = threading.Lock()
        self._rules = argument_rules(config.max_hold_seconds, config.total_cores)
        # Inspected once, here: a cache keyed on the bound methods would keep every LockService alive.
        self._ping_parameters = _client_parameters(self.ping)
        self._check_cores_parameters = _client_parameters(self.check_cores)

    def is_admin(self, peer: PeerCredentials) -> bool:
        """True if the peer's uid is an admin uid, or its primary or supplementary groups include an admin gid.

        Supplementary groups are looked up in the user/group database for the peer's user, so
        they reflect configured membership rather than the groups the process currently holds.
        A uid with no user entry is judged on its primary group only.
        """
        if peer.uid in self.config.admin_uids:
            return True
        if not self.config.admin_gids:
            return False
        groups = {peer.gid, *self._supplementary_groups(peer)}
        return not groups.isdisjoint(self.config.admin_gids)

    def _supplementary_groups(self, peer: PeerCredentials) -> list[int]:
        """``peer``'s groups from the user database: none if the lookup fails or exceeds its time limit."""
        found: list[list[int]] = []

        def lookup() -> None:
            try:
                found.append(self._group_lookup(peer.uid, peer.gid))
            except Exception as e:
                logger.warning("group lookup for uid=%d failed (%s); judged on its primary group", peer.uid, e)

        worker = threading.Thread(target=lookup, name="trn-lockd-group-lookup", daemon=True)
        worker.start()
        worker.join(GROUP_LOOKUP_TIMEOUT_SECONDS)
        if worker.is_alive():
            logger.warning(
                "group lookup for uid=%d took over %.0f s; judged on its primary group",
                peer.uid,
                GROUP_LOOKUP_TIMEOUT_SECONDS,
            )
            return []
        return found[0] if found else []

    def ping(self) -> PingResult:
        """Liveness and version reply.

        Clients send ``ping`` before any lock command to confirm the daemon is up and that they
        support its ``protocol_version``; ``lock_version`` is the locking protocol version the
        daemon's lock state uses.
        """
        return PingResult(
            protocol_version=PROTOCOL_VERSION,
            script_version=lock_scripts.SCRIPT_VERSION,
            lock_version=self.config.lock_version,
        )

    def check_cores(self, core_ids: list[int], min_remaining_seconds: int = 0) -> CheckCoresResult:
        """Which of ``core_ids`` are not locked now, and which have less than ``min_remaining_seconds`` left.

        Read-only: lets a process about to use cores confirm that they are held. It does not say
        by whom: an owner's ``entry_id`` is what lets it release its cores, so it is never returned.
        """
        with self._mutex:
            state = lock_scripts.load_state(self.config.locks_file, self.config.lock_version)
        now = int(time.time())
        unlocked: list[int] = []
        expiring: list[int] = []
        for core in sorted(set(core_ids)):
            expiry = state.physical_neuron_cores_lock_timeout.get(str(core))
            if expiry is None or expiry <= now:
                unlocked.append(core)
            elif expiry - now < min_remaining_seconds:
                expiring.append(core)
        return CheckCoresResult(unlocked=unlocked, expiring=expiring)

    def handle(self, raw: Any, peer: PeerCredentials) -> Reply:
        """The reply to one decoded request line from ``peer``."""
        try:
            request = Request.parse(raw)
            if request.command is Command.PING:
                bind_arguments(self._ping_parameters, request.args, self._rules)
                return self.ping()
            if request.command is Command.CHECK_CORES:
                arguments = bind_arguments(self._check_cores_parameters, request.args, self._rules)
                return self.check_cores(**arguments)
            return self._serve_lock(request, peer)
        except RequestError as e:
            return ReplyError(e.code, e.message)
        except Exception:
            logger.exception("internal error handling request from uid=%d pid=%d", peer.uid, peer.pid)
            return ReplyError(ErrorCode.INTERNAL, "internal error")

    def _serve_lock(self, request: Request, peer: PeerCredentials) -> lock_scripts.LockResult:
        """Check the caller and the arguments of a lock command, then run it on the lock state."""
        name = request.command.value
        command = LOCK_COMMANDS[request.command]
        if command.admin and not self.is_admin(peer):
            logger.warning("denied %s from uid=%d pid=%d", name, peer.uid, peer.pid)
            raise RequestError(ErrorCode.DENIED, f"{name} requires an administrator")
        arguments = bind_arguments(command.parameters, request.args, {**self._rules, **command.rules}, command.required)
        if request.command is Command.POLL and arguments["num_physical"] % arguments["lnc_config"]:
            # Placement hands out whole logical cores of lnc_config physical cores each.
            raise RequestError(ErrorCode.BAD_REQUEST, "num_physical must be a multiple of lnc_config")

        def run(locks_file: str) -> lock_scripts.LockResult:
            return command.fn(locks_file=locks_file, version=self.config.lock_version, **arguments)

        with self._mutex:
            try:
                result = run(self.config.locks_file) if command.read_only else self._change_state(run)
            except Exception as e:
                logger.exception("%s failed for uid=%d pid=%d", name, peer.uid, peer.pid)
                message = f"{name} failed on the host; the trn-lockd log has the details"
                raise RequestError(ErrorCode.INTERNAL, message) from e
            if request.command is Command.RELEASE:
                state = lock_scripts.load_state(self.config.locks_file, self.config.lock_version)
                result = _report_skipped(arguments["core_ids"], arguments["entry_id"], result, state, peer)
        if command.admin:
            logger.info("%s by uid=%d pid=%d -> %s", name, peer.uid, peer.pid, result.status.value)
        return result

    def _change_state(self, change: Callable[[str], lock_scripts.LockResult]) -> lock_scripts.LockResult:
        """Run ``change`` on a copy of the lock state, then make that copy the lock state.

        The lock code rewrites its state file in place, and a torn file loads as empty state, which
        forgets every held lock. Here the state file is only ever replaced whole, by a rename, so a
        daemon killed at any point leaves the previous state or the new one, and so does a ``change``
        that raises. ``change`` gets the copy's path. The copy is not synced to disk: a power loss
        reboots the host, and the locks of an earlier boot are dropped at startup anyway.
        """
        locks_file, scratch = self.config.locks_file, self.config.scratch_locks_file
        _remove_if_present(scratch)
        try:
            shutil.copyfile(locks_file, scratch)
        except FileNotFoundError:
            pass
        result = change(scratch)
        if os.path.exists(scratch):
            os.replace(scratch, locks_file)
        return result


# ---------------------------------------------------------------------------
# Socket server
# ---------------------------------------------------------------------------


class _Handler(socketserver.StreamRequestHandler):
    def setup(self) -> None:
        super().setup()
        # Bytes received past the end of the line being served: the start of the next request.
        self._pending = bytearray()

    def handle(self) -> None:
        server = cast(LockDaemonServer, self.server)
        conn = cast(socket.socket, self.request)
        try:
            peer = peer_credentials(conn)
        except OSError:
            return
        while True:
            line = self._read_line(conn, server.connection_timeout)
            if len(line) > MAX_REQUEST_BYTES:
                too_long = ReplyError(ErrorCode.BAD_REQUEST, f"request exceeds {MAX_REQUEST_BYTES} bytes")
                self._reply(conn, server, too_long)
                return
            if not line.endswith(b"\n"):
                # The client closed the connection, was cut off, or is stopping with the daemon.
                return
            reply: Reply
            try:
                raw = json.loads(line)
            except (ValueError, RecursionError):
                # RecursionError: nested deeper than the decoder can follow, still within the size limit.
                reply = ReplyError(ErrorCode.BAD_REQUEST, "request is not valid JSON")
            else:
                reply = server.service.handle(raw, peer)
            if not self._reply(conn, server, reply):
                return

    def _read_line(self, conn: socket.socket, timeout: float) -> bytes:
        """The next request line, or whatever of it arrived before the connection ended or ``timeout`` ran out.

        One deadline covers the whole line: a timeout on each read alone would let a client that
        sends a byte at a time hold the connection's thread forever.
        """
        deadline = time.monotonic() + timeout
        while b"\n" not in self._pending and len(self._pending) <= MAX_REQUEST_BYTES:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return b""
            try:
                conn.settimeout(remaining)
                chunk = conn.recv(65536)
            except OSError:
                return b""
            if not chunk:
                break
            self._pending += chunk
        end = self._pending.find(b"\n")
        size = len(self._pending) if end < 0 else end + 1
        line = bytes(self._pending[:size])
        del self._pending[:size]
        return line

    def _reply(self, conn: socket.socket, server: "LockDaemonServer", reply: Reply) -> bool:
        try:
            conn.settimeout(server.connection_timeout)
            conn.sendall(reply_to_json(reply).encode() + b"\n")
        except OSError:
            return False
        return True


def _shut_down(conn: socket.socket, how: int = socket.SHUT_RDWR) -> None:
    try:
        conn.shutdown(how)
    except OSError:
        pass


def _remove_if_present(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _refuse(conn: socket.socket, message: str) -> None:
    """Answer a connection that will not be served with a retryable error, without waiting on the client."""
    try:
        conn.setblocking(False)
        conn.send(reply_to_json(ReplyError(ErrorCode.INTERNAL, message)).encode() + b"\n")
    except OSError:
        pass


def _clear_stale_socket(path: str) -> None:
    """Remove a leftover socket file nobody is listening on; refuse anything else."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise SocketInUseError(f"{path} exists and is not a socket")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(STALE_SOCKET_PROBE_SECONDS)
    try:
        probe.connect(path)
    except ConnectionRefusedError:
        os.unlink(path)
        return
    except (TimeoutError, BlockingIOError) as e:
        # A full backlog fails the connect at once (EAGAIN) on a socket with a timeout.
        raise SocketInUseError(f"{path} did not accept a connection: busy, so treated as in use") from e
    except OSError as e:
        raise SocketInUseError(f"cannot probe existing socket {path}: {e}") from e
    else:
        raise SocketInUseError(f"{path} is served by a running daemon")
    finally:
        probe.close()


class LockDaemonServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Threaded Unix-socket server; ``LockService`` serializes the lock commands."""

    # server_close waits for non-daemon handler threads, so stopping finishes the requests in flight.
    daemon_threads = False
    request_queue_size = LISTEN_BACKLOG

    def __init__(
        self,
        socket_path: str,
        service: LockService,
        socket_mode: int = 0o660,
        socket_gid: int | None = None,
        max_connections: int = MAX_CONNECTIONS,
        connection_timeout: float = CONNECTION_TIMEOUT_SECONDS,
    ) -> None:
        _clear_stale_socket(socket_path)
        self.socket_path = socket_path
        self.connection_timeout = connection_timeout
        self.service = service
        self._max_connections = max_connections
        self._connection_slots = threading.BoundedSemaphore(max_connections)
        self._open_connections: set[socket.socket] = set()
        self._open_connections_lock = threading.Lock()
        super().__init__(socket_path, _Handler)
        try:
            if socket_gid is not None:
                os.chown(socket_path, -1, socket_gid)
            os.chmod(socket_path, socket_mode)
        except OSError:
            self.close()
            raise

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._connection_slots.acquire(blocking=False):
            logger.warning("refused a connection: %d already open", self._max_connections)
            _refuse(cast(socket.socket, request), "too many connections")
            self.shutdown_request(request)
            return
        # Registered here, in the serving thread, so that every connection accepted before
        # shutdown() returns is known to close().
        with self._open_connections_lock:
            self._open_connections.add(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._forget_connection(request)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._forget_connection(request)

    def _forget_connection(self, request: Any) -> None:
        with self._open_connections_lock:
            self._open_connections.discard(request)
        self._connection_slots.release()

    def close(self) -> None:
        """Stop listening, finish the requests in flight, and remove the socket file; call after shutdown().

        Shutting down the read side of each open connection ends its wait for another request at
        once, while a request it has already read is still answered. ``server_close`` then waits for
        the handler threads.
        """
        with self._open_connections_lock:
            for conn in self._open_connections:
                _shut_down(conn, socket.SHUT_RD)
        self.server_close()
        try:
            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


def prepare_state_dir(path: str) -> None:
    """Create ``path`` as 0700 if missing; refuse a directory other users can reach."""
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
    except FileExistsError as e:
        raise StateDirError(f"{path} is not a directory") from e
    st = os.stat(path)
    if not stat.S_ISDIR(st.st_mode):
        raise StateDirError(f"{path} is not a directory")
    if st.st_uid != os.geteuid():
        raise StateDirError(f"{path} is owned by uid {st.st_uid}, not {os.geteuid()}")
    if st.st_mode & 0o077:
        raise StateDirError(f"{path} must not be accessible by group or others (mode {oct(stat.S_IMODE(st.st_mode))})")


def acquire_instance_lock(state_dir: str) -> IO[str]:
    """Hold an exclusive lock on the state dir for the daemon's lifetime; caller keeps the handle."""
    handle = open(os.path.join(state_dir, INSTANCE_LOCK_NAME), "a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        handle.close()
        raise InstanceLockError(f"another lock daemon is using {state_dir}") from e
    return handle


def read_boot_id(path: str = BOOT_ID_PATH) -> str:
    """The kernel's id for the current boot; it changes at every boot."""
    with open(path) as f:
        return f.read().strip()


def forget_locks_from_earlier_boots(config: DaemonConfig, boot_id: str) -> bool:
    """Drop the core locks and the queue if the lock state was last served before the host booted.

    No lock holder survives a reboot, so its cores would otherwise stay locked until they expire.
    A drain is kept: the reboot may be part of the maintenance the host was drained for. The boot
    id is recorded beside the lock state; a state directory without one is kept as it is.
    Returns whether the state was reset.
    """
    path = os.path.join(config.state_dir, BOOT_ID_FILE_NAME)
    try:
        with open(path) as f:
            recorded: str | None = f.read().strip()
    except FileNotFoundError:
        recorded = None
    if recorded == boot_id:
        return False
    reset = recorded is not None
    if reset:
        earlier = lock_scripts.load_state(config.locks_file, config.lock_version)
        fresh = replace(
            lock_scripts.LockState.empty(config.lock_version),
            draining_enabled_with_timeout=earlier.draining_enabled_with_timeout,
        )
        lock_scripts.save_state(config.scratch_locks_file, fresh)
        os.replace(config.scratch_locks_file, config.locks_file)
        logger.warning("the host rebooted since the lock state was served: dropped its core locks and queue")
    # Recorded after the reset, so a daemon stopped in between resets again at its next start.
    with open(path + ".new", "w") as f:
        f.write(boot_id + "\n")
    os.replace(path + ".new", path)
    return reset


@dataclass(frozen=True)
class ServerOptions:
    socket_path: str
    socket_mode: int
    socket_gid: int | None


@dataclass(frozen=True)
class DaemonArgs:
    """The daemon's command line: lock policy and storage, and where to listen."""

    config: DaemonConfig
    server: ServerOptions


def parse_args(argv: list[str]) -> DaemonArgs:
    parser = argparse.ArgumentParser(prog="trn-lockd", description="Host-local core-lock daemon")
    parser.add_argument("--total-cores", type=int, required=True, help="physical cores on this host")
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    parser.add_argument("--socket", dest="socket_path", default=DEFAULT_SOCKET_PATH)
    parser.add_argument("--socket-mode", type=lambda s: int(s, 8), default=0o660, help="octal, e.g. 660")
    parser.add_argument("--socket-gid", type=int, default=None, help="group that may connect")
    parser.add_argument("--lock-version", type=int, default=DEFAULT_LOCK_VERSION)
    parser.add_argument("--admin-uid", type=int, action="append", help="may drain/undrain (default: 0)")
    parser.add_argument("--admin-gid", type=int, action="append", help="members may drain/undrain")
    parser.add_argument("--max-hold-seconds", type=int, default=DEFAULT_MAX_HOLD_SECONDS)
    ns = parser.parse_args(argv)
    try:
        config = DaemonConfig(
            state_dir=ns.state_dir,
            total_cores=ns.total_cores,
            lock_version=ns.lock_version,
            admin_uids=frozenset(ns.admin_uid if ns.admin_uid is not None else [0]),
            admin_gids=frozenset(ns.admin_gid or []),
            max_hold_seconds=ns.max_hold_seconds,
        )
    except ValueError as e:
        parser.error(str(e))
    return DaemonArgs(config, ServerOptions(ns.socket_path, ns.socket_mode, ns.socket_gid))


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parsed = parse_args(argv)
    config, options = parsed.config, parsed.server
    # Blocked before any other thread starts, so every thread inherits the mask and the main thread
    # takes the signal with sigwait. A Python signal handler runs only in the main thread, and a
    # signal the kernel hands to another thread would not wake it.
    signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    os.umask(0o077)
    prepare_state_dir(config.state_dir)
    instance_lock = acquire_instance_lock(config.state_dir)
    forget_locks_from_earlier_boots(config, read_boot_id())
    server = LockDaemonServer(options.socket_path, LockService(config), options.socket_mode, options.socket_gid)
    thread = threading.Thread(target=server.serve_forever, name="trn-lockd-serve", daemon=True)
    thread.start()
    logger.info("serving %s (state %s, %d cores)", options.socket_path, config.state_dir, config.total_cores)
    try:
        received = signal.sigwait(STOP_SIGNALS)
        logger.info("%s received: finishing the requests in flight", signal.Signals(received).name)
    finally:
        server.shutdown()
        server.close()
        instance_lock.close()
    logger.info("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
