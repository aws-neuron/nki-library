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
"""
Lock client for executing lock operations on remote hosts over SSH.

Provides flock-guarded execution of lock_helpers.py commands on remote hosts
via fabric2.Connection, and unlocked calls of its rendezvous checks.

The ``core_lock`` package wraps these functions as a lock backend, beside the one for hosts
whose locks the trn-lockd daemon serves.
"""

from __future__ import annotations

import functools
import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

# fabric2 is imported lazily (see _is_fabric_connection)
if TYPE_CHECKING:
    import fabric2

# This file imports only from ``scripts/``: it is copied, with the helper there, into another package that has
# nothing else of this package beside it.

# Redundant aliases on the timing constants mark them as intentional re-exports
# so the client reads identical values without redefining them. The deployed
# helper remains the single source of truth for these timings.
from ..scripts.remote_lock_scripts import (  # noqa: F401
    COMMIT_WINDOW as COMMIT_WINDOW,
)
from ..scripts.remote_lock_scripts import (  # noqa: F401
    POLL_JITTER_MAX as POLL_JITTER_MAX,
)
from ..scripts.remote_lock_scripts import (  # noqa: F401
    POLL_PERIOD as POLL_PERIOD,
)
from ..scripts.remote_lock_scripts import SCRIPT_VERSION as _HELPER_SCRIPT_VERSION
from ..scripts.remote_lock_scripts import (  # noqa: F401
    STALE_THRESHOLD as STALE_THRESHOLD,
)
from ..scripts.remote_lock_scripts import (  # noqa: F401
    CheckResult,
    LockHelperOutdatedError,
    LockResult,
    LockStatus,
)

logger = logging.getLogger(__name__)


def _is_fabric_connection(executor: object) -> bool:
    """True if `executor` is a ``fabric2.Connection``.

    Imports fabric2 lazily so this module stays importable where fabric2 is
    absent.
    """
    # TODO: remove Connection support once host patcher uses RemoteExecutor
    try:
        import fabric2
    except ImportError:
        return False
    return isinstance(executor, fabric2.Connection)


# Remote paths for lock files
REMOTE_LOCK_DIR = "/tmp/neuronx-cc/core_locks"
REMOTE_VERSION_JSON = f"{REMOTE_LOCK_DIR}/infra_version.json"
REMOTE_LOCKS_JSON = f"{REMOTE_LOCK_DIR}/locks.json"
REMOTE_FLOCK_FILE = f"{REMOTE_LOCK_DIR}/atomic_lock"
REMOTE_LOCK_HELPERS = f"{REMOTE_LOCK_DIR}/lock_helpers.py"

# Locking protocol version of this client: the newest a host may require of it in infra_version.json
# (MIN_CLIENT_VERSION_KEY). A host requiring a newer one is refused (see check_lock_version).
DEFAULT_LOCKING_PROTOCOL_VERSION = 9

# Build-time guard: the protocol version equals the SCRIPT_VERSION of the helper
# this client deploys, whose rendezvous check verbs (see run_check) and release
# by entry id (see release) it calls as well as its queue verbs; fail fast at
# import if the two drift apart. The guard ties the two constants only and
# checks nothing on a host: a host keeps a deployed helper of this version even
# when that helper predates the check verbs, which a check then reports (see
# LockHelperOutdatedError). A host whose infra_version.json this client creates
# records this version as the least a client must support, in the legacy lock
# mode, so clients of an older protocol, whose releases are matched by expiry
# alone, refuse that host, and clients of this one lock it through the helper.
assert DEFAULT_LOCKING_PROTOCOL_VERSION == _HELPER_SCRIPT_VERSION == 9, (
    "locking protocol constant must stay pinned to v9, the version of the helper this client deploys"
)

# JSON keys in version file: the least locking protocol version a client must support, and the lock
# mode the host's locks are served in (see LockMode).
MIN_CLIENT_VERSION_KEY = "minClientLockingVersion"
LOCK_MODE_KEY = "lockMode"


class LockMode(str, Enum):
    """How a host's locks are served, as its infra_version.json names it under LOCK_MODE_KEY.

    A file that names no mode is in the legacy mode. Only provisioning names TRN_LOCKD, when it converts a host; a
    file this client creates names LEGACY.
    """

    # Through the client-deployed lock helper and the lock files in REMOTE_LOCK_DIR.
    LEGACY = "legacy"
    # Through the host's trn-lockd.
    TRN_LOCKD = "trn-lockd"


class UnsupportedLockModeError(Exception):
    """Raised when a host's infra_version.json names a lock mode this client does not know."""

    def __init__(self, mode: object) -> None:
        super().__init__(
            f"Host names lock mode {mode!r}, which this client does not support. Please update your client."
        )
        self.mode = mode


@dataclass(frozen=True)
class HostLockConfig:
    """What a host's infra_version.json says: the least locking protocol version a client must support, and the
    lock mode the host's locks are served in."""

    version: int
    mode: LockMode

    @classmethod
    def parse(cls, data: object) -> HostLockConfig:
        """The config ``data``, the loaded infra_version.json, names: a version that is missing or not an integer is
        this client's own, and a missing mode is the legacy one.

        Raises:
            UnsupportedLockModeError: If it names a lock mode this client does not know
        """
        fields = data if isinstance(data, dict) else {}
        version = fields.get(MIN_CLIENT_VERSION_KEY)
        mode = fields.get(LOCK_MODE_KEY, LockMode.LEGACY.value)
        try:
            lock_mode = LockMode(mode)
        except ValueError:
            raise UnsupportedLockModeError(mode) from None
        return cls(version=version if type(version) is int else DEFAULT_LOCKING_PROTOCOL_VERSION, mode=lock_mode)


# The infra_version.json this client writes where a host has none: its own version, in the legacy lock mode.
_CREATED_VERSION_JSON = json.dumps(
    {MIN_CLIENT_VERSION_KEY: DEFAULT_LOCKING_PROTOCOL_VERSION, LOCK_MODE_KEY: LockMode.LEGACY.value}
)

# Default timeouts
# Hold window of a lock whose caller names none, and the hold budget of an inference request whose test declares none.
# A lock is never renewed, so this doubles as the truthful worst-case release time; the capture inside it is stopped on
# its host before the lock expires. A caller whose capture needs another window names it in each lock call; an inference
# test declares it as InferenceArgs.hold_budget_seconds.
DEFAULT_LOCK_TIMEOUT_SECONDS = 60

# Seconds one lock helper call over a RemoteExecutor may take, from sending it to reading its result. The helper waits up
# to 30 s for its file lock before it runs the call, so this leaves as long again for the call to run and travel; a call
# that has not been answered by then fails, and the executor drops its channel rather than send the call again.
LOCK_RPC_TIMEOUT_SECONDS = 60

# Path to the local helper script that gets deployed to remote hosts
_LOCAL_LOCK_HELPERS_PATH = Path(__file__).parent.parent / "scripts" / "remote_lock_scripts.py"


@functools.lru_cache(maxsize=1)
def get_lock_helpers_content() -> str:
    """Load the lock helpers script content from the local filesystem."""
    try:
        return _LOCAL_LOCK_HELPERS_PATH.read_text()
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Lock helpers script not found at {_LOCAL_LOCK_HELPERS_PATH}. "
            f"Ensure {_LOCAL_LOCK_HELPERS_PATH.name} is present in the same directory."
        ) from e


# =============================================================================
# Remote functions — executed on the remote host via RemoteExecutor.call_function().
# Must be self-contained: all imports inside the body, no closures.
# =============================================================================


def _remote_initialize(
    lock_dir, lock_file, version_file, helpers_file, default_version_json, helpers_content, flock_timeout=30
):
    """Create lock directory, read/create version file, deploy helper script under flock."""
    import fcntl  # noqa: E401
    import json
    import os
    import random
    import re
    import time

    def _parse_script_version(text):
        # Best-effort parse of SCRIPT_VERSION from helper source; None if absent.
        m = re.search(r"SCRIPT_VERSION\s*=\s*(\d+)", text)
        return int(m.group(1)) if m else None

    os.makedirs(lock_dir, mode=0o777, exist_ok=True)
    open(lock_file, "a").close()
    try:
        os.chmod(lock_file, 0o666)
    except OSError:
        pass
    try:
        with open(version_file) as f:
            version_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        version_data = json.loads(default_version_json)
        with open(version_file, "w") as f:
            json.dump(version_data, f)
    deadline = time.monotonic() + flock_timeout
    with open(lock_file, "a") as lf:
        while True:
            try:
                fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as e:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"flock timed out after {flock_timeout}s") from e
                time.sleep(0.1 + random.uniform(0, 0.025))
        try:
            # Version-gate the deploy under the held flock (read + decide + write
            # atomically, no new TOCTOU). Only a strictly-newer client may
            # overwrite; an equal-or-newer deployed helper is preserved so a
            # stale client cannot downgrade verbs out from under newer clients.
            client_version = _parse_script_version(helpers_content)
            deployed_version = None
            try:
                with open(helpers_file) as hf:
                    deployed_version = _parse_script_version(hf.read())
            except (FileNotFoundError, OSError):
                deployed_version = None
            should_write = deployed_version is None or (
                client_version is not None and client_version > deployed_version
            )
            if should_write:
                with open(helpers_file, "w") as hf:
                    hf.write(helpers_content)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    return version_data


def _remote_lock_operation(lock_file, helpers_file, command, args, kwargs=None, flock_timeout=30):
    """Load lock_helpers module and call a function under flock."""
    import fcntl  # noqa: E401
    import importlib.util
    import random
    import sys
    import time

    spec = importlib.util.spec_from_file_location("lock_helpers", helpers_file)
    assert spec is not None and spec.loader is not None
    lh = importlib.util.module_from_spec(spec)
    sys.modules["lock_helpers"] = lh
    spec.loader.exec_module(lh)
    fn = getattr(lh, command)
    if kwargs is None:
        kwargs = {}
    deadline = time.monotonic() + flock_timeout
    with open(lock_file, "a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as e:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"flock timed out after {flock_timeout}s") from e
                time.sleep(0.1 + random.uniform(0, 0.025))
        try:
            lr = fn(*args, **kwargs)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    result = {
        "status": lr.status.value,
        "cores": lr.cores,
        "message": lr.message,
        "expiry": lr.expiry,
        "max_lock_expiry": lr.max_lock_expiry,
        "position": lr.position,
        "worst_case_eta": lr.worst_case_eta,
        "bumped": lr.bumped,
        "re_enqueued": lr.re_enqueued,
        # An older deployed helper's LockResult has no assembled field.
        "assembled": getattr(lr, "assembled", False),
        "should_reset_cores": lr.should_reset_cores,
    }
    return result


def _remote_helper_call(helpers_file, command, args, kwargs=None):
    """Load lock_helpers module and call one of its rendezvous checks without the flock: they touch no lock state.

    Returns the check's result as a dict. A verb that is not a rendezvous check is refused before anything is loaded or
    run, with ``{"error": "not_a_check_verb", "verb": command}``, and a check the deployed module lacks, as one deployed
    before the checks were added to it does, is reported with ``{"error": "unknown_verb", "verb": command}``.
    """
    import importlib.util
    import sys

    # The names of CheckVerb: only these run without the flock.
    if command not in ("check_port_bindable", "start_rendezvous_listener", "check_rendezvous_reachable"):
        return {"error": "not_a_check_verb", "verb": command}
    spec = importlib.util.spec_from_file_location("lock_helpers", helpers_file)
    assert spec is not None and spec.loader is not None
    lh = importlib.util.module_from_spec(spec)
    sys.modules["lock_helpers"] = lh
    spec.loader.exec_module(lh)
    check = getattr(lh, command, None)
    if check is None:
        return {"error": "unknown_verb", "verb": command}
    return check(*args, **(kwargs or {})).to_dict()


class CheckVerb(Enum):
    """A rendezvous check of the deployed lock helper, by the name of its function: the only verbs that run without the
    file lock (see ``run_check``), since they touch no lock state."""

    CHECK_PORT_BINDABLE = "check_port_bindable"
    START_RENDEZVOUS_LISTENER = "start_rendezvous_listener"
    CHECK_RENDEZVOUS_REACHABLE = "check_rendezvous_reachable"


# =============================================================================
# SSH operations (used by v1 locking path)
# =============================================================================


def get_host_locking_version(conn: fabric2.Connection) -> int:
    """Get the locking protocol version from the host, creating the file if missing.

    For hosts managed by host patcher, this reads the version set by the patcher.
    For hosts without a version file, creates one with the default version.

    Args:
        conn: Active fabric2 Connection to the remote host

    Returns:
        The locking protocol version (1 = mkdir, 2 = flock+JSON)
    """
    check_result = conn.run(f"test -f {REMOTE_VERSION_JSON}", warn=True, hide=True)

    if check_result.ok:
        result = conn.run(f"cat {REMOTE_VERSION_JSON}", warn=True, hide=True)
        if result.failed:
            raise RuntimeError(f"[{conn.host}] Failed to read {REMOTE_VERSION_JSON}: {result.stderr}")

        try:
            data = json.loads(result.stdout.strip())
            version = data.get(MIN_CLIENT_VERSION_KEY)
            if version is not None:
                return version
            logger.warning(f"[{conn.host}] Version file missing {MIN_CLIENT_VERSION_KEY} key, will recreate")
        except json.JSONDecodeError:
            logger.warning(f"[{conn.host}] Corrupted infra_version.json, will recreate")

    # Recreating the version file is a silent-regression risk: a wiped /tmp could
    # otherwise be rebuilt at an unexpected version. The downgrade race is accepted
    # as-is -- a concurrent recreate by another client is logged,
    # not prevented. Log at warning so the recreate is observable in test output.
    logger.warning(f"[{conn.host}] Recreating infra_version.json with {_CREATED_VERSION_JSON}")
    write_result = conn.run(
        f"mkdir -p {REMOTE_LOCK_DIR} && echo '{_CREATED_VERSION_JSON}' > {REMOTE_VERSION_JSON}", warn=True, hide=True
    )
    if write_result.failed:
        raise RuntimeError(f"[{conn.host}] Failed to create {REMOTE_VERSION_JSON}: {write_result.stderr}")

    return DEFAULT_LOCKING_PROTOCOL_VERSION


# =============================================================================
# RemoteExecutor operations
# =============================================================================


def initialize_and_deploy(executor) -> HostLockConfig:
    """Initialize lock dir, deploy helpers, and get the host's lock config in a single remote call.

    Combines initialize(), deploy_lock_helpers(), and get_host_locking_version()
    into one RemoteExecutor.call_function() round-trip.

    Args:
        executor: RemoteExecutor instance

    Returns:
        The host's lock config, from its infra_version.json, which is created in the legacy lock mode where missing

    Raises:
        UnsupportedLockModeError: If the file names a lock mode this client does not know
    """
    version_data = executor.call_function(
        _remote_initialize,
        timeout=LOCK_RPC_TIMEOUT_SECONDS,
        lock_dir=REMOTE_LOCK_DIR,
        lock_file=REMOTE_FLOCK_FILE,
        version_file=REMOTE_VERSION_JSON,
        helpers_file=REMOTE_LOCK_HELPERS,
        default_version_json=_CREATED_VERSION_JSON,
        helpers_content=get_lock_helpers_content(),
    )
    return HostLockConfig.parse(version_data)


def _remote_read_version_file(version_file):
    """Return the loaded content of ``version_file``, or None when it is missing, unreadable or not JSON; nothing is
    created or changed."""
    import json

    try:
        with open(version_file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_host_lock_config(executor) -> HostLockConfig | None:
    """The host's lock config, read without creating or changing anything on it; None when its infra_version.json is
    missing, unreadable or not JSON.

    Raises:
        UnsupportedLockModeError: If the file names a lock mode this client does not know
    """
    data = executor.call_function(
        _remote_read_version_file, timeout=LOCK_RPC_TIMEOUT_SECONDS, version_file=REMOTE_VERSION_JSON
    )
    return None if data is None else HostLockConfig.parse(data)


def _run_lock_helper(executor, command: str, *args, **kwargs) -> LockResult:
    """Run a lock helper command via RemoteExecutor."""
    resp = executor.call_function(
        _remote_lock_operation,
        timeout=LOCK_RPC_TIMEOUT_SECONDS,
        lock_file=REMOTE_FLOCK_FILE,
        helpers_file=REMOTE_LOCK_HELPERS,
        command=command,
        args=list(args),
        kwargs=kwargs if kwargs else None,
    )
    return LockResult(
        status=LockStatus[resp["status"]],
        cores=resp.get("cores"),
        message=resp.get("message"),
        expiry=resp.get("expiry"),
        max_lock_expiry=resp.get("max_lock_expiry"),
        position=resp.get("position"),
        worst_case_eta=resp.get("worst_case_eta"),
        bumped=resp.get("bumped", False),
        re_enqueued=resp.get("re_enqueued", False),
        assembled=resp.get("assembled", False),
        should_reset_cores=resp.get("should_reset_cores", True),
    )


def run_check(executor, verb: CheckVerb, *args, host_id: str, rpc_timeout_seconds: float, **kwargs) -> CheckResult:
    """Run the deployed lock helper's rendezvous check ``verb`` on ``executor``'s host, ``host_id``, without the file
    lock.

    ``args`` and ``kwargs`` go to the helper function as they are, its own time bounds among them. The call waits for
    its answer no longer than ``rpc_timeout_seconds`` from when it is made (see ``RemoteExecutor.call``); one that is
    not answered by then, whose check raised or whose answer cannot be read raises.

    Raises:
        LockHelperOutdatedError: The host's deployed helper has no such check, as one deployed before the checks were
            added to it does; no check can pass there until it is redeployed.
        RemoteExecutorError: The call was not answered in time, its channel failed, the check raised, or its answer is
            not a check result this client can read.
        SSHException, OSError, EOFError: The executor had to reopen its connection, and could not.
    """
    # Imported here: remote_executor imports this module, through host_communication.
    from ..remote_executor import RemoteExecutorError  # noqa: PLC0415

    response = executor.call_function(
        _remote_helper_call,
        timeout=rpc_timeout_seconds,
        helpers_file=REMOTE_LOCK_HELPERS,
        command=verb.value,
        args=list(args),
        kwargs=kwargs if kwargs else None,
    )
    if isinstance(response, dict) and response.get("error") == "unknown_verb":
        raise LockHelperOutdatedError(host_id, verb.value, REMOTE_LOCK_HELPERS)
    try:
        return CheckResult.from_dict(response)
    except (KeyError, ValueError, TypeError) as e:
        raise RemoteExecutorError(
            f"[{host_id}] the lock helper's answer to {verb.value} cannot be read: {response!r}"
        ) from e


def release(
    executor,
    core_ids: list[int],
    version: int,
    caller_id: str | None = None,
    expected_expiry: int | None = None,
    clean_exit: bool = True,
    entry_id: str | None = None,
) -> LockResult:
    """Release previously acquired physical cores.

    ``clean_exit=False`` tells the helper the run on the cores failed, so their staged lnc history is dropped.
    ``entry_id`` names the queue entry the cores were committed under; with it the deployed helper unlocks only the
    cores still locked under that entry and ``expected_expiry``, so the release can be sent again safely. Both are
    sent only when they carry information, so a call without them stays compatible with an older helper. The result's
    ``cores`` are the cores the helper unlocked (None from a helper older than SCRIPT_VERSION 8).
    """
    extra_kwargs: dict[str, object] = {}
    if not clean_exit:
        extra_kwargs["clean_exit"] = False
    if entry_id is not None:
        extra_kwargs["entry_id"] = entry_id
    return _run_lock_helper(
        executor,
        "release",
        REMOTE_LOCKS_JSON,
        core_ids,
        version,
        caller_id=caller_id,
        expected_expiry=expected_expiry,
        **extra_kwargs,
    )


def poll(
    executor,
    total_physical_cores: int,
    num_physical_cores: int,
    timeout_seconds: int,
    version: int,
    entry_id: str,
    ready: bool,
    lnc_config: int,
    caller_id: str | None = None,
    hold: bool = False,
    hold_cap_seconds: int | None = None,
) -> LockResult:
    """Poll the FIFO core-allocation queue (fast-path / enqueue / commit).

    ``hold`` is sent only when True so a default call stays compatible with an
    older deployed helper that does not accept it. ``hold_cap_seconds`` bounds
    how long a held entry keeps an assembled region before it is bumped; it is
    sent only together with ``hold`` and only when not None.
    """
    extra_kwargs: dict[str, bool | int] = {}
    if hold:
        extra_kwargs["hold"] = True
        if hold_cap_seconds is not None:
            extra_kwargs["hold_cap_seconds"] = hold_cap_seconds
    return _run_lock_helper(
        executor,
        "poll",
        REMOTE_LOCKS_JSON,
        total_physical_cores,
        num_physical_cores,
        timeout_seconds,
        version,
        entry_id,
        ready,
        lnc_config,
        caller_id=caller_id,
        **extra_kwargs,
    )


def dequeue(
    executor,
    total_physical_cores: int,
    version: int,
    entry_id: str,
    caller_id: str | None = None,
) -> LockResult:
    """Gracefully remove an entry from the FIFO core-allocation queue."""
    return _run_lock_helper(
        executor,
        "dequeue",
        REMOTE_LOCKS_JSON,
        total_physical_cores,
        version,
        entry_id,
        caller_id=caller_id,
    )


def probe(
    executor,
    total_physical_cores: int,
    num_physical_cores: int,
    timeout_seconds: int,
    version: int,
) -> LockResult:
    """Read-only worst-case ETA peek (no enqueue / no mutation)."""
    return _run_lock_helper(
        executor,
        "probe",
        REMOTE_LOCKS_JSON,
        total_physical_cores,
        num_physical_cores,
        timeout_seconds,
        version,
    )


def _conn_run_lock_helper(conn, command, *args):
    """Fallback for host patcher: run lock helper via connection.run() when RemoteExecutor is unavailable."""
    import uuid

    result_file = f"{REMOTE_LOCK_DIR}/result_{uuid.uuid4().hex}.json"
    args_str = " ".join(str(a) for a in args)
    cmd = f"flock -w 30 {REMOTE_FLOCK_FILE} python3 {REMOTE_LOCK_HELPERS} {command} --result-file {result_file} {args_str}"
    exec_result = conn.run(cmd, warn=True, hide=True)
    rc = exec_result.return_code
    status = LockStatus.from_exit_code(rc)
    if status in (LockStatus.ALLOCATED, LockStatus.DRAINED, LockStatus.ERROR):
        read_result = conn.run(f"cat {result_file} && rm -f {result_file}", warn=True, hide=True)
        if read_result.ok and read_result.stdout.strip():
            return LockResult.from_json(read_result.stdout.strip())
    conn.run(f"rm -f {result_file}", warn=True, hide=True)
    return LockResult(status=status) if status else LockResult(status=LockStatus.ERROR, message=f"exit code {rc}")


def is_draining(executor, version: int) -> bool:
    """Check if the remote host is currently in drain mode.

    Args:
        executor: RemoteExecutor instance

    Returns:
        True if the host is draining, False otherwise
    """
    return is_host_draining(executor, version).status == LockStatus.DRAINING


def is_host_draining(executor, version: int) -> LockResult:
    """The host's drain state as the lock helper reports it: ``DRAINING`` or ``UNDRAINED``."""
    return _run_lock_helper(executor, "is_host_draining", REMOTE_LOCKS_JSON, version)


def drain(executor, timeout_seconds: int, version: int) -> LockResult:
    """Enable drain mode. Accepts executor or fabric2.Connection (for host patcher compat)."""
    if _is_fabric_connection(executor):
        return _conn_run_lock_helper(executor, "drain", REMOTE_LOCKS_JSON, timeout_seconds, version)
    return _run_lock_helper(executor, "drain", REMOTE_LOCKS_JSON, timeout_seconds, version)


def undrain(executor, version: int) -> LockResult:
    """Disable drain mode. Accepts executor or fabric2.Connection (for host patcher compat)."""
    if _is_fabric_connection(executor):
        return _conn_run_lock_helper(executor, "undrain", REMOTE_LOCKS_JSON, version)
    return _run_lock_helper(executor, "undrain", REMOTE_LOCKS_JSON, version)


def initialize(executor) -> None:
    """Create lock dir, deploy helpers, read version. Accepts executor or Connection (host patcher compat)."""
    if _is_fabric_connection(executor):
        conn = executor
        conn.run(
            f"mkdir -p -m 777 {REMOTE_LOCK_DIR} && touch {REMOTE_FLOCK_FILE} && chmod 666 {REMOTE_FLOCK_FILE} 2>/dev/null || true",
            warn=True,
            hide=True,
        )
        script = get_lock_helpers_content()
        conn.run(
            f"flock -w 30 {REMOTE_FLOCK_FILE} bash -c 'cat > {REMOTE_LOCK_HELPERS}' << 'LOCK_HELPERS_EOF'\n{script}\nLOCK_HELPERS_EOF",
            warn=True,
            hide=True,
        )
        return
    initialize_and_deploy(executor)


def deploy_lock_helpers(conn: fabric2.Connection) -> None:
    # TODO: remove once host patcher uses RemoteExecutor (initialize() already deploys)
    pass
