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
import contextlib
import functools
import ipaddress
import json
import logging
import math
import os
import posixpath
import random
import re
import shlex
import shutil
import stat
import subprocess
import threading
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from enum import Enum
from random import Random, SystemRandom
from types import MappingProxyType, TracebackType
from typing import Any, Callable, Collection, Generator, Mapping, Sequence, final

from filelock import FileLock
from invoke.exceptions import CommandTimedOut
from paramiko import BadHostKeyException, SSHException
from typing_extensions import override

from .artifact_merge import CoverageSpec, MemberArtifactLayout, member_staging_dir, merge_member_artifacts
from .common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    MAX_PATH_COMPONENT_LENGTH,
    NEURON_LS_JSON_ARGS,
    NeuronDeviceInfo,
    NeuronLsReport,
    Platforms,
    ResolvedHost,
    looks_like_json,
    neuron_ls_json_command,
    resolve_probe_worker_count,
)
from .core_lock import (
    DaemonLockBackend,
    LegacyLockBackend,
    LockBackend,
    LockDaemonProtocolError,
    connect_daemon_backend,
)
from .core_lock import client as lock_client
from .core_lock.client import POLL_JITTER_MAX, POLL_PERIOD, REMOTE_LOCKS_JSON, STALE_THRESHOLD
from .core_lock.manager import (
    AllocationOutcome,
    AllocationStatus,
    CoreAllocation,
    CoreLockManager,
    GroupCoreAllocation,
    LeaseBudget,
    LockAcquisitionError,
    LockProtocolError,
    LockVersionError,
    ReleaseDisposition,
    calculate_total_needed_physical_cores,
    check_lock_version,
    earliest_lease,
)
from .exceptions import (
    CaptureStartRefused,
    CommandNotSubmittedException,
    DeploymentIncompatibleError,
    FetchedWeightMissing,
    FetchedWeightUnavailableError,
    FleetEmptyError,
    InferenceException,
    LocalExecutionException,
    NoNeuronDevicesException,
    QueuePatienceRotation,
    RemoteExecutionException,
    RemoteFileTransferException,
    RendezvousPortExhausted,
    TimeoutException,
    TransportInterruptedException,
    UnimplementedException,
)
from .file_presence import ExpectedFile, FilePresenceReport, describe_by_host, stat_expected_files
from .hold_budget import COMMIT_ALLOWANCE_SECONDS, MIN_HOLD_BUDGET_SECONDS, HoldBudgetMinimum
from .host_communication import (
    SSH_INFERENCE_TIMEOUT_SECONDS,
    ParamikoCommunication,
    SshCommunication,
    host_did_not_answer,
)
from .host_io import HostDirectory, UploadSelection
from .host_state import ClaimedDeployment, DeploymentRejection, HostGroup, HostStateStore, HostUnit
from .inference_execution import (
    CaptureArtifactSet,
    CompletionBasis,
    ExecutionFailed,
    ExecutionOutcome,
    ExecutionPhase,
    InferenceExecutionRequest,
    MemberCaptureOutcome,
    MemberExecutionSpec,
    MemberLaunchPlan,
    MemberOutcomeKind,
    RemoteDeadlineWindow,
    classify_exit_code,
    recovery_eligibility,
    resolve_execution_outcome,
)
from .metrics_collector import NOOP_METRICS_COLLECTOR, IMetricsCollector, MetricName, NoopMetricsCollector
from .profiler_utils import (
    CLEANUP_MARGIN_SECONDS,
    KILL_GRACE_SECONDS,
    MIN_CAPTURE_SECONDS,
    NEURON_RT_ULTRASERVER_MODE,
    RESPONSE_DELIVERY_ALLOWANCE_SECONDS,
    CaptureTimeout,
    InsufficientCaptureBudgetError,
)
from .remote_executor import RemoteExecutor, RemoteExecutorError, RemoteExecutorTimeout, RemoteSourceUnavailableError
from .s3_utils import S3ArtifactUploadConfig
from .scripts.remote_lock_scripts import CheckOutcome, LockState, find_contiguous_cores

# Consecutive retryable lock errors (or error cycles, for a group) tolerated before giving up on a host.
MAX_RETRYABLE_LOCK_ERRORS = 10

# Seconds each poll cycle of a multi-node group waits for its members' polls to be answered before it goes on without
# those that have not been. Such a member counts as not ready in that cycle, with no known position, and is sent no
# other poll until its lock helper call has ended, which the call's own deadline bounds; the others are polled again a
# poll period after the cycle began. One member's slow or unanswered call thus never delays another member's next poll,
# and each member's queue entry is refreshed by its own polls alone, as a single host's is. What a member's last answer
# showed of its place in the queue is kept through the cycles it has not answered (see _CycleReadiness.carry_set_aside).
# One poll period is the longest wait that still lets the next cycle begin on time. The wait itself is the group's
# CallWait, by default wait_for_calls on the real clock.
GROUP_POLL_ANSWER_WAIT_SECONDS = POLL_PERIOD

# How a multi-node group's allocation waits for its members' lock helper calls (see _MemberPolls): given the calls it
# waits for and every call in flight, the awaited ones among them, each by member index, and the answer wait in seconds,
# it returns once every awaited call has ended or the answer wait has passed. A wait that stands in for the passing of
# time can tell from the calls in flight when the answer wait would have passed.
CallWait = Callable[[Mapping[int, Future[Any]], Mapping[int, Future[Any]], float], object]


def wait_for_calls(awaited: Mapping[int, Future[Any]], in_flight: Mapping[int, Future[Any]], seconds: float) -> None:
    """The ``CallWait`` of a group's allocation: wait for the ``awaited`` calls no longer than ``seconds``, on the real
    clock; ``in_flight`` is not needed for that."""
    if awaited:
        wait(list(awaited.values()), timeout=seconds)


# Seconds from the start of one refresh of a soft-joined queue slot to the start of the next while the attempt's
# artifacts upload. The lock helper drops an entry it has not heard from for more than STALE_THRESHOLD seconds. As long
# as each refresh returns within this period, three refreshes start in that time, so the entry can be dropped only after
# two refreshes in a row have failed; a refresh that takes longer delays the next one until it returns.
UPLOAD_HEARTBEAT_PERIOD = STALE_THRESHOLD // 3

# Caller-side patience for FIFO core allocation: three default leases.
# If a host's worst-case ETA exceeds this, the caller dequeues and rotates to
# another host rather than camping. The ETA already counts each queued request's
# own hold budget, so a test's budget changes the waits it causes, not anyone's
# patience; --ssh-host-rotation-patience-seconds sets it for a session. Capped well
# under the per-test pytest timeout so the caller can cycle through a few hosts
# before the test is killed.
DEFAULT_PATIENCE_SECONDS = 3 * lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS  # = 180

# Wall-clock deadline for acquiring a host + core allocation. A busy FIFO queue
# is transient (not a host failure), so the caller keeps rotating across hosts
# until this deadline elapses rather than giving up after a fixed attempt count.
# ~2.5h, capped under the overall suite budget.
DEFAULT_ACQUISITION_DEADLINE_SECONDS = 9000
# Backoff between host rotations when the whole fleet is momentarily busy, so a
# fully-busy fleet re-cycles at a bounded rate instead of hot-spinning.
HOST_ROTATION_BACKOFF_SECONDS = 1

# Short poll cadence for a near-front waiter. 1 s is the empirical FCFS hand-off
# floor (bounded by the SSH round-trip), so polling this fast near the front
# closes the per-hand-off idle gap without spending extra load for no gain.
# Must stay below POLL_PERIOD (FAST_POLL_PERIOD < POLL_PERIOD).
FAST_POLL_PERIOD = 1

# Post-lock commands (e.g. profile post-processing) run without a core lock and
# may legitimately take much longer than a locked capture; bound them at 15 min.
POST_LOCK_TIMEOUT_SECONDS = 900

# Pause between capture-artifact presence checks that could not complete, so a host
# that cannot be reached is not hammered with reconnects until the check's deadline.
PRESENCE_CHECK_RETRY_DELAY_SECONDS = 1.0

# What a presence check raises when it got no answer: the connection failed, the wait
# expired, or the check exited before finishing. A retry may still get one.
_PRESENCE_CHECK_FAILURES = (TransportInterruptedException, TimeoutException, RemoteExecutionException)

# Seconds allowed for finding out which declared capture artifacts a capture whose result was lost left behind, from
# when no such capture can still be running: its remote deadline, kill grace included, has passed and its result would
# have arrived (see ``Host._lost_result_presence``). That wait, and the check after it, may outlast the core lease, as
# the controller's wait for a result may: by the lease's expiry the capture's own remote deadline has stopped it and its
# command has killed what it left in its process group, its outputs are in a directory unique to the attempt, and a
# late release cannot unlock cores another caller has locked since.
ARTIFACT_PRESENCE_RECOVERY_SECONDS = 30

# Downloads attempted for a capture's artifacts. A download can be repeated, so one whose transfer failed is attempted
# again on a fresh connection; the capture itself never is.
COLLECTION_ATTEMPTS = 3

# Pause before another download attempt, so a host whose connection fails at once is not retried in a tight loop.
COLLECTION_RETRY_DELAY_SECONDS = 2.0

# What a download raises when its transfer failed, so another attempt on a fresh connection may succeed.
_TRANSFER_FAILURES = (
    TransportInterruptedException,
    RemoteFileTransferException,
    OSError,
    SSHException,
    EOFError,
    TimeoutException,
)

# What a lock helper call raises when it did not complete: its connection or RPC channel failed, the helper raised, or
# its answer could not be read. A channel that failed with its connection works again only over a fresh connection. A
# host whose deployed helper lacks a rendezvous check (LockHelperOutdatedError) is not among them: no call can succeed
# there until the helper is redeployed.
_LOCK_RPC_FAILURES = (RemoteExecutorError, SSHException, OSError, EOFError)

# Consecutive ports a multi-node group tries for its rendezvous, from a base port on. The group holds every core of its
# hosts, so no other capture runs there and a port is normally taken only by a process that outlived its job, a
# connection still closing or an unrelated service; a few candidates get past those. Each candidate is checked on the
# members while their cores are locked, so the bound stays small.
RENDEZVOUS_PORT_ATTEMPTS = 8

# Highest TCP port number.
_MAX_PORT = 65535

# Seconds a rendezvous check's lock helper call is allowed, beyond the check's own time on the host, to reach the host
# and for its answer to come back: the check itself gets its call's wait less this margin.
CHECK_RPC_MARGIN_SECONDS = 1.0

# Least wait a check made before a multi-node launch is given for its answer: its call's margin and a second for the
# check itself. A check that cannot be given it before its deadline is not sent.
_MIN_CHECK_WAIT_SECONDS = CHECK_RPC_MARGIN_SECONDS + 1.0

# Time allowed for the check of a host's weight-store files, from the start of the check to its answer. A healthy host
# answers in seconds: a store of 128 ranks and 40 outputs lists about 5,000 paths. A check still running after this long
# means the host or its file system has stopped responding. The host is then treated as one that failed to connect,
# instead of holding the claim forever. A connect cannot be cut short, so one that begins before the limit can end
# after it, at the limits of the connection itself.
FILE_CHECK_TIMEOUT_SECONDS = 120

# The check of a host's weight-store files is the first thing a test asks of a claimed host, and many workers can
# connect to one host at the same moment, which the host may refuse for a short while. A connection that cannot be made
# is therefore attempted up to this many times, within the time above. Each pause is the base, doubled for every pause
# before it, plus up to a second of random delay, so that workers do not return together.
FILE_CHECK_CONNECT_ATTEMPTS = 5
FILE_CHECK_CONNECT_BASE_DELAY_SECONDS = 1.0
# An attempt connects, starts the executor's server and waits for the answer. With less than this much of the time
# left, the check gives up instead of starting an attempt that cannot finish.
FILE_CHECK_MIN_ATTEMPT_SECONDS = 1.0

# Directories excluded from the upload archive to reduce transfer size.
UPLOAD_EXCLUDED_PATHS = ["artifacts", "metrics"]

# Seconds a member's connection attempt to the root's rendezvous endpoint waits for the root to answer: long enough for
# a lost connection request to be sent again twice, after 1 s and then 2 s more, and for the last one to be answered.
RENDEZVOUS_CONNECT_TIMEOUT_SECONDS = 4

# Seconds the root of a multi-node group listens on its rendezvous endpoint, at most, so that every other member can
# show it reaches the root there before any capture is launched: long enough for a member whose first attempt to
# connect failed to make a second, with a second for each attempt's call to reach the member and its answer to come
# back. It also bounds the whole check.
RENDEZVOUS_LISTEN_SECONDS = 2 * (RENDEZVOUS_CONNECT_TIMEOUT_SECONDS + 1)

# Least time left on a core lease in which a capture still fits: the shortest capture, its kill grace and its cleanup
# margin.
_SHORTEST_CAPTURE_HOLD_SECONDS = MIN_CAPTURE_SECONDS + KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS


def minimum_group_hold_budget(member_count: int) -> HoldBudgetMinimum:
    """The shortest hold budget in which a capture across ``member_count`` hosts can launch once their cores are
    committed.

    It adds to what a capture on one host needs (``MIN_HOLD_BUDGET_SECONDS``) what the launch spends before its capture
    (see ``SshHostGroup._member_launch_plans``): a rendezvous port check on every member, one after another, each given
    ``_MIN_CHECK_WAIT_SECONDS`` at least (its lock helper call's ``CHECK_RPC_MARGIN_SECONDS`` and a second for the
    check), and the reachability check's ``RENDEZVOUS_LISTEN_SECONDS``. It also allows for the commit round: the
    members commit their cores one after another, the lease that ends first being the first member's, so each member
    after the first takes up to ``COMMIT_ALLOWANCE_SECONDS`` more of that lease.

    Raises:
        ValueError: ``member_count`` is not positive.
    """
    if member_count < 1:
        raise ValueError(f"a group has at least one member, got {member_count}")
    port_checks_seconds = math.ceil(member_count * _MIN_CHECK_WAIT_SECONDS)
    commit_round_seconds = (member_count - 1) * COMMIT_ALLOWANCE_SECONDS
    return HoldBudgetMinimum(
        MIN_HOLD_BUDGET_SECONDS + RENDEZVOUS_LISTEN_SECONDS + port_checks_seconds + commit_round_seconds,
        f"for a capture across {member_count} hosts, the {MIN_HOLD_BUDGET_SECONDS}s a capture fits in on one host, "
        f"the {RENDEZVOUS_LISTEN_SECONDS}s check that every member reaches the rendezvous, "
        f"{_MIN_CHECK_WAIT_SECONDS:g}s for the rendezvous port check of each of the {member_count} members and "
        f"{COMMIT_ALLOWANCE_SECONDS}s for each member that commits its cores after the first",
    )


# Runtime variables the placement of a multi-node capture sets for each member: its cores, its LNC and its core reset,
# the rendezvous endpoint, and its place in the topology. A multi-node request may not set any of them: the request's
# variables reach every member's capture after the placement's, so its value would replace the placement's.
PLACEMENT_RESERVED_ENV: frozenset[str] = frozenset(
    {
        "NEURON_RT_VISIBLE_CORES",
        "NEURON_LOGICAL_NC_CONFIG",
        "NEURON_RT_RESET_CORES",
        "NEURON_RT_ROOT_COMM_ID",
        "NEURON_GLOBAL_TOPOID",
        "NEURON_GLOBAL_TOPOID0_HOST",
        NEURON_RT_ULTRASERVER_MODE,
    }
)

# Topology mode the runtime of every member of a multi-node group runs in, by the group's host count. A mode names the
# shape the hosts form together rather than their count, and every member of a group runs in the same one.
TOPOLOGY_MODE_BY_MEMBER_COUNT: Mapping[int, str] = MappingProxyType({4: "1"})

# Names of environment variables to forward from the local environment to the remote
# workload when they are set. Test configurations that depend on an optional runtime
# component add the variable that selects it here, so the workload runs against the same
# component as the local process.
ENV_PASSTHROUGH: set[str] = set()


def _neuron_runtime_env(
    visible_cores: str, lnc_config: int, root_endpoint: str, debug_output_dir: str, reset_cores: bool
) -> dict[str, str]:
    """Neuron runtime settings for one capture, followed by the forwarded variables that are set locally."""
    env = {
        "NEURON_RT_ENABLE_OCP": "1",
        "NEURON_RT_ENABLE_OCP_SATURATION": "1",
        "NEURON_RT_VISIBLE_CORES": visible_cores,
        "NEURON_LOGICAL_NC_CONFIG": str(lnc_config),
        "NEURON_RT_ROOT_COMM_ID": root_endpoint,
        "NEURON_RT_DEBUG_OUTPUT_DIR": debug_output_dir,
        # Avoid core reset between tests (overriding per-test default).
        "NEURON_RT_RESET_CORES": "1" if reset_cores else "0",
    }
    for name in sorted(ENV_PASSTHROUGH):
        value = os.environ.get(name)
        if value:
            env[name] = value
    return env


def _pre_launch_failure(request: InferenceExecutionRequest, cause: str) -> ExecutionFailed:
    """Failure of an attempt that holds its cores but launched no capture."""
    members = tuple(member.member_index for member in request.members)
    outcome = ExecutionOutcome(
        ExecutionPhase.PRE_LAUNCH, CompletionBasis.FAILED, cause, members, (), (), hold_budget=request.hold_budget
    )
    return ExecutionFailed(outcome)


def _capture_timeout_within(
    request: InferenceExecutionRequest, host_id: str, remaining: float, lease_name: str = "the core lease"
) -> CaptureTimeout:
    """The longest capture deadline whose duration, kill grace and cleanup margin fit in ``remaining`` seconds left on
    ``lease_name``.

    Raises:
        ExecutionFailed: In phase PRE_LAUNCH when not even the shortest capture fits.
    """
    try:
        return CaptureTimeout.within(remaining)
    except InsufficientCaptureBudgetError as e:
        raise _pre_launch_failure(
            request, f"[{host_id}] {remaining:.1f}s left on {lease_name} cannot fit a capture: {e}"
        ) from e


def _check_shortest_capture_fits(
    request: InferenceExecutionRequest, host_id: str, remaining: float, lease_name: str = "the core lease"
) -> None:
    """Refuse the launch unless the shortest capture, with its kill grace and cleanup margin, fits in ``remaining``
    seconds left on ``lease_name``; the deadline that would fit is not used (see ``_capture_timeout_within``).

    Raises:
        ExecutionFailed: In phase PRE_LAUNCH when not even the shortest capture fits.
    """
    _capture_timeout_within(request, host_id, remaining, lease_name)


def _ending_by_lock_expiry(capture_timeout: CaptureTimeout, lease: LeaseBudget) -> CaptureTimeout:
    """``capture_timeout``, its duration fixed on the host as the capture starts so that the capture, kill grace and
    cleanup margin included, ends by the lock's expiry (see ``CaptureTimeout``); a lock that does not expire on its own
    leaves the duration as planned."""
    return replace(capture_timeout, remote_expiry_epoch=lease.remote_expiry_epoch)


def _single_member_launch(plans: Sequence[MemberLaunchPlan], commands: Sequence[str]) -> tuple[MemberLaunchPlan, str]:
    """The launch plan and capture command of a single host, which launches exactly one member."""
    if len(plans) != 1 or len(commands) != 1:
        raise ValueError(f"a single host launches one member, got {len(plans)} plans and {len(commands)} commands")
    return plans[0], commands[0]


def _remote_deadline(plan: MemberLaunchPlan, launch_started_monotonic: float) -> float:
    """``time.monotonic()`` value by which the capture of ``plan``, whose launch began at ``launch_started_monotonic``,
    is stopped by its remote deadline, kill grace included."""
    return launch_started_monotonic + plan.capture_timeout.duration_seconds + plan.capture_timeout.kill_after_seconds


def _deadline_window(plan: MemberLaunchPlan, launch_started_monotonic: float) -> RemoteDeadlineWindow:
    """When the remote deadline of ``plan``'s capture, whose launch began at ``launch_started_monotonic``, can stop it,
    counted from that launch. The time the lease had left then is time the lock had left too: the lease's local
    deadline never falls after the lock's expiry (see ``CaptureTimeout.earliest_term_seconds``)."""
    timeout = plan.capture_timeout
    lease_left = plan.lease.remaining_seconds(launch_started_monotonic)
    return RemoteDeadlineWindow(timeout.duration_seconds, timeout.earliest_term_seconds(lease_left))


def _reported_capture_outcome(
    plan: MemberLaunchPlan, exit_code: int, stdout: str, stderr: str, started_monotonic: float
) -> MemberCaptureOutcome:
    """Outcome of a capture that reported ``exit_code``."""
    return MemberCaptureOutcome(
        member_index=plan.member_index,
        host_id=plan.host_id,
        kind=classify_exit_code(exit_code),
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        error=None,
        elapsed_seconds=time.monotonic() - started_monotonic,
        remote_deadline_monotonic=_remote_deadline(plan, started_monotonic),
        deadline_window=_deadline_window(plan, started_monotonic),
    )


def _unreported_capture_outcome(
    plan: MemberLaunchPlan,
    kind: MemberOutcomeKind,
    error: BaseException,
    started_monotonic: float,
    *,
    stdout: str = "",
    stderr: str = "",
) -> MemberCaptureOutcome:
    """Outcome of a capture that reported no exit status: its result was lost, or it was never sent, ``error`` being
    what kept it from being sent."""
    sent = kind is not MemberOutcomeKind.NOT_SUBMITTED
    return MemberCaptureOutcome(
        member_index=plan.member_index,
        host_id=plan.host_id,
        kind=kind,
        exit_code=None,
        stdout=stdout,
        stderr=stderr,
        error=str(error) or type(error).__name__,
        elapsed_seconds=time.monotonic() - started_monotonic,
        submission_error=None if sent else error,
        remote_deadline_monotonic=_remote_deadline(plan, started_monotonic) if sent else None,
    )


def _result_settled_by(outcome: MemberCaptureOutcome) -> float:
    """``time.monotonic()`` value by which the capture of ``outcome``, which was sent, has been stopped by its remote
    deadline and its result would have arrived: no later than the controller's wait for that result would have
    ended."""
    deadline = outcome.remote_deadline_monotonic
    assert deadline is not None, "a capture that was sent has a remote deadline"
    return deadline + RESPONSE_DELIVERY_ALLOWANCE_SECONDS


def _no_capture_ran(target_id: str, outcome: ExecutionOutcome) -> Exception:
    """The error an attempt raises when no member's capture ran.

    When each capture that was never sent could not be sent because the connection to its host, or the session it was
    to run in, could not be opened (``CommandNotSubmittedException``), it is the lowest-ranked such capture's error,
    attributed to its host (see ``tag_failed_host``) with every other member's outcome noted on it: the retry loop
    treats it as that host failing.
    When a capture was never sent for any other reason, as when the controller could not start the shell that runs it
    or build its command, no host is to blame and another attempt would fail the same way: the attempt fails in phase
    PRE_LAUNCH (``ExecutionFailed``), which ends the request. When every capture refused to start, no host failed: too
    little of each lease was left by the time its capture reached its host, and the retry loop tries again as for a
    busy host.
    """
    unsent = [member for member in outcome.member_outcomes if member.kind is MemberOutcomeKind.NOT_SUBMITTED]
    if not unsent:
        return CaptureStartRefused(target_id, outcome.primary_cause or "every capture refused to start")
    unopened: list[tuple[MemberCaptureOutcome, CommandNotSubmittedException]] = []
    for member in unsent:
        error = member.submission_error
        if not isinstance(error, CommandNotSubmittedException):
            failure = ExecutionFailed(
                replace(outcome, phase=ExecutionPhase.PRE_LAUNCH, primary_cause=member.describe())
            )
            failure.__cause__ = error
            return failure
        unopened.append((member, error))
    first, error = unopened[0]
    tag_failed_host(error, first.host_id)
    for member in outcome.member_outcomes:
        if member is not first:
            error.add_note(f"No capture ran on the other members either: {member.describe()}")
    return error


def _as_text(output: str | bytes | None) -> str:
    """Captured process output as text; the partial output an expired wait keeps may be bytes."""
    if output is None:
        return ""
    return output.decode(errors="replace") if isinstance(output, bytes) else output


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _one_line(error: BaseException) -> str:
    """``error`` as one line: an error that carries a remote traceback reads as its last line, the error raised there."""
    lines = [line.strip() for line in _error_text(error).splitlines() if line.strip()]
    return lines[-1]


def _error_line(error: BaseException) -> str:
    """``error``'s type, followed by its message as one line when it has one (see ``_one_line``)."""
    return _one_line(error) if str(error).strip() else type(error).__name__


def _failure_line(error: BaseException) -> str:
    """``error``'s type and the first line of its message, which for a failed upload, setup or command says what failed
    ahead of the output it carries."""
    message = error.args[0] if error.args and isinstance(error.args[0], str) else str(error)
    first = next((line.strip() for line in message.splitlines() if line.strip()), "")
    return f"{type(error).__name__}: {first}" if first else type(error).__name__


class MemberCollectionError(Exception):
    """Collecting the capture artifacts of members of a multi-node group failed.

    ``failures`` holds, in rank order, each such member's index and host and the error that ended its collection;
    ``__cause__`` is the first member's error.
    """

    def __init__(self, failures: Sequence[tuple[int, str, Exception]]) -> None:
        super().__init__(
            "; ".join(f"member {index} ({host_id}): {_error_text(error)}" for index, host_id, error in failures)
        )
        self.failures = tuple(failures)
        self.__cause__ = failures[0][2]


def _note_collection_failure(failure: ExecutionFailed, collection_error: Exception | None) -> None:
    """Note on ``failure`` that collecting the capture artifacts failed too, so that error is not lost."""
    if collection_error is not None:
        failure.add_note(f"Collecting the capture artifacts also failed: {_error_text(collection_error)}")


class _CoresLeftLocked(Exception):
    """Cores of this attempt's commit that a release the lock helper answered did not unlock while the attempt's lease
    on them was live, as under a lock an older lock helper wrote without an owner, which a release naming the attempt's
    entry cannot name (see ``CoreLockManager.release``). One release naming only the commit's lock expiry is sent for
    them first (see ``SshHost._release_by_expiry_alone``); ``still_locked`` are those it did not unlock, which stay
    locked until the lease expires, none when it unlocked them all. On a host locked through its trn-lockd no such
    release exists, and ``still_locked`` are all of them. Raised either way, so that the release that could not name
    their lock is counted as failed."""

    def __init__(self, message: str, still_locked: Sequence[int]) -> None:
        super().__init__(message)
        self.still_locked = tuple(still_locked)


def _files_to_collect(member: MemberExecutionSpec, capture: MemberCaptureOutcome) -> list[str]:
    """The files to collect from ``member``: those its selection picks from the output its capture reported.

    A capture that reported no exit status kept at most part of its output, too little to pick its outputs from, so
    its declared capture artifacts are collected in their place, along with what the selection picks without any
    output.
    """
    if capture.exit_code is not None:
        return member.files_to_copy(capture.stdout)
    return sorted(set(member.files_to_copy("")) | member.required_capture_artifacts.required)


def select_poll_base(position: int | None, *, fast: int = FAST_POLL_PERIOD, slow: int = POLL_PERIOD) -> int:
    """Return the poll-loop sleep base for a queued caller.

    A caller at or one slot from the front of the queue (``position <= 1``)
    polls at the short ``fast`` cadence so it commits its reserved block
    within ~1 s of a hand-off instead of waiting a full slow poll cycle; any
    deeper position (or an unknown position) uses the normal ``slow`` cadence.
    The ``fast``/``slow`` arguments are injectable so callers can pass a
    customized slow period.
    """
    if position is not None and position <= 1:
        return fast
    return slow


def _helper_rejected_argument(error: Exception) -> bool:
    """Whether a lock helper call failed because the deployed helper does not accept one of its arguments.

    An older helper raises ``TypeError: ... got an unexpected keyword argument`` for
    a keyword it does not know, before the call does anything; the client only sees
    that text in the error message.
    """
    return "unexpected keyword argument" in str(error)


def should_rotate(worst_case_eta: int | None, draining: bool, patience_seconds: int) -> bool:
    """Pure predicate: should a queued caller abandon this host and rotate away?

    Returns True only for a non-draining caller whose worst-case ETA exceeds
    ``patience_seconds``. Negative patience disables rotation i.e. would always return negative guaidance.
    A draining host never triggers rotation (ETA is meaningless mid-drain, so the caller stays and keeps probing),
    and a missing ETA is treated as "stay". Kept pure/host-free for unit testing.
    """
    return (not draining) and worst_case_eta is not None and worst_case_eta > patience_seconds and patience_seconds > 0


def _rendezvous_port_candidates(base_port: int, max_attempts: int) -> range:
    """The ports a search from ``base_port`` tries: ``max_attempts`` consecutive ports, cut short at the highest port.

    Raises:
        ValueError: ``base_port`` is not a port number, or ``max_attempts`` is not positive.
    """
    if not 0 < base_port <= _MAX_PORT:
        raise ValueError(f"{base_port} is not a port number")
    if max_attempts < 1:
        raise ValueError(f"a port search needs at least one attempt, got {max_attempts}")
    return range(base_port, min(base_port + max_attempts, _MAX_PORT + 1))


def select_common_port(
    base_port: int, is_free: Callable[[int], bool], *, max_attempts: int = RENDEZVOUS_PORT_ATTEMPTS
) -> int | None:
    """Return the first port from ``base_port`` on that ``is_free`` reports free, or None when none of those tried is.

    Ports are tried in increasing order, up to ``max_attempts`` of them and none past 65535. ``is_free`` is asked
    about each port tried once, and about no port after the first one it reports free.

    Raises:
        ValueError: ``base_port`` is not a port number, or ``max_attempts`` is not positive; no port is tried.
    """
    for port in _rendezvous_port_candidates(base_port, max_attempts):
        if is_free(port):
            return port
    return None


def _check_wait(control_timeout: float, deadline_monotonic: float | None) -> float | None:
    """The wait a check sent now is given for its answer: ``control_timeout``, the wait of a control command, cut short
    at ``deadline_monotonic`` (a ``time.monotonic()`` value) when one is given. None when that leaves less than
    ``_MIN_CHECK_WAIT_SECONDS``: the check is then not sent."""
    if deadline_monotonic is None:
        return control_timeout
    wait = min(control_timeout, deadline_monotonic - time.monotonic())
    return wait if wait >= _MIN_CHECK_WAIT_SECONDS else None


class _AddressNotAssignable(Exception):
    """A port-bind check found that the address it binds is not an address of the host it ran on, so no port can be
    bound on that address there, now or later."""

    def __init__(self, host_id: str, address: str, detail: str) -> None:
        super().__init__(f"[{host_id}] {address} is not an address of this host: {detail}")
        self.host_id = host_id
        self.address = address
        self.detail = detail


class RendezvousCheckInconclusive(RendezvousPortExhausted):
    """Raised when the check that every member of a multi-node group reaches the root's rendezvous endpoint could not
    tell whether they do: a lock helper call of the check got no answer, raised or did not finish in time, or the root
    could not listen because the port was taken after it was checked.

    Like a port that cannot be bound, this is contention, not a host failure and not a reason to rule the deployment
    out: nothing was launched, the hosts stay eligible, and the retry loop backs off and tries again. ``host_id``
    identifies the group by its primary member and ``ports`` holds the one port the check was for.
    """

    def __init__(self, host_id: str, port: int, detail: str) -> None:
        QueuePatienceRotation.__init__(
            self,
            f"[{host_id}] could not tell whether every member of the group reaches the rendezvous on port {port}: "
            f"{detail}; no capture was launched",
        )
        self.host_id = host_id
        self.ports = range(port, port + 1)
        self.detail = detail


@dataclass(frozen=True)
class _PreLaunchRotation:
    """A kind of attempt that held its cores and launched no capture, which the retry loop tries again as for a busy
    host: ``error_type`` is what the attempt raises, ``label`` names the kind and ``metric`` counts such attempts."""

    error_type: type[QueuePatienceRotation]
    label: str
    metric: str


# Unlike a busy queue, an attempt of these kinds can fail the same way every time, as with a hold budget, an address or
# a host the launch cannot use, so each is warned about and counted apart. A subclass comes before the class it derives
# from.
_PRE_LAUNCH_ROTATIONS = (
    _PreLaunchRotation(
        RendezvousCheckInconclusive,
        "rendezvous check inconclusive",
        MetricName.RENDEZVOUS_CHECK_INCONCLUSIVE_ROTATION_COUNT,
    ),
    _PreLaunchRotation(
        RendezvousPortExhausted, "no rendezvous port free", MetricName.RENDEZVOUS_PORT_EXHAUSTED_ROTATION_COUNT
    ),
    _PreLaunchRotation(CaptureStartRefused, "capture start refused", MetricName.CAPTURE_START_REFUSED_ROTATION_COUNT),
)


def _pre_launch_rotation(error: QueuePatienceRotation) -> _PreLaunchRotation | None:
    """The kind of attempt that held its cores and launched no capture ``error`` reports, or None for a busy queue."""
    return next((kind for kind in _PRE_LAUNCH_ROTATIONS if isinstance(error, kind.error_type)), None)


def _is_ipv6_literal(address: str) -> bool:
    """Whether ``address`` is an IPv6 address literal; a host name is not."""
    try:
        return ipaddress.ip_address(address).version == 6
    except ValueError:
        return False


def _wildcard_address_like(address: str) -> str:
    """The wildcard bind address of ``address``'s family: ``::`` for an IPv6 literal, else ``0.0.0.0``. A host name
    counts as IPv4."""
    return "::" if _is_ipv6_literal(address) else "0.0.0.0"


def _endpoint(address: str, port: int) -> str:
    """``address:port``, with an IPv6 literal in brackets so its own colons do not run into the port's."""
    return f"[{address}]:{port}" if _is_ipv6_literal(address) else f"{address}:{port}"


def _run_local_neuron_ls_json(neuron_ls_path: str, timeout: float) -> "subprocess.CompletedProcess[str]":
    """Run local neuron-ls with the newest supported JSON flag, falling back to the legacy one when
    the installed neuron-ls rejects it. Returns the first JSON-producing run, or the last attempt so
    the caller can report the error.

    Acceptance tests the payload shape, not the exit code: an old neuron-ls prints ``unknown flag``
    to stdout, so a rejected attempt can otherwise masquerade as output.
    """
    newest, *older = NEURON_LS_JSON_ARGS
    result = subprocess.run([neuron_ls_path, *newest], capture_output=True, text=True, timeout=timeout)
    for args in older:
        if result.returncode == 0 and looks_like_json(result.stdout):
            break
        result = subprocess.run([neuron_ls_path, *args], capture_output=True, text=True, timeout=timeout)
    return result


@functools.lru_cache(maxsize=1)
def _run_neuron_ls(neuron_installation_path: str) -> list[NeuronDeviceInfo] | None:
    """Run neuron-ls with JSON output and return the parsed devices, or None on failure."""
    try:
        neuron_ls_path = (
            os.path.join(neuron_installation_path, "neuron-ls")
            if not neuron_installation_path.endswith("neuron-ls")
            else neuron_installation_path
        )
        if not os.path.isfile(neuron_ls_path):
            return None
        result = _run_local_neuron_ls_json(neuron_ls_path, timeout=10)
        if result.returncode == 0:
            devices = NeuronLsReport.from_stdout(result.stdout).devices
            if devices:
                return devices
        return None
    except Exception:
        return None


def detect_local_neuron_devices(neuron_installation_path: str) -> bool:
    """Check if local Neuron devices are available via neuron-ls.

    Returns False gracefully if neuron-ls is not installed, times out, or finds no devices.
    """
    return _run_neuron_ls(neuron_installation_path) is not None


def detect_local_platform(neuron_installation_path: str) -> Platforms | None:
    """Detect the local Neuron platform type from neuron-ls instance_type.

    Returns the Platforms enum value, or None if detection fails.
    """
    data = _run_neuron_ls(neuron_installation_path)
    if not data:
        return None

    instance_type = data[0].instance_type
    # instance_type is e.g. "trn2.48xlarge" or "trn3pds.48xlarge" — extract "trn" + digits
    match = re.match(r"(trn\d+)", instance_type)
    if not match:
        logging.warning(f"Unknown platform from instance_type '{instance_type}', cannot auto-detect")
        return None
    try:
        return Platforms(match.group(1))
    except ValueError:
        logging.warning(f"Unknown platform from instance_type '{instance_type}', cannot auto-detect")
        return None


# Default directory on a host under which each test run's working directory is created.
REMOTE_TESTS_BASE_PATH = "/tmp/neuronx-cc/tests"

# Seconds allowed for installing a run's wheels into its virtual environment.
WHEEL_INSTALL_TIMEOUT_SECONDS = 600

# The .pth file of a run's virtual environment that lists its setup's package directories.
_PACKAGE_DIRS_PTH = "remote_setup_package_dirs.pth"
# Run by the interpreter of a run's virtual environment with the environment's bin directory, the name of the .pth file
# and the package directories: lists the directories, in order, in that file of the environment's site-packages, and
# links each entry of a directory's bin into the environment's bin unless the name is taken, the first directory's
# entry winning.
_PACKAGE_DIRS_SCRIPT = """\
import os
import sys
import sysconfig

bin_dir, pth_name, *directories = sys.argv[1:]
with open(os.path.join(sysconfig.get_path("purelib"), pth_name), "w") as pth:
    pth.writelines(f"{directory}\\n" for directory in directories)
for directory in directories:
    programs = os.path.join(directory, "bin")
    for name in sorted(os.listdir(programs)) if os.path.isdir(programs) else ():
        link = os.path.join(bin_dir, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(programs, name), link)
"""

# A working directory name starts with an ASCII letter, digit or '_' and goes on with those, '.', '+' or '-'. It is one
# path component, neither '.' nor '..' nor an option, and a plain word to a shell: it expands to nothing else wherever the
# host's commands use it.
_WORKING_DIR_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+-]*")


@dataclass(frozen=True)
class RemoteSetup:
    """How a host is prepared for one test run, beyond uploading the run's files.

    ``working_dir_name`` names the run's working directory under the host's base path; None draws a fresh unique name
    (see ``unique_remote_dir_name``). A directory already of a chosen name is removed before the upload, so the name is
    limited to ASCII letters, digits, '_', '.', '+' and '-', and may not start with '.' or '-'.
    ``system_site_packages`` gives the run's virtual environment the packages installed for the host's own interpreter.
    ``wheels`` are the wheels, as paths relative to the uploaded directory, installed into that environment without
    their dependencies and without a package index. ``package_dirs`` are absolute directories of the host whose packages
    the environment sees after its own and ahead of the interpreter's: the setup fails, before it installs the wheels,
    unless each exists, and lists them, in their order, in a ``.pth`` file of the environment's site-packages, then links
    each entry of a directory's ``bin`` into the environment's ``bin`` unless that name is taken there.

    Raises:
        ValueError: ``working_dir_name`` is longer than ``MAX_PATH_COMPONENT_LENGTH`` bytes or holds anything but the
            characters above, which also rules out an empty name, ``.``, ``..`` and a path; or a wheel is absolute, has a
            ``..`` component or names the uploaded directory itself; or a package directory is relative, has a ``..``
            component or holds a line break.
    """

    working_dir_name: str | None = None
    system_site_packages: bool = False
    wheels: tuple[str, ...] = ()
    package_dirs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        name = self.working_dir_name
        if name is not None and (
            len(name.encode()) > MAX_PATH_COMPONENT_LENGTH or _WORKING_DIR_NAME.fullmatch(name) is None
        ):
            raise ValueError(
                f"working_dir_name must be one path component of at most {MAX_PATH_COMPONENT_LENGTH} bytes made of "
                "ASCII letters, digits, '_', '.', '+' and '-', and not starting with '.' or '-', "
                f"got {name!r}"
            )
        wheels = tuple(self.wheels)
        for wheel in wheels:
            if posixpath.isabs(wheel) or ".." in wheel.split("/") or posixpath.normpath(wheel) == ".":
                raise ValueError(
                    "wheels must be paths inside the uploaded directory (relative, with no '..' component, naming a "
                    f"file), got {wheel!r}"
                )
        object.__setattr__(self, "wheels", wheels)
        package_dirs = tuple(self.package_dirs)
        for directory in package_dirs:
            # A line break would split the directory's line of the .pth file.
            if not posixpath.isabs(directory) or ".." in directory.split("/") or "\n" in directory or "\r" in directory:
                raise ValueError(
                    f"package_dirs must be absolute paths with no '..' component and no line break, got {directory!r}"
                )
        object.__setattr__(self, "package_dirs", package_dirs)


class Host(ABC):
    def execute_command(
        self,
        command: str,
        target_directory: str,
        collector: IMetricsCollector,
        collective_ranks: int,
        lnc_config: int,
        do_copy_artifacts: bool = False,
        get_list_of_files_to_copy: Callable[[str], list[str]] | None = None,
        post_lock_command: str | None = None,
        skip_core_reset: bool = False,
    ) -> str | None:
        run_exception = None
        stdout = ""

        with self.get_core_allocation(
            collective_ranks=collective_ranks, lnc_config=lnc_config, collector=collector
        ) as core_allocation:
            with collector.timer(MetricName.CORE_LOCK_HOLD_TIME):
                unique_port = self._get_unique_collectives_port(core_allocation.logical_core_ids[0])
                reset_cores = (not skip_core_reset) or core_allocation.should_reset_cores
                neuron_env = self._build_neuron_env(
                    core_allocation,
                    lnc_config,
                    unique_port,
                    self._get_debug_output_dir(target_directory),
                    reset_cores,
                )

                neuron_env.update(self._setup_neuron_tags())
                try:
                    stdout = self._run_command(command, target_directory, neuron_env, collector)
                except Exception as e:
                    run_exception = e
                    core_allocation.clean_exit = False

        if not run_exception and post_lock_command:
            if self._should_run_post_lock():
                post_lock_stdout = self._run_post_lock_command(post_lock_command, target_directory, collector)
                stdout = stdout + "\n" + post_lock_stdout
            else:
                logging.error("Skipping post-lock commands: host is draining")

        artifact_path = None
        if do_copy_artifacts:
            try:
                artifact_path = self._collect_artifacts(target_directory, stdout, get_list_of_files_to_copy, collector)
            except Exception:
                if run_exception:
                    logging.warning("Failed to collect artifacts after command failure", exc_info=True)
                else:
                    raise

        if run_exception:
            raise run_exception

        return artifact_path

    def execute_inference(
        self,
        request: InferenceExecutionRequest,
        render_member: Callable[[MemberLaunchPlan], str],
        collector: IMetricsCollector,
    ) -> str:
        """Run ``request``'s capture on cores locked for its hold budget, then process and collect its artifacts.

        The capture is submitted once per member while the cores are locked (see ``_run_capture_phase``). Leaving
        the allocation releases the cores, or withholds their release when a capture whose result was lost may still
        be running, or when the capture phase was ended, as by an interrupt, between the launch and the decision on
        its outcome, before anything else runs: a remote member's cores then stay locked until their lease expires,
        while a local host frees its cores anyway, its locks having no expiry. A completed capture's post-lock
        processing then runs, unless the host is draining, which skips it without failing the request. The
        artifacts are collected whatever the outcome, a failed transfer being retried; nothing here runs the
        capture again.

        Returns:
            The local directory the artifacts were collected into.

        Raises:
            ExecutionFailed: The capture did not complete, in the phase that decided it and with any collection
                failure noted; or it completed, but its post-lock processing (phase POST_LOCK) or the collection
                (phase ARTIFACT_COLLECTION) failed. The capture may have run, so the failure is final for the
                request. Or, in phase PRE_LAUNCH, no capture ran, and one was never sent for a reason of the
                controller's own, which another attempt would meet too; the cores were released.
            CaptureStartRefused: No capture ran: every one refused to start. The cores were released and nothing was
                collected; the request can be tried again.
            Exception: Whatever allocating the cores raises; nothing was launched. Or, when no capture ran and one
                was never sent because the connection to its host, or the session it was to run in, could not be
                opened, that ``CommandNotSubmittedException``, attributed to its host; the cores were released and
                nothing was collected.
            BaseException: An interrupt, as ``KeyboardInterrupt`` or a test timeout's failure, or any other exception
                that ended the capture phase between the launch and the decision on its outcome, raised unchanged and
                tagged so that the retry loop never sends the capture again (see ``capture_may_have_run``). Every
                member's release was withheld, which leaves a remote member's cores locked until their lease expires (a
                local host frees its cores, its locks having no expiry), and nothing was processed or collected.
        """
        with self.get_core_allocation(
            collector=collector,
            collective_ranks=request.collective_ranks,
            lnc_config=request.lnc_config,
            hold_budget_seconds=request.hold_budget.effective_seconds,
        ) as allocation:
            with collector.timer(MetricName.CORE_LOCK_HOLD_TIME):
                outcome = self._run_capture_phase(request, render_member, allocation, collector)
        # The cores are released, or deliberately left locked until their lease expires: nothing below holds them.
        post_lock_error = self._run_post_lock_phase(request, collector) if outcome.completed else None
        artifact_dir, collection_error = self._collect_phase(request, outcome, collector)
        if not outcome.completed:
            failure = ExecutionFailed(outcome)
            _note_collection_failure(failure, collection_error)
            raise failure
        if post_lock_error is not None:
            cause = (
                f"[{self.get_host_id()}] post-lock processing failed after the capture completed: "
                f"{_error_text(post_lock_error)}"
            )
            failure = ExecutionFailed(replace(outcome, phase=ExecutionPhase.POST_LOCK, primary_cause=cause))
            _note_collection_failure(failure, collection_error)
            raise failure from post_lock_error
        if collection_error is not None:
            cause = f"[{self.get_host_id()}] collecting the capture artifacts failed: {_error_text(collection_error)}"
            raise ExecutionFailed(
                replace(outcome, phase=ExecutionPhase.ARTIFACT_COLLECTION, primary_cause=cause)
            ) from collection_error
        assert artifact_dir is not None, "a collection that reported no error returns its directory"
        return artifact_dir

    def _run_post_lock_phase(
        self, request: InferenceExecutionRequest, collector: IMetricsCollector
    ) -> Exception | None:
        """Run each member's post-lock profile processing, once the cores are released, and return the first failure.

        Nothing runs when no member has a post-lock command, nor when the host is draining: the drain skips the
        processing without failing the request. A command that fails, or cannot be run, is returned instead of being
        raised, once the other members' commands ran.
        """
        commands: list[tuple[int, str]] = []
        for member in request.members:
            command = member.post_lock_command
            if command:
                commands.append((member.member_index, command))
        if not commands:
            return None
        if not self._should_run_post_lock():
            logging.error(f"[{self.get_host_id()}] Skipping post-lock commands: host is draining")
            return None
        error: Exception | None = None
        for member_index, command in commands:
            try:
                self._run_post_lock_command(command, request.target_directory, collector)
            except Exception as e:
                logging.error(f"[{self.get_host_id()}] Post-lock processing of member {member_index} failed: {e}")
                if error is None:
                    error = e
        return error

    def _collect_phase(
        self, request: InferenceExecutionRequest, outcome: ExecutionOutcome, collector: IMetricsCollector
    ) -> tuple[str | None, Exception | None]:
        """Collect the capture's artifacts into the local artifact directory, whatever the outcome.

        A capture that failed still leaves its diagnostics. A download whose transfer failed is attempted again (see
        ``_collect_with_retries``). Errors are returned, not raised.

        Returns:
            The local artifact directory and None, or None and the error that ended the collection.
        """
        return self._collect_with_retries(lambda: self._collect_capture_artifacts(request, outcome, collector))

    def _collect_with_retries(self, collect: Callable[[], str]) -> tuple[str | None, Exception | None]:
        """Run ``collect``, a download from this host that returns the local directory it downloaded into.

        A download whose transfer failed is attempted again after a reconnect and a short pause, up to
        ``COLLECTION_ATTEMPTS`` attempts in all; any other error ends the collection at once. Errors are returned, not
        raised.

        Returns:
            The local directory and None, or None and the error that ended the collection.
        """
        host_id = self.get_host_id()
        transfer_error: Exception | None = None
        for attempt in range(1, COLLECTION_ATTEMPTS + 1):
            if transfer_error is not None:
                try:
                    self._reconnect()
                except Exception as reconnect_error:  # noqa: BLE001
                    logging.warning(
                        f"[{host_id}] Reconnect before collecting the artifacts again failed: {reconnect_error}"
                    )
                time.sleep(COLLECTION_RETRY_DELAY_SECONDS)
            try:
                return collect(), None
            except _TRANSFER_FAILURES as e:
                logging.warning(
                    f"[{host_id}] Collecting the capture artifacts failed on attempt {attempt} of "
                    f"{COLLECTION_ATTEMPTS}: {e}"
                )
                transfer_error = e
            except Exception as e:
                logging.error(f"[{host_id}] Collecting the capture artifacts failed: {e}", exc_info=True)
                return None, e
        logging.error(f"[{host_id}] Gave up collecting the capture artifacts after {COLLECTION_ATTEMPTS} attempts")
        return None, transfer_error

    def _collect_capture_artifacts(
        self, request: InferenceExecutionRequest, outcome: ExecutionOutcome, collector: IMetricsCollector
    ) -> str:
        """Collect the artifacts of this host's one member into the local artifact directory, once, and return it."""
        (member,) = request.members
        (capture,) = outcome.member_outcomes
        files = _files_to_collect(member, capture)
        return self._collect_artifacts(request.target_directory, capture.stdout, lambda _stdout: files, collector)

    def _run_capture_phase(
        self,
        request: InferenceExecutionRequest,
        render_member: Callable[[MemberLaunchPlan], str],
        allocation: CoreAllocation,
        collector: IMetricsCollector,
    ) -> ExecutionOutcome:
        """Run every member's capture on ``allocation``'s committed cores and decide whether the capture completed.

        Runs while the cores are locked. ``render_member`` renders each member's capture from its launch plan, and each
        capture is submitted exactly once. As it starts, each capture cuts its planned deadline on its host so that it
        ends before the member's lock expires there (see ``CaptureTimeout``); a local lock, which never expires, runs
        it for the planned duration.
        When results were lost, every member's capture ran and none reported a failure, the declared capture
        artifacts of every member whose result was lost are checked once no such capture can still be running, for up
        to ``ARTIFACT_PRESENCE_RECOVERY_SECONDS`` (see ``_lost_result_presence``); finding all of them completes the
        capture without its exit status. A member whose result was lost and not recovered may still be running, so its
        allocation's release is withheld and its cores stay locked until their lease expires. Every other member's
        cores, a capture that never ran included, are released when the allocation ends: as an unclean exit when the
        member's capture ran and did not succeed (a lost result recovered from its artifacts included), so that the
        lock helper drops the cores' lnc history and the next holder resets them.

        Between the launch and that decision the phase can also be ended by an exception it does not turn into an
        outcome: an interrupt of the controller or a test timeout, as while a capture runs or while a lost result
        waits for its remote deadline. A capture sent may then still be running, and only its remote deadline stops
        it, so every member's release is withheld, which leaves a remote member's cores locked until their lease
        expires (a local host frees its cores anyway, its locks having no expiry). The exception is raised unchanged,
        tagged so that the retry loop never sends the capture again, whatever its type (see
        ``capture_may_have_run``); nothing signals the captures. An exception raised before the launch, as while the
        rendezvous is checked or a capture is rendered, leaves every member's cores to be released.

        Records ``CAPTURE_LEASE_HEADROOM_TIME`` (the time left on the lease that ends first, when the phase
        ends), ``ARTIFACT_PRESENCE_RECOVERY_COUNT`` and ``MEMBER_CAPTURE_FAILURE_COUNT`` on ``collector``.
        None of them is recorded when the phase ends before the decision.

        Raises:
            ExecutionFailed: In phase PRE_LAUNCH when no capture fits in the time left, nothing being submitted, or
                when no capture ran and one was never sent for a reason of the controller's own (see
                ``_no_capture_ran``).
            CaptureStartRefused: Every member's capture refused to start, so none ran.
            CommandNotSubmittedException: No capture ran and one was never sent because the connection to its host,
                or the session it was to run in, could not be opened; attributed to its host (see
                ``_no_capture_ran``).
            BaseException: Whatever ended the phase between the launch and the decision, as ``KeyboardInterrupt``,
                raised unchanged and tagged (see ``capture_may_have_run``) once every member's release was withheld;
                a local host frees its cores even so.
        """
        plans = self._member_launch_plans(request, allocation, time.monotonic())
        commands = tuple(render_member(plan) for plan in plans)
        member_allocations = (
            allocation.member_allocations
            if isinstance(allocation, GroupCoreAllocation) and allocation.member_allocations
            else (allocation,)
        )
        try:
            outcomes = self._launch_members(plans, commands, request, collector)
            outcome = resolve_execution_outcome(
                outcomes,
                {member.member_index: member.required_capture_artifacts for member in request.members},
                self._lost_result_presence(request, outcomes),
                hold_budget=request.hold_budget,
            )
            for index in outcome.unconfirmed_members:
                member_allocations[index].withhold_release()
            for member in outcome.member_outcomes:
                # A capture that ran and did not succeed may have left the runtime's state on its cores (a killed or
                # crashed process leaks its DMA queues): its release says so, and the next holder resets the cores.
                if member.kind is not MemberOutcomeKind.SUCCEEDED and not member.kind.did_not_run:
                    member_allocations[member.member_index].clean_exit = False
        except BaseException as error:
            # No outcome was decided, and a capture sent may run until its remote deadline, which nothing here can
            # bring forward: every member's release is withheld, so a remote member keeps its cores until their lease
            # expires (a local host frees them, its locks having no expiry). Withheld before anything else, so a second
            # interrupt cannot skip it. Tagged, so that no error, of whatever type, sends the capture again.
            allocation.withhold_release()
            for member_allocation in member_allocations:
                member_allocation.clean_exit = False
            tag_capture_may_have_run(error)
            logging.error(
                f"[{self.get_host_id()}] Capture phase ended before its outcome was decided; a capture sent may still "
                f"be running, so every member's release is withheld: {_error_line(error)}"
            )
            raise

        now = time.monotonic()
        # Measured on the controller's count of the time left on each lease, which ends before the lock does on its
        # host: a capture is cut to the lock itself, so after a slow commit one that legitimately uses its lock ends
        # after that count and records 0.
        collector.record_timer(
            MetricName.CAPTURE_LEASE_HEADROOM_TIME, min(plan.lease.remaining_seconds(now) for plan in plans)
        )
        recovered = outcome.basis is CompletionBasis.RECOVERED_ARTIFACT_PRESENCE
        collector.record_metric(MetricName.ARTIFACT_PRESENCE_RECOVERY_COUNT, 1 if recovered else 0, "Count")
        collector.record_metric(
            MetricName.MEMBER_CAPTURE_FAILURE_COUNT,
            len(outcome.affected_members) - len(outcome.recovered_members),
            "Count",
        )
        if outcome.nothing_ran:
            error = _no_capture_ran(self.get_host_id(), outcome)
            if isinstance(error, ExecutionFailed):
                logging.error(
                    f"[{self.get_host_id()}] No capture ran ({error.outcome.primary_cause}); the cores are released "
                    "and the request fails, as another attempt would"
                )
            else:
                logging.warning(
                    f"[{self.get_host_id()}] No capture ran ({outcome.primary_cause}); the cores are released and "
                    "the request can be tried again"
                )
            raise error
        if recovered:
            logging.warning(
                f"[{self.get_host_id()}] Capture results were lost, but every declared capture artifact is "
                f"present; the capture counts as completed"
            )
        elif not outcome.completed:
            logging.error(
                f"[{self.get_host_id()}] Capture did not complete ({outcome.basis.value}, decided in phase "
                f"{outcome.phase.value}): {outcome.primary_cause}"
            )
        return outcome

    def _lost_result_presence(
        self, request: InferenceExecutionRequest, outcomes: Sequence[MemberCaptureOutcome]
    ) -> dict[int, frozenset[str] | None]:
        """Declared capture artifacts found for each member whose result was lost, when they may stand in for it.

        Nothing is checked unless a result was lost and no member reported a failure: a reported failure is
        never masked by the files it left behind. A capture whose result was lost may still be running, and only its
        remote deadline is sure to stop it, so its artifacts are not judged before then: the check waits until the
        latest such deadline, kill grace included, has passed and the results would have arrived
        (``RESPONSE_DELIVERY_ALLOWANCE_SECONDS`` later), then checks each member once, without polling for a missing
        artifact to appear. Every member's check ends by one deadline, ``ARTIFACT_PRESENCE_RECOVERY_SECONDS`` after
        that wait (see ``_presence_of_lost_results``).
        """
        verdict = recovery_eligibility(outcomes)
        if not verdict.eligible:
            return {}
        lost = [outcome for outcome in outcomes if outcome.member_index in verdict.affected_members]
        wait = max(_result_settled_by(outcome) for outcome in lost) - time.monotonic()
        if wait > 0:
            hosts = ", ".join(dict.fromkeys(outcome.host_id for outcome in lost))
            logging.warning(
                f"[{self.get_host_id()}] {verdict.reason}; the capture may still be running on {hosts}: waiting "
                f"{wait:.1f}s for its remote deadline before checking the declared capture artifacts"
            )
            time.sleep(wait)
        else:
            logging.warning(f"[{self.get_host_id()}] {verdict.reason}; checking the declared capture artifacts")
        deadline = time.monotonic() + ARTIFACT_PRESENCE_RECOVERY_SECONDS
        return self._presence_of_lost_results(request, verdict.affected_members, deadline)

    def _presence_of_lost_results(
        self, request: InferenceExecutionRequest, member_indices: Sequence[int], deadline_monotonic: float
    ) -> dict[int, frozenset[str] | None]:
        """Declared capture artifacts of each member in ``member_indices`` found on this host, which runs every member,
        checked one member after another until ``deadline_monotonic`` (see ``_member_presence``)."""
        return {index: self._member_presence(request, index, deadline_monotonic) for index in member_indices}

    def _member_presence(
        self, request: InferenceExecutionRequest, member_index: int, deadline_monotonic: float
    ) -> frozenset[str] | None:
        """Declared capture artifacts of ``request``'s member ``member_index`` that this host, which ran its capture,
        holds; None when that could not be established by ``deadline_monotonic``, a check that failed unexpectedly
        included."""
        try:
            return self._present_capture_artifacts(
                request.target_directory, request.members[member_index].required_capture_artifacts, deadline_monotonic
            )
        except Exception:
            logging.exception(
                f"[{self.get_host_id()}] Checking the capture artifacts of member {member_index} failed; "
                f"their presence is unknown"
            )
            return None

    def _member_launch_plans(
        self, request: InferenceExecutionRequest, allocation: CoreAllocation, now: float
    ) -> tuple[MemberLaunchPlan, ...]:
        """Plan this host's capture: one member running every rank of ``request`` on ``allocation``'s cores.

        The deadline is the longest capture that fits, with its kill grace and cleanup margin, in the lease's hold
        window. When the lock expires on the host's clock, the capture fixes its duration on the host as it starts,
        from the time left until that expiry and never longer than planned (see ``CaptureTimeout``): it ends inside
        the lock however long the commit took to answer and the capture took to reach the host, and that time is
        taken from it there, once, rather than also from the plan. A lock with no expiry of its own runs the capture
        for the planned duration. The time left on the lease at ``now`` (a ``time.monotonic()`` value), as the
        controller counts it, only decides whether the shortest capture can still start. The ranks rendezvous on this
        host, on a port derived from the first allocated core.

        Raises:
            ExecutionFailed: In phase PRE_LAUNCH when the allocation carries no lease, or the time left on it
                cannot fit the shortest capture with its kill grace and cleanup margin.
            ValueError: ``request`` has more than one member; a single host runs one.
        """
        host_id = self.get_host_id()
        if len(request.members) != 1:
            raise ValueError(f"[{host_id}] a single host runs one member, but the request has {len(request.members)}")
        lease = allocation.lease
        if lease is None:
            raise _pre_launch_failure(
                request, f"[{host_id}] the allocation carries no lease, so no capture deadline can be set"
            )
        # The controller's count of the time left never ends after the lock does; too little of it for the shortest
        # capture refuses the launch before anything is sent.
        _check_shortest_capture_fits(request, host_id, lease.remaining_seconds(now))
        # The plan is the cap the capture's host cuts to what the lock has left as it starts. It cannot fail once the
        # check above passed: a capture that fits in some time fits in any longer one, and no lease has more time left
        # than its hold window, since its count ends at most a hold window after the poll that committed the cores.
        capture_timeout = _ending_by_lock_expiry(CaptureTimeout.within(lease.hold_seconds), lease)
        (member,) = request.members
        port = self._get_unique_collectives_port(allocation.logical_core_ids[0])
        return (
            MemberLaunchPlan(
                member_index=member.member_index,
                host_id=host_id,
                global_rank_range=member.global_ranks,
                logical_core_ids=tuple(allocation.logical_core_ids),
                lnc_config=allocation.lnc_config,
                root_address="localhost",
                root_endpoint=f"localhost:{port}",
                topology_mode=None,
                remote_working_dir=self._capture_working_dir(request.target_directory),
                attempt_id=uuid.uuid4().hex,
                capture_timeout=capture_timeout,
                lease=lease,
                reset_cores=(not request.skip_core_reset) or allocation.should_reset_cores,
            ),
        )

    def _capture_working_dir(self, target_directory: str) -> str:
        """Directory on this host in which a capture prepared from ``target_directory`` runs and writes its outputs."""
        raise UnimplementedException()

    def _launch_members(
        self,
        plans: Sequence[MemberLaunchPlan],
        commands: Sequence[str],
        request: InferenceExecutionRequest,
        collector: IMetricsCollector,
    ) -> tuple[MemberCaptureOutcome, ...]:
        """Submit each plan's capture exactly once and return how each ended, in plan order.

        ``commands[i]`` is the capture rendered for ``plans[i]``. A capture whose result is lost is reported as
        such and never submitted again, since it may still be running. A capture that could not be sent is reported
        with the error that kept it from being sent.
        """
        raise UnimplementedException()

    def _present_capture_artifacts(
        self, target_directory: str, artifacts: CaptureArtifactSet, deadline_monotonic: float
    ) -> frozenset[str] | None:
        """Return the declared capture artifacts that are non-empty files where the capture prepared from
        ``target_directory`` ran, or None when that could not be established before ``deadline_monotonic``."""
        raise UnimplementedException()

    @abstractmethod
    def get_total_physical_cores(self) -> int:
        raise UnimplementedException()

    @abstractmethod
    def _get_debug_output_dir(self, target_directory: str) -> str:
        raise UnimplementedException()

    @abstractmethod
    def _run_command(
        self,
        command: str,
        target_directory: str,
        neuron_env: dict[str, str],
        collector: IMetricsCollector,
    ) -> str:
        """Run the command on the host and return stdout."""
        raise UnimplementedException()

    @abstractmethod
    def _collect_artifacts(
        self,
        target_directory: str,
        stdout: str,
        get_list_of_files_to_copy: Callable[[str], list[str]] | None,
        collector: IMetricsCollector,
    ) -> str:
        """Download/copy artifacts and return the local artifact directory path."""
        raise UnimplementedException()

    @abstractmethod
    def prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
        *,
        remote_setup: RemoteSetup | None = None,
    ) -> contextlib.AbstractContextManager[Any, Any]:
        raise UnimplementedException()

    @abstractmethod
    def get_core_allocation(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        timeout_seconds: int = 9000,
        poll_period_seconds: int = POLL_PERIOD,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> contextlib.AbstractContextManager[CoreAllocation, Any]:
        """
        Allocate logical cores for execution by locking physical cores.

        Prefers aligned allocations for better packing, with randomization to reduce
        contention when multiple workers allocate simultaneously.

        Args:
            collective_ranks: Number of logical cores to allocate
            lnc_config: LNC configuration (1 or 2) - determines physical cores per logical core
            timeout_seconds: Maximum time to wait for core allocation
            poll_period_seconds: Time between allocation attempts
            hold_budget_seconds: How long the allocated cores stay locked once committed

        Returns:
            Context manager yielding CoreAllocation with allocated logical core IDs and
            the committed lease. On exit the cores are released, unless the allocation's
            release was withheld and its lock can expire on its own.
        """
        raise UnimplementedException()

    @abstractmethod
    def _run_post_lock_command(
        self,
        command: str,
        target_directory: str,
        collector: IMetricsCollector,
    ) -> str:
        """Run a command that does NOT require Neuron hardware, after core lock release."""
        raise UnimplementedException()

    def _should_run_post_lock(self) -> bool:
        """Check if post-lock commands should run. Override to check drain state."""
        return True

    def _reconnect(self) -> None:
        """Re-establish the connection to this host after a transport failure. A host reached without a connection
        has nothing to re-establish."""
        return None

    def soft_join_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        """Reserve a FIFO core-queue slot before/while artifacts upload.

        ``hold_budget_seconds`` is the hold window the later ``get_core_allocation``
        commits with. Default no-op. Only SshHost participates in the remote FIFO
        queue; LocalHost uses the file-lock path and must NOT enqueue.
        """
        return None

    def abandon_queue(self) -> None:
        """Dequeue any core-queue entry this attempt still holds (best-effort, idempotent).

        Default no-op for hosts that do not join the remote FIFO queue.
        """
        return None

    @abstractmethod
    def get_neuron_device_info(self) -> list[NeuronDeviceInfo]:
        raise UnimplementedException()

    @abstractmethod
    def get_host_id(self) -> str:
        raise UnimplementedException()

    def probe_identity(self, platform: Platforms) -> ResolvedHost:
        """Probe this host's identity: its id, ``platform`` (the platform it was requested as)
        and physical-core capacity. The default reports a single-node host; a host whose
        tooling reports a multi-node deployment fills in the ``logical_host_*`` fields."""
        return ResolvedHost(
            ssh_host=self.get_host_id(),
            host_type=platform,
            num_physical_cores=self.get_total_physical_cores(),
        )

    @property
    def hosts(self) -> tuple["Host", ...]:
        """The physical hosts this execution target spans."""
        return (self,)

    def check_files(self, expected: Sequence[ExpectedFile]) -> FilePresenceReport:
        """Report which of the ``expected`` files this host lacks, holds with another size, or cannot read.

        Nothing on the host is created, changed or removed. A file that is absent, below a directory that is absent,
        or not a regular file is a finding in the report, not an exception. A host that cannot be reached, or does not
        answer within ``FILE_CHECK_TIMEOUT_SECONDS``, raises ``ConnectionError``, naming it. An answer that is not a
        report raises ``FetchedWeightError``. A host that cannot check files raises ``NotImplementedError``.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot check files")

    @staticmethod
    def _get_unique_collectives_port(core_id: int) -> int:
        """Generate unique port for collectives coordination based on first allocated core.

        This ensures parallel tests don't conflict on the same port.
        E.g., test on cores [8, 9] gets port 61242, test on cores [16, 17] gets port 61250.
        """
        return 61234 + core_id

    def _build_neuron_env(
        self,
        core_allocation: CoreAllocation,
        lnc_config: int,
        unique_port: int,
        debug_output_dir: str,
        reset_cores: bool,
    ) -> dict[str, str]:
        """Build the common Neuron runtime environment variables for execution."""
        return _neuron_runtime_env(
            core_allocation.get_core_list_str(), lnc_config, f"localhost:{unique_port}", debug_output_dir, reset_cores
        )

    def _build_member_env(self, plan: MemberLaunchPlan, debug_output_dir: str) -> dict[str, str]:
        """Environment of one member's capture: the runtime settings its launch plan fixes, the forwarded
        variables and the request tags.

        A member of a multi-node group, whose plan has a topology mode, also gets its index in the topology, the host
        of the root member and the topology mode every member shares; these replace any forwarded value.
        """
        env = _neuron_runtime_env(
            ",".join(str(core) for core in plan.logical_core_ids),
            plan.lnc_config,
            plan.root_endpoint,
            debug_output_dir,
            plan.reset_cores,
        )
        if plan.topology_mode is not None:
            # No bootstrap network interface is chosen here: the host state records none, so the runtime picks its
            # default. Hosts that need a particular one get it from the variable that selects it, forwarded through
            # ENV_PASSTHROUGH.
            env.update(
                {
                    "NEURON_GLOBAL_TOPOID": str(plan.member_index),
                    "NEURON_GLOBAL_TOPOID0_HOST": plan.root_address,
                    NEURON_RT_ULTRASERVER_MODE: plan.topology_mode,
                }
            )
        env.update(self._setup_neuron_tags())
        return env

    @staticmethod
    def _setup_neuron_tags() -> dict[str, str]:
        """Build the NEURON_TAG_* dict that ships to the remote workload:
        every NEURON_TAG_* in the local env, plus a fresh per-invocation
        REQUEST_ID. Future tags are picked up automatically.
        """
        tags = {k: v for k, v in os.environ.items() if k.startswith("NEURON_TAG_")}
        tags["NEURON_TAG_REQUEST_ID"] = str(uuid.uuid4())
        return tags

    def __lock__(self, lock_file_path: str, timeout_seconds: int):
        return FileLock(f"{lock_file_path}.lock", timeout=timeout_seconds * 1000)


@final
class LocalHost(Host):
    def __init__(
        self,
        local_neuron_installation_path: str,
        host_id: str,
        core_allocation_dir: str,
    ):
        self.neuron_ls_path: str = os.path.join(local_neuron_installation_path, "neuron-ls")
        self.host_id: str = host_id
        self.core_allocation_dir: str = core_allocation_dir
        self._core_state_path: str = os.path.join(core_allocation_dir, "local_core_locks.json")

    @override
    def get_host_id(self) -> str:
        return self.host_id

    @staticmethod
    def _check_no_remote_locks() -> None:
        """Raise if this machine has active remote SSH-based core locks (locks.json)."""
        if not os.path.isfile(REMOTE_LOCKS_JSON):
            return
        try:
            with open(REMOTE_LOCKS_JSON, "r") as f:
                data = json.load(f)
            state = LockState.from_dict(data, default_version=2)
            active = state.get_locked_cores(int(time.time()))
            if active:
                raise RuntimeError(
                    f"Active remote core locks found in {REMOTE_LOCKS_JSON} (cores: {active}). "
                    + "This machine appears to be in use as a shared fleet host via SSH. "
                    + "Local testing is not supported on shared fleet instances to avoid core allocation conflicts."
                )
        except (json.JSONDecodeError, OSError):
            pass

    @override
    def get_total_physical_cores(self) -> int:
        devices = _run_neuron_ls(self.neuron_ls_path)
        if devices is None:
            raise RuntimeError("Unable to detect local number of physical cores!")

        device_lnc_count: int = sum(len(d.neuroncore_ids) * d.logical_neuroncore_config for d in devices)
        return device_lnc_count

    @override
    def _get_debug_output_dir(self, target_directory: str) -> str:
        return os.path.join(target_directory, "debug_output")

    @override
    def _capture_working_dir(self, target_directory: str) -> str:
        return target_directory

    @override
    def _launch_members(
        self,
        plans: Sequence[MemberLaunchPlan],
        commands: Sequence[str],
        request: InferenceExecutionRequest,
        collector: IMetricsCollector,
    ) -> tuple[MemberCaptureOutcome, ...]:
        """Run this host's capture once in ``request.target_directory`` and classify how it ended.

        The wait for the capture is the plan's controller wait, which covers its deadline plus delivery time. A
        wait that expires is reported as a lost result; the shell is then killed, and the capture's own deadline
        still bounds anything it left running. A capture whose shell could not be started is reported as never sent:
        nothing ran, and the error is the controller's own, not the host's. Once the shell has started, any failure to
        read its result is a lost result, since the capture may have run.
        """
        plan, command = _single_member_launch(plans, commands)
        started = time.monotonic()
        try:
            env = os.environ.copy()
            env.update(self._build_member_env(plan, self._get_debug_output_dir(request.target_directory)))
            full_command = f"set -o pipefail; cd {request.target_directory} && {command}"
            wait_seconds = plan.capture_timeout.controller_wait_seconds
        except Exception as e:
            logging.error(f"[{self.host_id}] Capture was not started: {e}", exc_info=True)
            return (_unreported_capture_outcome(plan, MemberOutcomeKind.NOT_SUBMITTED, e, started),)
        logging.info(
            f"Executing local capture (wait {wait_seconds}s): {full_command} "
            f"with NEURON_RT_VISIBLE_CORES={env.get('NEURON_RT_VISIBLE_CORES')} "
            f"NEURON_LOGICAL_NC_CONFIG={env.get('NEURON_LOGICAL_NC_CONFIG')}"
        )
        try:
            process = subprocess.Popen(
                ["bash", "-c", full_command], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
        except OSError as e:
            # The shell that would run the capture could not be started, as when no process can be spared.
            logging.error(f"[{self.host_id}] Capture was not started: {e}", exc_info=True)
            return (_unreported_capture_outcome(plan, MemberOutcomeKind.NOT_SUBMITTED, e, started),)
        with process, collector.timer(MetricName.INFERENCE_TIME):
            try:
                stdout, stderr = process.communicate(timeout=wait_seconds)
            except subprocess.TimeoutExpired as e:
                process.kill()
                logging.warning(f"[{self.host_id}] No capture result within {wait_seconds}s: {e}")
                lost = _unreported_capture_outcome(
                    plan,
                    MemberOutcomeKind.CONTROLLER_WAIT_EXPIRED,
                    e,
                    started,
                    stdout=_as_text(e.stdout),
                    stderr=_as_text(e.stderr),
                )
                return (lost,)
            except Exception as e:
                # The capture may have run, but its result could not be read, as when its output cannot be decoded.
                process.kill()
                logging.error(f"[{self.host_id}] Capture result could not be read: {e}", exc_info=True)
                return (_unreported_capture_outcome(plan, MemberOutcomeKind.CONTROLLER_ERROR, e, started),)
        return (_reported_capture_outcome(plan, process.returncode, stdout, stderr, started),)

    @override
    def _run_command(
        self,
        command: str,
        target_directory: str,
        neuron_env: dict[str, str],
        collector: IMetricsCollector,
    ) -> str:
        env = os.environ.copy()
        env.update(neuron_env)

        full_command = f"set -o pipefail; cd {target_directory} && {command}"
        logging.info(
            f"Executing local command: {full_command} "
            f"with NEURON_RT_VISIBLE_CORES={env.get('NEURON_RT_VISIBLE_CORES')} "
            f"NEURON_LOGICAL_NC_CONFIG={env.get('NEURON_LOGICAL_NC_CONFIG')}"
        )

        with collector.timer(MetricName.INFERENCE_TIME):
            result = subprocess.run(
                ["bash", "-c", full_command],
                env=env,
                capture_output=True,
                text=True,
            )

        if result.returncode != 0:
            raise LocalExecutionException(
                f"Unable to execute {command} in {target_directory}",
                result,
            )
        return result.stdout

    @override
    def _run_post_lock_command(
        self,
        command: str,
        target_directory: str,
        collector: IMetricsCollector,
    ) -> str:
        full_command = f"set -o pipefail; cd {target_directory} && {command}"
        logging.info(f"Executing local post-lock command: {full_command}")

        result = subprocess.run(
            ["bash", "-c", full_command],
            env=os.environ.copy(),
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise LocalExecutionException(
                f"Post-lock command failed in {target_directory}",
                result,
            )
        return result.stdout

    @override
    def _present_capture_artifacts(
        self, target_directory: str, artifacts: CaptureArtifactSet, deadline_monotonic: float
    ) -> frozenset[str] | None:
        """Return the declared capture artifacts that are non-empty regular files under ``target_directory``.

        The check reads the local filesystem and cannot wait on a connection, so it runs once whatever
        ``deadline_monotonic``. Returns None when the filesystem cannot tell whether an artifact exists:
        presence is then unknown, which says nothing about whether the artifact is missing.
        """
        present: set[str] = set()
        for path in artifacts.required:
            try:
                status = os.stat(os.path.join(target_directory, path))
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as e:
                logging.error(f"[{self.host_id}] Capture artifact presence is unknown: cannot check {path}: {e}")
                return None
            if stat.S_ISREG(status.st_mode) and status.st_size > 0:
                present.add(path)
        return frozenset(present)

    @override
    def _collect_artifacts(
        self,
        target_directory: str,
        stdout: str,
        get_list_of_files_to_copy: Callable[[str], list[str]] | None,
        collector: IMetricsCollector,
    ) -> str:
        local_download_location = os.path.join(target_directory, INF_ARTIFACT_DIR_NAME)
        os.makedirs(local_download_location, exist_ok=True)

        if get_list_of_files_to_copy:
            files_to_copy = get_list_of_files_to_copy(stdout)
            for f in files_to_copy:
                src = os.path.join(target_directory, f)
                dst = os.path.join(local_download_location, f)
                if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.move(src, dst)

        return local_download_location

    @override
    @contextlib.contextmanager
    def prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
        *,
        remote_setup: RemoteSetup | None = None,
    ):
        """A local run works in the artifact directory and in the controller's own environment, so ``remote_setup`` is
        ignored."""
        yield

    @override
    @contextlib.contextmanager
    def get_core_allocation(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        timeout_seconds: int = 9000,
        poll_period_seconds: int = POLL_PERIOD,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> Generator[CoreAllocation, None, None]:
        """Lock cores through the local state file.

        The local lock has no expiry, so the lease is a budget only (no remote expiry)
        and the cores are always released on exit: a withheld release would keep them
        locked until this process exits.
        """
        # Guard against running LocalHost on a machine also used as a remote SshHost target.
        # SshHost uses locks.json for core locking — if it has active (non-expired) locks,
        # another user is running tests via SSH and our local locks won't coordinate with theirs.
        self._check_no_remote_locks()

        with collector.timer(MetricName.CORE_ALLOCATION_TIME):
            devices = self.get_neuron_device_info()
            collector.add_dimension({MetricName.INSTANCE_TYPE: devices[0].instance_type})
            total_physical_cores = self.get_total_physical_cores()

            # We lock at the physical core level to prevent conflicts between
            # LNC1 and LNC2 tests (same approach as SshHost/CoreLockManager).
            num_physical_needed = collective_ranks * lnc_config

            if num_physical_needed > total_physical_cores:
                raise NoNeuronDevicesException(
                    f"Requested {collective_ranks} logical cores (lnc{lnc_config} = {num_physical_needed} physical) "
                    f"but only {total_physical_cores} physical cores available on {self.host_id}"
                )

            os.makedirs(self.core_allocation_dir, exist_ok=True)
            lock = self.__lock__(self._core_state_path, timeout_seconds)
            allocated_physical: list[int] = []
            locked_at_monotonic = 0.0
            pid = os.getpid()

            deadline = time.time() + timeout_seconds
            while time.time() < deadline:
                with lock.acquire():
                    state = self._read_core_state(total_physical_cores)
                    self._purge_stale_owners(state)
                    all_physical = list(range(total_physical_cores))
                    available = [c for c in all_physical if c not in state["in_use"]]

                    # Find a contiguous, aligned block of physical cores
                    result = find_contiguous_cores(available, num_physical_needed, total_physical_cores)
                    if result:
                        allocated_physical = result
                        state["in_use"].extend(allocated_physical)
                        state.setdefault("owners", {})[str(pid)] = allocated_physical
                        self._write_core_state(state)
                        locked_at_monotonic = time.monotonic()
                        break

                logging.info(
                    f"Waiting for {num_physical_needed} physical cores (lnc{lnc_config}), "
                    f"{len(available)} available. Retrying in {poll_period_seconds}s..."
                )
                time.sleep(poll_period_seconds)
            else:
                raise TimeoutException(
                    f"Timed out waiting for {num_physical_needed} physical cores on {self.host_id} "
                    f"after {timeout_seconds}s"
                )

        # Convert physical core IDs to logical core IDs (same logic as CoreLockManager)
        logical_cores = CoreLockManager._physical_to_logical_cores(allocated_physical, lnc_config)

        allocation = CoreAllocation(
            host_id=self.host_id,
            logical_core_ids=logical_cores,
            lnc_config=lnc_config,
            lease=LeaseBudget(
                hold_seconds=hold_budget_seconds,
                remote_expiry_epoch=None,
                local_deadline_monotonic=locked_at_monotonic + hold_budget_seconds,
            ),
        )
        try:
            yield allocation
        finally:
            with lock.acquire():
                state = self._read_core_state(total_physical_cores)
                for core in allocated_physical:
                    if core in state["in_use"]:
                        state["in_use"].remove(core)
                state.get("owners", {}).pop(str(pid), None)
                self._write_core_state(state)
            if allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE:
                logging.error(
                    f"[{self.host_id}] Capture outcome unconfirmed; local core locks do not expire, "
                    f"so cores {allocated_physical} were released now"
                )
                collector.record_metric(MetricName.UNCONFIRMED_STOP_COUNT, 1, "Count")

    @staticmethod
    def _purge_stale_owners(state: dict) -> None:
        """Remove core reservations from PIDs that no longer exist."""
        owners = state.get("owners", {})
        stale_pids = []
        for pid_str, _cores in owners.items():
            try:
                os.kill(int(pid_str), 0)
            except OSError:
                stale_pids.append(pid_str)
        for pid_str in stale_pids:
            stale_cores = owners.pop(pid_str)
            for core in stale_cores:
                if core in state["in_use"]:
                    state["in_use"].remove(core)
            logging.warning(f"Purged stale core locks from dead PID {pid_str}: cores {stale_cores}")

    def _read_core_state(self, total_physical_cores: int) -> dict:
        """Read or initialize the local core allocation state file."""
        if os.path.exists(self._core_state_path):
            with open(self._core_state_path, "r") as f:
                return json.load(f)
        return {"total_physical_cores": total_physical_cores, "in_use": []}

    def _write_core_state(self, state: dict) -> None:
        """Write the local core allocation state file."""
        with open(self._core_state_path, "w") as f:
            json.dump(state, f)

    @override
    def get_neuron_device_info(self) -> list[NeuronDeviceInfo]:
        result = _run_local_neuron_ls_json(self.neuron_ls_path, timeout=SSH_INFERENCE_TIMEOUT_SECONDS)
        devices = NeuronLsReport.from_stdout(result.stdout).devices
        if not devices:
            raise NoNeuronDevicesException("localhost")
        return devices

    @override
    def check_files(self, expected: Sequence[ExpectedFile]) -> FilePresenceReport:
        """Check the files of this machine, with at most ``FILE_CHECK_TIMEOUT_SECONDS`` to do it.

        A stat call on a file system that has stopped responding blocks without end and cannot be interrupted, so the
        check runs in a daemon thread that is abandoned on expiry: it stays blocked until the call returns, if it ever
        does, and does not keep the process from exiting. Raises ``ConnectionError``, naming this host, on expiry.
        """
        payload = [[file.path, file.bytes] for file in expected]
        outcome: list[Any] = []  # the answer of the check, or the error that ended it

        def check() -> None:
            try:
                outcome.append(stat_expected_files(payload))
            except BaseException as e:
                outcome.append(e)

        worker = threading.Thread(target=check, name=f"check-files-{self.host_id}", daemon=True)
        worker.start()
        worker.join(FILE_CHECK_TIMEOUT_SECONDS)
        if worker.is_alive():
            raise ConnectionError(
                f"[{self.host_id}] file-presence check did not finish within {FILE_CHECK_TIMEOUT_SECONDS:g} s"
            )
        if isinstance(outcome[0], BaseException):
            raise outcome[0]
        return FilePresenceReport.from_raw(outcome[0])


def unique_remote_dir_name(local_dir_basename: str) -> str:
    """``<basename>_<16 random hex>``: the remote work directory for one test run.

    The suffix makes the directory unique per client, not per process: ``os.getpid()``
    (the previous scheme) repeats across PID namespaces, so two sandboxed clients
    running the same test on the same host shared a directory and overwrote each
    other's NEFF (``NEFF/NTFF mismatch``) or deleted each other's inputs on cleanup.

    Raises ValueError, naming the test, when the suffixed name would exceed NAME_MAX.
    """
    # 16 hex characters = 64 random bits. Directories whose cleanup never ran pile up on
    # the hosts (thousands per host); a new name must not land on one of those either,
    # and 64 bits keeps that below 1e-15 per run. The local name is capped at 200
    # characters (feature_flag_helper.MAX_DIR_NAME_LENGTH), so 16 always fits; the
    # check below guards other callers.
    name = f"{local_dir_basename}_{uuid.uuid4().hex[:16]}"
    if len(name.encode()) > MAX_PATH_COMPONENT_LENGTH:
        raise ValueError(
            f"Test name is too long for the fleet host's filesystem: the remote work directory "
            f"'{local_dir_basename}' is {len(local_dir_basename.encode())} bytes and needs 17 more "
            f"for a unique suffix, but path components are limited to {MAX_PATH_COMPONENT_LENGTH} "
            f"bytes. Shorten the test's parametrization id."
        )
    return name


class _UploadBarrier:
    """The upload barrier of a group's preparation: released once every member has arrived, each when its upload has
    ended, or at once when the preparation is aborted (see ``abort``). The install of a setup's wheels, which follows
    a member's upload, counts as part of it (see ``SshHost._upload_heartbeat``).

    A member counts once however often it arrives. ``hold_cap_seconds`` is the hold cap of the group's attempt, with
    which a member whose upload has ended holds its soft-joined slot (see ``SshHost._upload_heartbeat``), as the
    group's allocation polls do. ``upload_seconds`` is how long the members took to arrive, counted from the barrier's
    creation, as the group's preparation creates it when the members start, on the clock the group's allocation keeps
    its deadline by.
    """

    def __init__(self, members: int, *, hold_cap_seconds: int) -> None:
        self._members = members
        self.hold_cap_seconds = hold_cap_seconds
        self._arrived: set[int] = set()
        self._aborted = False
        self._lock = threading.Lock()
        self._created_at = time.time()
        self._upload_seconds: float | None = None
        # Set once every member has arrived, or the barrier was aborted.
        self.released = threading.Event()

    def arrive(self, member: object) -> None:
        """Count ``member`` as arrived, unless it already is, and release the barrier once every member has."""
        with self._lock:
            self._arrived.add(id(member))
            if len(self._arrived) >= self._members and not self.released.is_set():
                self._upload_seconds = max(0.0, time.time() - self._created_at)
                self.released.set()

    def abort(self, reason: str, error: BaseException | None = None) -> None:
        """Release the barrier now, whoever has arrived, because of ``reason``, with ``error`` as its cause when there is
        one: a member's preparation failed or never started, or the wait for the members was interrupted, so the attempt
        cannot go on.

        From then on no member waits at the barrier, and a member whose upload ends does not hold its slot; one that
        holds its slot already gives up its queue entry (see ``SshHost._upload_heartbeat``). A member still uploading
        goes on uploading, refreshing its slot unheld, and then runs its setup, as an abort stops neither. The first
        abort is logged at once with its reason and cause; aborting again changes nothing. A barrier every member has
        arrived at already is not aborted: the first failure after that is logged as such, the barrier left as it is.
        """
        cause = reason if error is None else f"{reason}: {_failure_line(error)}"
        with self._lock:
            if self._aborted:
                return
            self._aborted = True
            released_by_arrivals = self.released.is_set()
            self.released.set()
        if released_by_arrivals:
            logging.warning(f"{cause}, after every member's upload had ended")
            return
        logging.warning(
            f"{cause}; aborting the group's upload barrier, so no member waits at it any longer and none whose upload "
            "ends from now on holds its queue slot"
        )

    @property
    def aborted(self) -> bool:
        """Whether the barrier was aborted before every member had arrived."""
        return self._aborted and self._upload_seconds is None

    @property
    def upload_seconds(self) -> float | None:
        """Seconds from the barrier's creation until every member had arrived; None until then, and when it was aborted
        first."""
        return self._upload_seconds


@final
class SshHost(Host):
    # Seconds between the starts of the refreshes of a soft-joined queue slot while artifacts upload; see
    # UPLOAD_HEARTBEAT_PERIOD.
    upload_heartbeat_period_seconds: float = UPLOAD_HEARTBEAT_PERIOD
    # The clock those refreshes are scheduled by.
    upload_heartbeat_clock: Callable[[], float] = time.monotonic

    def __init__(
        self,
        ssh_alias: str,
        test_base_path: str,
        remote_neuron_install_dir: str,
        ssh_config_path: str,
        s3_config: S3ArtifactUploadConfig,
        patience_seconds: int = DEFAULT_PATIENCE_SECONDS,
        remote_base_path: str = REMOTE_TESTS_BASE_PATH,
        transport: str = "paramiko",
    ):
        self.ssh_alias: str = ssh_alias
        self.s3_config = s3_config
        self.patience_seconds = patience_seconds
        self._ssh_config_path = ssh_config_path

        if transport == "ssh":
            self._comm = SshCommunication(
                ssh_config_path=ssh_config_path,
                alias=ssh_alias,
                s3_config=s3_config,
            )
        elif transport == "paramiko":
            self._comm = ParamikoCommunication(
                ssh_config_path,
                ssh_alias,
                s3_config=s3_config,
            )
        else:
            raise ValueError(f"Unknown transport '{transport}' (expected 'ssh' or 'paramiko')")
        self.remote_base_path: str = remote_base_path
        self.remote_full_path: str | None = None

        self.lock_file_path: str = os.path.join(test_base_path, self.ssh_alias)
        self._total_physical_cores: int | None = None
        self._remote_executor = None
        self._host_locking_version: int | None = None
        # The lock mode the host's locks were last found served in (see _resolve_lock_backend).
        self._host_lock_mode: lock_client.LockMode | None = None
        # Whether the lock helper was deployed since the host was last found locked through its trn-lockd (see
        # _resolve_lock_backend): the helper is deployed once per stretch of attempts locked through it.
        self._lock_helper_deployed = False
        # Cached during one allocation attempt so a manager created by
        # soft_join_queue during artifact upload is reused (same entry_id) at
        # commit time. Bound to the owning collector and cleared on teardown so
        # it never bleeds across tests/attempts (see _ensure_core_lock_manager).
        self._core_lock_manager: CoreLockManager | None = None
        self.neuron_ls_path: str = os.path.join(remote_neuron_install_dir, "neuron-ls")
        # Cached for the lifetime of this SshHost — device topology is assumed stable during a test run.
        # Holds the full neuron-ls report so its multi-node deployment is kept alongside the devices.
        self._cached_neuron_ls_report: NeuronLsReport | None = None

    @override
    def get_host_id(self) -> str:
        return self.ssh_alias

    @override
    def get_total_physical_cores(self) -> int:
        if self._total_physical_cores is None:
            devices = self.get_neuron_device_info()
            self._total_physical_cores = sum(len(d.neuroncore_ids) * d.logical_neuroncore_config for d in devices)
        return self._total_physical_cores

    @override
    def _get_debug_output_dir(self, target_directory: str) -> str:
        return "$(pwd)/debug_output"

    @override
    def _capture_working_dir(self, target_directory: str) -> str:
        assert self.remote_full_path is not None, "You have to prepare host first!"
        return self.remote_full_path

    def _get_remote_executor(self, *, start: bool = True) -> RemoteExecutor:
        """Lazily create a RemoteExecutor for this host's connection.

        By default creating it starts its server and bounds the initial ping by the executor's control-call timeout.
        With ``start=False`` the server starts with the first call, so that a call with a time limit bounds the start
        too.
        """
        if self._remote_executor is None:
            if isinstance(self._comm, SshCommunication):
                lock_comm = ParamikoCommunication(self._ssh_config_path, self.ssh_alias)
                self._remote_executor = RemoteExecutor(lock_comm, start=start)
            else:
                self._remote_executor = RemoteExecutor(self._comm, start=start)
        return self._remote_executor

    @override
    def _reconnect(self) -> None:
        """Reconnect SSH and rebuild the remote executor."""
        self._comm.reconnect()
        # Force lazy re-creation: the old executor holds the dead transport.
        self._remote_executor = None

    @override
    def _run_command(
        self,
        command: str,
        target_directory: str,
        neuron_env: dict[str, str],
        collector: IMetricsCollector,
    ) -> str:
        assert self.remote_full_path is not None, "You have to prepare host first!"

        env_var = " && ".join(f'export {k}="{v}"' for k, v in neuron_env.items())
        full_command = self.inside_venv(f"set -o pipefail; cd {self.remote_full_path} && {env_var} && {command}")
        logging.info(f"Executing remote command: {full_command}")

        result = self._comm.run(full_command, timeout=self._comm.WORKLOAD_COMMAND_TIMEOUT)

        if result.failed:
            # Log PATH on remote host to help debug missing tools issues
            path_result = self._comm.run("echo DIAGNOSTIC: PATH=$PATH", warn=True)
            logging.warning(
                f"Remote PATH on {self.ssh_alias}: {path_result.stdout.strip() if path_result.ok else 'FAILED TO GET PATH'}"
            )
            raise RemoteExecutionException(f"Unable to execute {command} in {self.remote_full_path}", result)

        return result.stdout

    @override
    def _launch_members(
        self,
        plans: Sequence[MemberLaunchPlan],
        commands: Sequence[str],
        request: InferenceExecutionRequest,
        collector: IMetricsCollector,
    ) -> tuple[MemberCaptureOutcome, ...]:
        """Submit this host's capture once and classify how it ended.

        The capture runs in the prepared working directory and its virtual environment, with the runtime
        environment of its launch plan. The controller waits for the result for the plan's controller wait, which
        covers the capture's remote deadline plus delivery time. A lost result (the connection was interrupted, the
        wait expired, or the controller failed once the capture may have been sent) is reported, never resubmitted:
        the capture may still be running. A capture that was never sent, because the connection or the session the
        capture was to run in could not be opened, or the command could not be built, is reported with the error that
        kept it from being sent.
        """
        plan, command = _single_member_launch(plans, commands)
        started = time.monotonic()
        try:
            assert self.remote_full_path is not None, "You have to prepare host first!"
            env = self._build_member_env(plan, self._get_debug_output_dir(request.target_directory))
            env_var = " && ".join(f'export {k}="{v}"' for k, v in env.items())
            full_command = self.inside_venv(f"set -o pipefail; cd {self.remote_full_path} && {env_var} && {command}")
            wait_seconds = plan.capture_timeout.controller_wait_seconds
        except Exception as e:
            logging.error(f"[{self.ssh_alias}] Capture was not sent: {e}", exc_info=True)
            return (_unreported_capture_outcome(plan, MemberOutcomeKind.NOT_SUBMITTED, e, started),)
        logging.info(f"Executing remote capture (controller wait {wait_seconds}s): {full_command}")
        try:
            result = self._comm.run_once(full_command, timeout=wait_seconds)
        except CommandNotSubmittedException as e:
            logging.error(f"[{self.ssh_alias}] Capture was not sent: {e}")
            return (_unreported_capture_outcome(plan, MemberOutcomeKind.NOT_SUBMITTED, e, started),)
        except TransportInterruptedException as e:
            logging.warning(f"[{self.ssh_alias}] Capture result lost; not resubmitting the capture: {e}")
            return (_unreported_capture_outcome(plan, MemberOutcomeKind.CONNECTION_INTERRUPTED, e, started),)
        except TimeoutException as e:
            logging.warning(f"[{self.ssh_alias}] Capture result lost; not resubmitting the capture: {e}")
            return (_unreported_capture_outcome(plan, MemberOutcomeKind.CONTROLLER_WAIT_EXPIRED, e, started),)
        except Exception as e:
            # Raised once the capture may have been sent, so its outcome is unknown, as for a lost connection.
            logging.error(
                f"[{self.ssh_alias}] Capture result lost to a controller error; not resubmitting the capture: {e}",
                exc_info=True,
            )
            return (_unreported_capture_outcome(plan, MemberOutcomeKind.CONTROLLER_ERROR, e, started),)
        outcome = _reported_capture_outcome(plan, result.return_code, result.stdout, result.stderr, started)
        if outcome.kind is MemberOutcomeKind.REMOTE_FAILURE:
            self._log_remote_path()
        return (outcome,)

    def _log_remote_path(self) -> None:
        """Log the remote PATH, to help diagnose a capture that failed on a missing tool; best effort."""
        try:
            path_result = self._comm.run("echo DIAGNOSTIC: PATH=$PATH", warn=True)
        except Exception as e:  # noqa: BLE001
            logging.warning(f"Remote PATH on {self.ssh_alias}: FAILED TO GET PATH ({e})")
            return
        logging.warning(
            f"Remote PATH on {self.ssh_alias}: {path_result.stdout.strip() if path_result.ok else 'FAILED TO GET PATH'}"
        )

    @override
    def _run_post_lock_command(
        self,
        command: str,
        target_directory: str,
        collector: IMetricsCollector,
    ) -> str:
        assert self.remote_full_path is not None, "You have to prepare host first!"

        full_command = self.inside_venv(f"set -o pipefail; cd {self.remote_full_path} && {command}")
        logging.info(f"Executing remote post-lock command: {full_command}")

        result = self._comm.run(full_command, timeout=POST_LOCK_TIMEOUT_SECONDS)

        if result.failed:
            raise RemoteExecutionException(f"Post-lock command failed in {self.remote_full_path}", result)

        return result.stdout

    @override
    def _should_run_post_lock(self) -> bool:
        if self._host_locking_version is None:
            return True
        try:
            executor = self._get_remote_executor()
            backend: LockBackend = (
                DaemonLockBackend(executor)
                if self._host_lock_mode is lock_client.LockMode.TRN_LOCKD
                else LegacyLockBackend(executor, self._host_locking_version)
            )
            return backend.is_host_draining().status != lock_client.LockStatus.DRAINING
        except Exception as e:
            logging.warning(f"[{self.ssh_alias}] Failed to check drain state: {e}")
            return True

    @override
    def _present_capture_artifacts(
        self, target_directory: str, artifacts: CaptureArtifactSet, deadline_monotonic: float
    ) -> frozenset[str] | None:
        """Return the declared capture artifacts that are non-empty files in the remote working directory.

        ``target_directory`` is not read: the check runs in the working directory ``prepare_host`` created.
        A check that gets no answer is retried after a best-effort reconnect while ``time.monotonic()`` is
        before ``deadline_monotonic``, and none waits past it. Returns None when no check answered by then:
        presence is unknown, which says nothing about whether an artifact is missing.
        """
        assert self.remote_full_path is not None, "You have to prepare host first!"
        attempt = 0
        while (remaining := deadline_monotonic - time.monotonic()) > 0:
            attempt += 1
            try:
                present = self._comm.nonempty_files(
                    self.remote_full_path,
                    artifacts.required,
                    timeout=min(remaining, self._comm.CONTROL_COMMAND_TIMEOUT),
                )
            except _PRESENCE_CHECK_FAILURES as e:
                logging.warning(f"[{self.ssh_alias}] Capture artifact check {attempt} got no answer: {e}")
                try:
                    self._reconnect()
                except Exception as reconnect_error:
                    logging.warning(
                        f"[{self.ssh_alias}] Reconnect after capture artifact check failed: {reconnect_error}"
                    )
                time.sleep(min(PRESENCE_CHECK_RETRY_DELAY_SECONDS, max(0.0, deadline_monotonic - time.monotonic())))
                continue
            logging.info(
                f"[{self.ssh_alias}] Found {len(present)} of {len(artifacts.required)} declared capture artifacts"
            )
            return present
        logging.error(
            f"[{self.ssh_alias}] Capture artifact presence is unknown: no check answered before the deadline "
            f"after {attempt} attempts"
        )
        return None

    def _can_bind_port(self, address: str, port: int, *, deadline_monotonic: float | None = None) -> bool:
        """Whether a listener could bind ``port`` on ``address`` on this host right now.

        The check binds the port on a new socket and closes it at once, leaving nothing bound, so it can be repeated.
        It is a lock helper call over the attempt's remote executor (``check_port_bindable``), which takes no lock and
        waits for its answer no longer than ``CONTROL_COMMAND_TIMEOUT``, nor past ``deadline_monotonic`` (a
        ``time.monotonic()`` value) when one is given; its wait is sized once the executor is at hand, and a check
        that could not then be given ``_MIN_CHECK_WAIT_SECONDS`` before the deadline is not sent. False when the bind
        failed, and also when the check got no answer, raised, could not tell or was not sent: a port that cannot be
        shown to be free is not used.

        Raises:
            _AddressNotAssignable: ``address`` is not an address of this host, cannot be resolved here, or is of a
                family this host cannot open a socket for, so no port can be bound on it at all.
            LockHelperOutdatedError: The lock helper deployed on this host has no rendezvous checks.
        """
        try:
            executor = self._get_remote_executor()
            wait = _check_wait(self._comm.CONTROL_COMMAND_TIMEOUT, deadline_monotonic)
            if wait is None:
                return False
            result = lock_client.run_check(
                executor,
                lock_client.CheckVerb.CHECK_PORT_BINDABLE,
                address,
                port,
                host_id=self.ssh_alias,
                rpc_timeout_seconds=wait,
            )
        except _LOCK_RPC_FAILURES as e:
            logging.warning(
                f"[{self.ssh_alias}] Checking port {port} on {address} got no answer; not using the port: "
                f"{_one_line(e)}"
            )
            return False
        if result.outcome is CheckOutcome.ADDRESS_NOT_ASSIGNABLE:
            logging.warning(f"[{self.ssh_alias}] {address} is not an address of this host: {result.detail}")
            raise _AddressNotAssignable(self.ssh_alias, address, result.detail)
        if result.outcome is CheckOutcome.INCONCLUSIVE:
            logging.warning(
                f"[{self.ssh_alias}] Checking port {port} on {address} could not tell whether it is free; not using "
                f"the port: {result.detail}"
            )
            return False
        if result.outcome is not CheckOutcome.OK:
            logging.warning(f"[{self.ssh_alias}] Port {port} on {address} is not free: {result.detail}")
            return False
        return True

    def _start_rendezvous_listener(
        self, address: str, port: int, connections: int, lifetime_seconds: int, until_monotonic: float
    ) -> str | None:
        """Start a listener on ``port`` at ``address`` on this host, in the background, for ``connections`` connections
        and ``lifetime_seconds`` at most, and return as soon as it listens. The listener closes on its own once it had
        its connections, or when its time is up, leaving nothing listening.

        It is a lock helper call over the attempt's remote executor (``start_rendezvous_listener``), which takes no
        lock, binds and listens before it answers and leaves a detached process of the deployed helper serving the
        listener. It waits for its answer no longer than ``CONTROL_COMMAND_TIMEOUT``, nor past ``until_monotonic`` (a
        ``time.monotonic()`` value), its wait sized once the executor is at hand. Returns None once the listener
        listens; otherwise why it does not, which says nothing about whether the address can hold a rendezvous: the
        call got no answer or raised, it could not be given ``_MIN_CHECK_WAIT_SECONDS``, the listener could not be
        started this time, or the port was taken after it was checked.

        Raises:
            _AddressNotAssignable: ``address`` is not an address of this host, cannot be resolved here, or is of a
                family this host cannot open a socket for.
            LockHelperOutdatedError: The lock helper deployed on this host has no rendezvous checks.
        """
        endpoint = _endpoint(address, port)
        try:
            executor = self._get_remote_executor()
            wait = _check_wait(self._comm.CONTROL_COMMAND_TIMEOUT, until_monotonic)
            if wait is None:
                return "too little time was left to start a listener"
            result = lock_client.run_check(
                executor,
                lock_client.CheckVerb.START_RENDEZVOUS_LISTENER,
                address,
                port,
                connections,
                lifetime_seconds,
                host_id=self.ssh_alias,
                rpc_timeout_seconds=wait,
                helpers_file=lock_client.REMOTE_LOCK_HELPERS,
            )
        except _LOCK_RPC_FAILURES as e:
            logging.warning(f"[{self.ssh_alias}] Starting a listener on {endpoint} got no answer: {_one_line(e)}")
            return f"starting a listener got no answer: {_one_line(e)}"
        if result.outcome is CheckOutcome.OK:
            return None
        if result.outcome is CheckOutcome.ADDRESS_NOT_ASSIGNABLE:
            logging.warning(f"[{self.ssh_alias}] {address} is not an address of this host: {result.detail}")
            raise _AddressNotAssignable(self.ssh_alias, address, result.detail)
        if result.outcome is CheckOutcome.INCONCLUSIVE:
            logging.warning(
                f"[{self.ssh_alias}] A listener on {endpoint} could not be started this time: {result.detail}"
            )
            return f"the listener could not be started this time: {result.detail}"
        logging.warning(f"[{self.ssh_alias}] Could not listen on {endpoint}: {result.detail}")
        return result.detail

    def _rendezvous_reachable(self, address: str, port: int, until_monotonic: float) -> tuple[bool | None, str]:
        """Whether this host can open a connection to ``port`` at ``address``, an IPv6 literal without brackets, and
        why not.

        The check is a lock helper call over the attempt's remote executor (``check_rendezvous_reachable``), which
        takes no lock and waits for its answer no longer than ``CONTROL_COMMAND_TIMEOUT``, nor past ``until_monotonic``
        (a ``time.monotonic()`` value), until which whatever the check connects to is known to listen; its wait is
        sized once the executor is at hand. The check's attempts, one for each address ``address`` resolves to in turn,
        share ``RENDEZVOUS_CONNECT_TIMEOUT_SECONDS`` for the other end to answer, or the call's wait less
        ``CHECK_RPC_MARGIN_SECONDS`` when that is shorter. True once a connection opened; False, with why, when none
        could be opened and the check answered by ``until_monotonic``, or when this host cannot resolve ``address`` at
        all. None, with why, when the check cannot tell: it got no answer or raised, it could not be given
        ``_MIN_CHECK_WAIT_SECONDS``, it met an error on this host that need not recur, an attempt ran out of a wait
        shortened below ``RENDEZVOUS_CONNECT_TIMEOUT_SECONDS``, or its refusal came only after ``until_monotonic``,
        when nothing may have listened any more.

        Raises:
            LockHelperOutdatedError: The lock helper deployed on this host has no rendezvous checks.
        """
        try:
            executor = self._get_remote_executor()
            wait = _check_wait(self._comm.CONTROL_COMMAND_TIMEOUT, until_monotonic)
            if wait is None:
                return None, "too little time was left to check"
            connect_timeout = min(RENDEZVOUS_CONNECT_TIMEOUT_SECONDS, wait - CHECK_RPC_MARGIN_SECONDS)
            result = lock_client.run_check(
                executor,
                lock_client.CheckVerb.CHECK_RENDEZVOUS_REACHABLE,
                address,
                port,
                connect_timeout,
                host_id=self.ssh_alias,
                rpc_timeout_seconds=wait,
            )
        except _LOCK_RPC_FAILURES as e:
            return None, f"the check got no answer: {_one_line(e)}"
        if result.outcome is CheckOutcome.OK:
            return True, ""
        if result.outcome is CheckOutcome.INCONCLUSIVE:
            return None, f"the check could not tell: {result.detail}"
        if result.outcome is CheckOutcome.ADDRESS_NOT_ASSIGNABLE:
            # Whether or not anything listens, this host cannot reach an address it cannot resolve.
            return False, result.detail
        if result.timed_out and connect_timeout < RENDEZVOUS_CONNECT_TIMEOUT_SECONDS:
            return None, f"too little time was left to tell: the attempt waited {connect_timeout:g}s ({result.detail})"
        if time.monotonic() > until_monotonic:
            return None, f"the check answered only after the root may have stopped listening: {result.detail}"
        return False, result.detail

    @override
    def _collect_artifacts(
        self,
        target_directory: str,
        stdout: str,
        get_list_of_files_to_copy: Callable[[str], list[str]] | None,
        collector: IMetricsCollector,
    ) -> str:
        assert self.remote_full_path is not None, "You have to prepare host first!"

        local_download_location = os.path.join(target_directory, INF_ARTIFACT_DIR_NAME)
        # Clean up any existing infer_result directory from previous failed/retry attempts
        shutil.rmtree(local_download_location, ignore_errors=True)

        return self.__download_artifacts__(
            remote_path=self.remote_full_path,
            local_path=local_download_location,
            list_of_files_to_copy=(get_list_of_files_to_copy(stdout) if get_list_of_files_to_copy else None),
            collector=collector,
        )

    def __download_artifacts__(
        self,
        remote_path: str,
        local_path: str,
        collector: IMetricsCollector,
        list_of_files_to_copy: list[str] | None = None,
    ):
        with collector.timer(MetricName.FILE_TRANSFER_DOWNLOAD_TIME):
            return self._comm.directory(remote_path, collector).download(
                destination_dir_path=local_path,
                list_of_files=list_of_files_to_copy,
            )

    def _download_capture_artifacts(
        self, target_directory: str, local_path: str, files: list[str], collector: IMetricsCollector
    ) -> str:
        """Download ``files`` from the working directory of the capture prepared from ``target_directory`` into
        ``local_path``, first removing what an earlier attempt left there, and return ``local_path``."""
        shutil.rmtree(local_path, ignore_errors=True)
        return self.__download_artifacts__(
            remote_path=self._capture_working_dir(target_directory),
            local_path=local_path,
            collector=collector,
            list_of_files_to_copy=files,
        )

    def __cleanup_remote_paths__(self, *remote_path_list: str, base_exception: Exception | None = None):
        exceptions: list[Exception] = [base_exception] if base_exception else []
        for remote_path in remote_path_list:
            try:
                self._comm.run(f"rm -rf {remote_path}")
            except Exception as e:
                exceptions.append(e)

        if len(exceptions) > 0:
            raise Exception(*exceptions)

    def __cleanup_local_paths__(self, *local_path_list: str, base_exception: Exception | None = None):
        exceptions: list[Exception] = [base_exception] if base_exception else []
        for local_path in local_path_list:
            command_result = subprocess.run(["rm", "-rf", local_path])
            if command_result.returncode != 0:
                exceptions.append(LocalExecutionException(f"Unable to delete {local_path}", command_result))

        if len(exceptions) > 0:
            raise Exception(*exceptions)

    @override
    @contextlib.contextmanager
    def prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
        *,
        upload_selection: UploadSelection | None = None,
        keep_slot_until: _UploadBarrier | None = None,
        cleanup_failure_collector: IMetricsCollector | None = None,
        remote_setup: RemoteSetup | None = None,
    ):
        """Upload the test's files into a new remote working directory, set it up and yield the directory's path.

        The whole ``target_directory`` is uploaded, less ``UPLOAD_EXCLUDED_PATHS``, unless ``upload_selection`` names
        exactly the files to upload. The preparation owns the working directory from the upload on, since a failed
        upload can leave part of it behind: unless ``skip_remote_cleanup``, the directory is removed when the body
        exits, and also when the upload or the setup after it fails. A failure to remove it is never the error raised:
        after the upload, the setup or the body failed, it is logged and noted on that failure, which is the error
        raised; after the body completed, it is logged and counted on ``cleanup_failure_collector``, or on ``collector``
        when that is None, the directory is left on the host and the body's result stands (see
        ``_remove_after_completion``).

        While the upload runs, and, for a setup with wheels, while its virtual environment is made and its wheels are
        installed right after the upload (timed as ``REMOTE_SETUP_TIME``, apart from the upload), the queue slot this
        attempt soft-joined for ``collector``, if any, is kept from going stale (see ``_upload_heartbeat``).
        ``keep_slot_until`` is the upload barrier of the group this host is a member of: a soft-joined slot is then held
        once the upload, and the install of the wheels after it, have ended and kept until every member's have ended or
        the group's preparation is aborted, and the setup of a host without wheels, made after the upload, waits for
        that.

        ``remote_setup`` chooses the working directory's name, how its virtual environment is made, which wheels are
        installed into it and which package directories of the host it sees (see ``RemoteSetup``), all before the body
        runs. A directory already of a chosen name is removed before the upload, whether or not ``skip_remote_cleanup``.
        """
        setup = RemoteSetup() if remote_setup is None else remote_setup
        if setup.working_dir_name is None:
            # Unique per client (random suffix), not per process: see unique_remote_dir_name.
            test_base_dir = unique_remote_dir_name(os.path.basename(target_directory))
        else:
            test_base_dir = setup.working_dir_name
        remote_full_path = os.path.join(self.remote_base_path, test_base_dir)

        remote_dir = self._comm.directory(remote_full_path, collector)

        try:
            if setup.working_dir_name is not None:
                # A run of the same name may have left its directory behind.
                remote_dir.cleanup()
            with self._upload_heartbeat(collector, keep_slot_until):
                with collector.timer(MetricName.FILE_TRANSFER_UPLOAD_TIME):
                    if upload_selection is None:
                        remote_dir.upload(
                            target_directory,
                            force_local_cleanup=force_local_cleanup,
                            excluded_paths=UPLOAD_EXCLUDED_PATHS,
                        )
                    else:
                        remote_dir.upload(
                            target_directory, force_local_cleanup=force_local_cleanup, selection=upload_selection
                        )
                # The install can outlast STALE_THRESHOLD, so it sits inside the heartbeat that keeps the queue slot.
                if setup.wheels:
                    with collector.timer(MetricName.REMOTE_SETUP_TIME):
                        self.__install_prerequisites__(remote_path=remote_full_path, remote_setup=setup)

            if not setup.wheels:
                self.__install_prerequisites__(remote_path=remote_full_path, remote_setup=setup)
        except BaseException as error:
            if not skip_remote_cleanup:
                self._remove_after_failure(remote_dir, error, "its preparation")
            raise

        self.remote_full_path = remote_full_path

        try:
            yield remote_full_path
        except BaseException as error:
            # The body's failure stays the one raised: a removal that fails after it, as on a host that can no longer be
            # reached, would otherwise replace it with an error the retry loop takes for a failure of this host.
            if not skip_remote_cleanup:
                self._remove_after_failure(remote_dir, error, "the attempt")
            raise
        else:
            # The body's result stands whatever error the removal raises (see _remove_after_completion); an interrupt
            # still propagates.
            if not skip_remote_cleanup:
                self._remove_after_completion(
                    remote_dir, collector if cleanup_failure_collector is None else cleanup_failure_collector
                )

    @contextlib.contextmanager
    def _upload_heartbeat(
        self, collector: IMetricsCollector, keep_slot_until: _UploadBarrier | None = None
    ) -> Generator[None, None, None]:
        """While the block runs, refresh the queue slot this attempt soft-joined for ``collector``.

        The block is the upload and, for a setup with wheels, the install after it, which counts as part of the upload
        below. The lock helper drops a queue entry it has not heard from for ``STALE_THRESHOLD`` seconds, and the next
        poll appends it again at the tail, so an upload outlasting that time would cost the attempt its place. The slot
        is refreshed once before the block starts, then by a background thread, each refresh starting
        ``upload_heartbeat_period_seconds`` after the previous one started, or as soon as that one returns if it took
        longer. When the block exits the thread is stopped and joined, so no refresh runs alongside the lock calls that
        follow; the join waits for a refresh in progress, which ends at the latest when its lock helper call times out.
        Without a slot soft-joined by ``collector``'s attempt, nothing is refreshed and no thread starts. Refreshes are
        best effort (see ``_refresh_queue_slot``); the first one skipped because the lock helper's channel is not open
        is logged as a warning, later ones at debug level.

        ``keep_slot_until`` is the upload barrier of the group this host is a member of. A group acquires its cores
        only once every member is prepared, so the slot of a member whose upload ends first would otherwise go
        unrefreshed while the others upload. While the block runs the slot is refreshed as it was soft-joined; a group
        member's is not held then (see ``SshHostGroup.soft_join_queue``), so other callers can use the host meanwhile.
        Once the block has returned, the slot is held with the barrier's hold cap (see ``_hold_queue_slot``), this host
        arrives at the barrier, and the thread keeps refreshing the slot until every member has arrived or the barrier
        is aborted; only then is the thread stopped and joined. A block that raises aborts the barrier instead (see
        ``_UploadBarrier.abort``), and its error is raised unchanged once the thread is stopped and joined. Once the
        barrier was aborted, a member whose block returns holds nothing and waits for no one; one whose block has not
        returned yet goes on with it, refreshing its slot unheld; and one that held its slot, however late, dequeues its
        entry once its thread is joined (see ``_give_up_held_slot``), so the cores the lock helper set aside for it are
        not kept from other callers by an attempt that cannot go on. The setup after the block, that of a host without
        wheels, is thus delayed until the last member's upload has ended, which the group waits for anyway. Without a
        slot, this host arrives, or aborts the barrier if the block raised, and goes on.
        """
        manager = self._core_lock_manager
        if manager is None or manager.collector is not collector or not manager.has_refreshable_slot:
            try:
                yield
            except BaseException as error:
                if keep_slot_until is not None:
                    keep_slot_until.abort(f"[{self.ssh_alias}] Its upload failed", error)
                raise
            if keep_slot_until is not None:
                keep_slot_until.arrive(self)
            return
        period = self.upload_heartbeat_period_seconds
        clock = self.upload_heartbeat_clock
        skipped_before = False

        def refresh() -> None:
            nonlocal skipped_before
            if self._refresh_queue_slot(manager)[0]:
                return
            if skipped_before:
                logging.debug(
                    f"[{self.ssh_alias}] Lock helper channel is not open; skipping a refresh of the soft-joined "
                    "queue slot"
                )
                return
            skipped_before = True
            logging.warning(
                f"[{self.ssh_alias}] Lock helper channel is not open; refreshes of the soft-joined queue slot are "
                "suspended until the next lock call reopens the channel"
            )

        first_started = clock()
        refresh()
        stopped = threading.Event()

        def refresh_until_stopped() -> None:
            previous_started = first_started
            while not stopped.wait(max(0.0, previous_started + period - clock())):
                previous_started = clock()
                refresh()

        heartbeat = threading.Thread(
            target=refresh_until_stopped, name=f"upload-heartbeat-{self.ssh_alias}", daemon=True
        )
        heartbeat.start()
        held = False
        try:
            try:
                yield
            except BaseException as error:
                if keep_slot_until is not None:
                    keep_slot_until.abort(f"[{self.ssh_alias}] Its upload failed", error)
                raise
            if keep_slot_until is not None and not keep_slot_until.aborted:
                held = self._hold_queue_slot(manager, keep_slot_until.hold_cap_seconds)
                keep_slot_until.arrive(self)
                keep_slot_until.released.wait()
        finally:
            stopped.set()
            heartbeat.join()
            # Also covers a member that held its slot just as another member aborted the barrier.
            if held and keep_slot_until is not None and keep_slot_until.aborted:
                self._give_up_held_slot(manager)

    def _hold_queue_slot(self, manager: CoreLockManager, hold_cap_seconds: int) -> bool:
        """Hold ``manager``'s soft-joined slot from now on, with ``hold_cap_seconds`` as the hold cap, and refresh it at
        once; return whether there was a slot to hold.

        For a group member whose upload has ended (see ``_upload_heartbeat``): its refreshes are then the held polls
        the group's allocation waits with. A refresh reads the slot's request in the executor's exclusive section (see
        ``_refresh_queue_slot``), so one the heartbeat thread has under way is answered before this one, never after
        it. Best effort, as every refresh: what the lock helper did is logged once the refresh has ended. The slot's
        cores are set aside only once the answer shows a region assembled for it; behind an entry that holds them, or
        another caller's lock on them, the slot is held with none set aside yet. When no held refresh was answered,
        because no channel was open or the refresh failed, a warning says that the slot is not held yet; the next
        refresh that is answered, or the group's first allocation poll, holds it.
        """
        if not manager.hold_slot(hold_cap_seconds):
            return False
        sent, outcome = self._refresh_queue_slot(manager)
        if outcome is None and not manager.slot_held:
            unanswered = "its held refresh failed" if sent else "no channel to the lock helper is open"
            logging.warning(
                f"[{self.ssh_alias}] Upload ended, but the queue slot is not held yet: {unanswered}; the next refresh "
                "that is answered, or the group's first allocation poll, holds it"
            )
        elif outcome is None:
            # A refresh of the heartbeat's, answered before this one failed, held it.
            logging.info(f"[{self.ssh_alias}] Upload ended; holding the queue slot")
        elif outcome.status is AllocationStatus.DRAINING:
            logging.info(f"[{self.ssh_alias}] Upload ended; holding the queue slot while the host drains")
        elif outcome.assembled:
            logging.info(f"[{self.ssh_alias}] Upload ended; holding the queue slot, its cores set aside for the group")
        else:
            logging.info(
                f"[{self.ssh_alias}] Upload ended; holding the queue slot at queue position {outcome.position}, with no "
                "region of free cores assembled for it yet"
            )
        return True

    def _give_up_held_slot(self, manager: CoreLockManager) -> None:
        """Dequeue ``manager``'s held slot, for a group member whose preparation was aborted (see ``_upload_heartbeat``):
        what the lock helper set aside for it goes to other callers at once, rather than once the entry has gone
        unrefreshed long enough to be dropped as stale. Best effort: a failure is logged. The attempt's own abandon
        later dequeues the entry again, which changes nothing."""
        try:
            manager.dequeue()
        except Exception as e:  # noqa: BLE001
            logging.warning(
                f"[{self.ssh_alias}] Dequeuing the held queue slot after the group's preparation was aborted failed; "
                f"the lock helper drops the entry once it goes unrefreshed: {e}"
            )
            return
        logging.info(f"[{self.ssh_alias}] The group's preparation was aborted; gave up the held queue slot")

    def _refresh_queue_slot(self, manager: CoreLockManager) -> tuple[bool, AllocationOutcome | None]:
        """Refresh ``manager``'s soft-joined queue slot once; a failure is logged, never raised.

        Uses the lock helper's channel only when it is open, so a refresh never opens a connection or a channel: one
        that is closed, as after a failed call, is left for the attempt's next lock call to reopen.

        Returns:
            Whether a refresh was sent, False when no channel was open, and the refresh's outcome when the lock helper
            answered it.
        """
        executor = manager.executor
        if executor is None:
            return False, None
        try:
            with executor.exclusive():
                if not executor.has_channel:
                    return False, None
                return True, manager.refresh_slot()
        except Exception as e:  # noqa: BLE001
            logging.warning(f"[{self.ssh_alias}] Refreshing the soft-joined queue slot failed: {e}")
        return True, None

    def _remove_after_failure(self, remote_dir: HostDirectory, error: BaseException, failed: str) -> None:
        """Remove the working directory after ``failed``, the step named, failed with ``error``.

        A failure to remove it is logged and noted on ``error`` rather than raised, so ``error`` stays the one
        reported.
        """
        try:
            remote_dir.cleanup()
        except Exception as cleanup_error:  # noqa: BLE001
            logging.warning(
                f"[{self.ssh_alias}] Removing {remote_dir.target_path} after {failed} failed also failed: "
                f"{cleanup_error}"
            )
            error.add_note(
                f"[{self.ssh_alias}] removing {remote_dir.target_path} after {failed} failed also failed: "
                f"{cleanup_error!r}"
            )

    def _remove_after_completion(self, remote_dir: HostDirectory, collector: IMetricsCollector) -> None:
        """Remove the working directory once the body that used it has completed.

        A failure to remove it is logged and counted as ``REMOTE_CLEANUP_FAILED_COUNT`` on ``collector``, never raised,
        and the directory is left on the host. Raised from here, the error would replace the body's result with one the
        retry loop takes for a failure of this host, and the attempt, its capture included, would run again on another
        host. The directory's name is unique to the attempt, so what is left behind costs disk space and nothing else.
        """
        try:
            remote_dir.cleanup()
        except Exception as cleanup_error:  # noqa: BLE001
            logging.warning(
                f"[{self.ssh_alias}] Removing {remote_dir.target_path} after the attempt completed failed; the "
                f"directory is left on the host: {cleanup_error!r}"
            )
            collector.record_metric(MetricName.REMOTE_CLEANUP_FAILED_COUNT, 1, "Count")

    def __install_prerequisites__(self, remote_path: str, remote_setup: RemoteSetup | None = None):
        setup = RemoteSetup() if remote_setup is None else remote_setup
        site_packages = " --system-site-packages" if setup.system_site_packages else ""
        venv_dir = shlex.quote(f"{remote_path}/.venv")
        result = self._comm.run(f"python3 -m venv{site_packages} {venv_dir}")
        if result.failed:
            raise RemoteExecutionException(
                f"Unable to initialize python virtual env at {remote_path}/.venv",
                result,
            )
        for directory in setup.package_dirs:
            result = self._comm.run(f"test -d {shlex.quote(directory)}")
            if result.failed:
                raise RemoteExecutionException(
                    f"[{self.ssh_alias}] The package directory {directory} does not exist on the host", result
                )
        interpreter = shlex.quote(f"{remote_path}/.venv/bin/python")
        if setup.wheels:
            # --ignore-installed makes a wheel replace an identical version in the interpreter's own site-packages,
            # which the environment can see; PYTHONNOUSERSITE keeps the user site out of the install.
            wheel_paths = " ".join(shlex.quote(f"{remote_path}/{wheel}") for wheel in setup.wheels)
            result = self._comm.run(
                f"PYTHONNOUSERSITE=1 {interpreter} -m pip install --no-deps --no-index "
                f"--ignore-installed --disable-pip-version-check {wheel_paths}",
                timeout=WHEEL_INSTALL_TIMEOUT_SECONDS,
            )
            if result.failed:
                raise RemoteExecutionException(
                    f"Unable to install {len(setup.wheels)} wheel(s) into {remote_path}/.venv",
                    result,
                )
        if setup.package_dirs:
            # After the wheels, so that a program a wheel installed keeps its name.
            arguments = " ".join(
                shlex.quote(word) for word in (f"{remote_path}/.venv/bin", _PACKAGE_DIRS_PTH, *setup.package_dirs)
            )
            result = self._comm.run(
                f"PYTHONNOUSERSITE=1 {interpreter} -c {shlex.quote(_PACKAGE_DIRS_SCRIPT)} {arguments}"
            )
            if result.failed:
                raise RemoteExecutionException(
                    f"Unable to add {len(setup.package_dirs)} package directory(ies) to {remote_path}/.venv",
                    result,
                )

    def inside_venv(self, command):
        assert self.remote_full_path
        return f"source {self.remote_full_path}/.venv/bin/activate && {command}"

    def __run_with_retry__(self, command: str, max_retries: int = 5, base_delay: float = 1.0, hide: bool = False):
        """
        Execute SSH command with exponential backoff retry logic to avoid SSH rate limiting. A connection the transport
        could not open because the host did not answer at all (``host_did_not_answer``) is raised at once; one the host
        refused, or closed or reset as it does to throttle new connections, is retried after the jittered backoff like
        any other failure.
        """
        import random

        for attempt in range(max_retries):
            try:
                logging.info(f"Executing remote command (attempt {attempt + 1}): {command}")
                result = self._comm.run(command, hide=hide)
                return result
            except Exception as e:
                # A host that does not answer is for the host-rotation loop to mark and move on from.
                if host_did_not_answer(e) or attempt == max_retries - 1:
                    raise
                if isinstance(e, (SSHException, OSError)):
                    logging.warning(f"SSH connection error (attempt {attempt + 1}): {e}. Reconnecting...")
                    try:
                        self._reconnect()
                    except Exception:
                        pass
                else:
                    logging.warning(f"Non-SSH error (attempt {attempt + 1}): {e}. Retrying...")
                # Exponential backoff with jitter
                delay = base_delay * (2**attempt) + random.uniform(0, 1)
                time.sleep(delay)

        raise Exception("Retry logic failed unexpectedly")

    def _ensure_core_lock_manager(self, collector: IMetricsCollector) -> CoreLockManager:
        """Create or return a CoreLockManager bound to the given collector.

        Resolves the host's physical-core count and locking version (creating
        infra_version.json with the default if missing), then returns a manager.
        The version is read once per host but checked on every call, so a host
        that requires a newer locking protocol than this client's is refused each
        time, including after ``soft_join_queue`` swallowed the first refusal.
        The cached manager is reused ONLY while it belongs to the same
        ``collector`` (the per-test/per-attempt owner): a manager created by
        ``soft_join_queue`` during artifact upload is the SAME instance
        ``get_core_allocation`` later commits with, so the FIFO slot anchored at
        soft-join time is reused (same ``entry_id``). When the collector differs
        (a new test/attempt) the cache is rebuilt, which re-mints ``entry_id``,
        rebinds the collector, and resets all fairness counters — making
        cross-test metric bleed impossible.
        """
        if self._core_lock_manager is not None and self._core_lock_manager.collector is collector:
            return self._core_lock_manager

        self._total_physical_cores = self.get_total_physical_cores()
        executor = self._get_remote_executor()
        with collector.timer(MetricName.CORE_LOCK_INIT_TIME):
            backend = self._resolve_lock_backend(executor)

        self._core_lock_manager = CoreLockManager(
            self.ssh_alias,
            self._total_physical_cores,
            collector,
            executor=executor,
            host_locking_version=self._host_locking_version,
            backend=backend,
        )
        return self._core_lock_manager

    def _resolve_lock_backend(self, executor: RemoteExecutor) -> LockBackend:
        """Read the host's lock config and return the lock backend that serves the host in its lock mode.

        The config is read for every new manager, so for each attempt: a session moves to the host's trn-lockd at its
        next attempt once the host is converted to the trn-lockd lock mode. In the legacy mode the host is locked
        through the lock helper, which is deployed on the first such attempt (creating the lock files, and
        infra_version.json in the legacy mode, where missing). In the trn-lockd mode the host is locked through its
        trn-lockd and nothing is deployed or written there.

        Raises:
            LockVersionError: If the host requires a newer locking protocol than this client's
            UnsupportedLockModeError: If the host names a lock mode this client does not know
            LockDaemonUnavailableError: If the host's trn-lockd cannot be reached; its legacy lock files are retired, so
                the host is dropped rather than locked through them
            LockDaemonProtocolError: If the host's trn-lockd speaks a protocol this client does not support
        """
        config = self._read_lock_config(executor)
        if config is None or (config.mode is lock_client.LockMode.LEGACY and not self._lock_helper_deployed):
            config = lock_client.initialize_and_deploy(executor)
            self._lock_helper_deployed = True
        check_lock_version(config.version)
        logging.info(f"[{self.ssh_alias}] Using locking protocol v{config.version}, lock mode {config.mode.value}")
        self._host_locking_version = config.version
        self._host_lock_mode = config.mode
        if config.mode is lock_client.LockMode.TRN_LOCKD:
            self._lock_helper_deployed = False
            return connect_daemon_backend(executor)
        return LegacyLockBackend(executor, config.version)

    def _read_lock_config(self, executor: RemoteExecutor) -> lock_client.HostLockConfig | None:
        """The host's lock config (see ``lock_client.read_host_lock_config``), read once more when the first read fails,
        as it does on a channel the executor then rebuilds for its next call.

        Raises:
            OSError: If the second read fails too, so that the host is dropped as one that cannot be reached
            RemoteSourceUnavailableError: If the read's source can't be loaded; a local fault, raised as it is
        """
        try:
            return lock_client.read_host_lock_config(executor)
        except RemoteSourceUnavailableError:
            raise
        except _LOCK_RPC_FAILURES as e:
            logging.warning(f"[{self.ssh_alias}] Reading the host's lock config failed; reading it again: {e}")
        try:
            return lock_client.read_host_lock_config(executor)
        except RemoteSourceUnavailableError:
            raise
        except _LOCK_RPC_FAILURES as e:
            raise OSError(f"[{self.ssh_alias}] Reading the host's lock config failed twice: {e}") from e

    @override
    def soft_join_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        """Reserve a FIFO core-queue slot before/while artifacts upload.

        Synchronous (no background threads). Both lock calls carry
        ``hold_budget_seconds`` as the hold window. First issue a read-only ``probe``
        that peeks the worst-case ETA for a not-yet-queued caller WITHOUT
        joining the queue. If that ETA exceeds patience (and the host is not
        draining) the host is rotated BEFORE any enqueue or upload by raising
        ``QueuePatienceRotation`` — no enqueue, no dequeue, no churn. Otherwise a
        single ``ready=False`` poll anchors this attempt's FIFO position so it
        does not pay the upload latency with its queue slot; ``prepare_host``
        refreshes that slot while the artifacts upload, so it does not go stale.
        The real commit happens later in ``get_core_allocation``, which reuses
        the SAME cached manager/``entry_id``.

        ``probe`` is the single ETA gate. ``should_rotate`` returns ``False``
        while draining (ETA is meaningless mid-drain), so a ``DRAINING`` probe
        does not short-circuit — it falls through to ``acquire(ready=False)`` and
        the normal stay-and-poll behavior.

        Best-effort: every ``probe``/``acquire`` RPC error is logged at warning
        and swallowed; ``get_core_allocation`` (the hard acquire) owns host
        lifetime — soft-join adds none. Only ``QueuePatienceRotation`` propagates
        so the surrounding host-assignment retry rotates. The cached manager is
        intentionally NOT dropped: a patience rotation does not mark the host
        failed, so the unused/enqueued entry is reused or transparently
        re-enqueued (by the ``poll`` verb) on the next attempt.
        """
        try:
            self._check_patience(collector, collective_ranks, lnc_config, hold_budget_seconds=hold_budget_seconds)
            self._join_queue(collector, collective_ranks, lnc_config, hold_budget_seconds=hold_budget_seconds)
        except QueuePatienceRotation:
            raise
        except Exception as e:  # noqa: BLE001
            logging.warning(f"[{self.ssh_alias}] Best-effort soft-join failed: {e}")

    def _attempt_manager(self, collector: IMetricsCollector) -> CoreLockManager:
        """Return the manager cached by an earlier step of this attempt for ``collector``, else build one."""
        manager = self._core_lock_manager
        if manager is not None and manager.collector is collector:
            return manager
        return self._ensure_core_lock_manager(collector)

    def _check_patience(
        self,
        collector: IMetricsCollector,
        collective_ranks: int,
        lnc_config: int,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        """Probe the queue without joining; raise ``QueuePatienceRotation`` if the ETA exceeds patience."""
        manager = self._ensure_core_lock_manager(collector)
        probe_outcome = manager.probe(collective_ranks, lnc_config, timeout_seconds=hold_budget_seconds)
        if probe_outcome.status in (AllocationStatus.QUEUED, AllocationStatus.DRAINING) and should_rotate(
            probe_outcome.worst_case_eta,
            draining=(probe_outcome.status == AllocationStatus.DRAINING),
            patience_seconds=self.patience_seconds,
        ):
            raise self._patience_rotation(probe_outcome.worst_case_eta)

    def _patience_rotation(self, worst_case_eta: int | None, *, while_acquiring: bool = False) -> QueuePatienceRotation:
        """The rotation away from this host for a worst-case wait of ``worst_case_eta`` seconds past its patience, found
        by its acquisition, after its upload, when ``while_acquiring``, else by its soft-join's probe."""
        found = " while acquiring, after its upload;" if while_acquiring else ","
        return QueuePatienceRotation(
            f"[{self.ssh_alias}] Queue ETA {worst_case_eta}s exceeds patience {self.patience_seconds}s{found} "
            "rotating host"
        )

    def _waits_past_patience(self, manager: CoreLockManager, outcome: AllocationOutcome) -> bool:
        """Whether the acquisition polling with ``manager``, whose poll answered ``outcome``, should leave the queue for
        a worst-case wait past this host's patience, as its soft-join would have (see ``should_rotate``).

        An entry that joined while what it waits behind was passed over, as a multi-node group member's uploading
        unheld is, can be quoted a longer wait once that is held. Never for a slot the lock helper holds (see
        ``CoreLockManager.slot_held``), nor for an entry the answer shows heading its queue with a region assembled
        for it, whose cores are set aside for it. Only a multi-node group member holds its slot, and a member never runs
        this acquisition, so for a single host the first exception is defence in depth.
        """
        if manager.slot_held or (outcome.position == 0 and outcome.assembled):
            return False
        return outcome.status in (AllocationStatus.QUEUED, AllocationStatus.DRAINING) and should_rotate(
            outcome.worst_case_eta,
            draining=outcome.status == AllocationStatus.DRAINING,
            patience_seconds=self.patience_seconds,
        )

    def _join_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int,
        lnc_config: int,
        *,
        hold: bool = False,
        hold_cap_seconds: int | None = None,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> AllocationOutcome:
        """Anchor a FIFO slot with one soft-join poll (``ready=False``) and return its outcome."""
        outcome = self._poll_queue(
            collector,
            collective_ranks,
            lnc_config,
            ready=False,
            hold=hold,
            hold_cap_seconds=hold_cap_seconds,
            hold_budget_seconds=hold_budget_seconds,
            soft_join=True,
        )
        logging.info(
            f"[{self.ssh_alias}] Soft-joined core queue (ready=False): "
            f"status={outcome.status} position={outcome.position}"
        )
        return outcome

    def _poll_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int,
        lnc_config: int,
        *,
        ready: bool,
        hold: bool = False,
        hold_cap_seconds: int | None = None,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
        soft_join: bool = False,
    ) -> AllocationOutcome:
        """Issue one ``acquire`` poll on this attempt's manager.

        The poll's hold window is ``hold_budget_seconds``: a commit locks the cores
        for that long. A held poll sends ``hold_cap_seconds`` as the hold cap when
        given, else this host's patience, or ``DEFAULT_PATIENCE_SECONDS`` when
        patience is not positive (rotation disabled), so a held entry always carries
        a positive cap. An unheld poll sends no cap. With ``soft_join`` the poll is
        the attempt's soft-join (see ``CoreLockManager.acquire``). If the deployed
        helper rejects the held poll's arguments, the helper is redeployed once and
        the poll retried; a second failure propagates.
        """
        if not hold:
            hold_cap_seconds = None
        elif hold_cap_seconds is None:
            hold_cap_seconds = self.patience_seconds if self.patience_seconds > 0 else DEFAULT_PATIENCE_SECONDS

        def poll() -> AllocationOutcome:
            return self._attempt_manager(collector).acquire(
                collective_ranks,
                lnc_config,
                timeout_seconds=hold_budget_seconds,
                ready=ready,
                hold=hold,
                hold_cap_seconds=hold_cap_seconds,
                soft_join=soft_join,
            )

        try:
            return poll()
        except LockAcquisitionError as e:
            if not hold or not _helper_rejected_argument(e) or not self._attempt_manager(collector).uses_lock_helper:
                raise
            logging.warning(f"[{self.ssh_alias}] Lock helper rejected a held poll ({e}); redeploying and retrying once")
            self._redeploy_lock_helper()
        return poll()

    def _redeploy_lock_helper(self) -> None:
        """Re-run the version-gated helper deploy and refresh the cached locking version."""
        self._host_locking_version = lock_client.initialize_and_deploy(self._get_remote_executor()).version
        check_lock_version(self._host_locking_version)

    def _abandon_queue(self) -> None:
        """End this attempt: flush contention metrics, best-effort dequeue, then drop the cached manager.

        No-op without a manager. Dropping the manager (as ``_release_cores`` does)
        makes any later abandon in the same attempt a no-op, so metrics are
        flushed and the entry dequeued at most once.
        """
        manager = self._core_lock_manager
        if manager is None:
            return
        try:
            # Flush this attempt's queue-wait / contention / drain-wait metrics BEFORE
            # freeing the slot so starved attempts are not invisible (success and
            # abandon are mutually exclusive within an attempt, so this never
            # double-counts the success path's flush).
            manager.record_contention_metrics()
            # Best-effort: a failed dequeue is non-fatal (TTL prune is the crash safety net).
            try:
                manager.dequeue()
            except Exception as dq_err:  # noqa: BLE001
                logging.warning(f"[{self.ssh_alias}] Best-effort dequeue failed: {dq_err}")
        finally:
            self._core_lock_manager = None

    @override
    def abandon_queue(self) -> None:
        """Dequeue any core-queue entry this attempt still holds (best-effort, idempotent).

        A no-op without a cached manager (released or already abandoned) and when
        the cached manager never enqueued: a patience rotation keeps that manager
        for reuse on a later attempt on this host and has no entry to dequeue.
        """
        try:
            manager = self._core_lock_manager
            if manager is None or not manager.has_enqueued:
                return
            self._abandon_queue()
        except Exception as e:  # noqa: BLE001
            logging.warning(f"[{self.ssh_alias}] Abandoning the core queue entry failed: {e}")

    def _lock_signal_counts(self) -> tuple[int, int]:
        """Return this attempt's ``(bump_count, reenqueue_count)``; ``(0, 0)`` without a manager."""
        manager = self._core_lock_manager
        if manager is None:
            return 0, 0
        return manager.bump_count, manager.reenqueue_count

    def _soft_join_held_seconds(self) -> float | None:
        """Seconds this attempt's soft-joined slot was held, once its soft-join has ended (see
        ``CoreLockManager.soft_join_held_seconds``); None without a manager."""
        manager = self._core_lock_manager
        return None if manager is None else manager.soft_join_held_seconds

    def _record_contention_metrics(self) -> None:
        """Flush this attempt's queue-wait / contention metrics; no-op without a manager."""
        if self._core_lock_manager is not None:
            self._core_lock_manager.record_contention_metrics()

    def _release_cores(
        self, collector: IMetricsCollector, physical_cores: list[int], *, clean_exit: bool = True
    ) -> None:
        """Best-effort release of ``physical_cores``, ending this attempt: the cached manager is dropped.

        A release that did not complete is sent once more (see ``_release``); one that still fails, or that leaves
        cores locked under a lock it could not name, is counted as ``CORE_LOCK_RELEASE_FAILED_COUNT`` on ``collector``
        (see ``_count_release_failure``), and the cores it leaves locked stay so until their lease expires.

        Dropping the manager ends this attempt's queue identity: the next poll
        mints a new entry at the tail of the queue.
        """
        try:
            # best effort release attempt. we don't much care about the outcome because core reservation
            # is time bound by its lease, so worst case scenario we are going to waste a bit of time
            self._release(physical_cores, clean_exit=clean_exit)
        except Exception as e:
            self._count_release_failure(collector, e)
        # Drop the cached manager so the next attempt always starts fresh
        # (re-minted entry_id, rebound collector, reset counters) even if it
        # skips soft-join. The collector-identity guard in
        # _ensure_core_lock_manager already prevents cross-test reuse; this
        # is defense in depth and a clean per-attempt teardown hook.
        self._core_lock_manager = None

    def _release(self, physical_cores: list[int], *, clean_exit: bool = True) -> None:
        """Release ``physical_cores`` through this attempt's manager, which is kept, so that the next poll appends the
        same entry id at the tail of the queue; no-op without a manager.

        A release that did not complete is sent once more (see ``_release_with_one_retry``). Records no metric, so it
        may run on another thread than the one using the manager's collector, though never alongside another call of
        this host's.

        Raises:
            _CoresLeftLocked: The release that took effect left cores locked under a lock it could not name, whether or
                not the release naming only their lock's expiry sent for them then unlocked them.
            Exception: Whatever the last release sent raised, when it did not complete either.
        """
        manager = self._core_lock_manager
        if manager is not None:
            self._release_with_one_retry(manager, physical_cores, clean_exit=clean_exit)

    def _count_release_failure(self, collector: IMetricsCollector, error: Exception) -> None:
        """Log ``error``, which ended a release of this host's cores (see ``_release``), and count it as
        ``CORE_LOCK_RELEASE_FAILED_COUNT`` on ``collector``. The cores stay locked until their lease expires, but for
        those a release naming only their lock's expiry unlocked after the release that could not name their lock,
        which a ``_CoresLeftLocked`` says."""
        if isinstance(error, _CoresLeftLocked):
            logging.warning(str(error))
        else:
            logging.warning(
                f"[{self.ssh_alias}] Unable to unlock cores; they stay locked until their lease expires: "
                f"{_error_line(error)}"
            )
        collector.record_metric(MetricName.CORE_LOCK_RELEASE_FAILED_COUNT, 1)

    def _count_cores_a_refused_commit_left(self, collector: IMetricsCollector, error: BaseException) -> None:
        """Count, as ``CORE_LOCK_RELEASE_FAILED_COUNT`` on ``collector``, the release of a commit refused for reporting
        no lock expiry when it may have left some of the commit's cores locked (see ``LockProtocolError``), which the
        manager warned about; nothing is recorded for any other ``error``."""
        if isinstance(error, LockProtocolError) and error.cores_left_locked:
            collector.record_metric(MetricName.CORE_LOCK_RELEASE_FAILED_COUNT, 1, "Count")

    def _release_with_one_retry(
        self, manager: CoreLockManager, physical_cores: list[int], *, clean_exit: bool = True
    ) -> None:
        """Release ``physical_cores``; a release that did not complete is sent once more.

        Sending a release again is safe whether or not the helper applied it: the helper unlocks only the cores still
        locked under this attempt's queue entry and lock expiry, so a repeat leaves alone the cores the first one
        unlocked and any core another caller has locked since, even until the same second. A release the deployed
        helper rejected for an argument it does not know, as a helper older than this client's does with the entry id,
        failed binding its arguments, before it did anything; once the helper is redeployed, which replaces only an
        older one, it is sent again naming the commit's expiry alone (see ``CoreLockManager.release``), so it also
        unlocks cores locked through the older helper, which records no owner. Any other failure is sent again after a
        reconnect, since a lost connection takes the helper's channel with it. Cores a release naming the entry left
        locked under a lock it could not name, as one an older helper rewrote without its owner, are sent one release
        naming only that expiry, which is as safe (see ``_release_by_expiry_alone``). ``clean_exit=False`` tells the
        helper the run on the cores failed, so their staged lnc history is dropped and the next holder resets them.

        Raises:
            _CoresLeftLocked: The release that took effect left cores locked under a lock it could not name: the first
                one sent, or the one sent again after a failure whose outcome is unknown that unlocked some of the
                cores, each followed by one naming only the commit's lock expiry (see ``_release_by_expiry_alone``); or
                the one sent again by that expiry alone after a rejection. One sent again after a failure whose outcome
                is unknown that unlocks none of the cores raises nothing, as the release that failed may have unlocked
                them.
            Exception: Whatever the last release sent raised, when it did not complete either.
        """
        helper_outdated = False
        try:
            left = manager.release(physical_cores, clean_exit=clean_exit)
        except _LOCK_RPC_FAILURES as e:
            logging.warning(f"[{self.ssh_alias}] Releasing cores {physical_cores} failed; retrying once: {e}")
            helper_outdated = manager.uses_lock_helper and _helper_rejected_argument(e)
        else:
            if left:
                raise self._release_by_expiry_alone(manager, left, clean_exit=clean_exit)
            return
        if helper_outdated:
            logging.warning(
                f"[{self.ssh_alias}] The deployed lock helper predates the release's arguments; redeploying it and "
                "releasing the cores by their lock's expiry"
            )
            try:
                self._redeploy_lock_helper()
            except Exception as redeploy_error:  # noqa: BLE001
                logging.warning(
                    f"[{self.ssh_alias}] Redeploying the lock helper before retrying the release failed: {redeploy_error}"
                )
            left = manager.release(physical_cores, clean_exit=clean_exit, name_entry=False)
            if left:
                raise _CoresLeftLocked(
                    f"[{self.ssh_alias}] The release by the commit's lock expiry left cores {left} locked while the "
                    "attempt's lease on them was live; they stay locked until it expires",
                    left,
                )
            return
        try:
            self._reconnect()
        except Exception as reconnect_error:  # noqa: BLE001
            logging.warning(f"[{self.ssh_alias}] Reconnect before retrying the release failed: {reconnect_error}")
        # The manager's executor opens a new channel, on the connection as it is now, for its next request.
        left = manager.release(physical_cores, clean_exit=clean_exit)
        if set(left) == set(physical_cores):
            logging.info(
                f"[{self.ssh_alias}] The release sent again unlocked none of cores {physical_cores}; the one that "
                "failed may have unlocked them before its answer was lost"
            )
            return
        if left:
            raise self._release_by_expiry_alone(manager, left, clean_exit=clean_exit)

    def _release_by_expiry_alone(
        self, manager: CoreLockManager, left: list[int], *, clean_exit: bool = True
    ) -> _CoresLeftLocked:
        """Send one release naming only the commit's lock expiry for ``left``, cores that a release naming this
        attempt's entry, answered by the lock helper, did not unlock while the lease on them was live, as under a lock
        it could not name; return the error that counts that release as failed (see ``_CoresLeftLocked``).

        Such a core still carries the commit's lock expiry: while the lease is live no other caller can lock it, and a
        lock taken once it has expired expires later, so the expiry names only this attempt's lock, as for the release
        sent again after a rejection. A failure of this release is noted on the error, never raised. Nothing is sent on
        a host locked through its trn-lockd, which records the owner of every lock and serves no release by expiry
        alone: the cores are counted as left locked until their lease expires.
        """
        if not manager.uses_lock_helper:
            return _CoresLeftLocked(
                f"[{self.ssh_alias}] trn-lockd did not unlock cores {left} under this attempt's entry while its lease on "
                "them was live; they may stay locked until their lease expires",
                left,
            )
        left_by = (
            f"[{self.ssh_alias}] The release did not unlock cores {left} while the attempt's lease on them was live, "
            "as under a lock an older lock helper wrote without an owner"
        )
        try:
            still_locked = manager.release(left, clean_exit=clean_exit, name_entry=False)
        except _LOCK_RPC_FAILURES as e:
            return _CoresLeftLocked(
                f"{left_by}; releasing them by their lock's expiry alone failed, so they may stay locked until their "
                f"lease expires: {_error_line(e)}",
                left,
            )
        if still_locked:
            return _CoresLeftLocked(
                f"{left_by}; releasing them by their lock's expiry alone left cores {still_locked} locked until their "
                "lease expires",
                still_locked,
            )
        return _CoresLeftLocked(f"{left_by}; released them by their lock's expiry alone", ())

    def _leave_lease_to_expire(
        self, collector: IMetricsCollector, physical_cores: list[int], lease: LeaseBudget | None
    ) -> None:
        """End the attempt without releasing ``physical_cores``; they stay locked until their lease expires.

        For a capture whose outcome could not be confirmed: work that may still be
        running keeps its cores until its deadline rather than sharing them with the
        next caller. Logs an operational error and records ``UNCONFIRMED_STOP_COUNT``
        on ``collector``; the cached manager is dropped as on a release.
        """
        expiry = lease.remote_expiry_epoch if lease is not None else None
        logging.error(
            f"[{self.ssh_alias}] Capture outcome unconfirmed; leaving cores {physical_cores} locked until "
            f"their lease expires at epoch {expiry if expiry is not None else 'unknown'}"
        )
        collector.record_metric(MetricName.UNCONFIRMED_STOP_COUNT, 1, "Count")
        self._core_lock_manager = None

    @override
    @contextlib.contextmanager
    def get_core_allocation(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        timeout_seconds: int = 9000,
        poll_period_seconds: int = POLL_PERIOD,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> Generator[CoreAllocation, None, None]:
        """
        Allocate logical cores for execution by locking physical cores.

        Physical cores are locked to prevent conflicts between LNC1 and LNC2 tests.
        Logical core IDs are returned for use with NEURON_RT_VISIBLE_CORES. The cores
        are locked for ``hold_budget_seconds`` and the yielded allocation carries that
        lease. On exit they are released, or left to expire when the allocation's
        release was withheld. A poll whose worst-case wait is past this host's patience
        ends the acquisition as the soft-join's patience check does (see
        ``_waits_past_patience``): the entry is dequeued, best effort, the rotation is
        counted as ``CORE_LOCK_PATIENCE_ROTATION_AFTER_UPLOAD_COUNT`` on ``collector``, as
        it throws the attempt's upload away, and ``QueuePatienceRotation`` is raised. A
        commit refused for reporting no lock expiry whose cores may be left locked is
        counted as ``CORE_LOCK_RELEASE_FAILED_COUNT`` on ``collector`` (see
        ``_count_cores_a_refused_commit_left``).
        """
        collector.add_dimension({MetricName.INSTANCE_TYPE: self.get_instance_type()})

        # Reuse the cached manager (and its entry_id) if soft_join_queue already
        # created one during artifact upload; otherwise build it now.
        core_lock_manager = self._ensure_core_lock_manager(collector)

        with collector.timer(MetricName.CORE_ALLOCATION_TIME):
            logging.info(
                f"[{self.ssh_alias}] Trying to acquire {collective_ranks} logical cores (lnc_config={lnc_config})"
            )

            # Poll until we get cores or timeout
            max_retryable_errors = MAX_RETRYABLE_LOCK_ERRORS
            # Liveness invariant: STALE_THRESHOLD must cover the poll loop's full
            # retry budget *including jitter* so a caller actively retrying
            # through transient SSH disruption is never pruned out from under
            # itself mid-budget. The real inter-refresh gap is POLL_PERIOD +
            # up to POLL_JITTER_MAX, so the budget is max_retryable_errors
            # refreshes at that spacing.
            assert STALE_THRESHOLD >= max_retryable_errors * (POLL_PERIOD + POLL_JITTER_MAX)
            consecutive_retryable_errors = 0
            start_time = time.time()
            outcome = None

            while time.time() - start_time < timeout_seconds:
                try:
                    # Artifacts are uploaded before acquisition in the current
                    # ordering, so the caller is always ready to commit.
                    outcome = self._poll_queue(
                        collector, collective_ranks, lnc_config, ready=True, hold_budget_seconds=hold_budget_seconds
                    )
                    consecutive_retryable_errors = 0
                    if outcome.status == AllocationStatus.ALLOCATED:
                        break
                    if outcome.status == AllocationStatus.DRAINING:
                        # Host draining: stay-and-probe. Keep polling
                        # the same host without counting this as a retryable error
                        # and without aborting. Drains are typically fleet-wide, so
                        # rotating off would just land on another draining host, so
                        # position is preserved organically as last_seen_ts keeps
                        # refreshing.
                        logging.info(
                            f"[{self.ssh_alias}] Host draining; continuing to poll (position={outcome.position})"
                        )
                    # QUEUED / DRAINING: no cores yet, keep polling.
                except (LockAcquisitionError, LockVersionError) as e:
                    logging.warning(f"[{self.ssh_alias}] Lock error (retryable={e.retryable}): {e}")
                    if not e.retryable:
                        self._count_cores_a_refused_commit_left(collector, e)
                        raise
                    consecutive_retryable_errors += 1
                    # An error is not evidence the caller is near the front, so
                    # discard any stale near-front position from a prior
                    # successful poll; the cadence below must fall back to the
                    # SLOW base (select_poll_base(None) -> slow) instead of
                    # fast-spinning and burning the retry budget early.
                    outcome = None
                    if consecutive_retryable_errors >= max_retryable_errors:
                        self._abandon_queue()
                        raise OSError(
                            f"[{self.ssh_alias}] Lock acquisition failed after {max_retryable_errors} "
                            f"consecutive retryable errors. Last error: {e}"
                        ) from e
                if outcome is not None and self._waits_past_patience(core_lock_manager, outcome):
                    self._abandon_queue()
                    collector.record_metric(MetricName.CORE_LOCK_PATIENCE_ROTATION_AFTER_UPLOAD_COUNT, 1, "Count")
                    raise self._patience_rotation(outcome.worst_case_eta, while_acquiring=True)
                base = select_poll_base(
                    outcome.position if outcome is not None else None,
                    slow=poll_period_seconds,
                )
                jitter = random.uniform(0, POLL_JITTER_MAX)
                time.sleep(base + jitter)

            if outcome is None or outcome.status != AllocationStatus.ALLOCATED:
                self._abandon_queue()
                raise TimeoutException(
                    f"[{self.ssh_alias}] Unable to allocate {collective_ranks} logical cores within {timeout_seconds}s"
                )

            logical_cores = outcome.logical_cores
            physical_cores = outcome.physical_cores
            if logical_cores is None or physical_cores is None:
                self._abandon_queue()
                raise TimeoutException(
                    f"[{self.ssh_alias}] Allocation reported success without a core assignment "
                    f"(logical={logical_cores}, physical={physical_cores})"
                )
            core_lock_manager.record_contention_metrics()
            logging.info(f"[{self.ssh_alias}] Allocated logical cores {logical_cores} (physical: {physical_cores})")

        allocation = CoreAllocation(
            host_id=self.ssh_alias,
            logical_core_ids=logical_cores,
            lnc_config=lnc_config,
            should_reset_cores=outcome.should_reset_cores if outcome.should_reset_cores is not None else True,
            lease=outcome.lease,
        )
        try:
            yield allocation
        finally:
            if allocation.release_disposition is ReleaseDisposition.RELEASE_NOW:
                self._release_cores(collector, physical_cores, clean_exit=allocation.clean_exit)
            else:
                self._leave_lease_to_expire(collector, physical_cores, allocation.lease)

    @override
    def get_neuron_device_info(self) -> list[NeuronDeviceInfo]:
        """Get Neuron device information from remote host with retry logic. Cached after first call."""
        return list(self._get_neuron_ls_report().devices)

    def _get_neuron_ls_report(self) -> NeuronLsReport:
        """Run neuron-ls once (with retry) and cache the parsed report, devices and deployment alike.
        Raises if the command fails or reports no devices; nothing is cached then."""
        if self._cached_neuron_ls_report is not None:
            return self._cached_neuron_ls_report
        result = self.__run_with_retry__(neuron_ls_json_command(self.neuron_ls_path), hide=True)
        if result.failed:
            raise RemoteExecutionException(f"Unable to find neuron device on {self.ssh_alias}", result)
        logging.debug("neuron-ls output: %s", result.stdout)
        report = NeuronLsReport.from_stdout(result.stdout)
        if not report.devices:
            raise NoNeuronDevicesException(self.ssh_alias)
        self._cached_neuron_ls_report = report
        return report

    @override
    def probe_identity(self, platform: Platforms) -> ResolvedHost:
        """The base identity plus the multi-node deployment from the same cached neuron-ls report
        (all ``None`` for a single-node host or a neuron-ls predating instance-level output)."""
        report = self._get_neuron_ls_report()
        return replace(
            super().probe_identity(platform),
            logical_host_id=report.logical_host_id,
            logical_host_rank=report.logical_host_rank,
            logical_host_size=report.logical_host_size,
        )

    def get_instance_type(self) -> str:
        return self.get_neuron_device_info()[0].instance_type

    @override
    def check_files(self, expected: Sequence[ExpectedFile]) -> FilePresenceReport:
        """Run the check on the host through its remote executor, in one request for the whole list.

        The executor serves one call at a time: a call made while another is in progress waits for it, and that wait
        counts against the time limit below. Raises ``ConnectionError``, naming the host, when the executor cannot
        reach the host or fails, and when the host has not answered within ``FILE_CHECK_TIMEOUT_SECONDS``. That time
        limit covers connecting, starting the executor's server when it is not running, and the request; a connect that
        begins before the limit can end after it, at the limits of the connection itself. A missing file is a finding
        in the report, not an error.

        A connection that cannot be made is attempted again, after a pause, up to ``FILE_CHECK_CONNECT_ATTEMPTS``
        attempts in all and while at least ``FILE_CHECK_MIN_ATTEMPT_SECONDS`` of the time limit is left after the
        pause; each attempt has the time that is left. A host key that does not match is final, as is, once
        connected, a failure of the check or its running out of time. So is a request that cannot be prepared on this
        machine, because the source of the function it sends cannot be loaded: that is no failure to connect and none
        of the host, so ``RemoteSourceUnavailableError``, which is not an ``OSError``, is raised as it is, at once, and
        the retry loop does not mark the host unavailable.
        """
        payload = [[file.path, file.bytes] for file in expected]
        deadline = time.monotonic() + FILE_CHECK_TIMEOUT_SECONDS
        attempt = 0
        last_error: Exception | None = None  # why the attempt before the current one failed
        while True:
            left = deadline - time.monotonic()
            if left < FILE_CHECK_MIN_ATTEMPT_SECONDS:
                # A pause or a connect took the rest of the time, so an attempt started now could not finish.
                after = f"; the last attempt failed: {last_error}" if last_error is not None else ""
                raise ConnectionError(
                    f"[{self.ssh_alias}] file-presence check ran out of time ({FILE_CHECK_TIMEOUT_SECONDS:g} s) "
                    f"after {attempt} attempt(s){after}"
                ) from last_error
            attempt += 1
            try:
                raw = self._get_remote_executor(start=False).call_function_with_timeout(
                    stat_expected_files, left, expected=payload
                )
            except RemoteExecutorTimeout as e:
                # Name the limit of the check: the error of the executor names the time that was left to this attempt.
                raise ConnectionError(
                    f"[{self.ssh_alias}] file-presence check did not finish within {FILE_CHECK_TIMEOUT_SECONDS:g} s"
                ) from e
            except RemoteSourceUnavailableError:
                # A local fault that every attempt and every host would hit: not turned into a connection error.
                raise
            except RemoteExecutorError as e:
                raise ConnectionError(f"[{self.ssh_alias}] file-presence check failed: {e}") from e
            except (SSHException, OSError, EOFError) as e:
                # What the connection raises when the host refuses or drops it, or does not answer its handshake. That
                # includes a login that fails because the connection drops or times out while it runs. The executor
                # connects anew in its next call, so the pause is all that the next attempt needs. A host key that does
                # not match would not match again, so it ends the attempts. A source file that cannot be loaded here
                # raises the executor's own error, not an OSError, so it is not caught here and ends the check at once.
                last_error = e
                pause = FILE_CHECK_CONNECT_BASE_DELAY_SECONDS * 2 ** (attempt - 1) + random.uniform(0, 1)
                bad_host_key = isinstance(e, BadHostKeyException)
                # An attempt needs FILE_CHECK_MIN_ATTEMPT_SECONDS at least, so a pause after which less is left is
                # not slept.
                too_late = time.monotonic() + pause > deadline - FILE_CHECK_MIN_ATTEMPT_SECONDS
                if bad_host_key or attempt == FILE_CHECK_CONNECT_ATTEMPTS or too_late:
                    raise ConnectionError(
                        f"[{self.ssh_alias}] file-presence check could not connect after {attempt} attempt(s): {e}"
                    ) from e
                logging.warning(
                    f"[{self.ssh_alias}] Connection error before the file-presence check (attempt {attempt} of "
                    f"{FILE_CHECK_CONNECT_ATTEMPTS}): {e}. Trying again in {pause:.1f} s"
                )
                time.sleep(pause)
            else:
                return FilePresenceReport.from_raw(raw)


# A multi-node group runs a capture only as one inference request, which plans and launches each member's own capture;
# the single command and the single-host steps of execute_command have no member to run on.
_GROUP_RUNS_ONLY_INFERENCE = (
    "a multi-node group runs a capture only as an inference request, through execute_inference, not as a single command"
)


def tag_failed_host(error: BaseException, host_id: str) -> None:
    """Attribute ``error`` to ``host_id`` unless an inner call already attributed it."""
    if getattr(error, "failed_host_id", None) is None:
        error.failed_host_id = host_id  # ty: ignore[unresolved-attribute]


def tag_capture_may_have_run(error: BaseException) -> None:
    """Mark ``error`` as having ended a capture phase once a capture may have been sent (see
    ``capture_may_have_run``)."""
    error.capture_may_have_run = True  # ty: ignore[unresolved-attribute]


def capture_may_have_run(error: BaseException) -> bool:
    """Whether ``error`` ended a capture phase between the launch and the decision on its outcome (see
    ``Host._run_capture_phase``): a capture sent may still be running, so the request must not send it again, to this
    host or another, whatever the error's type."""
    return getattr(error, "capture_may_have_run", False) is True


def _exit_attributed_to(
    host_id: str, manager: contextlib.AbstractContextManager[str]
) -> Callable[[type[BaseException] | None, BaseException | None, TracebackType | None], bool | None]:
    """``manager.__exit__``, with an error the exit raises attributed to ``host_id`` (see ``tag_failed_host``).

    Only an error of the exit's own is attributed. An exit usually lets an error it was handed propagate by returning
    false, but one may raise it again instead: that error, as the body's or another member's, passes through with the
    attribution it had.
    """

    def exit_manager(
        exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> bool | None:
        try:
            return manager.__exit__(exc_type, exc, tb)
        except BaseException as error:
            if error is not exc:
                tag_failed_host(error, host_id)
            raise

    return exit_manager


@dataclass(frozen=True)
class GroupAttemptPolicy:
    """Contention bounds for one group allocation attempt, shared by every member.

    ``hold_cap_seconds`` is sent with every held poll, the held refreshes a member
    makes once its upload has ended included. ``partial_wait_seconds`` is the stall
    budget: how long the group waits, partially assembled, while a lagging member waits
    on another queue entry (see ``_CycleReadiness.stalled``) and no lagging member
    reaches a new best queue position, before it attempts to withdraw every queue entry
    and retries. ``retry_backoff_seconds`` is the group's sleep between that withdrawal and
    the rotation it raises (see ``SshHostGroup._withdraw``).
    """

    hold_cap_seconds: int
    partial_wait_seconds: float
    retry_backoff_seconds: float


def sample_group_attempt_policy(base_seconds: int, rng: Random) -> GroupAttemptPolicy:
    """Sample a policy from ``base_seconds`` (see ``SshHostGroup._attempt_policy``).

    - Hold cap in [0.9, 1.1] x base: equal caps on two groups whose held entries cross
      on two hosts lapse in the same poll and swap the crossing forever.
    - Partial wait (stall budget) in [0.5, 0.75] x base: numerically below the smallest
      cap. This does not guarantee a stuck group withdraws before its held regions are
      bumped: the helper starts a region's cap when it assembles, which can happen once a
      member's own upload has ended, while the others still upload, and the stall clock
      starts later, at the first allocation poll that observes the stall. Either outcome
      is live: a bumped region rejoins the tail and the stall clock keeps running. The
      0.25 x base spread (45s at the 180s default, 9 poll periods) makes two groups stuck
      since the same poll usually withdraw in different polls.
    - Backoff in [1, 2] poll periods: the peer that the withdrawal unblocks commits on
      its next poll, before the withdrawn group joins again. A group that withdraws while
      a member waits at its queue head behind another caller's lock is not retried on its
      hosts before that lock is due to end, less its upload, unless another deployment is
      untried (see ``SshHostGroup._withdraw``).
    """
    return GroupAttemptPolicy(
        hold_cap_seconds=max(1, round(rng.uniform(0.9, 1.1) * base_seconds)),
        partial_wait_seconds=rng.uniform(0.5, 0.75) * base_seconds,
        retry_backoff_seconds=rng.uniform(POLL_PERIOD, 2 * POLL_PERIOD),
    )


class _StallReason(Enum):
    """How a lagging member of a group waits on another queue entry (see ``_CycleReadiness.stalled_member``)."""

    BEHIND_A_PREDECESSOR = "is behind a predecessor"
    CROSSED_AT_THE_QUEUE_HEAD = "is crossed at the queue head"


@dataclass(frozen=True)
class _CycleReadiness:
    """Outcome of one wait cycle: every member assembled, only some assembled, or any member draining.

    ``positions`` and ``etas`` hold each member's 0-based queue position and worst-case ETA in rank order (None when the
    poll reported none or no answer came). ``lagging`` holds the rank indices of the members not assembled, among them
    ``unanswered``: those whose poll had not been answered when the cycle stopped waiting, and ``set_aside_elsewhere``:
    those whose answer showed them at the head of their queue, asking for every core of their host, with none of those
    cores locked (a worst-case ETA of 0, which for the head of a queue counts locked cores only), and yet not assembled.
    Every placement of the lock helper places a held entry at the head of the queue before any entry behind it, so such
    a member's cores are set aside for an entry behind it, as for another group's member that held its entry while this
    one was not held yet. Only the answer to the poll that appended the entry anew, as after a rollback or a prune,
    reads the same without that, since it never shows a region yet. An answer the lock helper flags as having appended
    the entry anew or moved it to the tail (see ``AllocationOutcome.re_enqueued`` and ``bumped``) is never
    ``set_aside_elsewhere``; one to a poll that appended the entry anew after another caller's poll or dequeue dropped it
    carries no such flag. ``retryable_error`` is the last retryable lock error a member's poll raised in the cycle, which
    the cycle raises once its answers are accounted for.
    """

    all_ready: bool
    partial: bool
    draining: bool
    positions: tuple[int | None, ...]
    lagging: tuple[int, ...]
    unanswered: tuple[int, ...]
    set_aside_elsewhere: tuple[int, ...]
    etas: tuple[int | None, ...]
    retryable_error: LockAcquisitionError | LockVersionError | None

    def stalled_member(self, set_aside_before: Collection[int]) -> tuple[int, _StallReason] | None:
        """The first lagging member, in rank order, that waits on another queue entry while the group is partially
        assembled, and how it waits; None when the group is not stalled.

        A lagging member waits on another entry when it is queued behind predecessors, or when its cores are set aside
        for an entry behind it, as ``set_aside_elsewhere`` shows in this cycle and ``set_aside_before`` in that member's
        answer before this one (see ``carry_set_aside``): one such answer alone may be the one that appended the entry
        anew. Two groups whose members held their entries in opposite orders on two hosts stall each other that way,
        each assembled on one host and heading the other host's queue. A lagging member at its queue head whose cores
        are locked waits for active work to release them, which is ordinary progress and stalls nothing; so does one
        asking for only part of its host, whose unlocked cores, enough by count, can lie in aligned blocks that each
        hold a locked core. A lagging member with an unknown position is conservatively counted as queued behind
        predecessors.
        """
        if not self.partial:
            return None
        for index in self.lagging:
            if self.positions[index] != 0:
                return index, _StallReason.BEHIND_A_PREDECESSOR
            if index in self.set_aside_elsewhere and index in set_aside_before:
                return index, _StallReason.CROSSED_AT_THE_QUEUE_HEAD
        return None

    def stalled(self, set_aside_before: Collection[int]) -> bool:
        """Whether the group is partially assembled while a lagging member waits on another queue entry (see
        ``stalled_member``)."""
        return self.stalled_member(set_aside_before) is not None

    def carry_set_aside(self, set_aside_before: Collection[int]) -> frozenset[int]:
        """The members whose last answer showed their cores set aside for an entry behind them: those whose answer in
        this cycle did, and those of ``set_aside_before`` that did not answer in it. A member answers every other cycle
        at best when its lock helper calls take longer than the answer wait, so what a member showed is kept through
        the cycles it has not answered, whatever another member's call did meanwhile. A member's own retryable error
        drops it, as its entry may have been dropped and appended anew since, and so does an answer of its that the lock
        helper flags as having appended the entry anew or moved it to the tail: the answer to the poll that appended it
        reads the same without its cores being set aside for anyone."""
        return frozenset(self.set_aside_elsewhere) | (frozenset(set_aside_before) & frozenset(self.unanswered))

    def lease_wait_seconds(self) -> int | None:
        """The longest worst-case ETA of a lagging member heading its queue without being assembled: the wait for
        another caller's lock on its cores to end, which, at the head of the queue, is all the ETA counts. None when no
        such member is quoted a wait. Behind predecessors, an ETA also counts what they would hold, which a withdrawal
        can itself free, as when two groups cross."""
        waits = []
        for index in self.lagging:
            eta = self.etas[index]
            if self.positions[index] == 0 and eta is not None and eta > 0:
                waits.append(eta)
        return max(waits, default=None)


class _MemberMetricsCollector(NoopMetricsCollector):
    """Discards metrics but carries the caller's test name, so lock-helper event logs still name the test."""

    def __init__(self, test_name: str):
        super().__init__()
        self.test_name = test_name


class _MemberPolls:
    """The lock helper calls of a group's members during one allocation, each member's sent from a thread of its own.

    The pool has one thread per member and a member has at most one call at a time: ``send`` starts the member's poll
    at once, and the member is sent no other until that poll has ended and ``take_answers`` has handed it over.
    ``wait_for_answers`` waits for the polls in flight no longer than ``answer_wait_seconds``, through ``call_wait``
    (see ``CallWait``); a poll that has not ended by then stays in flight, its lock helper call ending by its own
    deadline, while the other members are polled and answered as usual. Each member's calls go over that member's own
    connection, so no member's call waits for another's. A rollback's releases are calls of the members they release,
    so they go through the same threads (``send_release``), and a member is sent nothing else until its release has
    ended and ``take_releases`` has handed it over. ``sleep_out_cycle`` sleeps out the poll period of a cycle from when
    it began. ``member_ids`` names the members, in rank order, in what is logged. A poll reported as not answered (see
    ``report_unanswered``) is counted in ``unanswered_count``, and its answer, once taken, is logged with how long it
    took.

    Used from the allocating thread only. ``close`` waits for every poll and release still in flight and hands over
    the polls not taken, and every commit not settled, so that the caller releases or dequeues entries only once no
    call is on its way to a host, and releases the cores of a commit whose answer it took but did not get to record.
    """

    def __init__(
        self,
        member_ids: Sequence[str],
        name: str,
        *,
        poll_period_seconds: float,
        answer_wait_seconds: float,
        call_wait: CallWait = wait_for_calls,
    ) -> None:
        self._member_ids = tuple(member_ids)
        self._pool = ThreadPoolExecutor(max_workers=len(self._member_ids), thread_name_prefix=name)
        self._polls: dict[int, Future[AllocationOutcome]] = {}
        # When each member's poll in flight was sent, as a time.time() value.
        self._sent_at: dict[int, float] = {}
        # Commits sent, by rank index, kept from when they are sent, through being taken, until the caller has recorded
        # what they locked (see settle_commit).
        self._unsettled_commits: dict[int, Future[AllocationOutcome]] = {}
        # Releases sent, by rank index, until they are taken.
        self._releases: dict[int, Future[object]] = {}
        # Members whose poll in flight has been reported as not answered.
        self._reported: set[int] = set()
        self._poll_period_seconds = poll_period_seconds
        self._call_wait = call_wait
        self.answer_wait_seconds = answer_wait_seconds
        # Polls reported as not answered within the answer wait.
        self.unanswered_count = 0

    def is_idle(self, index: int) -> bool:
        """Whether member ``index`` has no poll or release that is in flight or has ended without being taken."""
        return index not in self._polls and index not in self._releases

    def send(self, index: int, poll: Callable[[], AllocationOutcome], *, commit: bool = False) -> None:
        """Start ``poll``, member ``index``'s, on a thread of the pool. A ``commit`` is also kept, once taken, until
        ``settle_commit``, so that ``close`` hands it over should the caller not get to record what it locked.

        Raises:
            RuntimeError: Member ``index`` has a poll or a release that has not been taken.
        """
        if not self.is_idle(index):
            raise RuntimeError(f"member {index} already has a call that has not been taken")
        future = self._pool.submit(poll)
        self._polls[index] = future
        self._sent_at[index] = time.time()
        if commit:
            self._unsettled_commits[index] = future
        self._reported.discard(index)

    def send_release(self, index: int, release: Callable[[], object]) -> None:
        """Start ``release``, member ``index``'s release of the cores it committed, on a thread of the pool.

        Raises:
            RuntimeError: Member ``index`` has a poll or a release that has not been taken.
        """
        if not self.is_idle(index):
            raise RuntimeError(f"member {index} already has a call that has not been taken")
        self._releases[index] = self._pool.submit(release)

    @property
    def releasing(self) -> bool:
        """Whether a release has been sent and not taken."""
        return bool(self._releases)

    def _in_flight(self) -> dict[int, Future[Any]]:
        """Every member's call that has been sent and not taken, by rank index; a member has at most one."""
        return {**self._polls, **self._releases}

    def wait_for_releases(self) -> None:
        """Wait no longer than ``answer_wait_seconds`` for the releases in flight to end."""
        if self._releases:
            self._call_wait(dict(self._releases), self._in_flight(), self.answer_wait_seconds)

    def take_releases(self) -> dict[int, Future[object]]:
        """Hand over, by rank index, the releases that have ended; those members are idle again."""
        ended = {index: future for index, future in self._releases.items() if future.done()}
        for index in ended:
            del self._releases[index]
        return ended

    def settle_commit(self, index: int) -> None:
        """Forget member ``index``'s commit: the caller has recorded what it locked, that it locked nothing, or the
        error it raised."""
        self._unsettled_commits.pop(index, None)

    def wait_for_answers(self, members: Collection[int] | None = None) -> None:
        """Wait no longer than ``answer_wait_seconds`` for the polls in flight, or those of ``members``, to end."""
        awaited = {index: future for index, future in self._polls.items() if members is None or index in members}
        if awaited:
            self._call_wait(awaited, self._in_flight(), self.answer_wait_seconds)

    def take_answers(self, members: Collection[int] | None = None) -> dict[int, Future[AllocationOutcome]]:
        """Hand over, by rank index, the ended polls of every member or of ``members``; those members are idle again.

        The answer of a poll reported as not answered is logged with how long after it was sent it is taken.
        """
        ended = {
            index: future
            for index, future in self._polls.items()
            if future.done() and (members is None or index in members)
        }
        for index in ended:
            del self._polls[index]
            sent_at = self._sent_at.pop(index)
            if index in self._reported:
                logging.info(
                    f"[{self._member_ids[index]}] Lock helper answered the poll that had not been answered, "
                    f"{time.time() - sent_at:.1f}s after it was sent"
                )
        return ended

    def report_unanswered(self, index: int) -> bool:
        """Note that member ``index``'s poll in flight has not been answered; return whether it had not been noted
        before, so that each poll is reported, and counted in ``unanswered_count``, once however many cycles it stays
        unanswered."""
        if index in self._reported:
            return False
        self._reported.add(index)
        self.unanswered_count += 1
        return True

    def sleep_out_cycle(self, started: float) -> None:
        """Sleep until a poll period, plus up to ``POLL_JITTER_MAX``, has passed since ``started`` (a ``time.time()``
        value), however long the cycle took; never longer than one period, should the clock have stepped back."""
        period = self._poll_period_seconds + random.uniform(0, POLL_JITTER_MAX)
        time.sleep(min(period, max(0.0, period - (time.time() - started))))

    def close(self) -> dict[int, Future[AllocationOutcome]]:
        """Wait for every poll and release in flight to end, stop the pool's threads and hand over, once, the polls not
        taken and the commits not settled. A release not taken is dropped: the rollback that sent it had not ended, so
        its member is still among the caller's committed ones, and releasing it again unlocks nothing that an applied
        release unlocked already."""
        self._pool.shutdown(wait=True)
        ended = self.take_answers()
        ended.update(self._unsettled_commits)
        self._unsettled_commits.clear()
        self._releases.clear()
        return ended


@final
class SshHostGroup(Host):
    """One execution target spanning the SshHost members of a multi-node deployment.

    Members are held in rank order and the primary (first) member identifies the
    group. Supports identity, capacity, device discovery, the soft-join queue
    reservation, concurrent preparation of every member, coordinated core
    allocation, finding a rendezvous port every member can bind and checking that
    every member reaches the root there, and running one inference request across
    the members (``execute_inference``): every member launches its own capture at
    once, a lost result is resolved from the declared capture artifacts on the
    member that lost it, post-lock processing runs on the profiled member, and the
    members' downloads are merged into one artifact directory. A single command
    (``execute_command``) is not run across members.

    Each member call receives a member collector: the primary gets the caller's
    collector and every other member a metrics-discarding one, so a group test
    records one set of per-host lock, upload, setup and download metrics (the primary's)
    and only the primary's calls touch the caller's collector concurrently.
    Group-level signals are recorded on the caller's collector from the calling
    thread: ``GROUP_PREPARE_TIME``, ``GROUP_COMMIT_ROLLBACK_COUNT``, the member
    maxima ``GROUP_MEMBER_MAX_BUMP_COUNT`` / ``GROUP_MEMBER_MAX_REENQUEUE_COUNT`` /
    ``GROUP_MEMBER_MAX_CORES_HELD_TIME``, ``GROUP_STALL_WITHDRAWAL_COUNT``,
    ``GROUP_UNANSWERED_POLL_COUNT``, ``CORE_LOCK_RELEASE_FAILED_COUNT`` for every
    member's release, ``REMOTE_CLEANUP_FAILED_COUNT`` for every member's removal of its
    working directory, ``UNCONFIRMED_STOP_COUNT`` for every member whose release was
    withheld, ``GROUP_LAUNCH_TIME`` and ``GROUP_CAPTURE_TIME`` for the members' captures,
    and ``OUTPUT_COVERAGE_RANK_COUNT`` for their merged downloads.

    Each attempt (soft-join through release or abandon) samples one
    ``GroupAttemptPolicy`` from ``rng``, by default a ``SystemRandom`` so groups in
    differently seeded or identically seeded processes draw independent bounds.
    ``call_wait`` is how the allocation waits for its members' lock helper calls (see
    ``CallWait``), by default on the real clock.

    ``rotate_on_patience`` enables the soft-join patience gate. The caller enables it only
    while another eligible unit is untried, or once the claimed unit is no longer eligible: a
    group passes the gate only when every member is under patience in the same pass, which a
    single busy deployment may never reach.

    A group built from a claim carries the deployment facts the host state recorded for that
    claim as ``placement``: the members' ranks, physical-core capacities and collective
    addresses, with the members in rank order. ``placement`` comes from the claim, not from a
    member connection's cached neuron-ls report, and a later refresh of the host state changes
    only later claims.
    """

    def __init__(
        self,
        members: tuple[SshHost, ...],
        *,
        rng: Random | None = None,
        rotate_on_patience: bool = True,
        placement: ClaimedDeployment | None = None,
        call_wait: CallWait = wait_for_calls,
    ):
        if not members:
            raise ValueError("SshHostGroup needs at least one member")
        member_ids = [member.get_host_id() for member in members]
        if len(set(member_ids)) != len(member_ids):
            raise ValueError(f"SshHostGroup members must be distinct, got {member_ids}")
        if placement is not None and list(placement.member_ids) != member_ids:
            raise ValueError(
                f"SshHostGroup members {member_ids} are not the hosts of deployment {placement.deployment_id} "
                f"in rank order, {list(placement.member_ids)}"
            )
        self._members = members
        self._placement = placement
        # First member not ready (or not committed) in the latest lock cycle; blamed on timeout.
        self._lagging_member: SshHost | None = None
        # Member collectors for the caller collector they were built for; reused across soft-join,
        # prepare and allocation so each member's cached lock manager (bound to its collector) stays valid.
        self._collectors_owner: IMetricsCollector | None = None
        self._collectors: tuple[IMetricsCollector, ...] = ()
        self._rng: Random = rng if rng is not None else SystemRandom()
        self._rotate_on_patience = rotate_on_patience
        # Sampled on first use in an attempt; cleared when the attempt ends (see _end_attempt).
        self._policy: GroupAttemptPolicy | None = None
        self._call_wait = call_wait
        # How long the members of this attempt's preparation took to upload (see _UploadBarrier.upload_seconds); None
        # until every member has arrived, and once the attempt ends.
        self._upload_seconds: float | None = None

    def _end_attempt(self) -> None:
        """End this attempt: forget its policy and its upload time, so that the next attempt samples and measures its
        own."""
        self._policy = None
        self._upload_seconds = None

    def _attempt_policy(self) -> GroupAttemptPolicy:
        """Return this attempt's policy, sampling it from the smallest positive member patience on first use.

        With no positive patience the base is ``DEFAULT_PATIENCE_SECONDS``: disabling
        ETA-based rotation (patience <= 0) does not disable group liveness recovery, so
        the stall budget stays positive and a stalled group still withdraws.
        """
        if self._policy is None:
            patience = [member.patience_seconds for member in self._members if member.patience_seconds > 0]
            base = min(patience) if patience else DEFAULT_PATIENCE_SECONDS
            self._policy = sample_group_attempt_policy(base, self._rng)
        return self._policy

    def _member_collectors(self, collector: IMetricsCollector) -> tuple[IMetricsCollector, ...]:
        """Return the per-member collectors (rank order) for ``collector``, creating them on first use."""
        if self._collectors_owner is not collector:
            test_name = getattr(collector, "test_name", "") or ""
            self._collectors = (collector, *(_MemberMetricsCollector(test_name) for _ in self._members[1:]))
            self._collectors_owner = collector
        return self._collectors

    @property
    @override
    def hosts(self) -> tuple[SshHost, ...]:
        return self._members

    @property
    def placement(self) -> ClaimedDeployment | None:
        """The deployment facts recorded for the claim this group was built from, or None without a claim."""
        return self._placement

    def require_placement(self) -> ClaimedDeployment:
        """``placement``, for a step that cannot run without the claimed deployment facts.

        Raises:
            RuntimeError: The group was built without a claim.
        """
        if self._placement is None:
            raise RuntimeError(f"SshHostGroup {self.get_host_id()} was built without a claimed placement")
        return self._placement

    @override
    def get_host_id(self) -> str:
        return self._members[0].get_host_id()

    @override
    def get_total_physical_cores(self) -> int:
        return sum(member.get_total_physical_cores() for member in self._members)

    @override
    def get_neuron_device_info(self) -> list[NeuronDeviceInfo]:
        return [device for member in self._members for device in member.get_neuron_device_info()]

    @override
    def probe_identity(self, platform: Platforms) -> ResolvedHost:
        """A group spans several store rows, so it has no single identity; probe each member."""
        raise NotImplementedError("Probe the members of an SshHostGroup individually")

    def _ranks_per_member(self, collective_ranks: int) -> int:
        if collective_ranks % len(self._members) != 0:
            raise ValueError(
                f"{collective_ranks} collective ranks cannot be split evenly across {len(self._members)} hosts"
            )
        return collective_ranks // len(self._members)

    @override
    def soft_join_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        """Reserve a FIFO slot on every member; with ``rotate_on_patience``, none if any member exceeds patience.

        With ``rotate_on_patience``, every member's patience is checked before any
        member joins, so a ``QueuePatienceRotation`` leaves no entry behind. Without
        it, every member joins without a probe; the hold cap and the stall budget
        bound what the held entries cost. Every member joins as a single host does,
        without a hold: nothing is set aside for its entry, so other callers can use
        its host while it uploads, and on a host with free cores a readiness grace
        that lapses moves the entry to the tail of the queue. The group's
        ``prepare_host`` has each member refresh its entry while it uploads, hold it
        with this attempt's hold cap once its own upload has ended, so its cores are
        set aside, and keep refreshing it until every member's upload has ended; an
        entry is dropped, and rejoins at the tail on the next poll, only once it has
        gone unrefreshed for longer than the stale threshold, as when its refreshes
        keep failing or its member's lock helper channel is lost. Other errors are
        logged per member; a member whose patience check failed is not joined. Every
        probe and join carries ``hold_budget_seconds`` as the hold window.
        """
        ranks_per_member = self._ranks_per_member(collective_ranks)
        collectors = self._member_collectors(collector)
        joinable: list[tuple[SshHost, IMetricsCollector]] = []
        for member, member_collector in zip(self._members, collectors, strict=True):
            if not self._rotate_on_patience:
                joinable.append((member, member_collector))
                continue
            try:
                member._check_patience(
                    member_collector, ranks_per_member, lnc_config, hold_budget_seconds=hold_budget_seconds
                )
            except QueuePatienceRotation:
                self._end_attempt()
                raise
            except Exception as e:  # noqa: BLE001
                logging.warning(f"[{member.get_host_id()}] Best-effort patience check failed: {e}")
                logging.warning(f"[{member.get_host_id()}] Skipping soft-join after the failed patience check")
                continue
            joinable.append((member, member_collector))
        for member, member_collector in joinable:
            try:
                member._join_queue(
                    member_collector, ranks_per_member, lnc_config, hold_budget_seconds=hold_budget_seconds
                )
            except Exception as e:  # noqa: BLE001
                logging.warning(f"[{member.get_host_id()}] Best-effort soft-join failed: {e}")

    @override
    def abandon_queue(self) -> None:
        """Dequeue every member's core-queue entry this attempt still holds (best-effort, idempotent).

        Applies ``SshHost.abandon_queue`` per member, so only members whose manager enqueued are abandoned.
        Ends the attempt, so the next one samples a new policy (see ``_end_attempt``).
        """
        self._end_attempt()
        for member in self._members:
            member.abandon_queue()

    @override
    @contextlib.contextmanager
    def prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
        *,
        upload_selections: Sequence[UploadSelection | None] | None = None,
        remote_setup: RemoteSetup | None = None,
    ) -> Generator[tuple[str, ...], None, None]:
        """Prepare every member concurrently and yield their remote paths in rank order.

        ``upload_selections`` holds, in rank order, each member's ``upload_selection`` (see
        ``SshHost.prepare_host``); a member given None, or every member when it is None, uploads the whole
        ``target_directory``. Every member is given the same ``remote_setup``, if any.

        Every member is given the same upload barrier (see ``SshHost._upload_heartbeat``): a member that soft-joined
        refreshes its queue entry while it uploads, holds it with this attempt's hold cap once its own upload has ended,
        and keeps refreshing it until every member's upload has ended, since the group's acquisition starts only after
        the slowest member and an entry left unrefreshed meanwhile could be dropped as stale. How long that took is kept
        for the allocation, whose withdrawal from a long lease takes it into account (see ``_withdraw``). A member's
        upload counts as ended once the wheels of ``remote_setup``, if it has any, are installed. A member that
        fails, before, during or after its upload, a member that is never started, and an interrupted wait each abort
        the barrier (see ``_UploadBarrier.abort``): no member waits at it any longer, a member whose upload ends
        afterwards does not hold its entry, and one that holds its entry already dequeues it. A member still uploading
        then keeps uploading, and refreshing its entry unheld, and runs its setup, before it is cleaned up.

        If any member fails, every member's queue entry is dequeued, ending the attempt (see ``_abandon_all``), so
        that no entry a member held once every upload had ended keeps its host's cores set aside for an attempt that
        cannot go on; then the members that were prepared are cleaned up (a member
        that failed cleans up after itself, as ``SshHost.prepare_host`` describes) and the
        first failure in rank order is re-raised, tagged with that member's id;
        every failure is logged and the later ones are attached as notes. If starting
        the members or waiting for them is interrupted, a member whose preparation no
        worker has picked up is not started (one already queued for a worker may still
        be), every member that started finishes entering, every member's queue entry is
        dequeued, as after a failure, and the entered ones are cleaned up before the
        interrupt propagates. The concurrent
        preparation is timed as ``GROUP_PREPARE_TIME`` on ``collector``; only the
        primary records its own upload metrics.

        When the body exits, every member removes its working directory as ``SshHost.prepare_host`` describes: a member
        whose removal fails after the body completed logs it and leaves its directory, and the group's result stands;
        every member's failure is counted on ``collector``, from the calling thread, which exits the members. An error a
        member's exit raises of its own, not one it was handed, is tagged with that member's id, as one raised entering
        it is.

        Raises:
            ValueError: ``upload_selections`` does not hold one entry per member; no member is prepared.
        """
        selections = (None,) * len(self._members) if upload_selections is None else tuple(upload_selections)
        if len(selections) != len(self._members):
            raise ValueError(
                f"group {self.get_host_id()} has {len(self._members)} members but got {len(selections)} upload "
                "selections"
            )
        barrier = _UploadBarrier(len(self._members), hold_cap_seconds=self._attempt_policy().hold_cap_seconds)
        self._upload_seconds = None
        # Only a given setup is passed on; a member without one uses its own default.
        setup_option = {} if remote_setup is None else {"remote_setup": remote_setup}
        managers = [
            member.prepare_host(
                target_directory,
                member_collector,
                skip_remote_cleanup,
                force_local_cleanup,
                upload_selection=selection,
                keep_slot_until=barrier,
                cleanup_failure_collector=collector,
                **setup_option,
            )
            for member, member_collector, selection in zip(
                self._members, self._member_collectors(collector), selections, strict=True
            )
        ]
        # How each member's entry ended, in rank order: the remote path it yielded or the error it raised; None for a
        # member whose entry never ran.
        entered: list[str | BaseException | None] = [None] * len(managers)

        def enter(index: int, member: SshHost, manager: contextlib.AbstractContextManager[str]) -> None:
            try:
                entered[index] = manager.__enter__()
            except BaseException as error:
                entered[index] = error
                # Wherever the member failed, the attempt cannot go on: no member waits at the barrier or holds its slot
                # for it from now on.
                barrier.abort(f"[{member.get_host_id()}] Its preparation failed", error)
            else:
                # Its upload has ended; it counts once however often it arrives.
                barrier.arrive(member)

        with contextlib.ExitStack() as stack:
            pool = ThreadPoolExecutor(max_workers=len(managers))
            futures: list[Future[None]] = []
            interrupt: BaseException | None = None
            awaited = False
            paths: list[str] = []
            # Whether every member was prepared, so that the attempt goes on.
            prepared = False
            try:
                try:
                    for index, (member, manager) in enumerate(zip(self._members, managers, strict=True)):
                        futures.append(pool.submit(enter, index, member, manager))
                    with collector.timer(MetricName.GROUP_PREPARE_TIME):
                        wait(futures)
                    awaited = True
                except BaseException as e:
                    interrupt = e
                finally:
                    if not awaited:
                        # A member that was never started never arrives, and an interrupted wait cannot go on: release
                        # every member waiting at the barrier. Here rather than in the handler, so that a second
                        # interrupt landing in the handler cannot skip it and leave the join below waiting for those
                        # members.
                        barrier.abort(
                            f"[{self.get_host_id()}] A member could not be started"
                            if len(futures) < len(managers)
                            else f"[{self.get_host_id()}] The wait for the members' preparation was interrupted",
                            interrupt,
                        )
                    # Joins the workers, so every entry that ran has ended below. After an interrupt no entry that has
                    # not started runs; one that ran although its submission raised is still recorded in ``entered``.
                    pool.shutdown(wait=True, cancel_futures=not awaited)
                # Measured once every member arrived, for a later withdrawal to know what another attempt's upload
                # takes.
                self._upload_seconds = barrier.upload_seconds
                errors: list[tuple[SshHost, BaseException]] = []
                for member, manager, outcome in zip(self._members, managers, entered, strict=True):
                    if isinstance(outcome, BaseException):
                        logging.warning(f"[{member.get_host_id()}] Preparing host failed: {outcome}")
                        errors.append((member, outcome))
                    elif outcome is not None:
                        stack.push(_exit_attributed_to(member.get_host_id(), manager))
                        paths.append(outcome)
                # Leaving the stack exits the members that did enter.
                if interrupt is not None:
                    raise interrupt
                if errors:
                    first_member, first_error = errors[0]
                    tag_failed_host(first_error, first_member.get_host_id())
                    for member, error in errors[1:]:
                        first_error.add_note(f"[{member.get_host_id()}] also failed to prepare: {error!r}")
                    raise first_error
                prepared = True
            finally:
                if not prepared:
                    # After a failure or an interrupt every member's entry is dequeued before leaving the stack removes
                    # any working directory, as one held once every upload had ended still has its host's cores set
                    # aside. In a finally, so that a second interrupt cannot skip it.
                    self._abandon_all()
            yield tuple(paths)

    @override
    def execute_command(
        self,
        command: str,
        target_directory: str,
        collector: IMetricsCollector,
        collective_ranks: int,
        lnc_config: int,
        do_copy_artifacts: bool = False,
        get_list_of_files_to_copy: Callable[[str], list[str]] | None = None,
        post_lock_command: str | None = None,
        skip_core_reset: bool = False,
    ) -> str | None:
        """Refused before any member's cores are locked: a group runs captures through ``execute_inference``."""
        raise NotImplementedError(_GROUP_RUNS_ONLY_INFERENCE)

    @override
    def _run_command(
        self,
        command: str,
        target_directory: str,
        neuron_env: dict[str, str],
        collector: IMetricsCollector,
    ) -> str:
        """A step of a single command only; each member launches its own capture in ``_launch_members``."""
        raise NotImplementedError(_GROUP_RUNS_ONLY_INFERENCE)

    @override
    def _collect_artifacts(
        self,
        target_directory: str,
        stdout: str,
        get_list_of_files_to_copy: Callable[[str], list[str]] | None,
        collector: IMetricsCollector,
    ) -> str:
        """A step of a single command only; each member's artifacts are collected in ``_collect_phase``."""
        raise NotImplementedError(_GROUP_RUNS_ONLY_INFERENCE)

    @override
    def _run_post_lock_command(
        self,
        command: str,
        target_directory: str,
        collector: IMetricsCollector,
    ) -> str:
        """A step of a single command only; each profiled member processes its own profile in
        ``_run_post_lock_phase``."""
        raise NotImplementedError(_GROUP_RUNS_ONLY_INFERENCE)

    @override
    def _launch_members(
        self,
        plans: Sequence[MemberLaunchPlan],
        commands: Sequence[str],
        request: InferenceExecutionRequest,
        collector: IMetricsCollector,
    ) -> tuple[MemberCaptureOutcome, ...]:
        """Submit every member's capture once, all of them before any result is awaited, and return how each ended, in
        rank order.

        Member k submits ``commands[k]`` for ``plans[k]`` itself, over its own connection and under its own plan's
        controller wait (see ``SshHost._launch_members``), from a thread of its own. No result is awaited until every
        capture has been handed to its thread, and each call then settles on its own: a member whose result is lost,
        or whose capture fails, neither stops nor shortens another member's call, and no capture is submitted again. A
        member's launch reports every way its capture can end; an error it raises instead is raised once every
        member's call has ended.

        Records on ``collector``, from the calling thread, ``GROUP_LAUNCH_TIME``: the time from the first submission
        until the last member's call began, and ``GROUP_CAPTURE_TIME``: the time until every member's call had ended.

        Raises:
            ValueError: ``plans`` and ``commands`` are not one for each member, in rank order; nothing is submitted.
        """
        member_ids = [member.get_host_id() for member in self._members]
        planned_ids = [plan.host_id for plan in plans]
        if planned_ids != member_ids or len(commands) != len(plans):
            raise ValueError(
                f"[{self.get_host_id()}] launching takes one plan and one command for each of {member_ids}, in rank "
                f"order; got plans for {planned_ids} and {len(commands)} commands"
            )
        logging.info(f"[{self.get_host_id()}] Launching the captures of all {len(plans)} members at once")
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(plans)) as pool:
            futures = [
                pool.submit(self._launch_member, member, plan, command, request, member_collector)
                for member, plan, command, member_collector in zip(
                    self._members, plans, commands, self._member_collectors(collector), strict=True
                )
            ]
            # Only once every capture has been handed to its thread is any result awaited.
            wait(futures)
        ended = time.monotonic()
        launches = [future.result() for future in futures]
        collector.record_timer(MetricName.GROUP_LAUNCH_TIME, max(began for began, _ in launches) - started)
        collector.record_timer(MetricName.GROUP_CAPTURE_TIME, ended - started)
        return tuple(outcome for _, outcome in launches)

    @staticmethod
    def _launch_member(
        member: SshHost,
        plan: MemberLaunchPlan,
        command: str,
        request: InferenceExecutionRequest,
        collector: IMetricsCollector,
    ) -> tuple[float, MemberCaptureOutcome]:
        """Launch one member's capture on that member; return when the call began, as a ``time.monotonic()`` value,
        and how the capture ended."""
        began = time.monotonic()
        (outcome,) = member._launch_members((plan,), (command,), request, collector)
        return began, outcome

    @override
    def _presence_of_lost_results(
        self, request: InferenceExecutionRequest, member_indices: Sequence[int], deadline_monotonic: float
    ) -> dict[int, frozenset[str] | None]:
        """Declared capture artifacts of each member in ``member_indices``, each found on that member's own host.

        The members are checked at once, each from a thread of its own and every one until ``deadline_monotonic``,
        so a member whose check takes all the time there is, as one that cannot be reached does, leaves no other
        member unchecked.
        """
        if not member_indices:
            return {}
        with ThreadPoolExecutor(max_workers=len(member_indices)) as pool:
            futures = {
                index: pool.submit(self._members[index]._member_presence, request, index, deadline_monotonic)
                for index in member_indices
            }
        return {index: future.result() for index, future in futures.items()}

    @override
    def _run_post_lock_phase(
        self, request: InferenceExecutionRequest, collector: IMetricsCollector
    ) -> Exception | None:
        """Run the post-lock profile processing of each profiled member on that member's own host, once every member's
        cores are released, and return the first failure.

        Only a member that records a profile has a trace to process, so no other member's command runs. A profiled
        member whose own host is draining skips its processing without failing the request. A command that fails, or
        cannot be run, is returned instead of being raised, once the other members' commands ran.
        """
        error: Exception | None = None
        for member, spec, member_collector in zip(
            self._members, request.members, self._member_collectors(collector), strict=True
        ):
            command = spec.post_lock_command
            if not (spec.profiled and command):
                continue
            if not member._should_run_post_lock():
                logging.error(f"[{member.get_host_id()}] Skipping post-lock commands: host is draining")
                continue
            try:
                member._run_post_lock_command(command, request.target_directory, member_collector)
            except Exception as e:
                logging.error(
                    f"[{member.get_host_id()}] Post-lock processing of member {spec.member_index} failed: {e}"
                )
                if error is None:
                    error = e
        return error

    @override
    def _collect_phase(
        self, request: InferenceExecutionRequest, outcome: ExecutionOutcome, collector: IMetricsCollector
    ) -> tuple[str | None, Exception | None]:
        """Download every member's capture artifacts into a staging directory of its own and, once the capture
        completed, merge them into the local artifact directory.

        The local artifact directory is first emptied of what an earlier attempt left there. Member k then downloads
        into ``member_staging_dir`` k the files its selection picks from the output its capture reported or, when its
        result was lost, its declared capture artifacts along with them (see ``_files_to_collect``). A download whose
        transfer failed is attempted again on that member alone, after it reconnects (see ``_collect_with_retries``),
        and a member whose download fails does not stop the others', so every member's diagnostics that can be
        collected are. A completed capture's downloads are then merged (see ``_merge_member_downloads``); those of a
        capture that did not complete stay staged. Errors are returned, not raised.

        Returns:
            The local artifact directory and None, or None and the error that ended the collection: a
            ``MemberCollectionError`` naming every member whose download failed, else the merge's error.
        """
        infer_dir = os.path.join(request.target_directory, INF_ARTIFACT_DIR_NAME)
        shutil.rmtree(infer_dir, ignore_errors=True)
        failures: list[tuple[int, str, Exception]] = []
        for member, spec, capture, member_collector in zip(
            self._members, request.members, outcome.member_outcomes, self._member_collectors(collector), strict=True
        ):
            download = functools.partial(
                member._download_capture_artifacts,
                request.target_directory,
                member_staging_dir(infer_dir, spec.member_index),
                _files_to_collect(spec, capture),
                member_collector,
            )
            _, error = member._collect_with_retries(download)
            if error is not None:
                failures.append((spec.member_index, member.get_host_id(), error))
        if failures:
            return None, MemberCollectionError(failures)
        if not outcome.completed:
            return infer_dir, None
        try:
            self._merge_member_downloads(infer_dir, request, collector)
        except Exception as e:
            logging.error(f"[{self.get_host_id()}] Merging the members' capture artifacts failed: {e}")
            return None, e
        return infer_dir, None

    @staticmethod
    def _merge_member_downloads(
        infer_dir: str, request: InferenceExecutionRequest, collector: IMetricsCollector
    ) -> None:
        """Merge the members' staged downloads into ``infer_dir`` (see ``merge_member_artifacts``).

        Each rank's output directory must come from the member that ran the rank, and every global rank of the request
        must hold each rank output the members are declared to write (see ``CoverageSpec.from_declared``). The log and
        profile files of the first profiled member, or of member 0 when none is profiled, go to the top of the
        directory, where they stand for the whole capture.

        Raises:
            ArtifactMergeError: The downloads cannot be merged; nothing was moved.
            ValueError: No rank output is declared, so the coverage of the ranks cannot be checked; nothing was moved.
        """
        primary = next((spec.member_index for spec in request.members if spec.profiled), 0)
        layouts = [
            MemberArtifactLayout(spec.member_index, spec.global_ranks, spec.member_index == primary)
            for spec in request.members
        ]
        # The request has its members run consecutive runs of global ranks, so together they run this one run.
        ranks = range(request.members[0].global_ranks.start, request.members[-1].global_ranks.stop)
        coverage = CoverageSpec.from_declared(ranks, (spec.required_capture_artifacts for spec in request.members))
        merge_member_artifacts(infer_dir, layouts, coverage, collector=collector)

    @override
    def _get_debug_output_dir(self, target_directory: str) -> str:
        """Each member's debug output stays in the working directory its own capture runs in."""
        return "$(pwd)/debug_output"

    @override
    def _member_launch_plans(
        self, request: InferenceExecutionRequest, allocation: CoreAllocation, now: float
    ) -> tuple[MemberLaunchPlan, ...]:
        """Plan every member's capture: member k runs the ranks of the request's member k on the cores its own
        allocation locked, in the working directory its own preparation created, and every member joins one
        collective world rooted at the rank-0 member.

        The members' hosts, their order and the root's collective address come from the claimed placement, never from
        a member connection. The root endpoint is that address with the first port, from the one derived from the
        root's first allocated core, that every member can bind (see ``_select_rendezvous_port``), and at which every
        other member then shows it reaches the root (see ``_confirm_rendezvous_reachable``). Every check ends while
        the lease that ends first still has time for a capture, the port checks early enough to leave the
        reachability check its ``RENDEZVOUS_LISTEN_SECONDS``. The members share one deadline: the longest capture that
        fits, with its kill grace and cleanup margin, in the time that lease has left once the checks are done, from
        ``now`` (a ``time.monotonic()`` value). On its own host's clock, each member's capture fixes its duration as it
        starts from the time left until its own lock's expiry (see ``CaptureTimeout``). Every member runs in the
        topology mode of the group's host count, and every plan carries one attempt id.

        Raises:
            ExecutionFailed: In phase PRE_LAUNCH, with nothing sent to any host, when the request sets a variable in
                ``PLACEMENT_RESERVED_ENV``, no topology mode is known for the group's host count, a member's
                allocation carries no lease, or the time left on the lease that ends first cannot fit a rendezvous
                port check given ``_MIN_CHECK_WAIT_SECONDS``, the reachability check and the shortest capture: no port
                could be checked, so another attempt with the same hold budget would end the same way. Or, with only
                checks sent, when no capture fits in the time the checks left.
            RendezvousPortExhausted: No port tried could be bound on every member before the lease left too little
                time for the reachability check and a capture, or the reachability check could not tell whether every
                member reaches the root (``RendezvousCheckInconclusive``); only checks were sent.
            DeploymentIncompatibleError: A member cannot bind its rendezvous address at all, or cannot connect to the
                root's endpoint while the root listens there; only checks were sent.
            LockHelperOutdatedError: A member's deployed lock helper has no rendezvous checks; only checks were sent.
            ValueError: ``allocation`` does not hold one allocation for each member in rank order, or ``request`` does
                not have one member for each host.
            RuntimeError: The group was built without a claimed placement.
        """
        group_id = self.get_host_id()
        placement = self.require_placement()
        member_ids = [member.get_host_id() for member in self._members]
        if (
            not isinstance(allocation, GroupCoreAllocation)
            or [member.host_id for member in allocation.member_allocations] != member_ids
        ):
            raise ValueError(f"[{group_id}] the allocation does not hold one allocation for each of {member_ids}")
        if len(request.members) != len(self._members):
            raise ValueError(
                f"[{group_id}] a group of {len(self._members)} hosts runs one member on each, but the request has "
                f"{len(request.members)}"
            )
        reserved = sorted(PLACEMENT_RESERVED_ENV.intersection(request.env_vars))
        if reserved:
            raise _pre_launch_failure(
                request,
                f"[{group_id}] the request sets {', '.join(reserved)}, which the placement of a multi-node capture "
                "sets for each member; remove them from the request's environment",
            )
        topology_mode = TOPOLOGY_MODE_BY_MEMBER_COUNT.get(len(self._members))
        if topology_mode is None:
            supported = " or ".join(str(count) for count in sorted(TOPOLOGY_MODE_BY_MEMBER_COUNT))
            raise _pre_launch_failure(
                request,
                f"[{group_id}] multi-node execution runs on groups of {supported} hosts, not {len(self._members)}",
            )
        leases: list[LeaseBudget] = []
        for member_id, member_allocation in zip(member_ids, allocation.member_allocations, strict=True):
            if member_allocation.lease is None:
                raise _pre_launch_failure(
                    request, f"[{member_id}] the allocation carries no lease, so no capture deadline can be set"
                )
            leases.append(member_allocation.lease)
        working_dirs = [member._capture_working_dir(request.target_directory) for member in self._members]
        lease_name = "the core lease that ends first"
        remaining = allocation.earliest_remaining_seconds(now)
        # Refuses before anything is checked when no capture fits in the time already left, or none fits once a port
        # check has had its least wait and the reachability check its time.
        _check_shortest_capture_fits(request, group_id, remaining, lease_name)
        if remaining < _MIN_CHECK_WAIT_SECONDS + RENDEZVOUS_LISTEN_SECONDS + _SHORTEST_CAPTURE_HOLD_SECONDS:
            raise _pre_launch_failure(
                request,
                f"[{group_id}] {remaining:.1f}s left on {lease_name} cannot fit a rendezvous port check "
                f"({_MIN_CHECK_WAIT_SECONDS:g}s at least), the {RENDEZVOUS_LISTEN_SECONDS}s check that every member "
                f"reaches the rendezvous and the shortest capture with its kill grace and cleanup margin "
                f"({_SHORTEST_CAPTURE_HOLD_SECONDS}s)",
            )
        # Every check ends by the time that leaves the shortest capture its place on that lease.
        checks_deadline = now + remaining - _SHORTEST_CAPTURE_HOLD_SECONDS
        port = self._select_rendezvous_port(
            self._get_unique_collectives_port(allocation.member_allocations[0].logical_core_ids[0]),
            deadline_monotonic=checks_deadline - RENDEZVOUS_LISTEN_SECONDS,
        )
        self._confirm_rendezvous_reachable(port, checks_deadline)
        # The checks used part of the lease, so the deadline is what they left.
        capture_timeout = _capture_timeout_within(
            request, group_id, allocation.earliest_remaining_seconds(time.monotonic()), lease_name
        )
        root_address = placement.root.collective_address
        root_endpoint = _endpoint(root_address, port)
        attempt_id = uuid.uuid4().hex
        return tuple(
            MemberLaunchPlan(
                member_index=index,
                host_id=member_id,
                global_rank_range=spec.global_ranks,
                logical_core_ids=tuple(member_allocation.logical_core_ids),
                lnc_config=member_allocation.lnc_config,
                root_address=root_address,
                root_endpoint=root_endpoint,
                topology_mode=topology_mode,
                remote_working_dir=working_dir,
                attempt_id=attempt_id,
                capture_timeout=_ending_by_lock_expiry(capture_timeout, lease),
                lease=lease,
                reset_cores=(not request.skip_core_reset) or member_allocation.should_reset_cores,
            )
            for index, (member_id, spec, member_allocation, lease, working_dir) in enumerate(
                zip(member_ids, request.members, allocation.member_allocations, leases, working_dirs, strict=True)
            )
        )

    def _rendezvous_bind_addresses(self) -> tuple[str, ...]:
        """The address each member must be able to bind for the rendezvous, in rank order.

        The root binds its collective address, where every member connects to it. Every other member opens a listener
        on the same port number on its loopback address; it is checked at the wildcard address of the root address's
        family instead, whose bind fails while any socket on the member holds the port.

        Raises:
            RuntimeError: The group was built without a claimed placement.
        """
        root_address = self.require_placement().root.collective_address
        wildcard = _wildcard_address_like(root_address)
        return (root_address, *(wildcard for _ in self._members[1:]))

    def _port_is_free_on_all(self, port: int, *, deadline_monotonic: float | None = None) -> bool:
        """Whether every member could bind ``port`` for the rendezvous right now, at its address from
        ``_rendezvous_bind_addresses``.

        Members are checked one at a time in rank order, and checking stops at the first that cannot bind the port.
        A check that got no answer or could not tell counts as a port that cannot be bound, never as a reason to stop
        using a host. With ``deadline_monotonic``, no check waits for its answer past it, and once a check could not be
        given ``_MIN_CHECK_WAIT_SECONDS`` before it, no member is checked and the port counts as one that cannot be
        bound (see ``SshHost._can_bind_port``).

        Raises:
            _AddressNotAssignable: A member cannot bind its address at all; no later member is checked.
            LockHelperOutdatedError: A member's deployed lock helper has no rendezvous checks; no later member is
                checked.
            RuntimeError: The group was built without a claimed placement; no member is checked.
        """
        addresses = self._rendezvous_bind_addresses()
        return all(
            member._can_bind_port(address, port, deadline_monotonic=deadline_monotonic)
            for member, address in zip(self._members, addresses, strict=True)
        )

    def _cannot_hold_the_rendezvous(self, error: _AddressNotAssignable) -> DeploymentIncompatibleError:
        """The incompatibility of the claimed deployment when its host ``error.host_id`` cannot listen on
        ``error.address`` at all."""
        return DeploymentIncompatibleError(
            self.get_host_id(),
            self.require_placement().fingerprint,
            f"host {error.host_id} cannot listen for the rendezvous on {error.address}, which is not one of its "
            f"addresses ({error.detail})",
        )

    def _select_rendezvous_port(self, base_port: int, *, deadline_monotonic: float | None = None) -> int:
        """Return the first port from ``base_port`` on that every member can bind right now, for the group's rendezvous.

        Up to ``RENDEZVOUS_PORT_ATTEMPTS`` consecutive ports are tried (see ``select_common_port``), each checked on
        the members by ``_port_is_free_on_all`` until ``deadline_monotonic``, if given: no check waits past it. Nothing
        but those checks is sent to the hosts. A port found free can still be taken before the rendezvous binds it.

        Raises:
            RendezvousPortExhausted: No port tried was found free on every member, by the deadline if one is given;
                nothing was launched. The retry loop treats it as contention, like a busy queue, and marks no host
                unavailable.
            DeploymentIncompatibleError: A member cannot bind its rendezvous address at all, because the address is not
                one of that host's own, the host cannot resolve it, or the host cannot open a socket of its family. The
                deployment as claimed cannot host the rendezvous, so the retry loop does not claim it again for the
                request while its recorded facts are unchanged, and marks no host unavailable.
            LockHelperOutdatedError: A member's deployed lock helper has no rendezvous checks, so no port can be
                checked there until it is redeployed; the retry loop ends the request.
            RuntimeError: The group was built without a claimed placement; no port is checked.
        """
        try:
            port = select_common_port(
                base_port,
                functools.partial(self._port_is_free_on_all, deadline_monotonic=deadline_monotonic),
                max_attempts=RENDEZVOUS_PORT_ATTEMPTS,
            )
        except _AddressNotAssignable as e:
            raise self._cannot_hold_the_rendezvous(e) from e
        if port is None:
            tried = _rendezvous_port_candidates(base_port, RENDEZVOUS_PORT_ATTEMPTS)
            if deadline_monotonic is not None and deadline_monotonic - time.monotonic() < _MIN_CHECK_WAIT_SECONDS:
                logging.warning(
                    f"[{self.get_host_id()}] Stopped checking rendezvous ports from {tried.start} on before finding "
                    "one free on every member: too little of the core lease is left for the checks and a capture; "
                    "retrying later"
                )
            else:
                logging.warning(
                    f"[{self.get_host_id()}] No rendezvous port in {tried.start}-{tried.stop - 1} is free on every "
                    "member; retrying later"
                )
            raise RendezvousPortExhausted(self.get_host_id(), tried)
        if port != base_port:
            logging.info(
                f"[{self.get_host_id()}] Rendezvous port {base_port} is not free on every member; using {port}"
            )
        return port

    def _confirm_rendezvous_reachable(self, port: int, deadline_monotonic: float) -> None:
        """Check that every member other than the root can open a connection to the root's rendezvous endpoint: the
        root's collective address, as the claimed placement records it, at ``port``.

        The root listens there for ``RENDEZVOUS_LISTEN_SECONDS`` at most (see ``SshHost._start_rendezvous_listener``),
        and once it listens every other member connects to it, each from a thread of its own (see
        ``_reaches_rendezvous``), trying once more if it could not. The listener closes on its own once each of them
        connected, or when its time is up, so nothing is left listening. Only these lock helper calls are sent, and
        none waits past the end of the listener's time, nor past ``deadline_monotonic`` (a ``time.monotonic()`` value).

        Raises:
            DeploymentIncompatibleError: A member could not connect to the root's endpoint while the root listened
                there, on either of its attempts, or the root cannot listen on its collective address at all: the
                deployment as claimed cannot hold the rendezvous. Nothing was launched.
            RendezvousCheckInconclusive: The check could not tell whether every member reaches the root: one of its
                calls got no answer, raised or answered too late, a member's connection attempt ran out of a wait
                shortened by the time left, a check met an error on its host that need not recur, or the port was
                taken after it was checked. Nothing was launched.
            LockHelperOutdatedError: A member's deployed lock helper has no rendezvous checks. Nothing was launched.
            RuntimeError: The group was built without a claimed placement; nothing is checked.
        """
        placement = self.require_placement()
        group_id = self.get_host_id()
        root, others = self._members[0], self._members[1:]
        if not others:
            return
        address = placement.root.collective_address
        endpoint = _endpoint(address, port)
        # Until then the listener listens, unless it already has every connection: it starts only after this, and
        # listens that long.
        until = min(time.monotonic() + RENDEZVOUS_LISTEN_SECONDS, deadline_monotonic)
        try:
            not_listening = root._start_rendezvous_listener(
                address, port, len(others), RENDEZVOUS_LISTEN_SECONDS, until
            )
        except _AddressNotAssignable as e:
            raise self._cannot_hold_the_rendezvous(e) from e
        if not_listening is not None:
            raise RendezvousCheckInconclusive(
                group_id, port, f"host {root.get_host_id()} could not listen on {endpoint}: {not_listening}"
            )
        with ThreadPoolExecutor(max_workers=len(others)) as pool:
            futures = [pool.submit(self._reaches_rendezvous, member, address, port, until) for member in others]
        checks = [(member.get_host_id(), *future.result()) for member, future in zip(others, futures, strict=True)]
        unreachable = [
            f"host {host_id} cannot connect to the rendezvous endpoint {endpoint} of host {root.get_host_id()}, on "
            f"either of two attempts ({detail})"
            for host_id, connected, detail in checks
            if connected is False
        ]
        if unreachable:
            logging.error(f"[{group_id}] The deployment cannot hold the rendezvous: {'; '.join(unreachable)}")
            raise DeploymentIncompatibleError(group_id, placement.fingerprint, "; ".join(unreachable))
        unknown = [f"host {host_id}: {detail}" for host_id, connected, detail in checks if connected is None]
        if unknown:
            logging.warning(
                f"[{group_id}] Could not tell whether every member reaches {endpoint}; retrying later: "
                f"{'; '.join(unknown)}"
            )
            raise RendezvousCheckInconclusive(group_id, port, "; ".join(unknown))
        logging.info(f"[{group_id}] Every member reaches the rendezvous endpoint {endpoint}")

    @staticmethod
    def _reaches_rendezvous(
        member: SshHost, address: str, port: int, until_monotonic: float
    ) -> tuple[bool | None, str]:
        """Whether ``member`` can open a connection to ``port`` at ``address``, and why not (see
        ``SshHost._rendezvous_reachable``), trying once more, while the root still listens, when it could not: a
        connection request lost on the network, or refused while it settles, does not rule the deployment out. False
        only when the second attempt could not open a connection either."""
        connected, detail = member._rendezvous_reachable(address, port, until_monotonic)
        if connected is not False:
            return connected, detail
        logging.warning(
            f"[{member.get_host_id()}] Could not connect to the rendezvous endpoint ({detail}); trying once more"
        )
        return member._rendezvous_reachable(address, port, until_monotonic)

    @override
    @contextlib.contextmanager
    def get_core_allocation(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        timeout_seconds: int = 9000,
        poll_period_seconds: int = POLL_PERIOD,
        *,
        hold_budget_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> Generator[GroupCoreAllocation, None, None]:
        """Lock ``collective_ranks // len(members)`` logical cores on every member at once.

        Wait phase: every cycle polls each member ``ready=False, hold=True``, each from a
        thread of its own, and cycles begin a poll period apart. A held entry keeps its FIFO
        position and has a region of cores set aside for it without locking them; a member
        whose slot the group's ``prepare_host`` kept has been held so since its own upload
        ended. A member is ready when its host is not draining and reports that region
        assembled (set aside with none of its cores locked). A member whose poll is not
        answered within ``GROUP_POLL_ANSWER_WAIT_SECONDS`` counts as not ready and is sent
        no other poll until that call has ended, while the others are polled as usual: one
        member's slow or unanswered lock call never costs another member its entry.

        Commit phase: entered in the first cycle where every member is assembled.
        Each member is polled ``ready=True`` once, in rank order, which locks its
        assembled region, so every member's lock lifetime starts within one cycle; while a
        member's commit, or a poll of its still under way when its turn comes, has not been
        answered, the members after it are polled held once a poll period. If any member
        does not commit (its region was reclaimed between polls), or a retryable error
        interrupts the round after a commit, the committed members' cores are released and
        the group waits again; they keep their entry ids and rejoin at the tail on the next
        wait-phase poll. Those releases are sent at once, each from its member's own
        thread, and until every one has ended the members still queued are polled held
        once a poll period, so a slow release costs no other member its entry either. Each
        such rollback records ``GROUP_COMMIT_ROLLBACK_COUNT`` on ``collector``. Once every
        member commits, the highest per-member bump and re-enqueue counts are recorded on
        ``collector``; other queue metrics come only from the primary.

        Stalled partial readiness: the stall clock starts at the first cycle where some
        members are assembled and a lagging (unassembled) member waits on another queue
        entry: it is queued behind predecessors (position > 0, or an unknown position), or
        it heads its queue, asking for every core of its host with none of them locked, in
        two of its answers in a row without being assembled, so that the cores it needs are
        set aside for an entry behind it (see ``_CycleReadiness``); its answers need not come
        in consecutive cycles, as a member whose calls outlast the answer wait answers every
        other cycle at best, and another member's retryable error between them does not
        break the run, while one of its own does, as does an answer of its that the lock
        helper flags as having appended its entry anew or moved it to the tail. The clock's
        start is logged with that member, how it waits, its queue position and its ETA. A
        lagging member at its queue head whose cores are locked waits for active work to
        release them and starts no clock. The clock restarts only when a lagging member
        reaches a new best queue position for this attempt (strictly below every position
        it reported before, assembled or not), so it is not restarted by lost readiness, a
        worse or repeated position, retryable errors or a cap bump; an ETA that falls over
        time is not progress. Cycles that are not stalled (every member unready, a drain, a member whose
        poll was not answered, or no lagging member waiting on another entry) keep the clock
        running but never withdraw, so a stall that resumes uses the time already elapsed.
        Once the clock has reached this attempt's ``partial_wait_seconds`` in a stalled
        cycle, the group releases committed cores and attempts to dequeue every member's
        entry (best effort: an entry whose dequeue fails can keep its reservation until the
        helper prunes it as stale), counts the withdrawal as ``GROUP_STALL_WITHDRAWAL_COUNT``,
        backs off ``retry_backoff_seconds`` for no longer than is left of ``timeout_seconds``
        after that cleanup, and raises ``QueuePatienceRotation`` so the retry loop retries
        without marking any host unavailable; while a member heads its queue behind another
        caller's lock, the rotation names when a retry on these hosts could first commit (see
        ``_withdraw``). Two groups whose held entries cross on two hosts each hold one host
        and wait behind the other's entry on the other; two whose members held their
        entries in opposite orders on two hosts each hold one host and head the other's
        queue, the cores they need there set aside for the other's entry. Either way the
        first to withdraw lets the other commit on its next poll. A member asking for only
        part of its host, which multi-node placement never does, is not counted at its
        queue head, since its host's unlocked cores can then lie in aligned blocks that each
        hold a locked core: a crossing of such members at their queue heads is bounded by
        the hold cap only. Waits made only of cycles that are not stalled end under
        ``timeout_seconds`` only.

        Errors, including setup failures, abandon every member's entry after
        releasing committed cores. Lock errors are attributed to the member that
        raised them; retryable ones are tolerated for up to
        ``MAX_RETRYABLE_LOCK_ERRORS`` consecutive cycles; a cycle in which a member's poll
        was not answered, and none raised such an error, neither counts towards that
        budget nor resets it. A timeout is attributed to the member that was not ready or
        did not commit in the last cycle. Once the allocation ends this way, or by a
        withdrawal, every member call still in flight is waited for first, and only then
        are committed cores released and entries dequeued, one member after another from
        the calling thread: every entry is being given up then, so none waits to be
        refreshed.

        Every poll carries ``hold_budget_seconds`` as its hold window, so a committed
        member stays locked that long from its own commit. Each member allocation
        carries its lease and the group's ``lease`` is the one that ends first. When
        the caller's block exits, every member's cores are released except those of a
        member whose release was withheld: they stay locked until its lease expires.
        Failed releases and withheld ones are counted on ``collector``.
        """
        ranks_per_member = self._ranks_per_member(collective_ranks)
        primary = self._members[0]
        collectors = self._member_collectors(collector)
        try:
            for member, member_collector in zip(self._members, collectors, strict=True):
                self._call_member(member, member._ensure_core_lock_manager, member_collector)
            instance_type = self._call_member(primary, primary.get_instance_type)
            collector.add_dimension({MetricName.INSTANCE_TYPE: instance_type})
        except BaseException:
            self._abandon_all()
            raise

        with collector.timer(MetricName.CORE_ALLOCATION_TIME):
            logging.info(
                f"[{self.get_host_id()}] Trying to acquire {ranks_per_member} logical cores on each of "
                f"{len(self._members)} hosts (lnc_config={lnc_config})"
            )
            outcomes = self._acquire_all(
                collectors,
                collective_ranks,
                ranks_per_member,
                lnc_config,
                timeout_seconds,
                poll_period_seconds,
                hold_budget_seconds=hold_budget_seconds,
            )
            for member in self._members:
                member._record_contention_metrics()
        self._record_member_signal_maxima(collector)

        member_allocations = tuple(
            CoreAllocation(
                host_id=member.get_host_id(),
                logical_core_ids=list(outcome.logical_cores or []),
                lnc_config=lnc_config,
                should_reset_cores=outcome.should_reset_cores if outcome.should_reset_cores is not None else True,
                lease=outcome.lease,
            )
            for member, outcome in zip(self._members, outcomes, strict=True)
        )
        group_allocation = GroupCoreAllocation(
            host_id=primary.get_host_id(),
            logical_core_ids=member_allocations[0].logical_core_ids,
            lnc_config=lnc_config,
            should_reset_cores=any(allocation.should_reset_cores for allocation in member_allocations),
            lease=earliest_lease(member_allocations),
            member_allocations=member_allocations,
        )
        try:
            yield group_allocation
        finally:
            # The caller's collector records release failures and withheld releases for every member;
            # members are handled sequentially. A run that failed on the group failed on every member's
            # cores as far as their lnc history is concerned, so each member's release reports it.
            self._end_attempt()
            clean_exit = group_allocation.clean_exit
            for member, outcome, allocation in zip(self._members, outcomes, member_allocations, strict=True):
                physical_cores = list(outcome.physical_cores or [])
                if allocation.release_disposition is ReleaseDisposition.RELEASE_NOW:
                    member._release_cores(collector, physical_cores, clean_exit=clean_exit and allocation.clean_exit)
                else:
                    member._leave_lease_to_expire(collector, physical_cores, allocation.lease)

    def _record_member_signal_maxima(self, collector: IMetricsCollector) -> None:
        """Record the highest bump and re-enqueue counts over members, and the longest any member's soft-joined slot was
        held, when one was; read before any release drops a manager."""
        counts = [member._lock_signal_counts() for member in self._members]
        collector.record_metric(MetricName.GROUP_MEMBER_MAX_BUMP_COUNT, max(bump for bump, _ in counts), "Count")
        collector.record_metric(
            MetricName.GROUP_MEMBER_MAX_REENQUEUE_COUNT, max(reenqueue for _, reenqueue in counts), "Count"
        )
        held = [seconds for member in self._members if (seconds := member._soft_join_held_seconds()) is not None]
        if held:
            collector.record_timer(MetricName.GROUP_MEMBER_MAX_CORES_HELD_TIME, max(held))

    @staticmethod
    def _call_member(member: SshHost, call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run ``call`` and attribute any exception it raises to ``member``."""
        try:
            return call(*args, **kwargs)
        except Exception as e:
            tag_failed_host(e, member.get_host_id())
            raise

    def _acquire_all(
        self,
        collectors: tuple[IMetricsCollector, ...],
        collective_ranks: int,
        ranks_per_member: int,
        lnc_config: int,
        timeout_seconds: int,
        poll_period_seconds: int,
        *,
        hold_budget_seconds: int,
    ) -> list[AllocationOutcome]:
        """Run wait/commit cycles until every member holds cores; return their outcomes in rank order.

        ``collectors`` holds the per-member collectors in rank order; the first is the caller's.
        Every poll carries ``hold_budget_seconds`` as its hold window. Cycles begin
        ``poll_period_seconds``, plus jitter, apart; every poll is sent from its member's own
        thread (see ``_MemberPolls``). However the allocation ends, the member polls that went
        unanswered past the answer wait are counted once on the caller's collector as
        ``GROUP_UNANSWERED_POLL_COUNT``.
        """
        max_retryable_errors = MAX_RETRYABLE_LOCK_ERRORS
        consecutive_error_cycles = 0
        committed: dict[int, AllocationOutcome] = {}
        self._lagging_member = None
        start_time = time.time()
        deadline = start_time + timeout_seconds
        policy = self._attempt_policy()
        # Start of the current stall (see the docstring); restarted only by a new best position.
        stalled_since: float | None = None
        best_positions: dict[int, int] = {}
        # The lagging members whose last answer found their cores set aside for another entry (see
        # _CycleReadiness.carry_set_aside).
        set_aside_before: frozenset[int] = frozenset()
        try:
            # One pool for the whole allocation, a thread for each member: a wait can last hours at one cycle per
            # POLL_PERIOD, so threads are not re-created every cycle. Closed, which waits for every call still in
            # flight, before the handler below releases or abandons entries.
            polls = _MemberPolls(
                [member.get_host_id() for member in self._members],
                f"group-poll-{self.get_host_id()}",
                poll_period_seconds=poll_period_seconds,
                answer_wait_seconds=min(GROUP_POLL_ANSWER_WAIT_SECONDS, poll_period_seconds),
                call_wait=self._call_wait,
            )
            try:
                while time.time() - start_time < timeout_seconds:
                    cycle_started = time.time()
                    try:
                        readiness = self._wait_cycle(
                            polls, collectors, ranks_per_member, lnc_config, policy, hold_budget_seconds
                        )
                        # What each member that answered showed is noted before another member's error is raised.
                        previous_set_aside = set_aside_before
                        set_aside_before = readiness.carry_set_aside(previous_set_aside)
                        if readiness.retryable_error is not None:
                            raise readiness.retryable_error
                        if readiness.all_ready and self._commit_all(
                            polls, collectors, ranks_per_member, lnc_config, committed, policy, hold_budget_seconds
                        ):
                            return [committed[index] for index in range(len(self._members))]
                        # A member that has not answered may yet answer with an error: only a cycle in which every
                        # member answered resets the budget.
                        if not readiness.unanswered:
                            consecutive_error_cycles = 0
                        now = time.time()
                        stall = readiness.stalled_member(previous_set_aside)
                        if self._record_best_positions(best_positions, readiness):
                            stalled_since = None
                        if stall is not None and stalled_since is None:
                            stalled_since = now
                            self._log_stall_start(stall, readiness, policy)
                        # Withdraw only from a cycle that is itself stalled (which excludes draining and a member
                        # that has not answered); all-unready cycles, and those in which no lagging member waits on
                        # another entry (see _CycleReadiness.stalled_member), keep the clock but never withdraw.
                        if (
                            stalled_since is not None
                            and stall is not None
                            and now - stalled_since >= policy.partial_wait_seconds
                        ):
                            lease_wait = readiness.lease_wait_seconds()
                            lease_ends_at = None if lease_wait is None else now + lease_wait
                            self._withdraw(polls, collectors, committed, policy, deadline, stall, lease_ends_at)
                    except (LockAcquisitionError, LockVersionError) as e:
                        logging.warning(
                            f"[{getattr(e, 'failed_host_id', None)}] Lock error (retryable={e.retryable}): {e}"
                        )
                        if not e.retryable:
                            raise
                        consecutive_error_cycles += 1
                        if consecutive_error_cycles >= max_retryable_errors:
                            error = OSError(
                                f"[{self.get_host_id()}] Group lock acquisition failed after {max_retryable_errors} "
                                f"consecutive cycles with retryable errors. Last error: {e}"
                            )
                            tag_failed_host(error, getattr(e, "failed_host_id", None) or self.get_host_id())
                            raise error from e
                    # Anchored at the cycle's start: a member that answered is polled again a period after this
                    # cycle's polls were sent, however long another member's call takes.
                    polls.sleep_out_cycle(cycle_started)
            finally:
                # Every call an interrupt left in flight, a commit or a rollback's release among them, is waited for
                # here; the cores a commit locked are released with the other committed members' below, which still
                # include the members of a rollback that had not ended, and what a refused commit left is counted.
                self._keep_late_commits(polls.close(), committed, collectors[0])
                collectors[0].record_metric(MetricName.GROUP_UNANSWERED_POLL_COUNT, polls.unanswered_count, "Count")
            timeout = TimeoutException(
                f"[{self.get_host_id()}] Unable to allocate {collective_ranks} logical cores across "
                f"{len(self._members)} hosts within {timeout_seconds}s"
            )
            if self._lagging_member is not None:
                tag_failed_host(timeout, self._lagging_member.get_host_id())
            raise timeout
        except QueuePatienceRotation:
            # Raised by _withdraw, which already attempted to release and dequeue every member.
            raise
        except BaseException:
            self._release_committed(collectors, committed)
            self._abandon_all()
            raise

    @staticmethod
    def _record_best_positions(best_positions: dict[int, int], readiness: _CycleReadiness) -> bool:
        """Record each member's lowest known queue position; return whether a lagging member set a new best.

        Every known position counts toward a member's best, including cycles where it is
        assembled. A first observation is not an improvement, and an unknown position
        neither improves nor resets a best.
        """
        improved = False
        for index, position in enumerate(readiness.positions):
            if position is None:
                continue
            best = best_positions.get(index)
            if best is None or position < best:
                if best is not None and index in readiness.lagging:
                    improved = True
                best_positions[index] = position
        return improved

    def _log_stall_start(
        self, stall: tuple[int, _StallReason], readiness: _CycleReadiness, policy: GroupAttemptPolicy
    ) -> None:
        """Log that the stall clock started in the cycle of ``readiness``: which lagging member waits on another queue
        entry, how, and where it is queued."""
        index, reason = stall
        logging.info(
            f"[{self.get_host_id()}] Stall clock started: [{self._members[index].get_host_id()}] {reason.value} "
            f"(queue position {readiness.positions[index]}, worst-case ETA {readiness.etas[index]}s); the group "
            f"withdraws unless a lagging member reaches a new best queue position within "
            f"{policy.partial_wait_seconds:.0f}s"
        )

    def _withdraw(
        self,
        polls: _MemberPolls,
        collectors: tuple[IMetricsCollector, ...],
        committed: dict[int, AllocationOutcome],
        policy: GroupAttemptPolicy,
        deadline: float,
        stall: tuple[int, _StallReason],
        lease_ends_at: float | None,
    ) -> None:
        """Attempt to release and dequeue every member's entry, back off, then raise ``QueuePatienceRotation``.

        Every poll still in flight is waited for first, so none reaches a host after its entry was dequeued.
        Cleanup is best effort and runs to completion. The withdrawal is counted once on the caller's collector as
        ``GROUP_STALL_WITHDRAWAL_COUNT`` and logged with how ``stall``'s member, the first one stalled, waits. The
        backoff is ``retry_backoff_seconds``, cut to what remains of ``deadline`` after the cleanup, so no sleep is
        added once cleanup has used the budget.

        While a lagging member heads its queue behind another caller's lock, which ends at ``lease_ends_at`` (a
        ``time.time()`` value; see ``_CycleReadiness.lease_wait_seconds``), the rotation carries, as
        ``retry_not_before``, the earliest a retry on these hosts is worth claiming them: a retry uploads again, and one
        that came back before that lock ends would wait behind it again, so that is when the lock is due to end less
        the time this attempt's upload took (see ``_UploadBarrier.upload_seconds``). It is left None when that falls
        within the backoff. The retry loop waits for it, holding no claim, unless another eligible unit is untried (see
        ``HostManager.get_host_assignment_with_retry``).
        """
        lagging = self._lagging_member.get_host_id() if self._lagging_member is not None else None
        stalled_index, reason = stall
        # Read before the cleanup ends the attempt, which forgets it. None when no preparation of this attempt had every
        # member arrive, as when none ran: no upload time is known, so none is taken off the lease.
        upload_seconds = self._upload_seconds or 0.0
        self._keep_late_commits(polls.close(), committed, collectors[0])
        self._release_committed(collectors, committed)
        failed = self._abandon_all()
        collectors[0].record_metric(MetricName.GROUP_STALL_WITHDRAWAL_COUNT, 1, "Count")
        now = time.time()
        backoff = max(0.0, min(policy.retry_backoff_seconds, deadline - now))
        retry_not_before: float | None = None
        waiting = ""
        if lease_ends_at is not None and lease_ends_at - upload_seconds > now + policy.retry_backoff_seconds:
            retry_not_before = lease_ends_at - upload_seconds
            waiting = (
                f"; a member waits behind a lease with ~{lease_ends_at - now:.0f}s left and the next attempt's upload "
                f"takes ~{upload_seconds:.0f}s, so unless another deployment is untried, backing off "
                f"~{retry_not_before - now:.0f}s before re-joining this deployment"
            )
        if failed:
            logging.warning(
                f"[{self.get_host_id()}] Queue withdrawal incomplete on {', '.join(failed)}; an entry whose "
                "dequeue failed may keep its reservation until the lock helper prunes it as stale"
            )
        logging.info(
            f"[{self.get_host_id()}] Group stalled waiting on another queue entry for "
            f"{policy.partial_wait_seconds:.0f}s ([{self._members[stalled_index].get_host_id()}] {reason.value}; first "
            f"unready: {lagging}); attempted to withdraw every queue entry (best effort), retrying in "
            f"{backoff:.1f}s{waiting}"
        )
        time.sleep(backoff)
        raise QueuePatienceRotation(
            f"[{self.get_host_id()}] Group stalled waiting on another queue entry for "
            f"{policy.partial_wait_seconds:.0f}s while partially assembled; attempted to withdraw every queue entry to "
            "retry",
            retry_not_before=retry_not_before,
        )

    def _abandon_all(self) -> list[str]:
        """Abandon every member's queue entry and end the attempt; one member's failure does not skip the others.

        Returns the ids of members whose abandon raised. An empty list does not confirm
        removal: a member's dequeue is itself best effort.
        """
        self._end_attempt()
        failed: list[str] = []
        for member in self._members:
            try:
                member._abandon_queue()
            except Exception as e:  # noqa: BLE001
                failed.append(member.get_host_id())
                logging.warning(f"[{member.get_host_id()}] Abandoning the core queue entry failed: {e}")
        return failed

    def _member_poll(
        self,
        index: int,
        collectors: tuple[IMetricsCollector, ...],
        ranks_per_member: int,
        lnc_config: int,
        policy: GroupAttemptPolicy,
        hold_budget_seconds: int,
        *,
        ready: bool,
    ) -> Callable[[], AllocationOutcome]:
        """Member ``index``'s held poll, a commit when ``ready``, as ``_MemberPolls.send`` takes it; an error it raises
        is attributed to the member."""
        member = self._members[index]
        return functools.partial(
            self._call_member,
            member,
            member._poll_queue,
            collectors[index],
            ranks_per_member,
            lnc_config,
            ready=ready,
            hold=True,
            hold_cap_seconds=policy.hold_cap_seconds,
            hold_budget_seconds=hold_budget_seconds,
        )

    def _keep_late_commits(
        self,
        ended: Mapping[int, Future[AllocationOutcome]],
        committed: dict[int, AllocationOutcome],
        collector: IMetricsCollector,
    ) -> None:
        """Add to ``committed`` each poll in ``ended`` that locked cores, so that they are released with the others',
        and record on ``collector``, the caller's, one failed release for each commit in ``ended`` refused for reporting
        no lock expiry whose release may have left cores locked (see ``SshHost._count_cores_a_refused_commit_left``).

        Only a commit locks cores, and one is in ``ended`` when the allocation ended before its round recorded it: an
        interrupt cut the round short while the commit was on its way, or after its answer was taken but before it
        was recorded. A refused commit whose answer the round took was counted and settled there (see ``_commit_all``),
        so it is not in ``ended``.
        """
        for index, future in ended.items():
            error = future.exception()
            if error is not None:
                self._members[index]._count_cores_a_refused_commit_left(collector, error)
                continue
            outcome = future.result()
            if outcome.status == AllocationStatus.ALLOCATED and outcome.physical_cores:
                committed[index] = outcome

    def _wait_cycle(
        self,
        polls: _MemberPolls,
        collectors: tuple[IMetricsCollector, ...],
        ranks_per_member: int,
        lnc_config: int,
        policy: GroupAttemptPolicy,
        hold_budget_seconds: int,
    ) -> _CycleReadiness:
        """Poll every member ``ready=False, hold=True``, each from a thread of its own; return the cycle's readiness.

        Every member whose last poll has been taken is polled at once; one whose poll is still in flight is sent no
        other. The cycle then waits for the polls in flight no longer than the answer wait, and a member's answer is
        its poll that has ended by then, sent in this cycle or an earlier one. A member without one counts as not
        ready, with no known position, and is ``unanswered``; its call is left to end by its own deadline and is
        reported once.

        Outcomes are evaluated in rank order once the wait has ended, so every answering member's entry is refreshed
        even when another member fails or does not answer. The first non-retryable error in rank order is raised;
        otherwise every retryable error is logged and the last one is returned as the readiness's ``retryable_error``,
        for the caller to raise once it has noted what the members that did answer showed. Records the first member that
        is not ready (None if all are). ``partial`` means some members are ready, some are not, none is draining and
        none is unanswered. A lagging member whose QUEUED answer puts it at the head of its queue, asking for every core
        of its host, with a worst-case ETA of 0, is ``set_aside_elsewhere`` (see ``_CycleReadiness``), unless the lock
        helper flags the answer as having appended its entry anew or moved it to the tail.
        """
        # Liveness: a member is polled again in the first cycle after its last poll was answered and taken, and cycles
        # begin POLL_PERIOD plus up to POLL_JITTER_MAX apart; a commit round that waits for one member's call, a commit
        # or a rollback's release, polls the members still queued at that period too (see _await_member and
        # _roll_back). So the time between two refreshes of a member's entry is at most its own last two lock helper
        # calls plus two such periods, and no other member's call is part of it: a member whose calls are answered
        # within seconds is refreshed long before STALE_THRESHOLD whatever its siblings' calls do, while one whose own
        # call runs to its deadline can lose its own entry, as a single host can.
        for index in range(len(self._members)):
            if polls.is_idle(index):
                polls.send(
                    index,
                    self._member_poll(
                        index, collectors, ranks_per_member, lnc_config, policy, hold_budget_seconds, ready=False
                    ),
                )
        polls.wait_for_answers()
        answers = polls.take_answers()
        needed_cores = calculate_total_needed_physical_cores(ranks_per_member, lnc_config)
        ready_count = 0
        draining = False
        positions: list[int | None] = []
        etas: list[int | None] = []
        lagging: list[int] = []
        unanswered: list[int] = []
        set_aside_elsewhere: list[int] = []
        last_error: LockAcquisitionError | LockVersionError | None = None
        self._lagging_member = None
        for index, member in enumerate(self._members):
            answer = answers.get(index)
            if answer is None:
                if polls.report_unanswered(index):
                    logging.warning(
                        f"[{member.get_host_id()}] Lock helper has not answered within {polls.answer_wait_seconds:g}s; "
                        "the member counts as not ready, and is not polled again, until its call ends"
                    )
                unanswered.append(index)
                positions.append(None)
                etas.append(None)
                lagging.append(index)
                if self._lagging_member is None:
                    self._lagging_member = member
                continue
            error = answer.exception()
            if error is not None:
                if not isinstance(error, (LockAcquisitionError, LockVersionError)) or not error.retryable:
                    raise error
                logging.warning(f"[{member.get_host_id()}] Retryable lock error while waiting: {error}")
                last_error = error
                positions.append(None)
                etas.append(None)
                lagging.append(index)
                if self._lagging_member is None:
                    self._lagging_member = member
                continue
            outcome: AllocationOutcome = answer.result()
            if outcome.status == AllocationStatus.DRAINING:
                draining = True
                logging.info(
                    f"[{member.get_host_id()}] Host draining; continuing to poll (position={outcome.position})"
                )
            ready = outcome.status == AllocationStatus.QUEUED and outcome.assembled
            ready_count += ready
            positions.append(outcome.position)
            etas.append(outcome.worst_case_eta)
            if not ready:
                lagging.append(index)
                if self._lagging_member is None:
                    self._lagging_member = member
                if (
                    outcome.status == AllocationStatus.QUEUED
                    and outcome.position == 0
                    and outcome.worst_case_eta == 0
                    and member.get_total_physical_cores() == needed_cores
                    # An answer that appended the entry anew or moved it to the tail shows no region yet, placed or
                    # not, so it is no sign that the cores are set aside for an entry behind this one.
                    and not (outcome.re_enqueued or outcome.bumped)
                ):
                    set_aside_elsewhere.append(index)
        return _CycleReadiness(
            all_ready=ready_count == len(self._members),
            partial=0 < ready_count < len(self._members) and not draining and not unanswered,
            draining=draining,
            positions=tuple(positions),
            lagging=tuple(lagging),
            unanswered=tuple(unanswered),
            set_aside_elsewhere=tuple(set_aside_elsewhere),
            etas=tuple(etas),
            retryable_error=last_error,
        )

    def _commit_all(
        self,
        polls: _MemberPolls,
        collectors: tuple[IMetricsCollector, ...],
        ranks_per_member: int,
        lnc_config: int,
        committed: dict[int, AllocationOutcome],
        policy: GroupAttemptPolicy,
        hold_budget_seconds: int,
    ) -> bool:
        """Poll every member ``ready=True`` once in rank order; return whether all committed.

        Each member's commit is sent from its own thread once the one before it has ended, so the members commit one
        after another as fast as they are answered. While a member's commit, or a poll of its still under way when its
        turn comes, has not been answered, the members after it, which wait for their turn with their held entries,
        are polled ``ready=False, hold=True`` once a poll period, so a call that takes long, at most its own deadline,
        leaves no other member's entry unrefreshed (see ``_await_member``). A rollback's releases are sent the same way,
        from the committed members' own threads, all at once, and the members still queued are polled once a poll
        period until every release has ended (see ``_roll_back``).

        ``committed`` maps rank index to its ALLOCATED outcome and is updated in
        place so the caller can release it on error. If a member does not commit,
        or a retryable lock error interrupts the round after a commit, the round is
        rolled back (see ``_roll_back``); a missed commit records the first
        uncommitted member as lagging and returns False, an error is re-raised. A commit
        refused for reporting no lock expiry is counted on the caller's collector for the
        cores it may have left locked (see ``SshHost._count_cores_a_refused_commit_left``),
        once: here when the round takes its answer, else once the polls close (see
        ``_keep_late_commits``).
        """
        for index, member in enumerate(self._members):
            if not polls.is_idle(index):
                # Polled while the round waited for an earlier member: the member is sent its commit once that poll has
                # ended, and its outcome is not used.
                self._log_refresh_failure(
                    index,
                    self._await_member(
                        polls, index, collectors, ranks_per_member, lnc_config, policy, hold_budget_seconds
                    ),
                )
            polls.send(
                index,
                self._member_poll(
                    index, collectors, ranks_per_member, lnc_config, policy, hold_budget_seconds, ready=True
                ),
                commit=True,
            )
            answer = self._await_member(
                polls, index, collectors, ranks_per_member, lnc_config, policy, hold_budget_seconds
            )
            # The commit stays with the polls until it is settled below, so an interrupt before then leaves its cores
            # to be released with the other committed members' (see _keep_late_commits), not to expire.
            try:
                outcome = answer.result()
            except (LockAcquisitionError, LockVersionError) as e:
                # Settled first, so that the polls do not hand it over to be counted again once they close. The
                # commit's own collector may discard what it records, so the caller's counts what it left locked.
                polls.settle_commit(index)
                member._count_cores_a_refused_commit_left(collectors[0], e)
                if e.retryable and committed:
                    self._roll_back(
                        polls, collectors, committed, ranks_per_member, lnc_config, policy, hold_budget_seconds
                    )
                raise
            if outcome.status != AllocationStatus.ALLOCATED:
                polls.settle_commit(index)
                logging.warning(
                    f"[{member.get_host_id()}] Assembled host did not commit (status={outcome.status}); "
                    f"releasing {len(committed)} committed hosts and waiting again"
                )
                self._lagging_member = member
                self._roll_back(polls, collectors, committed, ranks_per_member, lnc_config, policy, hold_budget_seconds)
                return False
            if outcome.logical_cores is None or outcome.physical_cores is None:
                error = TimeoutException(
                    f"[{member.get_host_id()}] Allocation reported success without a core assignment "
                    f"(logical={outcome.logical_cores}, physical={outcome.physical_cores})"
                )
                tag_failed_host(error, member.get_host_id())
                raise error
            committed[index] = outcome
            polls.settle_commit(index)
        return True

    def _await_member(
        self,
        polls: _MemberPolls,
        index: int,
        collectors: tuple[IMetricsCollector, ...],
        ranks_per_member: int,
        lnc_config: int,
        policy: GroupAttemptPolicy,
        hold_budget_seconds: int,
    ) -> Future[AllocationOutcome]:
        """Return member ``index``'s poll once it has ended, polling the members after it once a cycle until then.

        Each cycle waits for the poll no longer than the answer wait. While it has not ended, every member after it
        whose last poll has ended is sent a ``ready=False, hold=True`` poll, which refreshes its held entry; such a
        poll's outcome is not used and an error it raised is logged.
        """
        while True:
            cycle_started = time.time()
            polls.wait_for_answers([index])
            ended = polls.take_answers([index])
            if index in ended:
                return ended[index]
            if polls.report_unanswered(index):
                logging.warning(
                    f"[{self._members[index].get_host_id()}] Lock helper has not answered within "
                    f"{polls.answer_wait_seconds:g}s; waiting for it, and polling any member after it meanwhile"
                )
            for later in range(index + 1, len(self._members)):
                for refresh in polls.take_answers([later]).values():
                    self._log_refresh_failure(later, refresh)
                if polls.is_idle(later):
                    polls.send(
                        later,
                        self._member_poll(
                            later, collectors, ranks_per_member, lnc_config, policy, hold_budget_seconds, ready=False
                        ),
                    )
            polls.sleep_out_cycle(cycle_started)

    def _log_refresh_failure(self, index: int, refresh: Future[AllocationOutcome]) -> None:
        """Log the error, if any, of ``refresh``: a poll of member ``index`` sent while the commit round waited for
        another member's commit or release, whose outcome is not used."""
        error = refresh.exception()
        if error is not None:
            logging.warning(
                f"[{self._members[index].get_host_id()}] Polling while the commit round waited for another member's "
                f"call failed: {error}"
            )

    def _roll_back(
        self,
        polls: _MemberPolls,
        collectors: tuple[IMetricsCollector, ...],
        committed: dict[int, AllocationOutcome],
        ranks_per_member: int,
        lnc_config: int,
        policy: GroupAttemptPolicy,
        hold_budget_seconds: int,
    ) -> None:
        """Count one rollback on the caller's collector, release every committed member's cores, keeping its queue
        entry, and clear ``committed``.

        Every committed member's release is sent at once, each from the member's own thread (see
        ``_MemberPolls.send_release``), and each cycle waits for them no longer than the answer wait. While any has not
        ended, every member not committed, which waits with its held entry, is polled ``ready=False, hold=True`` once
        its last poll has ended, as while a commit is awaited (see ``_await_member``): a release that takes long, at most
        its deadline, a reconnect and the one more release it is then sent (see ``SshHost._release``), leaves no queued
        member's entry unrefreshed. Such a poll's outcome is not used and an error it raised is logged. Once every
        release has ended, each that failed is counted on the caller's collector, from this thread (see
        ``SshHost._count_release_failure``). The released members keep their managers, so their next poll appends the
        same entry ids at the tail of the queue.
        """
        collectors[0].record_metric(MetricName.GROUP_COMMIT_ROLLBACK_COUNT, 1.0, "Count")
        for index, outcome in sorted(committed.items()):
            polls.send_release(
                index, functools.partial(self._members[index]._release, list(outcome.physical_cores or []))
            )
        while True:
            cycle_started = time.time()
            polls.wait_for_releases()
            for index, release in sorted(polls.take_releases().items()):
                error = release.exception()
                if isinstance(error, Exception):
                    self._members[index]._count_release_failure(collectors[0], error)
                elif error is not None:
                    raise error
            if not polls.releasing:
                break
            for index in range(len(self._members)):
                if index in committed:
                    continue
                for refresh in polls.take_answers([index]).values():
                    self._log_refresh_failure(index, refresh)
                if polls.is_idle(index):
                    polls.send(
                        index,
                        self._member_poll(
                            index, collectors, ranks_per_member, lnc_config, policy, hold_budget_seconds, ready=False
                        ),
                    )
            polls.sleep_out_cycle(cycle_started)
        committed.clear()

    def _release_committed(
        self, collectors: tuple[IMetricsCollector, ...], committed: dict[int, AllocationOutcome]
    ) -> None:
        """Release every committed member's cores, ending each one's attempt, and clear ``committed``; one failure does
        not skip the others.

        For an allocation that has ended, by an error or a withdrawal: the members are released one after another from
        the calling thread, once none has a call in flight (see ``_MemberPolls.close``). Release failures are counted on
        the caller's collector (``collectors[0]``) for every member.
        """
        for index, outcome in sorted(committed.items()):
            member = self._members[index]
            try:
                member._release_cores(collectors[0], list(outcome.physical_cores or []))
            except Exception as e:  # noqa: BLE001
                logging.warning(f"[{member.get_host_id()}] Releasing committed cores failed: {e}")
        committed.clear()


def _safe_probe_identity(host: Host, platform: Platforms) -> ResolvedHost | None:
    """Probe a host's identity, returning None on any failure so a single unreachable host
    cannot abort fleet initialization; its store row is then left as it was."""
    try:
        return host.probe_identity(platform)
    except Exception as e:
        logging.warning(f"Could not probe host {host.get_host_id()}; keeping its known state: {e}")
        return None


def _another_eligible_unit_untried(eligible: Collection[str], tried: Collection[str], unit_id: str) -> bool:
    """Whether one of the ``eligible`` units other than ``unit_id`` is not among ``tried``, those this pass of the retry
    loop found busy, or ``unit_id`` is no longer one of them. A multi-node group claimed as the only eligible unit
    untried does not rotate on patience, and a rotation of it that names when a retry could first commit is waited for
    rather than rotated past (see ``HostManager.get_host_assignment_with_retry``). A unit that is no longer eligible
    never counts as that only unit, so its rotation is followed by the plain back-off."""
    return unit_id not in eligible or any(unit not in tried and unit != unit_id for unit in eligible)


def _back_off_before_claiming_again(
    collector: IMetricsCollector, unit_id: str, retry_not_before: float, deadline: float
) -> None:
    """Sleep until ``retry_not_before``, which the rotation of ``unit_id`` named as the earliest another attempt on its
    hosts could first commit, or until ``deadline``, the request's, should that come first; record how long as
    ``GROUP_LEASE_BACKOFF_TIME`` on ``collector``. The retry loop holds no claim meanwhile (see
    ``HostManager.get_host_assignment_with_retry``)."""
    seconds = max(0.0, min(retry_not_before, deadline) - time.time())
    until = "until the request's deadline" if retry_not_before > deadline else "before re-joining this deployment"
    logging.info(
        f"Host {unit_id} withdrew while a member waits behind a lease, and no other eligible unit is untried; backing "
        f"off ~{seconds:.0f}s {until}"
    )
    started = time.time()
    time.sleep(seconds)
    collector.record_timer(MetricName.GROUP_LEASE_BACKOFF_TIME, time.time() - started)


def _missing_store_host_lines(missing_store: Mapping[str, FetchedWeightMissing]) -> list[str]:
    """One line for each host found lacking the store: the host and its missing, wrong-size or unreadable files, as
    ``FilePresenceReport.describe`` lists them."""
    return [
        f"  - {host}: {report.describe()}"
        for signal in missing_store.values()
        for host, report in signal.reports.items()
    ]


def _ruled_out_for_store_text(missing_store: Mapping[str, FetchedWeightMissing]) -> str:
    """Name the store and list the hosts ruled out for lacking it. It is added to an error that ends a call for another
    reason (hosts that stayed busy, hosts that failed to connect), so that the error does not read as if those hosts
    had been among them."""
    label = next(iter(missing_store.values())).store_label
    header = f"Fetched-weight store {label} is missing or incomplete on the hosts ruled out for it:"
    return "\n".join([header, *_missing_store_host_lines(missing_store)])


def _missing_store_message(missing_store: Mapping[str, FetchedWeightMissing], host_errors: Mapping[str, str]) -> str:
    """Describe a fetched-weight store that no eligible host holds: the store, each host tried with its missing,
    wrong-size or unreadable files, then the errors of any host that failed to connect."""
    label = next(iter(missing_store.values())).store_label
    lines = [f"Fetched-weight store {label} is missing or incomplete on every eligible host.", "Hosts tried:"]
    lines.extend(_missing_store_host_lines(missing_store))
    if host_errors:
        lines.append("Errors from previous host attempts:")
        lines.extend(f"  - {host}: {error}" for host, error in host_errors.items())
    return "\n".join(lines)


@final
class HostManager:
    """Reader/distributor over an already-initialized host-state store.

    The store is the single source of truth for membership, host type, work-queue
    depth, and availability. HostManager only consumes it: it claims the least-busy
    available host, releases it, marks hosts unavailable, and hands out live host
    connections.
    """

    # Poll cadence while waiting for a recoverable host. In the normal case the wait ends
    # well before the deadline below: the background re-resolver monotonically drives the
    # pool toward either a claimable host (-> claim succeeds) or poison (-> fail fast), and
    # a short poll picks up whichever lands within ~one interval.
    _RECOVERABLE_CLAIM_POLL_SECONDS = 2
    # Hard ceiling on the wait, as a backstop for the case where the platform is never
    # poisoned due to some failure (eg. background process that brings hosts online or
    # poisons dies unexpectedly).
    _RECOVERABLE_CLAIM_DEADLINE_SECONDS = 1800  # 30 min

    def __init__(
        self,
        state_store: HostStateStore,
        neuron_installation_path: str,
        ssh_config_path: str,
        testrun_uid: str,
        needs_local_host: bool,
        s3_config: S3ArtifactUploadConfig | None = None,
        transport: str = "paramiko",
        host_rotation_patience_seconds: int | None = DEFAULT_PATIENCE_SECONDS,
        hosts_recoverable: bool = False,
    ) -> None:
        self.testrun_uid = testrun_uid
        self.ssh_config_path = ssh_config_path
        self.s3_config = s3_config or S3ArtifactUploadConfig()
        self.transport = transport
        self.neuron_installation_path = neuron_installation_path
        self.hosts_recoverable = hosts_recoverable
        # A missing/None value (e.g. the unset CLI flag resolving to None) falls
        # back to the default rather than propagating None into should_rotate.
        if host_rotation_patience_seconds is None:
            host_rotation_patience_seconds = DEFAULT_PATIENCE_SECONDS
        self.host_rotation_patience_seconds = host_rotation_patience_seconds

        self.state_store = state_store
        self.base_host_info_path = state_store.base_dir

        # In-process cache of live Host objects keyed by alias — NOT persisted state.
        self.target_hosts: dict[str, Host] = {}

        if needs_local_host:
            self._setup_local_host()

    def _get_host(self, alias: str) -> Host:
        """Return the host connection for alias (built and cached on first use)."""
        host = self.target_hosts.get(alias)
        if host is None:
            host = SshHost(
                alias,
                test_base_path=self.base_host_info_path,
                remote_neuron_install_dir=self.neuron_installation_path,
                ssh_config_path=self.ssh_config_path,
                s3_config=self.s3_config,
                patience_seconds=self.host_rotation_patience_seconds,
                transport=self.transport,
            )
            self.target_hosts[alias] = host
        return host

    def _get_target(self, unit: HostUnit, *, rotate_on_patience: bool = True) -> Host:
        """Return the execution target for a claimed unit: an SshHostGroup of the members (in
        rank order) for a multi-node deployment, otherwise the unit's single host. A group is
        bound to the deployment facts recorded in ``unit``, the claim's snapshot: cached member
        connections are reused, but their own neuron-ls reports do not replace those facts.
        ``rotate_on_patience`` applies to a group only (see ``SshHostGroup``)."""
        if not isinstance(unit, HostGroup):
            return self._get_host(unit.host_id)
        members = []
        for alias in unit.member_ids:
            member = self._get_host(alias)
            if not isinstance(member, SshHost):
                raise TypeError(f"Multi-node member {alias} is a {type(member).__name__}, not an SshHost")
            members.append(member)
        return SshHostGroup(
            members=tuple(members), rotate_on_patience=rotate_on_patience, placement=unit.claimed_deployment()
        )

    def mark_host_unavailable(self, host_id: str):
        """Mark a host unavailable in the store after a host-level failure (connection
        fault or exhausted core-lock acquisition); the row is kept (available=false)."""
        self.state_store.mark_unavailable(host_id)
        logging.warning(f"Host {host_id} marked unavailable")

    def get_failed_host_count(self) -> int:
        """Number of hosts currently marked unavailable — the deduplicated count
        of hosts that have failed this run (sourced from the store)."""
        return self.state_store.unavailable_count()

    def _eligible_host_aliases(
        self,
        platform_target: Platforms,
        num_of_physical_cores_needed: int,
        *,
        lnc_config: int = 1,
        rejected_deployments: Mapping[str, DeploymentRejection] | None = None,
    ) -> set[str]:
        """One id per unit currently eligible to serve this request (the unit's primary alias;
        same partition and predicate as the store's claim, so a deployment in
        ``rejected_deployments`` is left out while it is recorded as it was rejected). The retry
        loop compares its busy set against this to know when every eligible unit has been
        tried-and-busy and it should re-rotate."""
        return self.state_store.eligible_host_aliases(
            platform_target,
            num_of_physical_cores_needed,
            lnc_config=lnc_config,
            rejected_deployments=rejected_deployments,
        )

    def probe_and_record_capacity(self, aliases: list[str], max_probe_workers: int | None = None) -> None:
        """Probe ``aliases`` concurrently and persist each successful probe's physical-core
        capacity and multi-node deployment (as neuron-ls reports it) onto its existing store row,
        so capacity-based routing has real core counts to rank by and a deployment's members can
        be claimed together. A failed probe leaves its row unchanged; an alias with no row is
        skipped (its platform is unknown)."""
        state = self.state_store.read()
        platform_by_alias = {rec.resolved.ssh_host: rec.resolved.host_type for rec in state.hosts} if state else {}
        known = [alias for alias in aliases if alias in platform_by_alias]
        skipped = sorted(set(aliases) - set(known))
        if skipped:
            logging.warning(f"Not probing hosts with no store row: {skipped}")
        if not known:
            return
        workers = resolve_probe_worker_count(len(known), max_probe_workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_safe_probe_identity, self._get_host(alias), platform_by_alias[alias])
                for alias in known
            ]
            probed = [identity for future in futures if (identity := future.result()) is not None]
        self.state_store.record_probed_hosts(probed)

    LOCAL_HOST_ID = "localhost"

    def __get_host_assignment__(
        self,
        platform_target: Platforms,
        num_of_physical_cores_needed: int,
        collector: IMetricsCollector = NOOP_METRICS_COLLECTOR,
        exclude: set[str] | None = None,
        *,
        lnc_config: int = 1,
    ) -> Host:
        return self._get_host(
            self._claim_unit(
                platform_target,
                num_of_physical_cores_needed,
                collector=collector,
                exclude=exclude,
                lnc_config=lnc_config,
            ).host_id
        )

    def _claim_unit(
        self,
        platform_target: Platforms,
        num_of_physical_cores_needed: int,
        collector: IMetricsCollector = NOOP_METRICS_COLLECTOR,
        exclude: set[str] | None = None,
        *,
        lnc_config: int = 1,
        rejected_deployments: Mapping[str, DeploymentRejection] | None = None,
        never_claim: set[str] | None = None,
    ) -> HostUnit:
        # Claim a host atomically for a request needing num_of_physical_cores_needed cores.
        # The store does capacity-aware selection (skip too-small hosts, rank by
        # post-placement load ratio, deprioritize the ``exclude`` set of already-tried-busy
        # hosts, never pick a deployment in ``rejected_deployments`` while it is recorded as it
        # was rejected, leave out the ``never_claim`` hosts entirely) + work_queue_depth increment
        # under one lock, so concurrent workers can't both grab the same headroom. claim raises
        # FleetEmptyError if the platform is poisoned, and its IncompatibleDeploymentsError subtype
        # once only multi-node deployments could hold the request and none of them ever can. Both
        # apply equally to the recoverable and non-recoverable paths, so they're handled by the
        # store rather than duplicated here.
        # FIXME(work-queue-leak): a worker killed between claim and release_host() leaks its
        # reservation for the session, skewing balancing (not a correctness bug — core locks
        # still protect cores).
        claimed = self.state_store.claim_least_busy(
            platform_target,
            num_of_physical_cores_needed,
            exclude=exclude,
            lnc_config=lnc_config,
            rejected_deployments=rejected_deployments,
            never_claim=never_claim,
        )
        if claimed is None:
            if self.hosts_recoverable:
                claimed = self._wait_for_recoverable_host(
                    platform_target,
                    num_of_physical_cores_needed,
                    collector,
                    exclude=exclude,
                    lnc_config=lnc_config,
                    rejected_deployments=rejected_deployments,
                    never_claim=never_claim,
                )
            else:
                # Fail fast with a diagnostic distinguishing "no such platform" / "too
                # small" / "unavailable" so a sizing mismatch reads differently from an
                # exhausted fleet.
                reason = self.state_store.explain_unclaimable(
                    platform_target,
                    num_of_physical_cores_needed,
                    lnc_config=lnc_config,
                    rejected_deployments=rejected_deployments,
                )
                raise FleetEmptyError(f"No available hosts for platform {platform_target.value} - {reason}")

        return claimed

    def _setup_local_host(self):
        detected_platform = detect_local_platform(self.neuron_installation_path)
        if detected_platform:
            logging.info(f"Auto-detected local platform: {detected_platform.value}")
        else:
            raise ValueError("Unable to detect the platform on this (local) host. Ensure neuron-ls is available.")

        host = LocalHost(
            self.neuron_installation_path,
            self.LOCAL_HOST_ID,
            self.base_host_info_path,
        )
        resolved_host = ResolvedHost(self.LOCAL_HOST_ID, detected_platform, host.get_total_physical_cores())

        self.target_hosts[self.LOCAL_HOST_ID] = host
        self.state_store.initialize([resolved_host])

    def working_directory_for(self, name: str, artifacts_dir: str) -> str:
        """The directory the host serving a test will work in, known before any host is claimed.

        It is ``artifacts_dir``, the test's local output directory, when this manager built the local host, which works
        there. Otherwise it is ``<REMOTE_TESTS_BASE_PATH>/<name>``: where an ``SshHost`` prepared with
        ``RemoteSetup(working_dir_name=name)`` works, each member of an ``SshHostGroup`` included. A test whose compiled
        files record absolute paths compiles there, so that the paths hold on the host.
        """
        if isinstance(self.target_hosts.get(self.LOCAL_HOST_ID), LocalHost):
            return artifacts_dir
        return posixpath.join(REMOTE_TESTS_BASE_PATH, name)

    def _wait_for_recoverable_host(
        self,
        platform_target: Platforms,
        num_of_physical_cores_needed: int,
        collector: IMetricsCollector = NOOP_METRICS_COLLECTOR,
        exclude: set[str] | None = None,
        *,
        lnc_config: int = 1,
        rejected_deployments: Mapping[str, DeploymentRejection] | None = None,
        never_claim: set[str] | None = None,
    ) -> HostUnit:
        """Poll until a host can be claimed or the claim fails fast. Only called when
        ``hosts_recoverable`` is set. ``never_claim`` names hosts that are not claimed however
        long the wait (see ``HostStateStore.claim_least_busy``).

        Returns the claimed unit as soon as one is available, or raises
        ``FleetEmptyError`` once the fleet is poisoned, or its ``IncompatibleDeploymentsError``
        subtype once only multi-node deployments could hold the request and none of them ever
        can (see ``HostStateStore.claim_least_busy``).

        A ``_RECOVERABLE_CLAIM_DEADLINE_SECONDS`` ceiling backstops the one case the
        poison path can't terminate on its own: a dead background re-resolver that never
        reaches the poison threshold. It then raises ``TimeoutException`` (NOT
        ``FleetEmptyError``: the fleet was never declared empty).

        Records the wall-clock spent waiting so the time absorbed here is visible in
        metrics rather than hidden as unexplained wall-clock; the timer context records on
        both the success and the timeout (TimeoutException) paths (it records on __exit__ and
        does not suppress the exception)."""
        with collector.timer(MetricName.RECOVERABLE_HOST_WAIT_TIME) as timer:
            deadline = timer.start_time + self._RECOVERABLE_CLAIM_DEADLINE_SECONDS
            while time.time() < deadline:
                # claim_least_busy raises FleetEmptyError if the fleet is poisoned or no
                # deployment can ever hold the request.
                claimed = self.state_store.claim_least_busy(
                    platform_target,
                    num_of_physical_cores_needed,
                    exclude=exclude,
                    lnc_config=lnc_config,
                    rejected_deployments=rejected_deployments,
                    never_claim=never_claim,
                )
                if claimed is not None:
                    return claimed
                time.sleep(self._RECOVERABLE_CLAIM_POLL_SECONDS)
            reason = self.state_store.explain_unclaimable(
                platform_target,
                num_of_physical_cores_needed,
                lnc_config=lnc_config,
                rejected_deployments=rejected_deployments,
            )
            raise TimeoutException(
                f"No host for platform {platform_target.value} within "
                f"{self._RECOVERABLE_CLAIM_DEADLINE_SECONDS}s, and the pool was never poisoned - "
                f"{reason}. Unless that placement is impossible, the background host re-resolver "
                "likely stopped advancing (e.g. its thread died)."
            )

    def release_host(
        self,
        host: Host,
        num_of_physical_cores_to_release: int,
        member_ids: tuple[str, ...] | None = None,
    ):
        self.state_store.release(host.get_host_id(), num_of_physical_cores_to_release, member_ids=member_ids)

    def get_host_assignment_with_retry(
        self,
        platform_target: Platforms,
        collector: IMetricsCollector,
        collective_ranks: int,
        lnc_config: int,
        *,
        deadline_seconds: float = DEFAULT_ACQUISITION_DEADLINE_SECONDS,
        connection_failure_cap: int = 3,
        backoff_seconds: float = HOST_ROTATION_BACKOFF_SECONDS,
    ):
        """Execute a function with automatic retry on different hosts.

        A busy FIFO queue (``QueuePatienceRotation``) is transient: the host is NOT
        marked unavailable and stays eligible, the caller backs off briefly and keeps
        rotating across hosts until ``deadline_seconds`` elapses -- it never
        self-terminates merely because all matching hosts are currently busy. An attempt
        that held its cores but launched no capture -- every capture refused to start
        (``CaptureStartRefused``), or no rendezvous could be set up for a multi-node
        group (``RendezvousPortExhausted``, ``RendezvousCheckInconclusive``) -- ran
        nothing and is retried the same way. Unlike a busy queue it can fail alike every
        time, so each such attempt is logged as a warning with its cause and counted on a
        metric of its kind, and the error that ends the request at the deadline names how
        many of each kind there were and the last one's cause.
        Genuine host-level failures (connection faults, core-lock acquisition erroring
        out, or a host that requires a newer locking protocol than this client's,
        ``LockVersionError``, names a lock mode it does not know,
        ``UnsupportedLockModeError``, or whose trn-lockd speaks a protocol it does not
        support, ``LockDaemonProtocolError``) mark the host unavailable (recoverable -- a later re-resolution
        can bring it back), and stop after ``connection_failure_cap`` of them. A capture
        that could not be sent because its host's connection, or the session it was to run
        in, could not be opened is one. An error that ended an attempt's capture phase once a
        capture may have been sent, before its outcome was decided (``capture_may_have_run``),
        ends the request whatever its type: another host would run the capture again.

        A claimed multi-node deployment found unable to run the request
        (``DeploymentIncompatibleError``) is not a host failure either: no host is marked
        unavailable and the next claim follows at once, but this request never claims the
        deployment again while it is recorded with the facts it was claimed with (see
        ``DeploymentRejection``). Once every deployment that could hold the request is ruled out
        that way or by its recorded facts, the claim fails with each deployment's reason
        (``IncompatibleDeploymentsError``).

        A host that lacks the test's fetched-weight store (``FetchedWeightMissing``) is
        healthy but cannot serve this request. Its unit -- the whole group for a multi-node
        deployment -- is ruled out for the rest of this call: never claimed again, not even
        as the fallback when every other unit is busy. The next unit is claimed at once,
        with no backoff, no unavailable mark and no connection-failure count. Once every
        eligible unit is ruled out, ``FetchedWeightUnavailableError`` names the store and
        the files each host lacks. With ``hosts_recoverable`` set, a unit that is unavailable
        now but may serve the request once it is re-resolved still counts as one to try, so
        the claim waits for it instead (see ``HostStateStore.host_aliases_that_may_serve``).
        If the other units stay busy until the deadline, or fail
        to connect until the connection-failure cap, the error that ends the call lists the
        units ruled out and the files each lacks. Nothing is remembered after the call.

        A busy queue's rotation can name when another attempt on the same hosts could first
        commit (``QueuePatienceRotation.retry_not_before``), as a multi-node group that withdrew
        while a member waited behind another caller's lease does. While another eligible unit is
        untried, the loop rotates to it as for any busy queue. Otherwise, the case in which a
        group is built not to rotate on patience, it releases the claim, as after every attempt,
        and backs off until then, holding no claim and never past ``deadline_seconds``, records
        how long as ``GROUP_LEASE_BACKOFF_TIME``, and claims again.
        """
        # Track errors from each host attempt for better debugging
        host_errors: dict[str, str] = {}

        def format_host_errors() -> str:
            """Format all captured host errors for the exception message."""
            return "\n".join(f"  - {host}: {error}" for host, error in host_errors.items())

        def reraise_with_history(e: Exception) -> None:
            """Re-raise ``e`` as an InferenceException prefixed with the errors from prior
            host rotations, so a terminal failure shows the whole history. With no prior
            errors, re-raises ``e`` unchanged."""
            if host_errors:
                raise InferenceException(f"{e}\n\nErrors from previous host attempts:\n{format_host_errors()}") from e
            raise

        # in case code block that's yielded to by context_manager_wrapper does not directly return
        # make sure that we record successes and terminate retries
        success = False
        # Genuine connection failures for THIS allocation; bounded by connection_failure_cap.
        connection_failures = 0
        # Transient busy-queue rotations across hosts for THIS allocation (no failure).
        rotation_count = 0
        # Hosts whose FIFO queue was busy during THIS allocation. Excluded from the next
        # deterministic pick so selection rotates instead of re-picking the same host;
        # cleared once the whole eligible fleet has been tried so a sustained-busy fleet
        # keeps cycling until the deadline.
        busy_hosts: set[str] = set()
        # Multi-node deployments THIS request claimed and then found unable to run it, by unit id.
        # Never cleared: the claims and eligibility queries below skip a deployment here while it
        # is recorded with the facts it was rejected with.
        rejected_deployments: dict[str, DeploymentRejection] = {}
        # Attempts of THIS request that held their cores and launched no capture, by kind: how many, and the cause of
        # the last one.
        pre_launch_rotations: dict[_PreLaunchRotation, tuple[int, str]] = {}
        # The unit whose rotation named when a retry on it could first commit, and that time, while no other eligible
        # unit was untried: the loop backs off until then before its next claim.
        lease_backoff: tuple[str, float] | None = None
        # Units found to lack the fetched-weight store during THIS allocation, by unit id, with the
        # signal that reported them. Never claimed again within the call; nothing outlives it.
        missing_store: dict[str, FetchedWeightMissing] = {}

        def succeeded():
            nonlocal success
            success = True

        @contextlib.contextmanager
        def context_manager_wrapper(notify_success: Callable[[], None], execution_host: Host):
            nonlocal connection_failures, rotation_count, lease_backoff
            try:
                yield execution_host
            except QueuePatienceRotation as e:
                if capture_may_have_run(e):
                    # Ended an attempt whose capture may have been sent (see below): never retried.
                    raise
                # A busy FIFO queue is transient, NOT a host failure: do not mark the
                # host unavailable, do not count it toward the connection-failure cap, and
                # leave it eligible for re-selection. Record the rotation metric and
                # back off so a fully-busy fleet re-cycles at a bounded rate.
                host_id = execution_host.get_host_id() if execution_host else "unknown"
                rotation_count += 1
                busy_hosts.add(host_id)
                # Reset against the currently-ELIGIBLE hosts, not all target hosts:
                # ineligible hosts (wrong platform / too small) never enter busy_hosts,
                # so comparing against the full target set would keep this reset from
                # ever firing in a heterogeneous pool.
                eligible = self._eligible_host_aliases(
                    platform_target,
                    num_of_physical_cores_needed,
                    lnc_config=lnc_config,
                    rejected_deployments=rejected_deployments,
                )
                busy_hosts.intersection_update(eligible)  # drop entries no longer eligible (e.g. later failed)
                # Units lacking the weight store are never claimed again, so they can be neither waited for nor
                # rotated to.
                eligible = eligible.difference(missing_store)
                # The predicate a group is claimed without patience rotation on, now that this unit has been tried.
                tried_every_unit = not _another_eligible_unit_untried(eligible, busy_hosts, host_id)
                if eligible and busy_hosts >= eligible:
                    # Every eligible host has been tried-and-busy; clear so deterministic
                    # selection re-rotates the fleet rather than sticking on one host.
                    busy_hosts.clear()
                pre_launch = _pre_launch_rotation(e)
                if pre_launch is None:
                    logging.info(f"Host {host_id} queue busy (patience rotation #{rotation_count}); rotating: {e}")
                else:
                    attempts_of_kind, _ = pre_launch_rotations.get(pre_launch, (0, ""))
                    pre_launch_rotations[pre_launch] = (attempts_of_kind + 1, str(e))
                    logging.warning(
                        f"Attempt on {host_id} launched no capture ({pre_launch.label}, rotation #{rotation_count}); "
                        f"trying again: {e}"
                    )
                if collector:
                    collector.record_metric(
                        MetricName.CORE_LOCK_HOST_ROTATION_COUNT,
                        1.0,
                        "Count",
                    )
                    if pre_launch is not None:
                        collector.record_metric(pre_launch.metric, 1.0, "Count")
                if e.retry_not_before is not None and tried_every_unit:
                    # Backed off once the claim is released, before the next one (see the loop below).
                    lease_backoff = (host_id, e.retry_not_before)
                else:
                    time.sleep(backoff_seconds)
            except DeploymentIncompatibleError as e:
                if not isinstance(execution_host, SshHostGroup) or capture_may_have_run(e):
                    # Only a multi-node deployment is ruled out by its recorded facts; a single
                    # host would just be claimed again. Nor is another deployment claimed for an
                    # attempt whose capture may have been sent (see below).
                    raise
                # Not a host failure: leave every host available and the connection-failure count
                # unchanged, and claim the next deployment without backing off.
                rejected_deployments[e.unit_id] = DeploymentRejection(e.fingerprint, e.reason)
                logging.warning(
                    f"Deployment claimed as {e.unit_id} cannot run this request; not claiming it again while its "
                    f"recorded facts are unchanged: {e.reason}"
                )
                if collector:
                    collector.record_metric(MetricName.DEPLOYMENT_INCOMPATIBLE_COUNT, 1, "Count")
            except FetchedWeightMissing as e:
                # The host is healthy, so unlike a connection failure it is not marked unavailable
                # or counted toward the cap, and there is no backoff: rule its unit out for the rest of
                # this call and let the loop claim another one at once.
                unit_id = execution_host.get_host_id()
                missing_store[unit_id] = e
                busy_hosts.discard(unit_id)
                logging.warning(
                    f"Fetched-weight store {e.store_label} is incomplete on {unit_id}; rotating to another host. "
                    f"{describe_by_host(e.reports)}"
                )
                if collector:
                    collector.record_metric(MetricName.FETCHED_WEIGHT_HOST_ROTATION_COUNT, 1.0, "Count")
            except ExecutionFailed:
                # A failure reported by the attempt's execution ends the request, whatever error caused it: once its
                # capture may have been submitted, another host would run the capture again.
                raise
            except (
                OSError,
                TimeoutError,
                SSHException,
                TimeoutException,
                CommandTimedOut,
                LockVersionError,
                lock_client.UnsupportedLockModeError,
                LockDaemonProtocolError,
            ) as e:
                if capture_may_have_run(e):
                    # The error ended the attempt's capture phase once a capture may have been sent, before its
                    # outcome was decided: another host would run the capture again, so it ends the request, whatever
                    # its type, and no host is marked.
                    raise
                target_id = execution_host.get_host_id() if execution_host else "unknown"
                # A multi-node target tags the failing member; mark that host, not the primary.
                failed_id = getattr(e, "failed_host_id", None) or target_id
                error_msg = f"{type(e).__name__}: {e}"
                host_errors[failed_id] = error_msg

                connection_failures += 1
                logging.error(
                    f"Connection error on host {failed_id}, failure {connection_failures}/{connection_failure_cap}: {e}"
                )
                self.mark_host_unavailable(failed_id)
                busy_hosts.discard(failed_id)
                busy_hosts.discard(target_id)

                if collector:
                    # Emit one datapoint of 1.0 per rotation (a delta) so that
                    # sum/avg aggregations over EMF datapoints reflect the true
                    # rotation count instead of over-counting the cumulative value.
                    collector.record_metric(
                        MetricName.CORE_LOCK_HOST_ROTATION_COUNT,
                        1.0,
                        "Count",
                    )
                    collector.record_metric(
                        MetricName.FAILED_HOSTS_COUNT,
                        float(self.get_failed_host_count()),
                        "Count",
                    )

                if connection_failures >= connection_failure_cap:
                    error_details = format_host_errors()
                    cap_message = (
                        f"Connection error after {connection_failures} attempts. "
                        + f"Hosts attempted: {', '.join(attempted_hosts)}\n"
                        + f"Errors from each host:\n{error_details}"
                    )
                    if missing_store:
                        # The hosts given up for lacking the store did not fail, so they are named apart.
                        cap_message += "\n" + _ruled_out_for_store_text(missing_store)
                    raise InferenceException(cap_message) from e

                logging.warning("Retrying on a different host")
            else:
                notify_success()

        attempted_hosts = []

        num_of_physical_cores_needed: int = calculate_total_needed_physical_cores(
            collectives_ranks=collective_ranks, lnc_config=lnc_config
        )

        deadline = time.time() + deadline_seconds
        while not success and time.time() < deadline:
            if lease_backoff is not None:
                withdrawn_id, retry_not_before = lease_backoff
                lease_backoff = None
                _back_off_before_claiming_again(collector, withdrawn_id, retry_not_before, deadline)
                continue
            execution_host = None
            claimed_unit: HostUnit | None = None

            try:
                if missing_store:
                    # Once every unit left to try lacks the store, the call fails with the store's error. A deployment
                    # this request rejected is not one to try, so it is not waited for either. With no unit to try at
                    # all (e.g. the platform is under capacity), the claim below reports why. In a fixed pool, the
                    # units to try are those eligible now. A recoverable pool makes an unavailable host claimable again
                    # once it is re-resolved, and such a host may hold the store, so there they are every unit that may
                    # serve the request whatever its availability; while one is left, the claim waits for it.
                    if self.hosts_recoverable:
                        left_to_try = self.state_store.host_aliases_that_may_serve(
                            platform_target,
                            num_of_physical_cores_needed,
                            lnc_config=lnc_config,
                            rejected_deployments=rejected_deployments,
                        )
                    else:
                        left_to_try = self._eligible_host_aliases(
                            platform_target,
                            num_of_physical_cores_needed,
                            lnc_config=lnc_config,
                            rejected_deployments=rejected_deployments,
                        )
                    if left_to_try and left_to_try.issubset(missing_store):
                        raise FetchedWeightUnavailableError(_missing_store_message(missing_store, host_errors))
                with collector.timer(MetricName.HOST_LOCK_TIME):
                    claimed_unit = self._claim_unit(
                        platform_target,
                        num_of_physical_cores_needed=num_of_physical_cores_needed,
                        collector=collector,
                        exclude=busy_hosts,
                        lnc_config=lnc_config,
                        rejected_deployments=rejected_deployments,
                        never_claim=set(missing_store),
                    )
                    rotate_on_patience = True
                    if isinstance(claimed_unit, HostGroup):
                        # A group rotates on patience only while another eligible unit is untried in this pass, or
                        # once the claimed unit is no longer eligible; the last untried unit joins instead of
                        # re-cycling until the deadline.
                        eligible = self._eligible_host_aliases(
                            platform_target,
                            num_of_physical_cores_needed,
                            lnc_config=lnc_config,
                            rejected_deployments=rejected_deployments,
                        )
                        # A unit lacking the weight store is never tried again, so it is not an alternative.
                        eligible = eligible.difference(missing_store)
                        rotate_on_patience = _another_eligible_unit_untried(eligible, busy_hosts, claimed_unit.host_id)
                    execution_host = self._get_target(claimed_unit, rotate_on_patience=rotate_on_patience)

                host_id = execution_host.get_host_id()
                attempted_hosts.append(host_id)

                yield context_manager_wrapper(succeeded, execution_host)

            except FleetEmptyError as e:
                reraise_with_history(e)
            except InferenceException:
                raise
            except Exception as e:
                reraise_with_history(e)
            finally:
                # Dequeue any entry the attempt left behind (e.g. soft-joined before a failed
                # upload or an unsupported execute); a no-op after the cores were released.
                if execution_host is not None:
                    try:
                        execution_host.abandon_queue()
                    except Exception as abandon_error:  # noqa: BLE001
                        logging.warning(f"Abandoning core queue entries failed: {abandon_error}")
                # Release by the claimed unit, not the host connection: building the
                # connection can fail after the claim succeeded.
                if claimed_unit is not None:
                    self.state_store.release(
                        claimed_unit.host_id,
                        num_of_physical_cores_needed,
                        member_ids=claimed_unit.member_ids,
                    )

        if not success:
            # Distinct from "No available hosts" and "Connection error after N attempts":
            # the fleet was reachable but every matching host stayed busy past the deadline, or
            # held its cores for an attempt that launched no capture.
            outcome = (
                "every attempt found its hosts busy or launched no capture"
                if pre_launch_rotations
                else "all matching hosts remained busy"
            )
            message = (
                f"Core allocation deadline ({deadline_seconds}s) exceeded after rotating across hosts; {outcome}. "
                f"Patience rotations: {rotation_count}. Hosts attempted: {', '.join(attempted_hosts)}"
            )
            if pre_launch_rotations:
                kinds = "; ".join(
                    f"{kind.label}: {count} attempt{'' if count == 1 else 's'}, the last because {cause}"
                    for kind, (count, cause) in pre_launch_rotations.items()
                )
                message += f"\nAttempts that held their cores and launched no capture: {kinds}"
            if missing_store:
                # The hosts given up for lacking the store were not busy, so they are named apart.
                message += "\n" + _ruled_out_for_store_text(missing_store)
            raise InferenceException(message)
