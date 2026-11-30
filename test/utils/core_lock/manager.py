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
Core lock manager for neuron core allocation.

Provides orchestration of core locking operations for parallel test execution
on shared Neuron hardware, with metrics collection, version checking, and
contention tracking. Delegates low-level SSH lock operations to core_lock.client.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

from typing_extensions import override

from ..metrics_collector import IMetricsCollector, MetricName
from ..remote_executor import RemoteSourceUnavailableError
from ..scripts.remote_lock_scripts import LockResult, LockStatus
from . import client as lock_client
from .backend import LockBackend
from .daemon import LockDaemonRejectedError
from .legacy import LegacyLockBackend

if TYPE_CHECKING:
    from ..remote_executor import RemoteExecutor

logger = logging.getLogger(__name__)


class AllocationStatus(Enum):
    """Manager-level outcome of an allocation attempt.

    Deliberately distinct from the wire ``remote_lock_scripts.LockStatus`` so the
    low-level protocol types do not leak above the manager boundary; callers
    branch only on this manager-level status.
    """

    ALLOCATED = "ALLOCATED"
    QUEUED = "QUEUED"
    DRAINING = "DRAINING"


# The lock helper stamps a lock's expiry from whole seconds, so a lock can end up to this
# much before its commit time plus the hold window.
LOCK_EXPIRY_RESOLUTION_SECONDS = 1


@dataclass(frozen=True)
class LeaseBudget:
    """The committed hold window of one core allocation.

    Attributes:
        hold_seconds: Hold window the cores were locked for.
        remote_expiry_epoch: Host-clock epoch second at which the lock expires, or None
            when the lock has no expiry of its own.
        local_deadline_monotonic: ``time.monotonic()`` value by which the lock must be
            treated as expired. When the lock expires on its own, this never falls after
            that expiry, so the controller needs no clock synchronized with the host.
    """

    hold_seconds: int
    remote_expiry_epoch: int | None
    local_deadline_monotonic: float

    def remaining_seconds(self, now_monotonic: float) -> float:
        """Seconds left before ``local_deadline_monotonic``; never negative."""
        return max(0.0, self.local_deadline_monotonic - now_monotonic)


class ReleaseDisposition(Enum):
    """How an allocation's cores are handed back when the caller's block exits."""

    # Release the cores immediately.
    RELEASE_NOW = "release_now"
    # Keep the cores locked until the lease expires, because work that may still be
    # running on them could not be confirmed stopped.
    LET_LEASE_EXPIRE = "let_lease_expire"


@dataclass
class AllocationOutcome:
    """Manager-level result of ``CoreLockManager.acquire``.

    Mapped from the wire ``LockResult`` at the client boundary so callers branch
    on ``status`` without importing the remote protocol types.

    Attributes:
        status: Manager-level allocation status.
        logical_cores: Logical core IDs (set only when ALLOCATED).
        physical_cores: Physical core IDs locked (set only when ALLOCATED).
        position: 0-based FIFO queue position (set only when QUEUED/DRAINING).
        worst_case_eta: Worst-case wait estimate in relative seconds from now
            (QUEUED/DRAINING).
        should_reset_cores: Whether the cores need a reset before they are used,
            as when any of them last ran at another LNC configuration (set only
            when ALLOCATED).
        assembled: The entry holds a region with no locked core, so a
            ``ready=True`` poll would commit it (QUEUED/DRAINING).
        lease: The committed hold window (set only when ALLOCATED).
        bumped: The lock helper moved this attempt's entry to the tail of the
            queue while answering this poll, as when a hold cap or readiness
            grace lapsed (QUEUED/DRAINING).
        re_enqueued: The lock helper dropped this attempt's entry as stale
            while answering this poll and appended it anew at the tail of the
            queue (QUEUED/DRAINING). Not set when another caller's poll or
            dequeue dropped the entry first: the answer to the poll that
            appends it anew then reads as a first enqueue's.
    """

    status: AllocationStatus
    logical_cores: list[int] | None = None
    physical_cores: list[int] | None = None
    position: int | None = None
    worst_case_eta: int | None = None
    should_reset_cores: bool | None = None
    assembled: bool = False
    lease: LeaseBudget | None = None
    bumped: bool = False
    re_enqueued: bool = False


@dataclass
class CoreAllocation:
    """Represents an allocation of logical cores on a host.

    Logical cores are what the runtime sees via NEURON_RT_VISIBLE_CORES.
    The underlying locking mechanism uses physical cores to prevent conflicts
    between LNC1 and LNC2 tests running in parallel.

    Attributes:
        host_id: Identifier for the host where cores are allocated
        logical_core_ids: List of logical core IDs for NEURON_RT_VISIBLE_CORES
        lnc_config: LNC configuration (1 or 2) - physical cores per logical core
        lease: Committed hold window, or None when the allocator does not report one
        release_disposition: How the cores are handed back when the allocation ends
    """

    host_id: str
    logical_core_ids: list[int]
    lnc_config: int
    should_reset_cores: bool = True
    # Cleared by the holder when its run on the cores fails; reported on release.
    clean_exit: bool = True
    lease: LeaseBudget | None = None
    release_disposition: ReleaseDisposition = ReleaseDisposition.RELEASE_NOW

    def get_core_list_str(self) -> str:
        """Get comma-separated logical core IDs for NEURON_RT_VISIBLE_CORES."""
        return ",".join(str(core_id) for core_id in self.logical_core_ids)

    def withhold_release(self) -> None:
        """Leave the cores locked until the lease expires instead of releasing them when the allocation ends."""
        self.release_disposition = ReleaseDisposition.LET_LEASE_EXPIRE


@dataclass
class GroupCoreAllocation(CoreAllocation):
    """Allocation across a host group.

    The inherited host and core fields describe the primary member;
    ``should_reset_cores`` is True when any member needs a reset and ``lease`` is
    the member lease that ends first. Per-member cores, leases and release
    dispositions are in ``member_allocations``, in rank order.
    """

    member_allocations: tuple[CoreAllocation, ...] = ()

    def earliest_remaining_seconds(self, now_monotonic: float) -> float:
        """Seconds left on the member lease that ends first; 0 when any member has no lease."""
        lease = earliest_lease(self.member_allocations)
        return lease.remaining_seconds(now_monotonic) if lease is not None else 0.0

    @override
    def withhold_release(self) -> None:
        """Withhold every member's release; withhold a single member's through ``member_allocations``."""
        super().withhold_release()
        for member in self.member_allocations:
            member.withhold_release()


def earliest_lease(allocations: Iterable[CoreAllocation]) -> LeaseBudget | None:
    """The lease that ends first, or None when there are no allocations or any has no lease."""
    leases = [allocation.lease for allocation in allocations]
    known = [lease for lease in leases if lease is not None]
    if not known or len(known) != len(leases):
        return None
    return min(known, key=lambda lease: lease.local_deadline_monotonic)


class LockVersionError(Exception):
    """
    Raised when the host requires a newer locking protocol version than the client supports.

    This is a retryable error - the caller can try a different host.
    """

    def __init__(self, required_version: int, current_version: int):
        self.required_version = required_version
        self.current_version = current_version
        self.retryable = True  # Can retry on a different host
        super().__init__(
            f"Host requires locking protocol v{required_version}, "
            f"but client only supports up to v{current_version}. "
            "Please update your client."
        )


class LockAcquisitionError(Exception):
    """
    Raised when lock acquisition fails unexpectedly.

    This is a retryable error - the caller can try again or try a different host.
    """

    def __init__(self, message: str):
        self.retryable = True  # Can retry on a different host
        super().__init__(message)


class InsufficientCoreCountError(LockAcquisitionError):
    """
    Raised when a host does not have enough physical cores to satisfy the request.

    This is a non-retryable error on the same host - the core count is a fixed property.
    """

    def __init__(self, message: str):
        super().__init__(message)
        self.retryable = False


class LockProtocolError(LockAcquisitionError):
    """
    Raised when the host's lock helper answers as no helper this client deploys does, as with a commit that reports no
    lock expiry.

    This is a non-retryable error on the same host - polling its helper again would only lock more cores the same way.
    ``cores_left_locked`` are the cores such a commit locked that the release sent for them may have left locked until
    their lock expires; the manager records nothing for them, and its caller counts them as a failed release.
    """

    def __init__(self, message: str, *, cores_left_locked: Sequence[int] = ()):
        super().__init__(message)
        self.retryable = False
        self.cores_left_locked = tuple(cores_left_locked)


class LockRequestRejectedError(LockAcquisitionError):
    """
    Raised when the host's trn-lockd refuses a lock request (``bad_request`` or ``denied``).

    This is a non-retryable error - the same request would be refused again.
    """

    def __init__(self, message: str):
        super().__init__(message)
        self.retryable = False


def check_lock_version(host_locking_version: int) -> None:
    """
    Check if the host's locking protocol version is compatible with this client.

    Args:
        host_locking_version: The host's required minimum client locking version

    Raises:
        LockVersionError: If the host requires a newer locking protocol than this client supports
    """
    if host_locking_version > lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION:
        raise LockVersionError(
            required_version=host_locking_version,
            current_version=lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION,
        )


def calculate_total_needed_physical_cores(collectives_ranks: int, lnc_config: int) -> int:
    return collectives_ranks * lnc_config


@dataclass(frozen=True)
class _PollRequest:
    """What one queue poll asks of the lock helper, apart from whether the caller is ready to commit."""

    num_logical_cores: int
    lnc_config: int
    timeout_seconds: int
    hold: bool
    hold_cap_seconds: int | None


class CoreLockManager:
    """
    Manages neuron core allocation on one host through its lock backend: the client-deployed lock helper, which keeps
    the lock state in a flock-guarded JSON file, or the host's trn-lockd.

    Orchestrates core locking operations for parallel test execution on shared
    Neuron hardware. Adds metrics collection, version checking, and contention
    tracking on top of the low-level lock client.
    """

    def __init__(
        self,
        host: str,
        total_physical_cores: int,
        collector: IMetricsCollector,
        executor=None,
        host_locking_version: int | None = None,
        backend: LockBackend | None = None,
    ):
        """
        Initialize the core lock manager.

        Args:
            host: Remote host identifier (for logging)
            total_physical_cores: Total number of physical neuron cores on the host
            collector: Metrics collector for the current test
            executor: Optional RemoteExecutor for low-latency remote calls
            host_locking_version: Pre-resolved locking version (skips remote query)
            backend: The lock backend serving this host, such as its trn-lockd; by default the client-deployed lock
                helper, through ``executor``
        """
        self.total_physical_cores = total_physical_cores
        self.host = host
        self._collector = collector
        self._executor = executor
        self._lock_backend = backend
        self._entry_id = uuid.uuid4().hex
        self._caller_id = f"{self._entry_id}:{getattr(collector, 'test_name', None) or 'unknown'}"
        self._host_locking_version = host_locking_version
        self._no_cores_count = 0
        # Wall-clock span accounting: stamp the first observation of each waiting
        # state and compute the span (terminal - first) at metric-emit time so the
        # inter-poll sleeps between acquire() calls are included, not just each
        # poll's RPC duration.
        self._first_contention_ts: float | None = None
        self._current_expiry: int | None = None
        # time.monotonic() value by which the lease of the commit _current_expiry belongs to has ended (see LeaseBudget).
        self._current_lease_deadline: float | None = None
        # Queue-fairness observability state. Tracked manager-locally and emitted
        # at the point of measurement (the commit / contention-metrics call),
        # never propagated up the stack. The queue wait starts at the
        # acquisition's first queued poll, whose position and ETA are the ones
        # reported at enqueue; the first poll of either kind that found the entry
        # queued marks it as enqueued.
        self._enqueue_ts: float | None = None
        self._first_queued_ts: float | None = None
        self._first_queue_position: int | None = None
        self._first_queue_eta: int | None = None
        self._last_position: int | None = None
        self._bump_count = 0
        self._bump_warned = False
        self._reenqueue_count = 0
        self._first_drain_ts: float | None = None
        # The soft-join request refresh_slot repeats, recorded once a soft-join
        # found the entry queued, and when that first happened; when the lock
        # helper first answered a held refresh of it, and how long the slot had
        # been held once it was reported; how many refreshes the helper answered,
        # and how often the soft-join and its refreshes found the slot bumped;
        # whether the slot has been reported; and whether the acquisition, whose
        # own polls keep the entry from then on, has started.
        self._soft_join_request: _PollRequest | None = None
        self._soft_join_ts: float | None = None
        self._slot_held_ts: float | None = None
        self._slot_held_seconds: float | None = None
        self._slot_refresh_count = 0
        self._soft_join_bump_count = 0
        self._soft_join_reported = False
        self._acquisition_started = False
        # Guards the queue-fairness commit metrics so they are emitted exactly
        # once per attempt regardless of whether the attempt ends in an
        # ALLOCATED commit or an abandon flush.
        self._commit_metrics_recorded = False

    @property
    def entry_id(self) -> str:
        """Get the stable per-allocation-attempt UUID for this manager."""
        return self._entry_id

    @property
    def has_enqueued(self) -> bool:
        """Whether any poll of this attempt observed its entry in the queue."""
        return self._first_queued_ts is not None

    @property
    def has_refreshable_slot(self) -> bool:
        """Whether ``refresh_slot`` has a soft-joined slot to refresh, rather than returning None."""
        return self._soft_join_request is not None and not self._acquisition_started

    @property
    def slot_held(self) -> bool:
        """Whether the lock helper has answered a held refresh of the soft-joined slot (see ``hold_slot``). A held entry
        has cores set aside for it only once the helper has placed it, which an answer's ``assembled`` shows."""
        return self._slot_held_ts is not None

    @property
    def soft_join_held_seconds(self) -> float | None:
        """Seconds the soft-joined slot was held, as reported when its soft-join ended (see ``_report_soft_join``); None
        until then, and for a slot none of whose held refreshes the lock helper answered."""
        return self._slot_held_seconds

    @property
    def executor(self) -> RemoteExecutor | None:
        """The executor this manager's lock helper calls go through."""
        return self._executor

    @property
    def bump_count(self) -> int:
        """Times the acquisition's polls found this attempt's entry bumped to the tail of the queue."""
        return self._bump_count

    @property
    def reenqueue_count(self) -> int:
        """Times this attempt's entry was pruned and re-appended at the tail."""
        return self._reenqueue_count

    @property
    def collector(self) -> IMetricsCollector:
        """Get the metrics collector that owns this manager's allocation attempt.

        Exposed read-only so the host layer can bind the cached manager's
        validity to its owning collector (the per-test/per-attempt owner)
        without reaching into private state.
        """
        return self._collector

    @property
    def host_locking_version(self) -> int:
        """Get the locking protocol version for this host."""
        if self._host_locking_version is None:
            raise LockAcquisitionError(f"[{self.host}] Lock manager not initialized — host_locking_version not set")
        return self._host_locking_version

    @property
    def _backend(self) -> LockBackend:
        """Lock operations for this host: through the backend the manager was given, or else through the client-deployed
        lock helper."""
        if self._lock_backend is not None:
            return self._lock_backend
        return LegacyLockBackend(self._executor, self.host_locking_version)

    @property
    def uses_lock_helper(self) -> bool:
        """Whether this host's locks are served by the client-deployed lock helper, which alone serves a release by
        expiry alone and can be redeployed; False on a host locked through its trn-lockd."""
        return isinstance(self._backend, LegacyLockBackend)

    @staticmethod
    def _physical_to_logical_cores(physical_core_ids: list[int], lnc_config: int) -> list[int]:
        """
        Convert physical core IDs to logical core IDs based on LNC configuration.

        Physical cores are grouped by lnc_config to form logical cores.
        For LNC1: logical_core = physical_core (1:1 mapping)
        For LNC2: logical_core = physical_core // 2 (pairs of physical cores)

        Args:
            physical_core_ids: List of physical core IDs
            lnc_config: LNC configuration (1 or 2)

        Returns:
            List of unique logical core IDs

        Example:
            LNC2: [0, 1, 2, 3] -> [0, 1] (cores 0,1 map to logical 0; cores 2,3 map to logical 1)
            LNC1: [0, 1, 2, 3] -> [0, 1, 2, 3] (1:1 mapping)
        """
        if not physical_core_ids:
            return []

        first_physical = physical_core_ids[0]
        first_logical = first_physical // lnc_config
        num_logical = len(physical_core_ids) // lnc_config
        # Verify physical cores are contiguous and aligned
        expected = list(range(first_logical * lnc_config, (first_logical + num_logical) * lnc_config))
        assert physical_core_ids == expected, (
            f"Physical cores must be contiguous and aligned (lnc_config={lnc_config}): expected {expected}, got {physical_core_ids}"
        )
        return list(range(first_logical, first_logical + num_logical))

    def acquire(
        self,
        num_logical_cores: int,
        lnc_config: int,
        timeout_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
        ready: bool = True,
        hold: bool = False,
        hold_cap_seconds: int | None = None,
        *,
        soft_join: bool = False,
    ) -> AllocationOutcome:
        """Acquire logical cores via one FIFO-queue ``poll`` call.

        Performs a single ``lock_client.poll`` against the host's FIFO core-
        allocation queue and maps the wire ``LockResult`` to a manager-level
        ``AllocationOutcome`` at this boundary. Physical cores are
        locked to prevent conflicts between LNC1 and LNC2 tests; logical cores
        are for NEURON_RT_VISIBLE_CORES.

        Args:
            num_logical_cores: Number of logical cores to allocate
            lnc_config: LNC configuration (1 or 2) - physical cores per logical core
            timeout_seconds: How long the lock should be held before auto-expiring
            ready: Whether the caller is ready to commit. A ``ready=False`` poll
                enqueues/refreshes a queue slot but never grabs cores.
            hold: Keep a not-ready entry's FIFO position when its readiness
                grace lapses instead of being bumped to the tail.
            hold_cap_seconds: With ``hold``, how long the entry may keep an
                assembled region before it is bumped (helper default when None).
            soft_join: The poll is the attempt's soft-join: a not-ready poll that
                reserves its queue slot before its acquisition starts, and the
                poll ``refresh_slot`` repeats. It counts towards none of the
                acquisition's queue wait, contention and bumps, and the position
                and ETA it is quoted are not those reported at enqueue. Every
                other poll belongs to the acquisition, ready or not. Requires
                ``ready=False``.

        Returns:
            AllocationOutcome with status:
            - ALLOCATED: cores granted (logical_cores + physical_cores + lease set)
            - QUEUED: enqueued/waiting (position + worst_case_eta set)
            - DRAINING: host draining, grants withheld (position + eta set)

        Raises:
            ValueError: If ``soft_join`` is combined with ``ready``
            LockAcquisitionError: If an unexpected error occurs during the poll
            InsufficientCoreCountError: If the host cannot satisfy the request
            LockProtocolError: If the helper commits the cores without reporting the lock's expiry; the cores it locked
                were released by this attempt's entry first, best effort, and those that may still be locked are named
                on the error (see ``_release_commit_without_expiry``)
        """
        if soft_join and ready:
            raise ValueError("a soft-join poll reserves a queue slot and is never ready to commit")
        num_physical_cores = calculate_total_needed_physical_cores(num_logical_cores, lnc_config)
        assert num_physical_cores % lnc_config == 0, (
            f"num_physical_cores ({num_physical_cores}) must be a multiple of lnc_config ({lnc_config})"
        )

        if num_physical_cores > self.total_physical_cores:
            raise InsufficientCoreCountError(
                f"[{self.host}] Requested {num_logical_cores} logical cores (lnc{lnc_config} = "
                f"{num_physical_cores} physical) but host only has {self.total_physical_cores} physical cores"
            )

        attempt_start = time.time()
        # A commit made by this poll happens after this instant, so a deadline counted from
        # here never falls after the lock's real expiry, whatever the host's clock reads.
        poll_start_monotonic = time.monotonic()
        request = _PollRequest(num_logical_cores, lnc_config, timeout_seconds, hold, hold_cap_seconds)
        if not soft_join:
            self._start_acquisition(attempt_start)

        with self._collector.timer(MetricName.CORE_LOCK_ACQUIRE_TIME):
            lock_result = self._send_poll(request, ready)

        if lock_result.status == LockStatus.ALLOCATED:
            if lock_result.cores is None:
                raise LockAcquisitionError(f"[{self.host}] ALLOCATED status but no cores returned")
            # A capture on these cores fixes its duration on its host from this expiry, which is all that keeps it
            # inside the lock.
            if lock_result.expiry is None:
                left = self._release_commit_without_expiry(lock_result.cores)
                raise LockProtocolError(
                    f"[{self.host}] ALLOCATED status but no lock expiry returned", cores_left_locked=left
                )
            allocated_physical_cores = lock_result.cores
            self._current_expiry = lock_result.expiry
            local_deadline = poll_start_monotonic + timeout_seconds - LOCK_EXPIRY_RESOLUTION_SECONDS
            self._current_lease_deadline = local_deadline
            logical_cores = self._physical_to_logical_cores(allocated_physical_cores, lnc_config)
            self._record_commit_metrics()
            logging.info(
                f"[{self.host}] Acquired logical cores {logical_cores} "
                f"(physical: {allocated_physical_cores}, expires in {timeout_seconds}s)"
            )
            return AllocationOutcome(
                status=AllocationStatus.ALLOCATED,
                logical_cores=logical_cores,
                physical_cores=allocated_physical_cores,
                should_reset_cores=lock_result.should_reset_cores,
                lease=LeaseBudget(
                    hold_seconds=timeout_seconds,
                    remote_expiry_epoch=lock_result.expiry,
                    local_deadline_monotonic=local_deadline,
                ),
            )

        if lock_result.status in (LockStatus.DRAINING, LockStatus.IN_QUEUE):
            draining = lock_result.status == LockStatus.DRAINING
            if draining:
                logging.info(f"[{self.host}] System is draining, staying in queue")
            if soft_join:
                self._soft_join_request = request
                if self._soft_join_ts is None:
                    self._soft_join_ts = attempt_start
            else:
                self._no_cores_count += 1
                if self._first_contention_ts is None:
                    self._first_contention_ts = attempt_start
                if draining and self._first_drain_ts is None:
                    self._first_drain_ts = attempt_start
            self._note_enqueued(
                attempt_start,
                lock_result.position,
                lock_result.worst_case_eta,
                lock_result.bumped,
                lock_result.re_enqueued,
                soft_join=soft_join,
            )
            return self._queued_outcome(lock_result)

        if lock_result.status == LockStatus.ERROR:
            raise LockAcquisitionError(f"[{self.host}] Lock helper error: {lock_result.message}")

        # Unknown status - treat as error
        raise LockAcquisitionError(f"[{self.host}] Unexpected lock status: {lock_result.status}")

    def _release_commit_without_expiry(self, core_ids: list[int]) -> list[int]:
        """Release ``core_ids``, which a commit locked without reporting the lock's expiry, by this attempt's entry alone,
        so that they are not left locked until a lease the client never saw ends; return those it may have left locked.

        A helper that records each lock's entry, as every one this client deploys does, unlocks only the cores still
        locked under this attempt's entry, whatever their expiry. Best effort: a release that fails, answers an error or
        leaves some of the cores locked is warned about, never raised, and leaves those cores to their lock's expiry.
        Nothing is recorded for them here, since this manager's collector may discard what it records, as a multi-node
        group member's does (see ``LockProtocolError``).
        """
        logging.warning(
            f"[{self.host}] The lock helper committed cores {core_ids} without reporting their lock expiry; releasing "
            "them by this attempt's entry before the commit is refused"
        )
        try:
            lock_result = self._backend.release(
                core_ids,
                caller_id=self._caller_id,
                expected_expiry=None,
                entry_id=self._entry_id,
            )
        except Exception as e:  # noqa: BLE001
            return self._warn_left_locked(core_ids, f"releasing them failed: {e}")
        if lock_result.status != LockStatus.RELEASED:
            return self._warn_left_locked(
                core_ids, f"releasing them may have failed: {lock_result.status}, {lock_result.message}"
            )
        left = sorted(set(core_ids) - set(lock_result.cores or ()))
        if left:
            return self._warn_left_locked(left, "the release did not unlock them")
        logging.info(f"[{self.host}] Released cores {lock_result.cores} of the commit without a lock expiry")
        return []

    def _warn_left_locked(self, core_ids: list[int], why: str) -> list[int]:
        """Warn that ``core_ids``, of a commit refused for reporting no lock expiry, stay locked until their lock expires,
        because of ``why``; return them."""
        logging.warning(f"[{self.host}] Cores {core_ids} stay locked until their lock expires: {why}")
        return list(core_ids)

    def refresh_slot(self) -> AllocationOutcome | None:
        """Send the soft-join poll again so that the lock helper keeps this attempt's queue slot.

        The helper drops an entry it has not heard from for ``STALE_THRESHOLD`` seconds, and the next poll appends it
        again at the tail of the queue. A refresh repeats the soft-join's request, readiness, hold, hold cap and hold
        window, except that once ``hold_slot`` was called it is a held poll with the hold cap given there. Its result
        updates the queue position, the soft-join's bump count and the re-enqueue count, as the soft-join's did.

        A refresh records no metric, so it may run on another thread than the one using this manager's collector,
        though never alongside another poll of this manager.

        Returns:
            The refresh's QUEUED or DRAINING outcome. None, without calling the helper, while no soft-join has found
            the entry queued, once the acquisition has started, whose own polls keep the entry from then on, and once
            the entry was dequeued.

        Raises:
            LockAcquisitionError: If the poll fails or the helper reports an error
        """
        request = self._soft_join_request
        if request is None or self._acquisition_started:
            return None
        polled_at = time.time()
        lock_result = self._send_poll(request, ready=False)
        if lock_result.status not in (LockStatus.DRAINING, LockStatus.IN_QUEUE):
            if lock_result.status == LockStatus.ERROR:
                raise LockAcquisitionError(f"[{self.host}] Lock helper error: {lock_result.message}")
            # A not-ready poll never commits, so no other status is expected.
            raise LockAcquisitionError(f"[{self.host}] Unexpected lock status: {lock_result.status}")
        if request.hold and self._slot_held_ts is None:
            # The lock helper holds the entry once it has answered a held refresh of it.
            self._slot_held_ts = time.time()
        self._slot_refresh_count += 1
        self._note_enqueued(
            polled_at,
            lock_result.position,
            lock_result.worst_case_eta,
            lock_result.bumped,
            lock_result.re_enqueued,
            soft_join=True,
        )
        return self._queued_outcome(lock_result)

    def hold_slot(self, hold_cap_seconds: int) -> bool:
        """Make the soft-joined slot's refreshes held polls from the next one on, with ``hold_cap_seconds`` as the cap.

        A held, not-ready entry is placed like a ready one, a region of cores set aside for it without locking them
        once the lock helper can place it, and keeps its FIFO position when its readiness grace lapses; once the region
        is assembled, the lock helper keeps it for the hold cap. This is for a slot soft-joined without a hold whose
        attempt has finished uploading, as a multi-node group member's has (see ``SshHost._upload_heartbeat``). Sends
        nothing, so it may be called while a refresh is under way; that refresh is sent as it was read. The slot counts
        as held only from the first held refresh the lock helper answers (see ``slot_held``), since until then the
        helper holds nothing for it.

        Returns:
            Whether there was a slot to hold: False while no soft-join has found the entry queued, once the
            acquisition has started and once the entry was dequeued.
        """
        request = self._soft_join_request
        if request is None or self._acquisition_started:
            return False
        self._soft_join_request = replace(request, hold=True, hold_cap_seconds=hold_cap_seconds)
        return True

    def _send_poll(self, request: _PollRequest, ready: bool) -> LockResult:
        """Send one ``poll`` for ``request`` and return the lock helper's result.

        Raises:
            LockAcquisitionError: If the call fails
            RemoteSourceUnavailableError: If the lock helper call's source can't be loaded; a local fault, not wrapped
        """
        try:
            return self._backend.poll(
                self.total_physical_cores,
                calculate_total_needed_physical_cores(request.num_logical_cores, request.lnc_config),
                request.timeout_seconds,
                self._entry_id,
                ready,
                request.lnc_config,
                caller_id=self._caller_id,
                hold=request.hold,
                hold_cap_seconds=request.hold_cap_seconds,
            )
        except RemoteSourceUnavailableError:
            raise  # a local fault: retrying it as a lock error would mark the host unavailable
        except LockDaemonRejectedError as e:
            raise LockRequestRejectedError(str(e)) from e
        except Exception as e:
            raise LockAcquisitionError(str(e)) from e

    @staticmethod
    def _queued_outcome(lock_result: LockResult) -> AllocationOutcome:
        """The outcome of a poll that found the entry IN_QUEUE or DRAINING."""
        draining = lock_result.status == LockStatus.DRAINING
        return AllocationOutcome(
            status=AllocationStatus.DRAINING if draining else AllocationStatus.QUEUED,
            position=lock_result.position,
            worst_case_eta=lock_result.worst_case_eta,
            assembled=lock_result.assembled,
            bumped=lock_result.bumped,
            re_enqueued=lock_result.re_enqueued,
        )

    def _start_acquisition(self, started_at: float) -> None:
        """Note the acquisition's first poll; for an attempt that soft-joined, report how long its slot was held."""
        if self._acquisition_started:
            return
        self._acquisition_started = True
        self._report_soft_join(started_at, "before its acquisition began")

    def _report_soft_join(self, ended_at: float, ending: str) -> None:
        """Report, once, how long the soft-joined slot was held until ``ended_at`` and what its refreshes saw.

        ``ending`` says what ended the soft-join, for the log line. No-op for an attempt that never soft-joined. For a
        slot one of whose held refreshes the lock helper answered, how long it was refreshed as a held entry, from the
        first such answer, is reported too, and kept as ``soft_join_held_seconds``.
        """
        if self._soft_join_ts is None or self._soft_join_reported:
            return
        self._soft_join_reported = True
        held_seconds = ended_at - self._soft_join_ts
        self._collector.record_timer(MetricName.CORE_LOCK_SOFT_JOIN_HOLD_TIME, held_seconds)
        self._collector.record_metric(MetricName.CORE_LOCK_SOFT_JOIN_HEARTBEAT_COUNT, self._slot_refresh_count, "Count")
        self._collector.record_metric(MetricName.CORE_LOCK_SOFT_JOIN_BUMP_COUNT, self._soft_join_bump_count, "Count")
        slot_held = ""
        if self._slot_held_ts is not None:
            self._slot_held_seconds = ended_at - self._slot_held_ts
            self._collector.record_timer(MetricName.CORE_LOCK_SOFT_JOIN_CORES_HELD_TIME, self._slot_held_seconds)
            slot_held = f" (refreshed as a held entry for the last {self._slot_held_seconds:.1f}s)"
        logging.info(
            f"[{self.host}] held queue position for {held_seconds:.1f}s {ending}{slot_held}, "
            f"{self._slot_refresh_count} beats, {self._soft_join_bump_count} bumps"
        )

    def probe(
        self,
        num_logical_cores: int,
        lnc_config: int,
        timeout_seconds: int = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> AllocationOutcome:
        """Read-only worst-case ETA peek for a not-yet-queued caller.

        Maps the wire ``LockResult`` to an ``AllocationOutcome``. Joins no queue
        and emits no event, so it touches none of the contention/position
        counters ``acquire`` maintains (metric-neutral).

        Args:
            num_logical_cores: Number of logical cores the caller would request
            lnc_config: LNC configuration (1 or 2) - physical cores per logical core
            timeout_seconds: Hold-window passed to the probe so the quoted ETA
                matches what a subsequent ``acquire`` would observe

        Returns:
            AllocationOutcome with status QUEUED (IN_QUEUE) or DRAINING, carrying
            ``worst_case_eta``.

        Raises:
            InsufficientCoreCountError: If the host cannot satisfy the request
            LockAcquisitionError: If an unexpected error occurs during the probe
        """
        num_physical_cores = calculate_total_needed_physical_cores(num_logical_cores, lnc_config)
        if num_physical_cores > self.total_physical_cores:
            raise InsufficientCoreCountError(
                f"[{self.host}] Requested {num_logical_cores} logical cores (lnc{lnc_config} = "
                f"{num_physical_cores} physical) but host only has {self.total_physical_cores} physical cores"
            )

        try:
            lock_result = self._backend.probe(self.total_physical_cores, num_physical_cores, timeout_seconds)
        except RemoteSourceUnavailableError:
            raise  # a local fault: retrying it as a lock error would mark the host unavailable
        except LockDaemonRejectedError as e:
            raise LockRequestRejectedError(str(e)) from e
        except Exception as e:
            raise LockAcquisitionError(str(e)) from e

        if lock_result.status in (LockStatus.DRAINING, LockStatus.IN_QUEUE):
            draining = lock_result.status == LockStatus.DRAINING
            return AllocationOutcome(
                status=AllocationStatus.DRAINING if draining else AllocationStatus.QUEUED,
                worst_case_eta=lock_result.worst_case_eta,
            )

        if lock_result.status == LockStatus.ERROR:
            raise LockAcquisitionError(f"[{self.host}] Lock helper error: {lock_result.message}")

        # Unknown status - treat as error
        raise LockAcquisitionError(f"[{self.host}] Unexpected lock status: {lock_result.status}")

    def dequeue(self) -> None:
        """Gracefully remove this manager's entry from the host FIFO queue.

        Used when abandoning a host (patience rotation or pre-acquire error).
        Removing a non-existent entry is a server-side no-op. The soft-joined
        slot ends with it, so a refresh made afterwards, as by a heartbeat that
        outlived its attempt, sends nothing rather than append the entry again.
        """
        self._soft_join_request = None
        logging.info(f"[{self.host}] Dequeuing entry {self._entry_id}")
        lock_result = self._backend.dequeue(self.total_physical_cores, self._entry_id, caller_id=self._caller_id)
        if lock_result.status != LockStatus.RELEASED:
            logging.warning(f"[{self.host}] Dequeue may have failed: {lock_result.status}, {lock_result.message}")

    def release(self, core_ids: list[int], *, clean_exit: bool = True, name_entry: bool = True) -> list[int]:
        """
        Release previously acquired cores.

        The release names this attempt's queue entry and the expiry its commit returned, and the lock helper unlocks
        only the cores still locked under both. Sending it again, as after a release whose answer was lost, is a no-op
        for the cores it unlocked already and for any core another caller has locked since, even until the same second.
        The expiry is kept until the helper answers, so a repeat carries it too, and also while cores it did not unlock
        may still be locked under it (see Returns), so that a release naming it alone can still unlock them. Without
        ``name_entry`` the release names the expiry alone, for a helper that rejected the entry id before doing
        anything, as one older than this client's does, or for cores locked under a lock that records no owner: until
        that expiry no other caller can lock these cores, and any later lock expires later.

        Args:
            core_ids: List of physical core IDs to release
            clean_exit: False when the run on the cores failed, so the helper drops their staged lnc history
            name_entry: Whether the release names this attempt's queue entry as well as its commit's expiry

        Returns:
            The listed cores the helper did not unlock while this attempt's lease on them was live: they may stay locked
            under a lock the release could not name, as one an older helper wrote without an owner, until it expires,
            unless a release naming the expiry alone unlocks them. Empty when it unlocked every listed core or did not
            say which it unlocked, and when the cores it did not unlock may have been released already or freed since:
            no commit of this attempt was known to hold them, or the lease had ended, so their lock may have expired.
        """
        if not core_ids:
            return []

        expiry = self._current_expiry
        if not name_entry and expiry is None:
            # A release naming neither would unlock whatever lock the listed cores carry now.
            logging.warning(f"[{self.host}] Not releasing cores {core_ids}: no lock expiry of this attempt's is known")
            return []
        lease_live = (
            expiry is not None
            and self._current_lease_deadline is not None
            and time.monotonic() < self._current_lease_deadline
        )
        logging.info(f"[{self.host}] Releasing cores {core_ids}")

        if name_entry:
            lock_result = self._backend.release(
                core_ids,
                caller_id=self._caller_id,
                expected_expiry=expiry,
                clean_exit=clean_exit,
                entry_id=self._entry_id,
            )
        else:
            assert expiry is not None, "a release by expiry alone is only sent with one, as checked above"
            # Only the client-deployed helper serves it: trn-lockd requires the entry.
            backend = self._backend
            assert isinstance(backend, LegacyLockBackend), "a release by expiry alone needs the lock helper"
            lock_result = backend.release_by_expiry(core_ids, expiry, caller_id=self._caller_id, clean_exit=clean_exit)

        if lock_result.status != LockStatus.RELEASED:
            logging.warning(f"[{self.host}] Release may have failed: {lock_result.status}, {lock_result.message}")
            return list(core_ids) if lease_live else []
        left = [] if lock_result.cores is None else sorted(set(core_ids) - set(lock_result.cores))
        if left and lease_live:
            named, why = (
                ("entry and expiry", "released already, or locked by an older helper that recorded no owner")
                if name_entry
                else ("lock expiry", "released already")
            )
            logging.info(
                f"[{self.host}] Released cores {lock_result.cores}; cores {left} are not locked under this attempt's "
                f"{named}, although their lease has not ended ({why})"
            )
            return left
        self._current_expiry = None
        self._current_lease_deadline = None
        if not left:
            logging.info(f"[{self.host}] Released cores {core_ids}")
            return []
        logging.info(
            f"[{self.host}] Released cores {lock_result.cores}; cores {left} are not locked under this attempt's entry "
            "and expiry (released already, or their lock expired and was freed or taken by another caller since) and "
            "are left as they are"
        )
        return []

    def drain(self, timeout_seconds: int) -> int:
        """
        Enable drain mode to block new acquisitions.

        Used for graceful shutdown - blocks new test acquisitions while
        allowing existing tests to complete.

        Args:
            timeout_seconds: How long drain should last before auto-expiring

        Returns:
            Max lock expiry epoch seconds (0 if no active locks)
        """
        logging.info(f"[{self.host}] Enabling drain mode for {timeout_seconds}s")

        lock_result = self._backend.drain(timeout_seconds)

        if lock_result.status == LockStatus.DRAINED:
            max_lock_expiry = lock_result.max_lock_expiry or 0
            logging.info(f"[{self.host}] Drain mode enabled, max_lock_expiry={max_lock_expiry}")
            return max_lock_expiry
        else:
            logging.warning(f"[{self.host}] Drain may have failed: {lock_result.status}, {lock_result.message}")
            return 0

    def disable_drain(self) -> None:
        """Disable drain mode to allow new test acquisitions."""
        logging.info(f"[{self.host}] Disabling drain mode")

        lock_result = self._backend.undrain()

        if lock_result.status == LockStatus.UNDRAINED:
            logging.info(f"[{self.host}] Drain disabled")
        else:
            logging.warning(f"[{self.host}] Undrain may have failed: {lock_result.status}, {lock_result.message}")

    def _note_enqueued(
        self,
        polled_at: float,
        position: int | None,
        worst_case_eta: int | None,
        bumped: bool,
        re_enqueued: bool = False,
        *,
        soft_join: bool = False,
    ) -> None:
        """Record queue-fairness state for one IN_QUEUE/DRAINING poll; ``soft_join`` marks the soft-join or a refresh.

        The first poll of either kind that found the entry queued marks it as
        enqueued. The acquisition's first queued poll starts its queue wait, and
        the position and ETA that poll was quoted are the ones reported at
        enqueue and the ETA overrun is measured against, so all three describe
        the same wait.

        Bump detection is driven by the explicit ``bumped`` signal the server
        sets when reconcile moves THIS entry to the tail. This catches a
        sole-entry bump (the head bumps to an empty tail and stays at position 0,
        a 0->0 move a position delta cannot see) and avoids miscounting a
        prune->re-enqueue position jump as a bump. A bump the soft-join or a
        refresh finds is counted apart: the helper bumps a slot that is not
        ready once its readiness grace lapses, which on a host with free cores
        happens between refreshes and says nothing about the acquisition. Three
        bumps found by the acquisition's polls signal a possible sole-entry bump
        livelock, so warn once at >=3.

        ``re_enqueued`` is a distinct, mutually-exclusive signal: the server sets
        it (and never ``bumped``) when THIS entry was pruned this cycle then
        re-appended at the tail -- a FIFO position loss, counted and logged as a
        warning whichever poll finds it.
        """
        if self._first_queued_ts is None:
            self._first_queued_ts = polled_at
        if not soft_join and self._enqueue_ts is None:
            self._enqueue_ts = polled_at
            self._first_queue_position = position
            self._first_queue_eta = worst_case_eta
        if bumped and soft_join:
            self._soft_join_bump_count += 1
        elif bumped:
            self._bump_count += 1
            if self._bump_count >= 3 and not self._bump_warned:
                self._bump_warned = True
                logging.warning(
                    f"[{self.host}] entry {self._entry_id} bumped {self._bump_count} times; "
                    f"possible sole-entry bump livelock"
                )
        if re_enqueued:
            self._reenqueue_count += 1
            logging.warning(
                f"[{self.host}] Queue entry {self._entry_id} was pruned as stale and re-appended at the tail of the "
                f"queue (position {position})"
            )
        if position is not None:
            self._last_position = position

    def _record_commit_metrics(self) -> None:
        """Emit queue-fairness metrics once per attempt.

        Called both at the ALLOCATED commit and on the abandon flush; the
        ``_commit_metrics_recorded`` guard makes it idempotent so the two paths
        (which are mutually exclusive within an attempt) never double-emit.

        QueueDepthAtEnqueue is intentionally omitted: the wire ``LockResult``
        carries only ``position``, not absolute queue depth, so
        ``QueuePositionAtEnqueue`` is recorded instead as a truthful lower bound
        on depth.

        ``QueueWaitTime``, ``EtaOverrunTime``, ``QueuePositionAtEnqueue`` and
        ``EtaAtEnqueue`` all come from the acquisition's first queued poll, so
        the time a soft-joined slot was held before the acquisition started is
        part of none of them, and none is recorded when the acquisition never
        queued.
        """
        if self._commit_metrics_recorded:
            return
        self._commit_metrics_recorded = True
        now = time.time()
        if self._enqueue_ts is not None:
            self._collector.record_timer(MetricName.CORE_LOCK_QUEUE_WAIT_TIME, now - self._enqueue_ts)
            if self._first_queue_eta is not None:
                # How much longer the acquisition waited than the worst-case ETA
                # its first queued poll was quoted, clamped to zero so it is never
                # negative: a positive value means the quote under-estimated the
                # wait.
                overrun = max(0.0, now - self._enqueue_ts - self._first_queue_eta)
                self._collector.record_timer(MetricName.CORE_LOCK_ETA_OVERRUN_TIME, overrun)
        if self._first_queue_position is not None:
            self._collector.record_metric(
                MetricName.CORE_LOCK_QUEUE_POSITION_AT_ENQUEUE, self._first_queue_position, "Count"
            )
        if self._first_queue_eta is not None:
            self._collector.record_metric(MetricName.CORE_LOCK_ETA_AT_ENQUEUE, self._first_queue_eta, "Seconds")
        self._collector.record_metric(MetricName.CORE_LOCK_BUMP_COUNT, self._bump_count, "Count")
        self._collector.record_metric(MetricName.CORE_LOCK_REENQUEUE_COUNT, self._reenqueue_count, "Count")

    def record_contention_metrics(self) -> None:
        """Flush this attempt's queue-fairness and contention metrics.

        Safe to call on either terminal path: the ALLOCATED success path and
        every abandon path (patience rotation, retryable give-up, wall-clock
        timeout). It first flushes the queue-fairness commit metrics (idempotent
        via ``_record_commit_metrics``, so the success path's earlier commit-time
        emission is not double-counted), then emits the per-attempt NO_CORES count
        and the contention / drain-wait spans measured as wall-clock from the
        acquisition's first contended / draining poll to this terminal moment
        (inter-poll sleeps included). Soft-join polls and their refreshes count
        towards none of these. An attempt that soft-joined and is flushed before
        its acquisition started, so abandoned, reports its soft-joined slot here,
        held until this moment; one whose acquisition started reported it then.
        """
        self._record_commit_metrics()
        # Compute the wait spans as wall-clock from first observation to this
        # terminal moment, so the inter-poll sleeps that elapse between acquire()
        # calls in the host loop are included (not just each poll's RPC duration).
        terminal = time.time()
        if not self._acquisition_started:
            self._report_soft_join(terminal, "before the attempt was abandoned")
        contention_wait = terminal - self._first_contention_ts if self._first_contention_ts is not None else 0.0
        drain_wait = terminal - self._first_drain_ts if self._first_drain_ts is not None else 0.0
        self._collector.record_metric(MetricName.CORE_LOCK_NO_CORES_COUNT, self._no_cores_count, "Count")
        self._collector.record_timer(MetricName.CORE_LOCK_CONTENTION_WAIT_TIME, contention_wait)
        self._collector.record_timer(MetricName.CORE_LOCK_DRAIN_WAIT_TIME, drain_wait)
        if self._no_cores_count > 0:
            logging.info(f"[{self.host}] Contention: {self._no_cores_count} rejections, {contention_wait:.2f}s wait")
