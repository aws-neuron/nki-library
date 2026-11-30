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
"""Unit tests for the core_lock.manager module."""

import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from test.utils.core_lock import DaemonLockBackend, LockDaemonRejectedError
from test.utils.core_lock import manager as core_lock_manager
from test.utils.core_lock.client import (
    DEFAULT_LOCK_TIMEOUT_SECONDS,
    DEFAULT_LOCKING_PROTOCOL_VERSION,
)
from test.utils.core_lock.manager import (
    AllocationStatus,
    CoreAllocation,
    CoreLockManager,
    GroupCoreAllocation,
    InsufficientCoreCountError,
    LeaseBudget,
    LockAcquisitionError,
    LockProtocolError,
    LockRequestRejectedError,
    LockVersionError,
    ReleaseDisposition,
    calculate_total_needed_physical_cores,
    check_lock_version,
)
from test.utils.metrics_collector import MetricName, NoopMetricsCollector
from test.utils.remote_executor import RemoteExecutorError
from test.utils.scripts import remote_lock_scripts
from test.utils.scripts.remote_lock_scripts import LockResult, LockStatus
from test.utils.scripts.trn_lockd import ErrorCode

# How often a host refreshes a soft-joined slot while the attempt's artifacts upload: three times in STALE_THRESHOLD.
_HEARTBEAT_PERIOD = remote_lock_scripts.STALE_THRESHOLD // 3


class TestLockVersionError:
    """Tests for LockVersionError exception."""

    def test_error_message(self):
        """Test that error message contains version information."""
        error = LockVersionError(required_version=99, current_version=2)
        assert "99" in str(error)
        assert "2" in str(error)
        assert error.required_version == 99
        assert error.current_version == 2
        assert error.retryable is True


class TestCheckLockVersion:
    """Tests for the check_lock_version guard (pure version comparison)."""

    def test_passes_when_equal(self):
        """Returns None (does not raise) when host version == client's supported version."""
        assert check_lock_version(DEFAULT_LOCKING_PROTOCOL_VERSION) is None

    def test_passes_when_host_requires_lower(self):
        """Returns None (does not raise) when the host requires an older version."""
        assert check_lock_version(DEFAULT_LOCKING_PROTOCOL_VERSION - 1) is None

    def test_fails_when_client_too_old(self):
        """Raise LockVersionError when the host requires a newer version than the client."""
        with pytest.raises(LockVersionError) as exc_info:
            check_lock_version(99)

        assert exc_info.value.required_version == 99
        assert exc_info.value.current_version == DEFAULT_LOCKING_PROTOCOL_VERSION


class TestManagerOverALockBackend:
    """A manager given a lock backend, as for a host locked through its trn-lockd, locks through that backend."""

    @staticmethod
    def _manager(backend) -> CoreLockManager:
        return CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=MagicMock(),
            host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
            backend=backend,
        )

    def test_polls_and_releases_through_the_backend(self) -> None:
        backend = MagicMock(spec=DaemonLockBackend)
        backend.poll.return_value = LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=int(time.time()) + 60)
        backend.release.return_value = LockResult(status=LockStatus.RELEASED, cores=[0, 1])
        mgr = self._manager(backend)

        outcome = mgr.acquire(1, lnc_config=2)

        assert outcome.status == AllocationStatus.ALLOCATED
        assert outcome.physical_cores == [0, 1]
        assert backend.poll.call_args.args[3] == mgr.entry_id
        assert mgr.release([0, 1]) == []
        assert backend.release.call_args.kwargs["entry_id"] == mgr.entry_id

    def test_only_the_lock_helper_serves_a_release_by_expiry_alone(self) -> None:
        helper = CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=MagicMock(),
            host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
        )

        assert helper.uses_lock_helper
        assert not self._manager(MagicMock(spec=DaemonLockBackend)).uses_lock_helper

    @pytest.mark.parametrize("code", [ErrorCode.BAD_REQUEST, ErrorCode.DENIED])
    def test_a_request_trn_lockd_refuses_is_not_retried(self, code) -> None:
        backend = MagicMock(spec=DaemonLockBackend)
        backend.poll.side_effect = LockDaemonRejectedError(code, "refused")
        backend.probe.side_effect = LockDaemonRejectedError(code, "refused")
        mgr = self._manager(backend)

        with pytest.raises(LockRequestRejectedError) as polled:
            mgr.acquire(1, lnc_config=2)
        with pytest.raises(LockRequestRejectedError) as probed:
            mgr.probe(1, lnc_config=2)

        assert polled.value.retryable is False
        assert probed.value.retryable is False


class TestCalculateTotalNeededPhysicalCores:
    """Tests for calculate_total_needed_physical_cores (collectives_ranks * lnc_config)."""

    def test_lnc2_multiplies_ranks_by_two(self):
        assert calculate_total_needed_physical_cores(collectives_ranks=4, lnc_config=2) == 8

    def test_lnc1_equals_ranks(self):
        assert calculate_total_needed_physical_cores(collectives_ranks=4, lnc_config=1) == 4

    def test_single_rank(self):
        assert calculate_total_needed_physical_cores(collectives_ranks=1, lnc_config=2) == 2

    def test_zero_ranks(self):
        assert calculate_total_needed_physical_cores(collectives_ranks=0, lnc_config=2) == 0


class TestPhysicalToLogicalCores:
    """Tests for CoreLockManager._physical_to_logical_cores."""

    def test_lnc2_conversion(self):
        """Test LNC2: 2 physical cores = 1 logical core."""
        result = CoreLockManager._physical_to_logical_cores([0, 1, 2, 3], lnc_config=2)
        assert result == [0, 1]

    def test_lnc2_offset(self):
        """Test LNC2 with offset physical cores."""
        result = CoreLockManager._physical_to_logical_cores([4, 5, 6, 7], lnc_config=2)
        assert result == [2, 3]

    def test_lnc1_conversion(self):
        """Test LNC1: 1 physical core = 1 logical core."""
        result = CoreLockManager._physical_to_logical_cores([0, 1, 2], lnc_config=1)
        assert result == [0, 1, 2]

    def test_lnc1_offset(self):
        """Test LNC1 with offset physical cores."""
        result = CoreLockManager._physical_to_logical_cores([4, 5, 6, 7], lnc_config=1)
        assert result == [4, 5, 6, 7]

    def test_misaligned_raises(self):
        """Test that misaligned physical cores raise assertion."""
        with pytest.raises(AssertionError) as exc_info:
            CoreLockManager._physical_to_logical_cores([1, 2, 3, 4], lnc_config=2)
        assert "contiguous and aligned" in str(exc_info.value)


class TestDrain:
    """Tests for CoreLockManager.drain method."""

    def _make_manager(self) -> CoreLockManager:
        mock_executor = MagicMock()
        mgr = CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=mock_executor,
            host_locking_version=2,
        )
        return mgr

    @patch("test.utils.core_lock.client.drain")
    def test_drain_returns_max_lock_expiry(self, mock_drain):
        """drain() returns max_lock_expiry from result file."""
        mock_drain.return_value = LockResult(status=LockStatus.DRAINED, max_lock_expiry=1234567890)
        mgr = self._make_manager()
        assert mgr.drain(timeout_seconds=1800) == 1234567890

    @patch("test.utils.core_lock.client.drain")
    def test_drain_returns_zero_when_no_active_locks(self, mock_drain):
        """drain() returns 0 when no active locks."""
        mock_drain.return_value = LockResult(status=LockStatus.DRAINED, max_lock_expiry=0)
        mgr = self._make_manager()
        assert mgr.drain(timeout_seconds=1800) == 0

    @patch("test.utils.core_lock.client.drain")
    def test_drain_returns_zero_on_failure(self, mock_drain):
        """drain() returns 0 when helper reports error."""
        mock_drain.return_value = LockResult(status=LockStatus.ERROR, message="test error")
        mgr = self._make_manager()
        assert mgr.drain(timeout_seconds=1800) == 0


class TestDisableDrain:
    """Tests for CoreLockManager.disable_drain method."""

    def _make_manager(self) -> CoreLockManager:
        mock_executor = MagicMock()
        mgr = CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=mock_executor,
            host_locking_version=2,
        )
        return mgr

    @patch("test.utils.core_lock.client.undrain")
    def test_disable_drain_succeeds(self, mock_undrain):
        """disable_drain() calls undrain helper."""
        mock_undrain.return_value = LockResult(status=LockStatus.UNDRAINED)
        mgr = self._make_manager()
        mgr.disable_drain()  # Should not raise

    @patch("test.utils.core_lock.client.undrain")
    def test_disable_drain_warns_on_failure(self, mock_undrain):
        """disable_drain() logs warning on failure."""
        mock_undrain.return_value = LockResult(status=LockStatus.ERROR, message="test error")
        mgr = self._make_manager()
        mgr.disable_drain()  # Should not raise, just warn


class TestEntryId:
    """Tests for CoreLockManager entry_id / caller_id minting."""

    def _make_manager(self, collector) -> CoreLockManager:
        return CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=collector,
            executor=MagicMock(),
            host_locking_version=2,
        )

    def test_distinct_entry_ids(self):
        """Two managers get distinct entry_id values."""
        mgr1 = self._make_manager(NoopMetricsCollector())
        mgr2 = self._make_manager(NoopMetricsCollector())
        assert mgr1.entry_id != mgr2.entry_id

    def test_caller_id_unknown_when_test_name_none(self):
        """caller_id ends in ':unknown' when collector.test_name is None."""
        collector = MagicMock()
        collector.test_name = None
        mgr = self._make_manager(collector)
        assert mgr._caller_id == f"{mgr.entry_id}:unknown"

    def test_caller_id_unknown_when_test_name_absent(self):
        """caller_id ends in ':unknown' when collector lacks test_name."""
        mgr = self._make_manager(NoopMetricsCollector())
        assert mgr._caller_id.endswith(":unknown")

    def test_caller_id_uses_test_name_when_present(self):
        """caller_id is f'{entry_id}:{test_name}' when test_name is present."""
        collector = MagicMock()
        collector.test_name = "my_test"
        mgr = self._make_manager(collector)
        assert mgr._caller_id == f"{mgr.entry_id}:my_test"

    def test_entry_id_stable_across_reads(self):
        """entry_id property returns the same value across repeated reads."""
        mgr = self._make_manager(NoopMetricsCollector())
        assert mgr.entry_id == mgr.entry_id == mgr._entry_id

    def test_bump_and_reenqueue_counts_reflect_enqueue_signals(self):
        mgr = self._make_manager(NoopMetricsCollector())
        assert (mgr.bump_count, mgr.reenqueue_count) == (0, 0)
        mgr._note_enqueued(1.0, 0, 10, bumped=True)
        mgr._note_enqueued(2.0, 1, 10, bumped=True)
        mgr._note_enqueued(3.0, 1, 10, bumped=False, re_enqueued=True)
        assert (mgr.bump_count, mgr.reenqueue_count) == (2, 1)

    def test_has_enqueued_turns_true_on_the_first_enqueue(self):
        mgr = self._make_manager(NoopMetricsCollector())
        assert mgr.has_enqueued is False
        mgr._note_enqueued(1.0, 0, 10, bumped=False)
        assert mgr.has_enqueued is True


class TestAcquireOutcome:
    """Tests for queue-aware CoreLockManager.acquire -> AllocationOutcome mapping."""

    def _make_manager(self) -> CoreLockManager:
        return CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=MagicMock(),
            host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
        )

    @patch("test.utils.core_lock.client.poll")
    def test_allocated_maps_to_logical_and_physical(self, mock_poll):
        """ALLOCATED wire result maps to AllocationOutcome with logical+physical cores."""
        mock_poll.return_value = LockResult(status=LockStatus.ALLOCATED, cores=[0, 1, 2, 3], expiry=123)
        mgr = self._make_manager()
        outcome = mgr.acquire(num_logical_cores=2, lnc_config=2)
        assert outcome.status == AllocationStatus.ALLOCATED
        assert outcome.physical_cores == [0, 1, 2, 3]
        assert outcome.logical_cores == [0, 1]
        assert mgr._current_expiry == 123
        # poll is called once with this manager's entry_id and ready=True default.
        _, kwargs = mock_poll.call_args
        args = mock_poll.call_args[0]
        assert mgr.entry_id in args
        assert kwargs.get("caller_id") == mgr._caller_id

    @patch("test.utils.core_lock.client.poll")
    def test_in_queue_maps_to_queued(self, mock_poll):
        """IN_QUEUE wire result maps to QUEUED with position + worst_case_eta."""
        mock_poll.return_value = LockResult(status=LockStatus.IN_QUEUE, position=2, worst_case_eta=42)
        mgr = self._make_manager()
        outcome = mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert outcome.status == AllocationStatus.QUEUED
        assert outcome.position == 2
        assert outcome.worst_case_eta == 42
        assert outcome.logical_cores is None

    @patch("test.utils.core_lock.client.poll")
    def test_draining_distinct_from_queued(self, mock_poll):
        """DRAINING wire result maps to a DRAINING outcome (NOT collapsed to QUEUED/None)."""
        mock_poll.return_value = LockResult(status=LockStatus.DRAINING, position=0, worst_case_eta=7)
        mgr = self._make_manager()
        outcome = mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert outcome.status == AllocationStatus.DRAINING
        assert outcome.status != AllocationStatus.QUEUED
        assert outcome.position == 0
        assert outcome.worst_case_eta == 7

    @patch("test.utils.core_lock.client.poll")
    def test_ready_flag_forwarded(self, mock_poll):
        """acquire(ready=False) forwards ready=False to the poll wire call."""
        mock_poll.return_value = LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1)
        mgr = self._make_manager()
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False)
        assert False in mock_poll.call_args[0]

    @patch("test.utils.core_lock.client.poll")
    def test_hold_cap_forwarded(self, mock_poll):
        """acquire forwards hold_cap_seconds to the poll wire call; default is None."""
        mock_poll.return_value = LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1)
        mgr = self._make_manager()
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, hold=True, hold_cap_seconds=120)
        assert mock_poll.call_args.kwargs["hold_cap_seconds"] == 120
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False)
        assert mock_poll.call_args.kwargs["hold_cap_seconds"] is None

    @patch("test.utils.core_lock.client.poll")
    def test_assembled_surfaced_on_queued(self, mock_poll):
        mock_poll.return_value = LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=0, assembled=True)
        outcome = self._make_manager().acquire(num_logical_cores=1, lnc_config=2, ready=False, hold=True)
        assert outcome.status == AllocationStatus.QUEUED
        assert outcome.assembled is True

    @patch("test.utils.core_lock.client.poll")
    def test_assembled_defaults_false(self, mock_poll):
        mock_poll.return_value = LockResult(status=LockStatus.DRAINING, position=0, worst_case_eta=1)
        outcome = self._make_manager().acquire(num_logical_cores=1, lnc_config=2, ready=False)
        assert outcome.assembled is False

    def test_allocated_lease_is_measured_from_before_the_commit_poll(self):
        """The lease carries the requested hold and the helper's expiry; its local deadline
        starts before the commit poll (the poll's own duration never extends it) and ends a
        second early, because the helper stamps the expiry from whole seconds."""
        clock = SimpleNamespace(now=1000.25)

        def commit_after_four_seconds(*args, **kwargs):  # noqa: ARG001
            clock.now += 4.0
            return LockResult(status=LockStatus.ALLOCATED, cores=[0, 1, 2, 3], expiry=1_700_000_120)

        fake_time = SimpleNamespace(time=time.time, monotonic=lambda: clock.now)
        with (
            patch("test.utils.core_lock.client.poll", side_effect=commit_after_four_seconds),
            patch.object(core_lock_manager, "time", fake_time),
        ):
            outcome = self._make_manager().acquire(num_logical_cores=2, lnc_config=2, timeout_seconds=120)

        lease = outcome.lease
        assert lease == LeaseBudget(
            hold_seconds=120,
            remote_expiry_epoch=1_700_000_120,
            local_deadline_monotonic=1000.25 + 120 - 1,
        )
        assert lease is not None and lease.local_deadline_monotonic <= 1000.25 + 120

    @patch("test.utils.core_lock.client.poll")
    def test_queued_outcome_carries_no_lease(self, mock_poll):
        mock_poll.return_value = LockResult(status=LockStatus.IN_QUEUE, position=1, worst_case_eta=30)
        assert self._make_manager().acquire(num_logical_cores=1, lnc_config=2).lease is None


class TestLeaseBudget:
    """LeaseBudget remaining time and the release disposition of core allocations."""

    def test_remaining_seconds_counts_down_to_zero_and_never_below(self):
        lease = LeaseBudget(hold_seconds=60, remote_expiry_epoch=None, local_deadline_monotonic=100.0)
        assert lease.remaining_seconds(40.0) == 60.0
        assert lease.remaining_seconds(99.5) == 0.5
        assert lease.remaining_seconds(100.0) == 0.0
        assert lease.remaining_seconds(130.0) == 0.0

    def test_allocation_releases_now_until_its_release_is_withheld(self):
        allocation = CoreAllocation(host_id="a", logical_core_ids=[0], lnc_config=2)
        assert allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        allocation.withhold_release()
        assert allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE

    def test_withholding_a_group_release_withholds_every_member(self):
        members = tuple(CoreAllocation(host_id=host, logical_core_ids=[0], lnc_config=2) for host in ("a", "b"))
        group = GroupCoreAllocation(host_id="a", logical_core_ids=[0], lnc_config=2, member_allocations=members)
        group.withhold_release()
        assert [member.release_disposition for member in members] == [ReleaseDisposition.LET_LEASE_EXPIRE] * 2

    def test_group_remaining_seconds_follow_the_member_lease_that_ends_first(self):
        members = (
            CoreAllocation("a", [0], 2, lease=LeaseBudget(60, 1_700_000_060, local_deadline_monotonic=160.0)),
            CoreAllocation("b", [0], 2, lease=LeaseBudget(60, 1_700_000_061, local_deadline_monotonic=158.5)),
        )
        group = GroupCoreAllocation("a", [0], 2, member_allocations=members)
        assert group.earliest_remaining_seconds(150.0) == 8.5
        assert group.earliest_remaining_seconds(170.0) == 0.0

    def test_group_has_no_time_left_when_any_member_lacks_a_lease(self):
        members = (CoreAllocation("a", [0], 2, lease=LeaseBudget(60, None, 160.0)), CoreAllocation("b", [0], 2))
        assert GroupCoreAllocation("a", [0], 2, member_allocations=members).earliest_remaining_seconds(100.0) == 0.0
        assert GroupCoreAllocation("a", [0], 2).earliest_remaining_seconds(100.0) == 0.0


class TestDequeueProbe:
    """Tests for CoreLockManager.dequeue / probe delegation."""

    def _make_manager(self) -> CoreLockManager:
        return CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=MagicMock(),
            host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
        )

    @patch("test.utils.core_lock.client.dequeue")
    def test_dequeue_delegates_with_entry_id(self, mock_dequeue):
        """dequeue() calls the client with this manager's entry_id and caller_id."""
        mock_dequeue.return_value = LockResult(status=LockStatus.RELEASED)
        mgr = self._make_manager()
        mgr.dequeue()
        args = mock_dequeue.call_args[0]
        kwargs = mock_dequeue.call_args[1]
        assert mgr.entry_id in args
        assert kwargs.get("caller_id") == mgr._caller_id


class TestProbe:
    """Tests for CoreLockManager.probe -> AllocationOutcome mapping (metric-neutral)."""

    def _make_manager(self, collector=None) -> CoreLockManager:
        return CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=collector or NoopMetricsCollector(),
            executor=MagicMock(),
            host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
        )

    @patch("test.utils.core_lock.client.probe")
    def test_in_queue_maps_to_queued_with_eta(self, mock_probe):
        """IN_QUEUE probe result maps to a QUEUED outcome carrying worst_case_eta."""
        mock_probe.return_value = LockResult(status=LockStatus.IN_QUEUE, worst_case_eta=42)
        mgr = self._make_manager()
        outcome = mgr.probe(num_logical_cores=1, lnc_config=2)
        assert outcome.status == AllocationStatus.QUEUED
        assert outcome.worst_case_eta == 42

    @patch("test.utils.core_lock.client.probe")
    def test_draining_maps_to_draining_with_eta(self, mock_probe):
        """DRAINING probe result maps to a DRAINING outcome carrying worst_case_eta."""
        mock_probe.return_value = LockResult(status=LockStatus.DRAINING, worst_case_eta=7)
        mgr = self._make_manager()
        outcome = mgr.probe(num_logical_cores=1, lnc_config=2)
        assert outcome.status == AllocationStatus.DRAINING
        assert outcome.worst_case_eta == 7

    @patch("test.utils.core_lock.client.probe")
    def test_probe_is_metric_neutral(self, mock_probe):
        """probe() touches no contention/position counters, never calls _note_enqueued,
        and records no metric (read-only peek joins no queue)."""
        mock_probe.return_value = LockResult(status=LockStatus.IN_QUEUE, worst_case_eta=99)
        collector = MagicMock()
        collector.test_name = "test_probe"
        mgr = self._make_manager(collector)
        before_no_cores = mgr._no_cores_count
        before_contention_ts = mgr._first_contention_ts
        with patch.object(mgr, "_note_enqueued") as spy_enqueue:
            mgr.probe(num_logical_cores=1, lnc_config=2)
        assert mgr._no_cores_count == before_no_cores
        assert mgr._first_contention_ts == before_contention_ts
        spy_enqueue.assert_not_called()
        # No metric of any kind recorded by the probe path.
        collector.record_metric.assert_not_called()
        collector.record_timer.assert_not_called()
        collector.timer.assert_not_called()

    @patch("test.utils.core_lock.client.probe")
    def test_over_capacity_raises_without_client_call(self, mock_probe):
        """A request exceeding host capacity raises InsufficientCoreCountError and never
        reaches the client probe wrapper."""
        mgr = self._make_manager()
        with pytest.raises(InsufficientCoreCountError):
            mgr.probe(num_logical_cores=5, lnc_config=2)  # 10 physical > 8
        mock_probe.assert_not_called()

    @patch("test.utils.core_lock.client.probe")
    def test_default_timeout_matches_acquire_default(self, mock_probe):
        """probe()'s default timeout_seconds equals acquire's default."""
        mock_probe.return_value = LockResult(status=LockStatus.IN_QUEUE, worst_case_eta=1)
        mgr = self._make_manager()
        mgr.probe(num_logical_cores=1, lnc_config=2)
        assert DEFAULT_LOCK_TIMEOUT_SECONDS in mock_probe.call_args[0]

    @patch("test.utils.core_lock.client.probe")
    def test_rpc_error_wrapped_as_lock_acquisition_error(self, mock_probe):
        """A client probe RPC exception is blanket-wrapped as LockAcquisitionError."""
        mock_probe.side_effect = RuntimeError("ssh boom")
        mgr = self._make_manager()
        with pytest.raises(LockAcquisitionError):
            mgr.probe(num_logical_cores=1, lnc_config=2)

    @patch("test.utils.core_lock.client.probe")
    def test_error_status_raises_retryable_lock_acquisition_error(self, mock_probe):
        """An ERROR LockResult raises a retryable LockAcquisitionError carrying the
        host and the 'Lock helper error' prefix (the helper-error branch)."""
        mock_probe.return_value = LockResult(status=LockStatus.ERROR, message="helper boom")
        mgr = self._make_manager()
        with pytest.raises(LockAcquisitionError) as exc_info:
            mgr.probe(num_logical_cores=1, lnc_config=2)
        assert "test-host" in str(exc_info.value)
        assert "Lock helper error" in str(exc_info.value)
        assert exc_info.value.retryable is True

    @patch("test.utils.core_lock.client.probe")
    def test_unexpected_status_raises_lock_acquisition_error(self, mock_probe):
        """A status the read-only probe should never emit (ALLOCATED) falls through
        to the unknown-status branch and raises LockAcquisitionError. This is the
        contract that lets soft-join treat such a result as a swallowed probe
        failure."""
        mock_probe.return_value = LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=123)
        mgr = self._make_manager()
        with pytest.raises(LockAcquisitionError) as exc_info:
            mgr.probe(num_logical_cores=1, lnc_config=2)
        assert "Unexpected lock status" in str(exc_info.value)


# =============================================================================
# Integration test (no hardware): a fake executor invokes the REAL helper verbs
# against a temp locks.json, driven through CoreLockManager.acquire. Proves the
# manager enqueues then commits (QUEUED -> ... -> ALLOCATED) across successive
# acquire(ready=True) calls without any SSH.
# =============================================================================


class _FakeExecutor:
    """Fake RemoteExecutor that runs the deployed helper locally on a temp file."""

    def __init__(self, helpers_file: str, lock_file: str, locks_json: str) -> None:
        self._helpers_file = helpers_file
        self._lock_file = lock_file
        self._locks_json = locks_json
        # Lock helper calls made, whatever their outcome.
        self.calls = 0

    def call_function(self, func, *, timeout: float | None = None, **kwargs):
        self.calls += 1
        kwargs = dict(kwargs)
        kwargs["helpers_file"] = self._helpers_file
        kwargs["lock_file"] = self._lock_file
        args = list(kwargs["args"])
        args[0] = self._locks_json  # redirect remote locks.json -> temp file
        kwargs["args"] = args
        return func(**kwargs)


def test_manager_acquire_enqueue_then_commit(tmp_path):
    """Manager enqueues on first poll then commits on a later poll (QUEUED -> ALLOCATED)."""
    helpers_file = str(remote_lock_scripts.__file__)
    executor = _FakeExecutor(
        helpers_file,
        str(tmp_path / "atomic_lock"),
        str(tmp_path / "locks.json"),
    )
    mgr = CoreLockManager(
        "test-host",
        total_physical_cores=8,
        collector=NoopMetricsCollector(),
        executor=executor,
        host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
    )

    # Pre-occupy all cores so the contending caller cannot commit -> enqueues.
    blocker = CoreLockManager(
        "test-host",
        total_physical_cores=8,
        collector=NoopMetricsCollector(),
        executor=executor,
        host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
    )
    blocked = None
    for _ in range(5):
        blocked = blocker.acquire(num_logical_cores=4, lnc_config=2)
        if blocked.status == AllocationStatus.ALLOCATED:
            break
    assert blocked is not None and blocked.status == AllocationStatus.ALLOCATED

    # First poll: cores busy -> manager enqueues, reports QUEUED.
    first = mgr.acquire(num_logical_cores=4, lnc_config=2)
    assert first.status == AllocationStatus.QUEUED
    assert first.position == 0

    # Release the blocker's cores; the head's next polls open a window and commit.
    assert blocked.physical_cores is not None, "an ALLOCATED outcome carries its physical cores"
    blocker.release(blocked.physical_cores)

    final = None
    for _ in range(5):
        final = mgr.acquire(num_logical_cores=4, lnc_config=2)
        if final.status == AllocationStatus.ALLOCATED:
            break
    assert final is not None
    assert final.status == AllocationStatus.ALLOCATED
    assert final.physical_cores is not None
    assert len(final.physical_cores) == 8


@pytest.mark.parametrize(
    ("release", "left", "why"),
    [
        pytest.param(
            "",
            (0, 1, 2, 3),
            "releasing them failed: module 'lock_helpers' has no attribute 'release'",
            id="release_raises",
        ),
        pytest.param(
            "def release(*args, **kwargs):\n    return LockResult(status=LockStatus.ERROR, message='corrupt state')\n",
            (0, 1, 2, 3),
            "releasing them may have failed: LockStatus.ERROR, corrupt state",
            id="release_answers_an_error",
        ),
        pytest.param(
            "def release(*args, **kwargs):\n    return LockResult(status=LockStatus.RELEASED, cores=[0, 1])\n",
            (2, 3),
            "the release did not unlock them",
            id="release_unlocks_only_some",
        ),
    ],
)
def test_cores_a_commit_without_a_lock_expiry_locked_that_its_release_leaves_locked_are_warned_about_and_named(
    tmp_path, caplog, release, left, why
):
    """A deployed helper whose commit reports no lock expiry, as none this client deploys does, would leave a capture
    on its cores with nothing on the host to end it before the lock ends: the commit is refused, and not as an error to
    retry, which would only lock more cores the same way. The best-effort release of the cores it committed fails,
    answers an error or unlocks only some of them: the cores it did not unlock stay locked until their lock expires,
    which is warned about, saying why, and the error that refuses the commit names them. The manager records no metric
    for them: its collector may discard what it records, as a multi-node group member's does, so its caller counts them
    (see ``LockProtocolError``)."""
    helpers_file = tmp_path / "lock_helpers.py"
    helpers_file.write_text(
        "from test.utils.scripts.remote_lock_scripts import LockResult, LockStatus\n"
        "def poll(*args, **kwargs):\n"
        "    return LockResult(status=LockStatus.ALLOCATED, cores=[0, 1, 2, 3])\n" + release
    )
    executor = _FakeExecutor(str(helpers_file), str(tmp_path / "atomic_lock"), str(tmp_path / "locks.json"))
    collector = _Recorder()
    manager = _manager(collector, executor)

    with caplog.at_level("WARNING"), pytest.raises(LockProtocolError, match="no lock expiry") as raised:
        manager.acquire(num_logical_cores=2, lnc_config=2)

    assert raised.value.retryable is False
    assert raised.value.cores_left_locked == left
    assert collector.values(MetricName.CORE_LOCK_RELEASE_FAILED_COUNT) == []
    assert [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING" and "stay locked until their lock expires" in record.getMessage()
    ] == [f"[test-host] Cores {list(left)} stay locked until their lock expires: {why}"]


def test_cores_a_commit_locked_without_reporting_their_expiry_are_released_by_the_entry_before_it_is_refused(
    tmp_path, caplog
):
    """A deployed helper that commits the cores, recording the attempt's entry as their owner, but reports no lock
    expiry, as none this client deploys does, still locked them: before the commit is refused they are released by the
    attempt's entry alone, so they are not left to a lease the client never saw, and another caller's lock is left as
    it is."""
    helpers_file = tmp_path / "lock_helpers.py"
    helpers_file.write_text(
        "import dataclasses\n"
        "from test.utils.scripts import remote_lock_scripts as _helper\n"
        "from test.utils.scripts.remote_lock_scripts import *  # noqa: F403\n"
        "def poll(*args, **kwargs):\n"
        "    result = _helper.poll(*args, **kwargs)\n"
        "    if result.status == _helper.LockStatus.ALLOCATED:\n"
        "        return dataclasses.replace(result, expiry=None)\n"
        "    return result\n"
    )
    lock_file, locks_json = str(tmp_path / "atomic_lock"), tmp_path / "locks.json"
    other = _manager(
        NoopMetricsCollector(), _FakeExecutor(str(remote_lock_scripts.__file__), lock_file, str(locks_json))
    )
    locked = None
    for _ in range(5):
        locked = other.acquire(num_logical_cores=2, lnc_config=2, timeout_seconds=100_000)
        if locked.status == AllocationStatus.ALLOCATED:
            break
    assert locked is not None and locked.lease is not None and locked.physical_cores is not None
    manager = _manager(NoopMetricsCollector(), _FakeExecutor(str(helpers_file), lock_file, str(locks_json)))

    with caplog.at_level("INFO"), pytest.raises(LockProtocolError, match="no lock expiry") as raised:
        for _ in range(5):
            manager.acquire(num_logical_cores=2, lnc_config=2)

    state = json.loads(locks_json.read_text())
    assert state["physical_neuron_cores_lock_timeout"] == {
        str(core): locked.lease.remote_expiry_epoch for core in locked.physical_cores
    }
    assert state["physical_neuron_cores_lock_owner"] == {str(core): other.entry_id for core in locked.physical_cores}
    assert raised.value.cores_left_locked == ()
    assert "without reporting their lock expiry" in caplog.text


@pytest.mark.parametrize("lease_ended", [False, True], ids=["lease_live", "lease_ended"])
def test_a_release_reports_the_cores_it_left_locked_only_while_their_lease_is_live(
    tmp_path, monkeypatch, caplog, lease_ended
):
    """The attempt's lock is no longer there, as when another caller's poll has unlocked it once it expired, so the
    release unlocks nothing. Once the lease has ended that is what an expired lock looks like: the release reports none
    of the cores as left locked, and says their lock expired. While the lease is live the release cannot tell this from
    a lock it cannot name, as one an older helper wrote without an owner, and reports the cores."""
    clock = {"t": 1_700_000_000.0}
    monkeypatch.setattr(time, "time", lambda: clock["t"])
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])
    executor = _FakeExecutor(
        str(remote_lock_scripts.__file__), str(tmp_path / "atomic_lock"), str(tmp_path / "locks.json")
    )
    manager = _manager(NoopMetricsCollector(), executor)
    committed = None
    for _ in range(2):
        committed = manager.acquire(num_logical_cores=2, lnc_config=2, timeout_seconds=60)
    assert committed is not None and committed.physical_cores is not None and committed.lease is not None
    if lease_ended:
        clock["t"] = committed.lease.local_deadline_monotonic + 1
    state = json.loads((tmp_path / "locks.json").read_text())
    state["physical_neuron_cores_lock_timeout"], state["physical_neuron_cores_lock_owner"] = {}, {}
    (tmp_path / "locks.json").write_text(json.dumps(state))

    with caplog.at_level("INFO"):
        left = manager.release(committed.physical_cores)

    assert left == ([] if lease_ended else committed.physical_cores)
    assert ("their lock expired" in caplog.text) is lease_ended


def test_manager_sole_entry_bump_surfaces_nonzero_bump_count(tmp_path, monkeypatch):
    """In-process integration: a sole ready=False head with free cores bumps to the
    empty tail each time its commit window lapses. The head never leaves position 0
    (a 0->0 bump invisible to position-delta detection), yet the explicit wire bump
    signal surfaces a non-zero bump count to the manager -- impossible before this fix.
    """
    helpers_file = str(remote_lock_scripts.__file__)
    executor = _FakeExecutor(
        helpers_file,
        str(tmp_path / "atomic_lock"),
        str(tmp_path / "locks.json"),
    )
    mgr = CoreLockManager(
        "test-host",
        total_physical_cores=8,
        collector=NoopMetricsCollector(),
        executor=executor,
        host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
    )

    # Controllable clock shared by the manager and the in-process helper (both call
    # time.time()), so the COMMIT_WINDOW can lapse without real waiting.
    clock = {"t": 1_700_000_000}
    monkeypatch.setattr(time, "time", lambda: clock["t"])

    # ready=False never fast-paths even though cores are free -> enqueue at head.
    first = mgr.acquire(num_logical_cores=4, lnc_config=2, ready=False)
    assert first.status == AllocationStatus.QUEUED
    assert first.position == 0

    # Next poll opens a commit window for the sole head (no bump yet).
    mgr.acquire(num_logical_cores=4, lnc_config=2, ready=False)

    # Each cycle: advance past COMMIT_WINDOW so the open window lapses; reconcile
    # bumps the sole head to the (empty) tail -- it stays at position 0 -- then
    # reopens a fresh window. The wire bump flag fires each time.
    for _ in range(3):
        clock["t"] += remote_lock_scripts.COMMIT_WINDOW + 1
        out = mgr.acquire(num_logical_cores=4, lnc_config=2, ready=False)
        assert out.status == AllocationStatus.QUEUED
        assert out.position == 0  # sole entry never leaves the head

    assert mgr._bump_count >= 3


# =============================================================================
# Queue-fairness observability metrics. A spy collector
# asserts each metric is emitted with the right name/unit at the right transition.
# =============================================================================


class TestQueueFairnessMetrics:
    """Tests for the queue-fairness metrics emitted by CoreLockManager."""

    def _make_manager(self, collector) -> CoreLockManager:
        return CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=collector,
            executor=MagicMock(),
            host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
        )

    def _spy_collector(self) -> MagicMock:
        collector = MagicMock()
        collector.test_name = "test_fairness"
        return collector

    @patch("test.utils.core_lock.client.poll")
    def test_queue_metrics_after_enqueue(self, mock_poll):
        """A queued-then-committed attempt records position/eta-at-enqueue and QueueWaitTime."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=3, worst_case_eta=42),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        first = mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert first.status == AllocationStatus.QUEUED
        second = mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert second.status == AllocationStatus.ALLOCATED

        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_QUEUE_POSITION_AT_ENQUEUE, 3, "Count")
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_ETA_AT_ENQUEUE, 42, "Seconds")
        # QueueWaitTime is a timer recorded once at the commit.
        wait_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_QUEUE_WAIT_TIME
        ]
        assert len(wait_calls) == 1
        assert wait_calls[0].args[1] >= 0.0

    @patch("test.utils.core_lock.client.poll")
    def test_eta_overrun_recorded_when_wait_exceeds_estimate(self, mock_poll, monkeypatch):
        """When the actual queue wait exceeds the first quoted worst-case ETA, the
        EtaOverrunTime metric records the excess (actual wait - first ETA)."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=3, worst_case_eta=10),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.QUEUED
        clock["t"] += 25.0  # simulated inter-poll waits: actual wait 25s vs 10s ETA
        assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.ALLOCATED
        overrun_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_ETA_OVERRUN_TIME
        ]
        assert len(overrun_calls) == 1
        assert overrun_calls[0].args[1] == pytest.approx(15.0)

    @patch("test.utils.core_lock.client.poll")
    def test_eta_overrun_zero_when_within_estimate(self, mock_poll, monkeypatch):
        """When the actual queue wait is shorter than the first quoted ETA, the
        EtaOverrunTime metric is clamped to zero (never negative)."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=3, worst_case_eta=30),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.QUEUED
        clock["t"] += 5.0  # actual wait 5s, well within the 30s ETA
        assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.ALLOCATED
        overrun_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_ETA_OVERRUN_TIME
        ]
        assert len(overrun_calls) == 1
        assert overrun_calls[0].args[1] == 0.0

    @patch("test.utils.core_lock.client.poll")
    def test_bump_count_increments_on_explicit_signal(self, mock_poll):
        """An explicit ``bumped=True`` signal is counted as a bump."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1, bumped=True),  # bump
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        for _ in range(3):
            mgr.acquire(num_logical_cores=1, lnc_config=2)
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_BUMP_COUNT, 1, "Count")

    @patch("test.utils.core_lock.client.poll")
    def test_three_sole_entry_bumps_emit_warning(self, mock_poll, caplog):
        """Three explicit bump signals on a SOLE entry (position stays 0) reach the
        >=3 livelock warning. The 0->0 sole-entry bump was invisible to the old
        position-delta heuristic, so this scenario was impossible to catch before.
        """
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1, bumped=True),  # bump 1
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1, bumped=True),  # bump 2
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1, bumped=True),  # bump 3 -> warn
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        with caplog.at_level("WARNING"):
            for _ in range(4):
                mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert any("bumped 3 times" in r.message for r in caplog.records)
        assert mgr._bump_count == 3

    @patch("test.utils.core_lock.client.poll")
    def test_reenqueue_without_bump_signal_not_counted(self, mock_poll, caplog):
        """A position increase WITHOUT an explicit bump signal (e.g. prune ->
        re-enqueue) must NOT be counted as a bump or warn."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=2, worst_case_eta=1),  # re-enqueued, not bumped
            LockResult(status=LockStatus.IN_QUEUE, position=3, worst_case_eta=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        with caplog.at_level("WARNING"):
            for _ in range(3):
                mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert not any("bump livelock" in r.message for r in caplog.records)
        assert mgr._bump_count == 0

    @patch("test.utils.core_lock.client.poll")
    def test_no_warning_below_three_bumps(self, mock_poll, caplog):
        """Fewer than 3 bumps must NOT emit the livelock warning."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1, bumped=True),  # bump 1
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1, bumped=True),  # bump 2
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        with caplog.at_level("WARNING"):
            for _ in range(3):
                mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert not any("bump livelock" in r.message for r in caplog.records)
        assert mgr._bump_count == 2

    @patch("test.utils.core_lock.client.poll")
    def test_reenqueue_signal_counted_distinctly_from_bump(self, mock_poll):
        """An explicit ``re_enqueued=True`` signal increments the re-enqueue count
        and emits CORE_LOCK_REENQUEUE_COUNT, but NOT the bump count."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=2, worst_case_eta=1, re_enqueued=True),  # re-enqueue
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        for _ in range(3):
            mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert mgr._reenqueue_count == 1
        assert mgr._bump_count == 0
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_REENQUEUE_COUNT, 1, "Count")
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_BUMP_COUNT, 0, "Count")

    @patch("test.utils.core_lock.client.poll")
    def test_bump_signal_does_not_increment_reenqueue(self, mock_poll):
        """An explicit ``bumped=True`` signal increments the bump count but NOT the
        re-enqueue count -- the two signals are mutually distinct."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1, bumped=True),  # bump
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        for _ in range(3):
            mgr.acquire(num_logical_cores=1, lnc_config=2)
        assert mgr._bump_count == 1
        assert mgr._reenqueue_count == 0
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_BUMP_COUNT, 1, "Count")
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_REENQUEUE_COUNT, 0, "Count")

    @patch("test.utils.core_lock.client.poll")
    def test_drain_wait_time_recorded(self, mock_poll):
        """DrainWaitTime is recorded by record_contention_metrics after a DRAINING poll."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.DRAINING, position=0, worst_case_eta=7),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2)
        mgr.acquire(num_logical_cores=1, lnc_config=2)
        mgr.record_contention_metrics()
        drain_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_DRAIN_WAIT_TIME
        ]
        assert len(drain_calls) == 1
        assert drain_calls[0].args[1] >= 0.0

    @patch("test.utils.core_lock.client.poll")
    def test_in_queue_does_not_set_drain_ts(self, mock_poll):
        """An IN_QUEUE poll must NOT arm the drain timer: after an IN_QUEUE poll
        followed by an ALLOCATED commit, DrainWaitTime is recorded as 0.0 while the
        no-cores count and contention wait are still recorded."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=7),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2)
        mgr.acquire(num_logical_cores=1, lnc_config=2)
        mgr.record_contention_metrics()
        drain_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_DRAIN_WAIT_TIME
        ]
        contention_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_CONTENTION_WAIT_TIME
        ]
        # IN_QUEUE never arms the drain timer -> DrainWaitTime is exactly 0.0.
        assert len(drain_calls) == 1
        assert drain_calls[0].args[1] == 0.0
        # The contention path is still recorded for the queued poll.
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_NO_CORES_COUNT, 1, "Count")
        assert len(contention_calls) == 1
        assert contention_calls[0].args[1] >= 0.0

    @patch("test.utils.core_lock.client.poll")
    def test_contention_wait_is_wall_span_including_inter_poll_sleeps(self, mock_poll, monkeypatch):
        """ContentionWaitTime must reflect the full wall span from the first contended
        poll to the terminal (commit), INCLUDING the inter-poll sleeps that elapse
        in the host loop between acquire() calls -- not the summed per-poll RPC
        durations (which are ~0 here since the poll is mocked)."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=2, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=1, worst_case_eta=1),
            LockResult(status=LockStatus.IN_QUEUE, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        period = remote_lock_scripts.POLL_PERIOD
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        # 3 contended polls spaced POLL_PERIOD apart (the mocked RPC takes 0 wall
        # time; the clock only advances during the simulated inter-poll sleep).
        for _ in range(3):
            mgr.acquire(num_logical_cores=1, lnc_config=2)
            clock["t"] += period
        mgr.acquire(num_logical_cores=1, lnc_config=2)  # ALLOCATED commit
        mgr.record_contention_metrics()
        contention_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_CONTENTION_WAIT_TIME
        ]
        assert len(contention_calls) == 1
        # Span = first contended poll -> terminal = 3 * POLL_PERIOD. The summed
        # RPC duration would be ~0, which this assertion explicitly rejects.
        assert contention_calls[0].args[1] == pytest.approx(3 * period)
        assert contention_calls[0].args[1] > period

    @patch("test.utils.core_lock.client.poll")
    def test_drain_wait_is_wall_span_including_inter_poll_sleeps(self, mock_poll, monkeypatch):
        """DrainWaitTime must reflect the full wall span across draining polls,
        including inter-poll sleeps, not the summed per-poll RPC durations."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.DRAINING, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.DRAINING, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.DRAINING, position=0, worst_case_eta=1),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        period = remote_lock_scripts.POLL_PERIOD
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        for _ in range(3):
            mgr.acquire(num_logical_cores=1, lnc_config=2)
            clock["t"] += period
        mgr.acquire(num_logical_cores=1, lnc_config=2)  # ALLOCATED commit
        mgr.record_contention_metrics()
        drain_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_DRAIN_WAIT_TIME
        ]
        assert len(drain_calls) == 1
        assert drain_calls[0].args[1] == pytest.approx(3 * period)
        assert drain_calls[0].args[1] > period

    @patch("test.utils.core_lock.client.poll")
    def test_never_contended_fast_path_records_zero_wait_spans(self, mock_poll, monkeypatch):
        """A first-poll ALLOCATED commit was never contended/draining, so both wait
        spans must be exactly 0 even when wall time elapses afterwards."""
        mock_poll.return_value = LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1)
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.ALLOCATED
        clock["t"] += 123.0  # wall time passes, but never contended
        mgr.record_contention_metrics()
        contention_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_CONTENTION_WAIT_TIME
        ]
        drain_calls = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_DRAIN_WAIT_TIME
        ]
        assert len(contention_calls) == 1
        assert len(drain_calls) == 1
        assert contention_calls[0].args[1] == 0.0
        assert drain_calls[0].args[1] == 0.0

    @patch("test.utils.core_lock.client.poll")
    def test_abandon_flush_records_queue_and_contention_metrics(self, mock_poll):
        """F11: record_contention_metrics on an abandoned (never-ALLOCATED) attempt
        flushes BOTH the queue-fairness commit metrics and the contention
        counters, so a starved attempt is observable."""
        mock_poll.return_value = LockResult(status=LockStatus.IN_QUEUE, position=4, worst_case_eta=99)
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        # Two queued polls (no commit), then abandon -> flush.
        assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.QUEUED
        assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.QUEUED
        mgr.record_contention_metrics()
        # Contention counters.
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_NO_CORES_COUNT, 2, "Count")
        # Queue-fairness commit metrics flushed on the abandon path too.
        collector.record_metric.assert_any_call(MetricName.CORE_LOCK_QUEUE_POSITION_AT_ENQUEUE, 4, "Count")
        queue_wait = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_QUEUE_WAIT_TIME
        ]
        contention_wait = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_CONTENTION_WAIT_TIME
        ]
        assert len(queue_wait) == 1
        assert len(contention_wait) == 1

    @patch("test.utils.core_lock.client.poll")
    def test_commit_metrics_not_double_emitted_when_contention_flush_follows_commit(self, mock_poll):
        """On the success path, the commit-time flush and the host-level
        record_contention_metrics call must not double-emit the queue metrics."""
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=3, worst_case_eta=42),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        collector = self._spy_collector()
        mgr = self._make_manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2)
        mgr.acquire(num_logical_cores=1, lnc_config=2)  # ALLOCATED -> commit flush
        mgr.record_contention_metrics()  # success-path host-level flush
        queue_wait = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_QUEUE_WAIT_TIME
        ]
        bump = [c for c in collector.record_metric.call_args_list if c.args[0] == MetricName.CORE_LOCK_BUMP_COUNT]
        assert len(queue_wait) == 1  # emitted exactly once despite two flush points
        assert len(bump) == 1


# =============================================================================
# Manager owner identity + per-instance counter isolation (F2 support).
#
# The host layer binds its cached manager's validity to the manager's owning
# collector (exposed read-only via the `collector` property) so a fresh manager
# is built whenever the collector changes. These tests pin that property and the
# fact that distinct managers carry independent entry_ids and fairness counters.
# =============================================================================


class TestManagerOwnerIdentity:
    """CoreLockManager.collector property and per-instance counter isolation."""

    def _make_manager(self, collector) -> CoreLockManager:
        return CoreLockManager(
            "test-host",
            total_physical_cores=8,
            collector=collector,
            executor=MagicMock(),
            host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
        )

    def test_collector_property_returns_owning_collector(self):
        """The read-only collector property exposes the manager's owner."""
        collector = NoopMetricsCollector()
        mgr = self._make_manager(collector)
        assert mgr.collector is collector

    def test_distinct_managers_have_distinct_entry_ids(self):
        """Each manager mints its own per-attempt entry_id."""
        mgr1 = self._make_manager(NoopMetricsCollector())
        mgr2 = self._make_manager(NoopMetricsCollector())
        assert mgr1.entry_id != mgr2.entry_id

    @patch("test.utils.core_lock.client.poll")
    def test_fresh_manager_counters_start_at_zero(self, mock_poll):
        """A brand-new manager emits per-attempt (not cumulative) contention counters.

        Simulates a prior attempt accumulating a rejection, then proves a second
        manager bound to its own collector reports a fresh zero count.
        """
        mock_poll.side_effect = [
            LockResult(status=LockStatus.IN_QUEUE, position=1, worst_case_eta=5),
            LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1),
        ]
        col1 = MagicMock()
        col1.test_name = "attempt-1"
        mgr1 = self._make_manager(col1)
        assert mgr1.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.QUEUED
        assert mgr1.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.ALLOCATED
        mgr1.record_contention_metrics()
        col1.record_metric.assert_any_call(MetricName.CORE_LOCK_NO_CORES_COUNT, 1, "Count")

        # A fresh manager (new attempt) starts counters at zero and attributes
        # to its own collector only.
        mock_poll.side_effect = [LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1)]
        col2 = MagicMock()
        col2.test_name = "attempt-2"
        mgr2 = self._make_manager(col2)
        assert mgr2.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.ALLOCATED
        mgr2.record_contention_metrics()
        col2.record_metric.assert_any_call(MetricName.CORE_LOCK_NO_CORES_COUNT, 0, "Count")
        # The first collector never received the second attempt's metrics.
        no_cores_for_col1 = [
            c for c in col1.record_metric.call_args_list if c.args[0] == MetricName.CORE_LOCK_NO_CORES_COUNT
        ]
        assert all(c.args[1] == 1 for c in no_cores_for_col1)


# =============================================================================
# Soft-join polls and their refreshes.
#
# A soft-join is the not-ready poll that reserves an attempt's queue slot before
# its acquisition starts; refresh_slot repeats it so the lock helper keeps the slot
# while the attempt's artifacts upload. Neither counts towards the acquisition's
# queue wait or contention, and how long the slot was held before the acquisition
# started is reported on its own.
# =============================================================================


class _Recorder(NoopMetricsCollector):
    """Records the value of every metric and timer, in order."""

    test_name = "test_soft_join"

    def __init__(self) -> None:
        self.recorded: list[tuple[str, float]] = []

    def record_metric(self, name, value, unit="None") -> None:  # noqa: ARG002
        self.recorded.append((name, value))

    def record_timer(self, name, duration_seconds) -> None:
        self.recorded.append((name, duration_seconds))

    def values(self, name: str) -> list[float]:
        """Every value recorded under ``name``, in order."""
        return [value for recorded, value in self.recorded if recorded == name]


class _UnreachableExecutor:
    """An executor whose every lock helper call fails as on a lost connection."""

    def __init__(self) -> None:
        self.calls = 0

    def call_function(self, func, **kwargs):  # noqa: ARG002
        self.calls += 1
        raise RemoteExecutorError("Channel I/O failed: Socket is closed")


def _queued(position: int, eta: int) -> LockResult:
    return LockResult(status=LockStatus.IN_QUEUE, position=position, worst_case_eta=eta)


def _committed() -> LockResult:
    return LockResult(status=LockStatus.ALLOCATED, cores=[0, 1], expiry=1)


def _manager(collector, executor=None) -> CoreLockManager:
    return CoreLockManager(
        "test-host",
        total_physical_cores=8,
        collector=collector,
        executor=executor if executor is not None else MagicMock(),
        host_locking_version=DEFAULT_LOCKING_PROTOCOL_VERSION,
    )


class TestSoftJoinAccounting:
    """Which polls of an attempt count towards its acquisition's queue wait and contention."""

    @patch("test.utils.core_lock.client.poll")
    def test_soft_join_and_refreshes_are_not_contention(self, mock_poll, caplog):
        """An acquisition that commits on its first poll reports no rejection, no contention or drain wait and no
        contention line, however often its soft-joined slot was found queued or draining before it started. It never
        queued, so it reports no queue wait either, nor a position, ETA or ETA overrun at enqueue: what the soft-join
        and its refreshes were quoted covered the time the attempt was not yet waiting for cores."""
        mock_poll.side_effect = [
            _queued(1, 30),
            LockResult(status=LockStatus.DRAINING, position=1, worst_case_eta=30),
            _queued(0, 5),
            _committed(),
        ]
        collector = _Recorder()
        mgr = _manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, soft_join=True)
        # A soft-joined entry is one the attempt dequeues if it is abandoned.
        assert mgr.has_enqueued
        mgr.refresh_slot()
        mgr.refresh_slot()
        with caplog.at_level("INFO"):
            assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.ALLOCATED
            mgr.record_contention_metrics()

        assert collector.values(MetricName.CORE_LOCK_NO_CORES_COUNT) == [0]
        assert collector.values(MetricName.CORE_LOCK_CONTENTION_WAIT_TIME) == [0.0]
        assert collector.values(MetricName.CORE_LOCK_DRAIN_WAIT_TIME) == [0.0]
        assert "Contention:" not in caplog.text
        assert collector.values(MetricName.CORE_LOCK_QUEUE_WAIT_TIME) == []
        assert collector.values(MetricName.CORE_LOCK_QUEUE_POSITION_AT_ENQUEUE) == []
        assert collector.values(MetricName.CORE_LOCK_ETA_AT_ENQUEUE) == []
        assert collector.values(MetricName.CORE_LOCK_ETA_OVERRUN_TIME) == []

    @patch("test.utils.core_lock.client.poll")
    def test_held_not_ready_polls_of_an_acquisition_are_contention(self, mock_poll, monkeypatch):
        """A multi-host acquisition waits with held not-ready polls before it commits. They are the acquisition's
        own polls, so they count as rejections and start its queue wait."""
        mock_poll.side_effect = [_queued(0, 5), _queued(0, 5), _committed()]
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = _Recorder()
        mgr = _manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, hold=True)
        clock["t"] += 10
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, hold=True)
        clock["t"] += 5
        assert mgr.acquire(num_logical_cores=1, lnc_config=2, hold=True).status == AllocationStatus.ALLOCATED
        mgr.record_contention_metrics()

        assert collector.values(MetricName.CORE_LOCK_NO_CORES_COUNT) == [2]
        assert collector.values(MetricName.CORE_LOCK_QUEUE_WAIT_TIME) == [15.0]
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_HOLD_TIME) == []

    @patch("test.utils.core_lock.client.poll")
    def test_queue_wait_and_contention_count_from_the_first_queued_acquisition_poll(
        self, mock_poll, monkeypatch, caplog
    ):
        """Soft-joined at t0 and refreshed at t0+20, the attempt is first queued by its acquisition at t0+40 and
        commits at t0+55: it waited in the queue for 15 s, not 55 s, and was turned away once."""
        mock_poll.side_effect = [_queued(1, 30), _queued(1, 30), _queued(0, 10), _committed()]
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = _Recorder()
        mgr = _manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, soft_join=True)
        clock["t"] += 20
        mgr.refresh_slot()
        clock["t"] += 20
        with caplog.at_level("INFO"):
            assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.QUEUED
            clock["t"] += 15
            assert mgr.acquire(num_logical_cores=1, lnc_config=2).status == AllocationStatus.ALLOCATED
            mgr.record_contention_metrics()

        assert collector.values(MetricName.CORE_LOCK_QUEUE_WAIT_TIME) == [15.0]
        assert collector.values(MetricName.CORE_LOCK_NO_CORES_COUNT) == [1]
        assert "Contention: 1 rejections" in caplog.text

    @patch("test.utils.core_lock.client.poll")
    def test_eta_overrun_and_the_quote_at_enqueue_come_from_the_first_queued_acquisition_poll(
        self, mock_poll, monkeypatch
    ):
        """Soft-joined at t0 at position 3 with a 10 s quote, the attempt is first queued by its acquisition at t0+30,
        at position 1 with a 4 s quote, and commits at t0+40. It reports that position and quote, and an overrun of
        6 s, its 10 s wait less that quote: the soft-join's quote, outlasted while the attempt was not yet waiting for
        cores, is not the one its wait is measured against."""
        mock_poll.side_effect = [_queued(3, 10), _queued(1, 4), _committed()]
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = _Recorder()
        mgr = _manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, soft_join=True)
        clock["t"] += 30
        mgr.acquire(num_logical_cores=1, lnc_config=2)
        clock["t"] += 10
        mgr.acquire(num_logical_cores=1, lnc_config=2)

        assert collector.values(MetricName.CORE_LOCK_QUEUE_WAIT_TIME) == [10.0]
        assert collector.values(MetricName.CORE_LOCK_QUEUE_POSITION_AT_ENQUEUE) == [1]
        assert collector.values(MetricName.CORE_LOCK_ETA_AT_ENQUEUE) == [4]
        assert collector.values(MetricName.CORE_LOCK_ETA_OVERRUN_TIME) == [6.0]

    def test_a_soft_join_poll_is_never_ready(self):
        with pytest.raises(ValueError, match="soft-join"):
            _manager(NoopMetricsCollector()).acquire(num_logical_cores=1, lnc_config=2, ready=True, soft_join=True)


class TestSoftJoinHoldReport:
    """How long an attempt's soft-joined slot was held, and how often it was refreshed and bumped, before its
    acquisition began or, when it never did, before the attempt was abandoned."""

    @pytest.mark.parametrize(
        ("abandoned_first", "ending"),
        [
            pytest.param(False, "before its acquisition began", id="acquisition_started_first"),
            pytest.param(True, "before the attempt was abandoned", id="abandoned_first"),
        ],
    )
    @patch("test.utils.core_lock.client.poll")
    def test_is_reported_once_when_the_soft_join_ends(self, mock_poll, monkeypatch, caplog, abandoned_first, ending):
        """Soft-joined at t0 and refreshed at t0+20, t0+40 and t0+60, once finding its slot bumped, the attempt ends
        its soft-join at t0+65: by starting its acquisition, or by being abandoned before it. The slot is reported
        then and only then: not by the refreshes, not again by the abandon flush after the acquisition began, and not
        again by an acquisition after the abandon. The bump is the slot's, not the acquisition's."""
        mock_poll.side_effect = [
            _queued(1, 30),
            _queued(1, 30),
            LockResult(status=LockStatus.IN_QUEUE, position=1, worst_case_eta=30, bumped=True),
            _queued(1, 30),
            _queued(0, 5),
            _committed(),
        ]
        clock = {"t": 1_700_000_000.0}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = _Recorder()
        mgr = _manager(collector)
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, soft_join=True)
        recorded_by_the_soft_join = list(collector.recorded)
        for _ in range(3):
            clock["t"] += 20
            mgr.refresh_slot()
        assert collector.recorded == recorded_by_the_soft_join
        clock["t"] += 5
        with caplog.at_level("INFO"):
            if abandoned_first:
                mgr.record_contention_metrics()
            mgr.acquire(num_logical_cores=1, lnc_config=2)
            clock["t"] += 5
            mgr.acquire(num_logical_cores=1, lnc_config=2)
            mgr.record_contention_metrics()

        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_HOLD_TIME) == [65.0]
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_HEARTBEAT_COUNT) == [3]
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_BUMP_COUNT) == [1]
        assert collector.values(MetricName.CORE_LOCK_BUMP_COUNT) == [0]
        held = [record for record in caplog.records if "held queue position" in record.getMessage()]
        assert [(record.levelname, record.getMessage()) for record in held] == [
            ("INFO", f"[test-host] held queue position for 65.0s {ending}, 3 beats, 1 bumps")
        ]

    @patch("test.utils.core_lock.client.poll")
    def test_is_not_reported_for_an_attempt_that_never_soft_joined(self, mock_poll, caplog):
        mock_poll.side_effect = [_queued(0, 5), _committed()]
        collector = _Recorder()
        mgr = _manager(collector)
        with caplog.at_level("INFO"):
            mgr.acquire(num_logical_cores=1, lnc_config=2)
            mgr.acquire(num_logical_cores=1, lnc_config=2)
            mgr.record_contention_metrics()

        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_HOLD_TIME) == []
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_HEARTBEAT_COUNT) == []
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_BUMP_COUNT) == []
        assert "held queue position" not in caplog.text


class TestRefreshSlot:
    """``refresh_slot`` against the real lock helper on a temp locks.json."""

    @staticmethod
    def _executor(tmp_path) -> _FakeExecutor:
        return _FakeExecutor(
            str(remote_lock_scripts.__file__), str(tmp_path / "atomic_lock"), str(tmp_path / "locks.json")
        )

    @staticmethod
    def _queue(tmp_path) -> list[dict]:
        with open(tmp_path / "locks.json") as f:
            return json.load(f).get("queue", [])

    def test_sends_and_holds_nothing_before_a_soft_join_or_once_the_acquisition_started(self, tmp_path):
        executor = self._executor(tmp_path)
        mgr = _manager(NoopMetricsCollector(), executor)
        assert mgr.hold_slot(150) is False
        assert mgr.refresh_slot() is None
        assert executor.calls == 0

        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, soft_join=True)
        mgr.acquire(num_logical_cores=1, lnc_config=2)
        calls_by_the_acquisition = executor.calls
        assert mgr.hold_slot(150) is False
        assert mgr.refresh_slot() is None
        assert executor.calls == calls_by_the_acquisition

    def test_sends_nothing_after_a_soft_join_that_failed(self):
        executor = _UnreachableExecutor()
        mgr = _manager(NoopMetricsCollector(), executor)
        with pytest.raises(LockAcquisitionError, match="Socket is closed"):
            mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, soft_join=True)

        assert mgr.refresh_slot() is None
        assert executor.calls == 1

    def test_repeats_the_soft_join_poll_unchanged(self, tmp_path, monkeypatch):
        """The helper sees the soft-join poll again: same entry, request, readiness, hold, hold cap and hold window.
        Only the time it last heard from the entry moves on."""
        clock = {"t": 1_700_000_000}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        mgr = _manager(NoopMetricsCollector(), self._executor(tmp_path))
        mgr.acquire(
            num_logical_cores=2,
            lnc_config=2,
            timeout_seconds=90,
            ready=False,
            hold=True,
            hold_cap_seconds=120,
            soft_join=True,
        )
        (joined,) = self._queue(tmp_path)
        clock["t"] += 20
        outcome = mgr.refresh_slot()
        (refreshed,) = self._queue(tmp_path)

        assert outcome is not None
        assert (outcome.status, outcome.position) == (AllocationStatus.QUEUED, 0)
        assert refreshed["last_seen_ts"] == joined["last_seen_ts"] + 20
        request = ("entry_id", "request_cores", "enqueued_ts", "ready", "hold", "hold_cap", "hold_window")
        assert {key: refreshed.get(key) for key in request} == {key: joined.get(key) for key in request}
        assert (joined["request_cores"], joined.get("ready", False), joined["hold"]) == (4, False, True)
        assert (joined["hold_cap"], joined["hold_window"]) == (120, 90)

    def test_a_held_slot_is_refreshed_with_its_cores_set_aside(self, tmp_path, monkeypatch, caplog):
        """Soft-joined without a hold, the slot's refreshes set no cores of the host aside. Once ``hold_slot`` was
        called, its next refresh is a held poll with the hold cap given there, otherwise the soft-join's request: the
        lock helper sets a region aside for the entry, and another caller's ready polls are turned away. How long the
        slot was held is reported with the slot."""
        clock = {"t": 1_700_000_000}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = _Recorder()
        executor = self._executor(tmp_path)
        mgr = _manager(collector, executor)
        other = _manager(NoopMetricsCollector(), executor)
        mgr.acquire(num_logical_cores=4, lnc_config=2, timeout_seconds=90, ready=False, soft_join=True)
        mgr.refresh_slot()
        (unheld,) = self._queue(tmp_path)
        clock["t"] += 20
        assert mgr.hold_slot(150) is True
        outcome = mgr.refresh_slot()
        (held,) = self._queue(tmp_path)
        turned_away = [other.acquire(num_logical_cores=1, lnc_config=2).status for _ in range(2)]
        clock["t"] += 30
        with caplog.at_level("INFO"):
            mgr.record_contention_metrics()

        assert (unheld.get("hold", False), unheld.get("reserved_region", [])) == (False, [])
        assert outcome is not None and (outcome.status, outcome.assembled) == (AllocationStatus.QUEUED, True)
        assert (held["hold"], held["hold_cap"], held["reserved_region"]) == (True, 150, list(range(8)))
        request = ("entry_id", "request_cores", "enqueued_ts", "ready", "hold_window")
        assert {key: held.get(key) for key in request} == {key: unheld.get(key) for key in request}
        assert turned_away == [AllocationStatus.QUEUED, AllocationStatus.QUEUED]
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_HOLD_TIME) == [50]
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_CORES_HELD_TIME) == [30]
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_HEARTBEAT_COUNT) == [2]
        assert (
            "[test-host] held queue position for 50.0s before the attempt was abandoned (refreshed as a held entry for "
            "the last 30.0s), 2 beats, 0 bumps"
        ) in caplog.text

    @pytest.mark.parametrize(
        ("answered_after", "cores_held"),
        [pytest.param(5, [25], id="a_later_refresh_answered"), pytest.param(None, [], id="none_answered")],
    )
    def test_a_slot_counts_as_held_only_from_the_first_held_refresh_the_helper_answered(
        self, tmp_path, monkeypatch, caplog, answered_after, cores_held
    ):
        """``hold_slot`` sends nothing, and the held refresh right after it fails, so the lock helper holds nothing yet:
        the time the slot was held counts from the first held refresh the helper answered, 5 s later here, and is not
        reported when none was answered."""
        clock = {"t": 1_700_000_000}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = _Recorder()
        executor = self._executor(tmp_path)
        mgr = _manager(collector, executor)
        mgr.acquire(num_logical_cores=4, lnc_config=2, timeout_seconds=90, ready=False, soft_join=True)
        clock["t"] += 20
        assert mgr.hold_slot(150) is True
        with monkeypatch.context() as lost:
            lost.setattr(executor, "call_function", _UnreachableExecutor().call_function)
            with pytest.raises(LockAcquisitionError, match="Socket is closed"):
                mgr.refresh_slot()
        if answered_after is not None:
            clock["t"] += answered_after
            assert mgr.refresh_slot() is not None
        clock["t"] = 1_700_000_050
        with caplog.at_level("INFO"):
            mgr.record_contention_metrics()

        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_CORES_HELD_TIME) == cores_held
        assert ("refreshed as a held entry" in caplog.text) is bool(cores_held)
        assert mgr.slot_held is bool(cores_held)

    def test_dequeue_ends_the_slot_so_a_later_refresh_sends_nothing(self, tmp_path):
        """A refresh made once the entry was dequeued, as by a heartbeat that outlived its attempt, sends nothing rather
        than append the entry to the queue again, and the slot can no longer be held."""
        mgr = _manager(NoopMetricsCollector(), self._executor(tmp_path))
        mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False, soft_join=True)
        mgr.dequeue()

        assert mgr.refresh_slot() is None
        assert mgr.hold_slot(150) is False
        assert not mgr.has_refreshable_slot
        assert self._queue(tmp_path) == []

    @pytest.mark.parametrize(
        ("refreshed", "position", "reenqueues"),
        [
            pytest.param(True, 0, 0, id="refreshed_keeps_its_place"),
            pytest.param(False, 1, 1, id="unrefreshed_rejoins_behind_a_later_caller"),
        ],
    )
    def test_an_upload_longer_than_the_stale_threshold(self, tmp_path, monkeypatch, refreshed, position, reenqueues):
        """A soft-joins at the head of a queue whose cores are all locked, and B queues behind it and keeps polling
        while A's artifacts upload for 80 s, longer than STALE_THRESHOLD. Refreshed every _HEARTBEAT_PERIOD, A's entry
        is never dropped and its first acquisition poll finds it still at the head. Unrefreshed, that poll finds the
        entry stale, so the lock helper drops it and appends it again, behind B."""
        clock = {"t": 1_700_000_000}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        executor = self._executor(tmp_path)
        blocker, a, b = (_manager(NoopMetricsCollector(), executor) for _ in range(3))
        locked = None
        for _ in range(3):
            locked = blocker.acquire(num_logical_cores=4, lnc_config=2, timeout_seconds=100_000)
            if locked.status == AllocationStatus.ALLOCATED:
                break
        assert locked is not None and locked.status == AllocationStatus.ALLOCATED
        a.acquire(num_logical_cores=2, lnc_config=2, ready=False, soft_join=True)
        for _ in range(4):
            b.acquire(num_logical_cores=2, lnc_config=2)
            clock["t"] += _HEARTBEAT_PERIOD
            if refreshed:
                a.refresh_slot()
        assert 4 * _HEARTBEAT_PERIOD > remote_lock_scripts.STALE_THRESHOLD

        outcome = a.acquire(num_logical_cores=2, lnc_config=2)

        assert (outcome.status, outcome.position) == (AllocationStatus.QUEUED, position)
        assert a.reenqueue_count == reenqueues
        order = [a.entry_id, b.entry_id] if refreshed else [b.entry_id, a.entry_id]
        assert [entry["entry_id"] for entry in self._queue(tmp_path)] == order

    def test_bumps_of_a_slot_refreshed_on_a_free_host_are_not_the_acquisitions(self, tmp_path, monkeypatch, caplog):
        """On a host whose cores are free, the lock helper gives a soft-joined slot that is not ready a readiness grace
        shorter than the time between refreshes, and bumps it at each refresh after that grace lapsed. The bumps are
        reported with the slot: the acquisition, which commits on its first poll, counts none, and nothing warns."""
        clock = {"t": 1_700_000_000}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        collector = _Recorder()
        mgr = _manager(collector, self._executor(tmp_path))
        mgr.acquire(num_logical_cores=2, lnc_config=2, ready=False, soft_join=True)
        with caplog.at_level("INFO"):
            refreshes = []
            for _ in range(4):
                clock["t"] += _HEARTBEAT_PERIOD
                refreshes.append(mgr.refresh_slot())
            assert mgr.acquire(num_logical_cores=2, lnc_config=2).status == AllocationStatus.ALLOCATED
            mgr.record_contention_metrics()

        assert _HEARTBEAT_PERIOD > remote_lock_scripts.COMMIT_WINDOW
        # Each refresh's outcome says whether that refresh found the slot moved to the tail.
        assert [(o.bumped, o.re_enqueued) for o in refreshes if o is not None] == [(False, False)] + [(True, False)] * 3
        assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
        assert collector.values(MetricName.CORE_LOCK_BUMP_COUNT) == [0]
        assert collector.values(MetricName.CORE_LOCK_SOFT_JOIN_BUMP_COUNT) == [3]
        assert "4 beats, 3 bumps" in caplog.text

    @pytest.mark.parametrize("by_the_acquisition", [False, True], ids=["a_refresh", "the_first_acquisition_poll"])
    def test_a_poll_that_finds_the_slot_pruned_warns_and_counts_a_reenqueue(
        self, tmp_path, monkeypatch, caplog, by_the_acquisition
    ):
        """Whichever poll finds that the lock helper dropped the soft-joined slot as stale and appended it again at the
        tail of the queue logs that once, as a warning, and counts a re-enqueue."""
        clock = {"t": 1_700_000_000}
        monkeypatch.setattr(time, "time", lambda: clock["t"])
        mgr = _manager(NoopMetricsCollector(), self._executor(tmp_path))
        mgr.acquire(num_logical_cores=2, lnc_config=2, ready=False, soft_join=True)
        clock["t"] += remote_lock_scripts.STALE_THRESHOLD + 1
        with caplog.at_level("WARNING"):
            outcome = mgr.acquire(num_logical_cores=2, lnc_config=2) if by_the_acquisition else mgr.refresh_slot()

        assert outcome is not None and outcome.status == AllocationStatus.QUEUED
        # The outcome says the poll found the entry pruned and appended it anew, not that it moved the entry.
        assert (outcome.re_enqueued, outcome.bumped) == (True, False)
        assert mgr.reenqueue_count == 1
        warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
        assert len(warnings) == 1
        assert mgr.entry_id in warnings[0] and "re-appended at the tail" in warnings[0]
        assert "upload" not in warnings[0]
