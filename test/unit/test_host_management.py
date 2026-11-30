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
"""Unit tests for host_management retry logic and error reporting."""

import collections
import contextlib
import heapq
import itertools
import json
import logging
import os
import random
import re
import subprocess
import tempfile
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from unittest.mock import ANY, MagicMock, call, create_autospec, patch

import pytest
from paramiko import AuthenticationException, BadHostKeyException, SSHException

from test.unit.fetched_weights_fakes import LocalExecChannel, make_record
from test.unit.test_host_communication import (
    _BANNER_CLOSED,
    _BANNER_TIMED_OUT,
    _CONNECT_REFUSED,
    _CONNECT_TIMED_OUT,
    _SESSION_RESET,
    _SshClock,
    _UnopenedSsh,
)
from test.utils.common_dataclasses import Platforms, ResolvedHost, TargetHost
from test.utils.core_lock import DaemonLockBackend, LockDaemonProtocolError, LockDaemonUnavailableError
from test.utils.core_lock.client import (
    DEFAULT_LOCK_TIMEOUT_SECONDS,
    LOCK_RPC_TIMEOUT_SECONDS,
    MIN_CLIENT_VERSION_KEY,
    HostLockConfig,
    LockMode,
    UnsupportedLockModeError,
    _remote_read_version_file,
)
from test.utils.core_lock.manager import LockVersionError
from test.utils.exceptions import (
    DeploymentIncompatibleError,
    FetchedWeightMissing,
    FetchedWeightUnavailableError,
    FleetEmptyError,
    IncompatibleDeploymentsError,
    InferenceException,
    RequestTooLargeError,
    TimeoutException,
)
from test.utils.file_presence import ExpectedFile, FilePresenceReport
from test.utils.host_communication import SshChannelOpenError, SshCommunication
from test.utils.host_management import (
    DEFAULT_ACQUISITION_DEADLINE_SECONDS,
    FILE_CHECK_TIMEOUT_SECONDS,
    Host,
    HostManager,
    LocalHost,
    SshHostGroup,
    _run_neuron_ls,
    detect_local_neuron_devices,
    detect_local_platform,
)
from test.utils.host_state import (
    ClaimedDeployment,
    ClaimedMember,
    HostGroup,
    HostRecord,
    HostState,
    HostStateStore,
    OwnerHostStateStore,
    temporary_random_seed,
)
from test.utils.metrics_collector import MetricName

pytestmark = pytest.mark.usefixtures("controller_environment")


def _initialized_store(base_dir, target_hosts, cores_by_alias=None):
    """Build a HostStateStore over base_dir and initialize it from a TargetHost
    list — the bootstrap the factory (make_host_manager) does — and return it to
    inject into a HostManager. An empty list leaves the store untouched (local /
    plugin-provisioned, where the controller initializes instead).

    ``cores_by_alias`` (optional) stamps each host's probed physical-core capacity so
    capacity-based routing has real counts to rank by; unspecified hosts default to a
    uniform 64 cores so plain balancing tests need not care about capacity."""
    store = HostStateStore(base_dir)
    if target_hosts:
        store.initialize([ResolvedHost(ssh_host=th.ssh_host, host_type=th.host_type) for th in target_hosts])
        cores = cores_by_alias or {th.ssh_host: 64 for th in target_hosts}
        store.set_physical_cores(cores)
    return store


def _poison_platform(base_dir, platform, poisoned=True):
    """Poison (or un-poison) ``platform`` in the state file at ``base_dir``.

    Poisoning is a controller/refresher action, so it goes through an OwnerHostStateStore —
    the manager's own store is the worker-side base store, which (correctly) can't poison.
    A worker's claim then observes the poison via the shared file, exactly as in a real run.
    """
    OwnerHostStateStore(base_dir).set_poisoned(platform, poisoned)


def _set_ceiling(base_dir, ceiling):
    """Set the per-platform provisionable ceiling in the state file at ``base_dir``.

    Writing the ceiling is a controller action (via apply_resolved), so it goes through an
    OwnerHostStateStore — matching how a real run publishes it — while preserving the existing
    host rows. A worker's claim then observes the ceiling via the shared file.
    """
    owner = OwnerHostStateStore(base_dir)
    current = owner.read()
    hosts = [rec.resolved for rec in current.hosts] if current else []
    owner.apply_resolved(hosts, provisionable_ceiling=ceiling)


class TestHostManagerRetryErrorReporting:
    """Test that host errors are captured and reported when all hosts fail."""

    def setup_method(self):
        self._patchers = []

    def teardown_method(self):
        # Reverse order: patches stacked on the same target must be undone LIFO, or the
        # target is left pointing at an intermediate mock instead of the real object.
        for p in reversed(self._patchers):
            p.stop()

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test artifacts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    @pytest.fixture
    def mock_host_manager(self, temp_dir):
        """Create a HostManager with mocked hosts for testing."""
        return self._build_manager_with_hosts(temp_dir, num_hosts=2)

    def test_error_details_included_when_all_retries_exhausted(self, mock_host_manager):
        """Test that error details from each host are included in final exception."""
        mock_collector = MagicMock()

        with pytest.raises(InferenceException) as exc_info:
            with closing(
                mock_host_manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=mock_collector,
                    connection_failure_cap=2,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as host:
                        # Simulate different errors on each host
                        host_id = host.get_host_id()
                        if host_id == "host1":
                            raise TimeoutError("Connection timed out after 30 seconds")
                        else:
                            raise SSHException("Authentication failed")

        # Verify error message contains details from both hosts
        error_message = str(exc_info.value)
        print("\n=== Test 1: All Retries Exhausted ===")
        print(error_message)
        print("=" * 50)
        assert "Connection error after 2 attempts" in error_message
        assert "host1" in error_message or "host2" in error_message
        assert "Errors from each host:" in error_message

    def test_error_details_included_when_no_hosts_available(self, mock_host_manager):
        """Test that previous errors are included when __get_host_assignment__ raises."""
        mock_collector = MagicMock()

        # First, manually fail host1 with a specific error
        with pytest.raises(InferenceException) as exc_info:
            with closing(
                mock_host_manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=mock_collector,
                    connection_failure_cap=3,
                )
            ) as host_generator:
                attempt = 0
                for host_attempt in host_generator:
                    with host_attempt as host:
                        attempt += 1
                        host_id = host.get_host_id()
                        # Fail both hosts - after 2 failures, no hosts will be available
                        raise OSError(f"Network unreachable on {host_id}")

        # Verify error message contains the enriched details
        error_message = str(exc_info.value)
        print("\n=== Test 2: No Hosts Available ===")
        print(error_message)
        print("=" * 50)
        assert "Errors from" in error_message
        assert "OSError" in error_message or "Network unreachable" in error_message

    def test_single_host_failure_shows_specific_error(self, temp_dir):
        """single host fails, error details should be shown."""
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=1)
        mock_collector = MagicMock()

        with pytest.raises(InferenceException) as exc_info:
            with closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=mock_collector,
                    connection_failure_cap=3,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as host:  # noqa: F841
                        raise TimeoutError("SSH connection timed out during inference")

        # Verify the specific error is included
        error_message = str(exc_info.value)
        print("\n=== Test 3: Single Host Failure ===")
        print(error_message)
        print("=" * 50)
        assert "host1" in error_message
        assert "TimeoutError" in error_message
        assert "SSH connection timed out during inference" in error_message
        assert "Errors from previous host attempts:" in error_message

    def test_patience_rotation_is_transient_does_not_mark_failed(self, mock_host_manager):
        """A QueuePatienceRotation (busy FIFO queue) is transient: the host is NOT marked
        unavailable and stays eligible, and the loop keeps rotating until it succeeds elsewhere."""
        from test.utils.exceptions import QueuePatienceRotation

        mock_collector = MagicMock()

        with patch.object(
            mock_host_manager, "mark_host_unavailable", wraps=mock_host_manager.mark_host_unavailable
        ) as mark_unavailable:
            first_host_id = None
            successful_host_id = None
            with closing(
                mock_host_manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=mock_collector,
                    backoff_seconds=0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as host:
                        host_id = host.get_host_id()
                        if first_host_id is None:
                            first_host_id = host_id
                            # Busy queue on the first host: transient, not a failure.
                            raise QueuePatienceRotation("queue ETA exceeds patience")
                        if host_id == first_host_id:
                            # Keep rotating until we land on a DIFFERENT host.
                            raise QueuePatienceRotation("queue ETA exceeds patience")
                        successful_host_id = host_id

        # The busy host was NEVER marked unavailable and stayed eligible; the loop
        # advanced to a different host and succeeded.
        assert mark_unavailable.call_count == 0
        assert mock_host_manager.get_failed_host_count() == 0
        assert first_host_id is not None
        assert successful_host_id is not None
        assert successful_host_id != first_host_id

    def test_acquisition_runs_until_deadline_not_attempt_count(self, temp_dir):
        """Under sustained busy queues the loop rotates until a WALL-CLOCK deadline
        (not a fixed attempt count), never marks hosts failed, and finally raises a
        DISTINCT deadline diagnostic."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager_with_hosts(temp_dir, num_hosts=2)
        mock_collector = MagicMock()

        clock = {"t": 1_700_000_000.0}

        def fake_time():
            return clock["t"]

        def fake_sleep(dt):
            clock["t"] += dt

        deadline_seconds = 100.0
        backoff = 5.0
        rotations = 0
        with (
            patch("test.utils.host_management.time.time", fake_time),
            patch("test.utils.host_management.time.sleep", fake_sleep),
        ):
            with pytest.raises(InferenceException) as exc_info:
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        deadline_seconds=deadline_seconds,
                        backoff_seconds=backoff,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:  # noqa: F841
                            rotations += 1
                            raise QueuePatienceRotation("queue busy")

        msg = str(exc_info.value)
        # Far more rotations than the old fixed cap of 3.
        assert rotations > 3
        assert rotations >= int(deadline_seconds / backoff) - 1
        # No host was ever marked unavailable for being merely busy.
        assert manager.get_failed_host_count() == 0
        # The diagnostic is DISTINCT from the other two terminal messages.
        assert "deadline" in msg.lower()
        assert "No available hosts" not in msg
        assert "Connection error after" not in msg

    def test_connection_failures_still_capped_and_mark_unavailable(self, temp_dir):
        """Genuine connection failures still mark hosts unavailable and stop at the cap."""
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=5)
        mock_collector = MagicMock()

        with patch.object(manager, "mark_host_unavailable", wraps=manager.mark_host_unavailable) as mark_unavail:
            with pytest.raises(InferenceException) as exc_info:
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        connection_failure_cap=3,
                        backoff_seconds=0,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:  # noqa: F841
                            raise OSError("network unreachable")

        msg = str(exc_info.value)
        assert "Connection error after 3 attempts" in msg
        assert mark_unavail.call_count == 3
        assert manager.get_failed_host_count() == 3

    def test_host_rotation_count_recorded_on_failure(self, mock_host_manager):
        """Each host rotation records CoreLockHostRotationCount as a delta of 1.0."""
        from test.utils.metrics_collector import MetricName

        mock_collector = MagicMock()
        successful_host_id = None
        iteration = 0
        with closing(
            mock_host_manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collective_ranks=1,
                lnc_config=1,
                collector=mock_collector,
                connection_failure_cap=2,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    iteration += 1
                    if iteration == 1:
                        # Fail the first host, succeed on the next.
                        raise TimeoutError("SSH timed out")
                    successful_host_id = host.get_host_id()
        assert successful_host_id is not None

        rotation_calls = [
            c
            for c in mock_collector.record_metric.call_args_list
            if c.args[0] == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        assert len(rotation_calls) == 1
        assert rotation_calls[0].args[1] == 1.0

    def _build_manager_with_hosts(self, temp_dir, num_hosts):
        """Build a HostManager backed by ``num_hosts`` mocked TRN2 hosts.

        Hosts are seeded into the state store; SshHost is patched so the manager
        builds alias-carrying mocks lazily on assignment rather than opening real
        connections.
        """
        aliases = [f"host{i}" for i in range(1, num_hosts + 1)]
        target_hosts = [TargetHost(ssh_host=a, host_type=Platforms.TRN2) for a in aliases]

        def fake_make(alias, **_kwargs):
            return MagicMock(get_host_id=MagicMock(return_value=alias), connection=MagicMock())

        patcher = patch("test.utils.host_management.SshHost", side_effect=fake_make)
        patcher.start()
        self._patchers.append(patcher)
        return HostManager(
            state_store=_initialized_store(temp_dir, target_hosts),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )

    def test_host_rotation_count_datapoints_sum_to_n(self, temp_dir):
        """N rotations must emit N datapoints of 1.0 that sum to N (not N(N+1)/2)."""
        from test.utils.metrics_collector import MetricName

        n_rotations = 3
        # Need enough distinct hosts: each failure marks a host failed and
        # rotates to a fresh one, so num_hosts must exceed n_rotations.
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=n_rotations + 1)

        mock_collector = MagicMock()
        successful_host_id = None
        iteration = 0
        with closing(
            manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collective_ranks=1,
                lnc_config=1,
                collector=mock_collector,
                connection_failure_cap=n_rotations + 1,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    iteration += 1
                    if iteration <= n_rotations:
                        # Fail the first ``n_rotations`` hosts, succeed after.
                        raise TimeoutError("SSH timed out")
                    successful_host_id = host.get_host_id()
        assert successful_host_id is not None

        rotation_values = [
            c.args[1]
            for c in mock_collector.record_metric.call_args_list
            if c.args[0] == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        # One datapoint per rotation, each exactly 1.0 ...
        assert len(rotation_values) == n_rotations
        assert all(v == 1.0 for v in rotation_values)
        # ... so EMF sum/avg aggregations reflect the true rotation count.
        assert sum(rotation_values) == n_rotations
        # Guard against a regression to the cumulative-count emission.
        assert sum(rotation_values) != n_rotations * (n_rotations + 1) / 2

    def test_core_lock_exhaustion_marks_host_unavailable(self, mock_host_manager):
        # Core-lock acquisition that keeps erroring on a host surfaces as a plain OSError
        # (see SshHost.get_core_allocation). It is routed through the same connection-fault
        # branch: the host is marked unavailable (recoverable) and the attempt rotates on.
        mock_collector = MagicMock()

        with pytest.raises(InferenceException, match="Connection error after 2 attempts"):
            with closing(
                mock_host_manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collector=mock_collector,
                    collective_ranks=1,
                    lnc_config=1,
                    connection_failure_cap=2,
                    backoff_seconds=0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as host:
                        raise OSError(
                            f"[{host.get_host_id()}] Lock acquisition failed after 10 consecutive retryable errors"
                        )

        # Every host hit was marked unavailable (recoverable), not permanently removed.
        rows = {h.resolved.ssh_host: h for h in mock_host_manager.state_store.read().hosts}
        assert rows["host1"].available is False
        assert rows["host2"].available is False

    def test_host_requiring_a_newer_locking_protocol_is_marked_unavailable_and_the_request_moves_on(
        self, mock_host_manager
    ):
        # A host whose version requires a newer client than this one refuses every attempt (see
        # SshHost._ensure_core_lock_manager), so it is taken out like a host-level failure.
        refused_host_id = None
        used_host_id = None
        with closing(
            mock_host_manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=MagicMock(),
                collective_ranks=1,
                lnc_config=1,
                backoff_seconds=0,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    if refused_host_id is None:
                        refused_host_id = host.get_host_id()
                        raise LockVersionError(required_version=9, current_version=8)
                    used_host_id = host.get_host_id()

        assert used_host_id is not None
        assert used_host_id != refused_host_id
        rows = {h.resolved.ssh_host: h for h in mock_host_manager.state_store.read().hosts}
        assert rows[refused_host_id].available is False

    def test_host_whose_trn_lockd_speaks_an_unsupported_protocol_is_marked_unavailable_and_the_request_moves_on(
        self, mock_host_manager
    ):
        refused_host_id = None
        used_host_id = None
        with closing(
            mock_host_manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=MagicMock(),
                collective_ranks=1,
                lnc_config=1,
                backoff_seconds=0,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    if refused_host_id is None:
                        refused_host_id = host.get_host_id()
                        raise LockDaemonProtocolError(daemon_version=2, supported_version=1)
                    used_host_id = host.get_host_id()

        assert used_host_id is not None
        assert used_host_id != refused_host_id
        rows = {h.resolved.ssh_host: h for h in mock_host_manager.state_store.read().hosts}
        assert rows[refused_host_id].available is False

    def test_host_naming_an_unknown_lock_mode_is_marked_unavailable_and_the_request_moves_on(self, mock_host_manager):
        refused_host_id = None
        used_host_id = None
        with closing(
            mock_host_manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=MagicMock(),
                collective_ranks=1,
                lnc_config=1,
                backoff_seconds=0,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    if refused_host_id is None:
                        refused_host_id = host.get_host_id()
                        raise UnsupportedLockModeError("trn-lockd-v2")
                    used_host_id = host.get_host_id()

        assert used_host_id is not None
        assert used_host_id != refused_host_id
        rows = {h.resolved.ssh_host: h for h in mock_host_manager.state_store.read().hosts}
        assert rows[refused_host_id].available is False

    def test_every_host_requiring_a_newer_locking_protocol_fails_the_request_with_the_reason(self, mock_host_manager):
        with pytest.raises(InferenceException, match="Please update your client"):
            with closing(
                mock_host_manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collector=MagicMock(),
                    collective_ranks=1,
                    lnc_config=1,
                    connection_failure_cap=2,
                    backoff_seconds=0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt:
                        raise LockVersionError(required_version=9, current_version=8)

    def test_unavailable_host_is_revived_by_resolution(self, mock_host_manager):
        # Recoverable end-to-end: a host taken out for a host-level failure comes back
        # when a later resolution lists it as good-to-use (no sticky removal).
        mock_host_manager.mark_host_unavailable("host1")
        # A resolution is a controller/refresher action, so it reconciles through an owner
        # store over the same file; the worker's base store (on the manager) then reads it.
        OwnerHostStateStore(mock_host_manager.state_store.base_dir).apply_resolved(
            [ResolvedHost(ssh_host="host1", host_type=Platforms.TRN2)]
        )
        row = {h.resolved.ssh_host: h for h in mock_host_manager.state_store.read().hosts}["host1"]
        assert row.available is True


class _PatienceRotatingHost(Host):
    """Concrete ``Host`` whose ``get_core_allocation`` always raises
    ``QueuePatienceRotation``. Because the real ``Host.execute_command`` opens
    ``with self.get_core_allocation(...)`` with no try/except, the exception
    propagates out of ``execute_command`` -- exactly the production path that the
    retry loop's ``context_manager_wrapper`` must treat as transient.
    """

    def __init__(self, host_id: str):
        self._host_id = host_id

    def get_host_id(self) -> str:
        return self._host_id

    def get_core_allocation(
        self,
        collector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        timeout_seconds: int = 9000,
        poll_period_seconds: int = 0,
        *,
        hold_budget_seconds: int = DEFAULT_LOCK_TIMEOUT_SECONDS,
    ):
        from test.utils.exceptions import QueuePatienceRotation

        raise QueuePatienceRotation(f"queue ETA exceeds patience on {self._host_id}")

    # Remaining abstract methods are never reached in these tests.
    def _get_debug_output_dir(self, target_directory: str) -> str:
        return target_directory

    def _run_command(self, command, target_directory, neuron_env, collector) -> str:
        return ""

    def _collect_artifacts(self, target_directory, stdout, get_list_of_files_to_copy, collector) -> str:
        return target_directory

    def prepare_host(
        self, target_directory, collector, skip_remote_cleanup=False, force_local_cleanup=False, *, remote_setup=None
    ):
        return contextlib.nullcontext()

    def _run_post_lock_command(self, command, target_directory, collector) -> str:
        return ""

    def get_neuron_device_info(self):
        return []

    def get_total_physical_cores(self) -> int:
        return 64


class TestHostRotationUntilDeadlineIntegration(TestHostManagerRetryErrorReporting):
    """Seam/regression test exercising the two combined behaviors TOGETHER through the
    real ``HostManager`` host-selection (``__get_host_assignment__`` + the state store's
    availability tracking) machinery -- only the wall clock and the per-attempt outcome
    are faked.

    1. ``QueuePatienceRotation`` (busy FIFO queue ETA exceeds patience) is transient: the
       host is NOT marked unavailable, NOT counted toward the connection-failure cap, the
       rotation metric is recorded, and rotation continues across hosts until a wall-clock
       deadline.
    2. Genuine connection failures still mark hosts unavailable and stop at
       ``connection_failure_cap``.
    """

    def _patched_clock(self):
        """Return (time_fn, sleep_fn) over an in-test fake monotonic clock."""
        clock = {"t": 1_700_000_000.0}

        def fake_time():
            return clock["t"]

        def fake_sleep(dt):
            clock["t"] += dt

        return fake_time, fake_sleep

    @staticmethod
    def _seed_hosts(manager, make_host):
        """Pre-populate the manager's lazy host cache with concrete hosts keyed by the
        store's aliases, so ``__get_host_assignment__`` returns these instances instead
        of lazily building a mock. ``make_host(alias)`` builds the host for each alias."""
        aliases = [h.resolved.ssh_host for h in manager.state_store.read().hosts]
        manager.target_hosts = {a: make_host(a) for a in aliases}
        return aliases

    def test_a_sustained_busy_reselects_hosts_and_terminates_on_deadline(self, temp_dir):
        """(a) Every attempt is busy: the loop rotates far past ``num_hosts`` (re-selecting
        hosts that stayed eligible), never marks a host failed, never raises
        "No available hosts", and terminates with the DISTINCT deadline diagnostic."""
        from test.utils.exceptions import QueuePatienceRotation

        num_hosts = 3
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=num_hosts)
        mock_collector = MagicMock()

        fake_time, fake_sleep = self._patched_clock()
        deadline_seconds = 100.0
        backoff = 5.0
        expected_min_rotations = int(deadline_seconds / backoff) - 1  # ~19

        attempted_hosts = []
        with (
            patch("test.utils.host_management.time.time", fake_time),
            patch("test.utils.host_management.time.sleep", fake_sleep),
        ):
            with pytest.raises(InferenceException) as exc_info:
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        deadline_seconds=deadline_seconds,
                        backoff_seconds=backoff,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:
                            attempted_hosts.append(host.get_host_id())
                            raise QueuePatienceRotation("queue ETA exceeds patience")

        rotations = len(attempted_hosts)
        # Rotated far more than the host count -> hosts were RE-selected, proving they
        # stayed eligible the whole time.
        assert rotations > num_hosts
        assert rotations >= expected_min_rotations
        # Some host must have been chosen more than once (re-selection).
        assert max(attempted_hosts.count(h) for h in set(attempted_hosts)) > 1
        # Only real hosts from the pool were ever selected.
        assert set(attempted_hosts).issubset(set(manager.target_hosts.keys()))
        # Merely-busy hosts were NEVER excluded.
        assert manager.get_failed_host_count() == 0
        # Distinct deadline termination, not the other two terminal messages.
        msg = str(exc_info.value)
        assert "deadline" in msg.lower()
        assert "No available hosts" not in msg
        assert "Connection error after" not in msg
        # No host lacked a weight store, so the message says nothing of one.
        assert "Fetched-weight" not in msg

    def test_b_connection_failures_exclude_hosts_and_stop_at_cap(self, temp_dir):
        """(b) Genuine connection failures still exclude hosts (mark them unavailable) and
        stop at ``connection_failure_cap`` with the connection-error message."""
        connection_failure_cap = 3
        num_hosts = 3
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=num_hosts)
        mock_collector = MagicMock()

        with patch.object(manager, "mark_host_unavailable", wraps=manager.mark_host_unavailable) as mark_failed:
            with pytest.raises(InferenceException) as exc_info:
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        connection_failure_cap=connection_failure_cap,
                        backoff_seconds=0,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:  # noqa: F841
                            raise OSError("network unreachable")

        msg = str(exc_info.value)
        assert f"Connection error after {connection_failure_cap} attempts" in msg
        assert "deadline" not in msg.lower()
        assert mark_failed.call_count == connection_failure_cap
        assert manager.get_failed_host_count() == connection_failure_cap
        all_rows = manager.state_store.read().hosts
        unavailable = {h.resolved.ssh_host for h in all_rows if not h.available}
        assert unavailable.issubset({h.resolved.ssh_host for h in all_rows})

    def _probe_devices_over_native_ssh(
        self, temp_dir, first_host: Sequence[str | tuple[float, str] | BaseException | None]
    ) -> tuple[list[str], set[str], list[list[float]]]:
        """Probe, over native ssh, the devices of each host the rotation loop of a two-host manager assigns, until a probe
        answers, on a clock that only sleeps and ssh advance. The first host attempted answers its ssh invocations as
        ``first_host`` scripts them, its last entry repeating: ssh's diagnostic as it exits 255 with no output, at once
        or, for a connect or banner exchange that timed out, once the connect timeout has passed, or, as
        ``(seconds, diagnostic)``, that many seconds after it started (see ``_UnopenedSsh``), an error
        ``subprocess.run`` raises, or None for the probe's answer; any other host answers at once. Returns the hosts
        attempted, those marked unavailable and, for each ssh invocation for the first host, the seconds of each sleep
        after it and before the next one."""
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=2)
        ssh_config = os.path.join(temp_dir, "ssh_config")
        with open(ssh_config, "w") as config:
            config.write("Host *\n  User ubuntu\n")
        clock = _SshClock()
        attempted: list[str] = []
        # How many sleeps came before each ssh invocation for the first host.
        sleeps_before: list[int] = []

        def ssh(argv: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
            answer = None
            if argv[-2] == attempted[0]:
                answer = first_host[min(len(sleeps_before), len(first_host) - 1)]
                sleeps_before.append(len(clock.sleeps))
            if isinstance(answer, BaseException):
                raise answer
            if answer is None:
                return subprocess.CompletedProcess(argv, 0, stdout=SAMPLE_NEURON_LS_OUTPUT, stderr="")
            if isinstance(answer, tuple):
                seconds, diagnostic = answer
            else:
                # A timeout takes the connect timeout (seconds None); any other diagnostic comes at once.
                seconds, diagnostic = (None if answer in (_CONNECT_TIMED_OUT, _BANNER_TIMED_OUT) else 0.0), answer
            return _UnopenedSsh(clock, diagnostic, seconds=seconds)(argv, **kwargs)

        with (
            patch("test.utils.host_communication.subprocess.run", ssh),
            # The clock of the transport's waits, and of its and the probe's back-offs.
            clock.patched(),
            closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=MagicMock(),
                    backoff_seconds=0,
                )
            ) as host_generator,
        ):
            for host_attempt in host_generator:
                with host_attempt as host:
                    attempted.append(host.get_host_id())
                    native = SshHost(
                        ssh_alias=host.get_host_id(),
                        test_base_path=temp_dir,
                        remote_neuron_install_dir="/opt/aws/neuron/bin",
                        ssh_config_path=ssh_config,
                        s3_config=MagicMock(),
                        transport="ssh",
                    )
                    native.get_neuron_device_info()

        unavailable = {row.resolved.ssh_host for row in manager.state_store.read().hosts if not row.available}
        bounds = [*sleeps_before, len(clock.sleeps)]
        return attempted, unavailable, [clock.sleeps[start:end] for start, end in itertools.pairwise(bounds)]

    @pytest.mark.parametrize(
        ("first_host", "invocations"),
        [
            # run() does not open again a connection whose banner never arrived.
            pytest.param([_BANNER_TIMED_OUT], 1, id="banner_never_arrives"),
            # client_loop runs only on an open session: the probe ran, then its connection dropped and run() retried it.
            pytest.param([_SESSION_RESET, _BANNER_TIMED_OUT], 2, id="after_a_session_that_dropped"),
        ],
    )
    def test_a_native_ssh_host_that_stops_answering_is_marked_unavailable_and_the_request_moves_on(
        self, temp_dir, first_host: list[str], invocations: int
    ):
        """The device probe over native ssh, which retries a command that fails, to a host whose connection stops
        opening, as one whose banner does not arrive within the connect timeout: ``run`` raises a connection failure
        that says the host did not answer, and the probe does not retry it. The host is marked unavailable after
        ``run``'s attempts alone and the request moves on to another host, as for a connection paramiko could not open,
        rather than failing as a command the host ran."""
        attempted, unavailable, sleeps_after = self._probe_devices_over_native_ssh(temp_dir, first_host)
        assert len(attempted) == 2
        assert attempted[1] != attempted[0]
        assert unavailable == {attempted[0]}
        assert len(sleeps_after) == invocations

    @pytest.mark.parametrize(
        ("first_host", "rounds"),
        [
            # sshd throttling new connections (MaxStartups) closes them at the banner exchange; run()'s retries, at the
            # same fixed intervals as every other worker's, are spent before it lets one through.
            pytest.param(
                [_BANNER_CLOSED] * SshCommunication._MAX_TRANSIENT_RETRIES + [None],
                [SshCommunication._MAX_TRANSIENT_RETRIES, 1],
                id="throttled_at_the_banner",
            ),
            # As slowly as behind a loaded proxy: run()'s third attempt, given a 7 s connect timeout by the 12.5 s left of
            # its wait, gives up before the host closes the connection, which says nothing of whether the host answers.
            pytest.param([(8.0, _BANNER_CLOSED)] * 3 + [None], [3, 1], id="throttled_at_the_banner_after_8s"),
            # The probe's session dropped, then the host refused run()'s retries: the probe may have run, and the host
            # answered.
            pytest.param(
                [_SESSION_RESET] + [_CONNECT_REFUSED] * (SshCommunication._MAX_TRANSIENT_RETRIES - 1) + [None],
                [SshCommunication._MAX_TRANSIENT_RETRIES, 1],
                id="refused_after_a_session_that_dropped",
            ),
            # Not a connection failure: the probe's wait ran out once.
            pytest.param([subprocess.TimeoutExpired("ssh", 30), None], [1, 1], id="no_answer_within_the_wait"),
        ],
    )
    def test_a_native_ssh_host_whose_probe_fails_otherwise_is_retried_after_a_back_off_and_kept(
        self, temp_dir, first_host: Sequence[str | tuple[float, str] | BaseException | None], rounds: list[int]
    ):
        """A device probe over native ssh that failed otherwise than on a host that does not answer, as on a connection
        the host refused, or closed to throttle new connections, or with a wait that ran out, runs again after the
        probe's jittered back-off rather than being left to the host-rotation loop: the host is not marked, and the
        probe answers on it. Each round of the probe is one ``run`` of the transport, making as many ssh invocations as
        ``rounds`` lists for it."""
        attempted, unavailable, sleeps_after = self._probe_devices_over_native_ssh(temp_dir, first_host)
        assert len(attempted) == 1
        assert unavailable == set()
        assert len(sleeps_after) == sum(rounds)
        # run() sleeps no backoff after its last attempt, so what is slept before the next round is the probe's.
        for round_end in itertools.accumulate(rounds[:-1]):
            assert any(seconds > 0 for seconds in sleeps_after[round_end - 1])

    def test_c_rotation_metric_recorded_once_per_patience_rotation(self, temp_dir):
        """(c) In the sustained-busy scenario, ``CoreLockHostRotationCount`` is recorded
        exactly once per patience rotation, each datapoint == 1.0."""
        from test.utils.exceptions import QueuePatienceRotation
        from test.utils.metrics_collector import MetricName

        manager = self._build_manager_with_hosts(temp_dir, num_hosts=3)
        mock_collector = MagicMock()

        fake_time, fake_sleep = self._patched_clock()
        deadline_seconds = 100.0
        backoff = 5.0

        rotations = 0
        with (
            patch("test.utils.host_management.time.time", fake_time),
            patch("test.utils.host_management.time.sleep", fake_sleep),
        ):
            with pytest.raises(InferenceException):
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        deadline_seconds=deadline_seconds,
                        backoff_seconds=backoff,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:  # noqa: F841
                            rotations += 1
                            raise QueuePatienceRotation("queue ETA exceeds patience")

        rotation_values = [
            c.args[1]
            for c in mock_collector.record_metric.call_args_list
            if c.args[0] == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        # One datapoint per rotation, each exactly 1.0, and no failure metrics.
        assert len(rotation_values) == rotations
        assert all(v == 1.0 for v in rotation_values)
        assert manager.get_failed_host_count() == 0

    def test_d_busy_host_is_reselectable_and_loop_can_succeed(self, temp_dir):
        """(d) A host that patience-rotates stays eligible; a later attempt succeeds and the
        context manager exits cleanly without any host being marked failed."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager_with_hosts(temp_dir, num_hosts=3)
        mock_collector = MagicMock()

        attempted_hosts = []
        successful_host_id = None
        with patch.object(manager, "mark_host_unavailable", wraps=manager.mark_host_unavailable) as mark_failed:
            with closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=mock_collector,
                    backoff_seconds=0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as host:
                        host_id = host.get_host_id()
                        attempted_hosts.append(host_id)
                        if len(attempted_hosts) <= 2:
                            # Busy queue on the first couple of attempts: transient.
                            raise QueuePatienceRotation("queue ETA exceeds patience")
                        # Notify success simply by not raising.
                        successful_host_id = host_id

        assert successful_host_id is not None
        assert len(attempted_hosts) >= 3
        # No host was excluded for being merely busy; the loop ended on success.
        assert mark_failed.call_count == 0
        assert manager.get_failed_host_count() == 0

    def _rotate_until_the_deadline(self, manager, collector, rotation) -> tuple[list[Exception], InferenceException]:
        """Run the retry loop for 100 s on the fake clock, every attempt raising ``rotation(n)`` for its index ``n``
        and backing off 5 s; return the errors raised, in order, and the error the deadline ended the request with."""
        fake_time, fake_sleep = self._patched_clock()
        raised: list[Exception] = []
        with (
            patch("test.utils.host_management.time.time", fake_time),
            patch("test.utils.host_management.time.sleep", fake_sleep),
            pytest.raises(InferenceException) as exc_info,
        ):
            with closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=collector,
                    deadline_seconds=100.0,
                    backoff_seconds=5.0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt:
                        raised.append(rotation(len(raised)))
                        raise raised[-1]
        return raised, exc_info.value

    @pytest.mark.parametrize(
        ("rotation", "label", "metric"),
        [
            pytest.param(
                lambda n: CaptureStartRefused("host1", f"member 0 (host1) capture refused to start, attempt {n}"),
                "capture start refused",
                MetricName.CAPTURE_START_REFUSED_ROTATION_COUNT,
                id="capture_start_refused",
            ),
            pytest.param(
                lambda n: RendezvousPortExhausted("host1", range(61234 + n, 61242 + n)),
                "no rendezvous port free",
                MetricName.RENDEZVOUS_PORT_EXHAUSTED_ROTATION_COUNT,
                id="rendezvous_port_exhausted",
            ),
            pytest.param(
                lambda n: host_management.RendezvousCheckInconclusive("host1", 61234, f"host2 did not answer, {n}"),
                "rendezvous check inconclusive",
                MetricName.RENDEZVOUS_CHECK_INCONCLUSIVE_ROTATION_COUNT,
                id="rendezvous_check_inconclusive",
            ),
        ],
    )
    def test_an_attempt_that_launched_no_capture_is_warned_about_counted_apart_and_named_at_the_deadline(
        self, temp_dir, caplog, rotation, label: str, metric: str
    ) -> None:
        """Unlike a busy queue, an attempt that got its cores and launched no capture can fail the same way every time,
        as with a hold budget or an address the launch cannot use. Each such attempt is logged as a warning with its
        cause and counted on a metric of its own as well as the rotation count, and the error that ends the request at
        the deadline says how many there were and names the last one's cause."""
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=2)
        collector = _RecordingCollector()

        with caplog.at_level(logging.INFO):
            raised, error = self._rotate_until_the_deadline(manager, collector, rotation)

        attempts = len(raised)
        assert attempts >= 100 // 5 - 1
        warned = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.WARNING and f"launched no capture ({label}" in record.getMessage()
        ]
        assert len(warned) == attempts
        assert all(str(cause) in message for cause, message in zip(raised, warned, strict=True))
        counted = [value for name, value, _unit in collector.metrics if name == metric]
        rotations = [
            value for name, value, _unit in collector.metrics if name == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        assert counted == rotations == [1.0] * attempts
        message = str(error)
        assert f"{label}: {attempts} attempts, the last because {raised[-1]}" in message
        assert str(raised[0]) not in message
        assert manager.get_failed_host_count() == 0

    def test_a_busy_queue_is_not_reported_as_an_attempt_that_launched_no_capture(self, temp_dir, caplog) -> None:
        """A busy queue is ordinary waiting: it is logged without a warning, counted only as a rotation, and the
        deadline's error names no attempt that launched no capture."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager_with_hosts(temp_dir, num_hosts=2)
        collector = _RecordingCollector()

        with caplog.at_level(logging.INFO):
            raised, error = self._rotate_until_the_deadline(
                manager, collector, lambda n: QueuePatienceRotation(f"queue ETA exceeds patience, {n}")
            )

        assert [record.levelno for record in caplog.records if "queue ETA exceeds patience" in record.getMessage()] == [
            logging.INFO
        ] * len(raised)
        assert {name for name, _value, _unit in collector.metrics} == {MetricName.CORE_LOCK_HOST_ROTATION_COUNT}
        assert "launched no capture" not in str(error)
        assert "all matching hosts remained busy" in str(error)

    def test_e_patience_rotation_through_execute_command_is_transient(self, temp_dir):
        """Gap #1: drive ``QueuePatienceRotation`` THROUGH the real
        ``Host.execute_command``/``get_core_allocation`` (not raised directly in the
        consumer body). The first two attempts call ``execute_command`` -- whose
        ``get_core_allocation`` raises -- and the propagated exception must be treated
        as transient (no host marked failed); a later attempt then succeeds."""
        from test.utils.metrics_collector import MetricName

        num_hosts = 3
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=num_hosts)
        # Seed concrete hosts that exercise the real execute_command ->
        # get_core_allocation propagation path (keyed by the store's aliases).
        self._seed_hosts(manager, _PatienceRotatingHost)
        mock_collector = MagicMock()

        attempted_hosts = []
        successful_host_id = None
        with patch.object(manager, "mark_host_unavailable", wraps=manager.mark_host_unavailable) as mark_failed:
            with closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collective_ranks=1,
                    lnc_config=1,
                    collector=mock_collector,
                    backoff_seconds=0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as host:
                        attempted_hosts.append(host.get_host_id())
                        if len(attempted_hosts) <= 2:
                            # Real production path: the exception originates inside
                            # get_core_allocation and propagates out of execute_command.
                            host.execute_command("cmd", "/tmp", mock_collector, 1, 2)
                        else:
                            successful_host_id = host.get_host_id()

        # The loop advanced past the transient rotations and succeeded.
        assert successful_host_id is not None
        assert len(attempted_hosts) >= 3
        # Transient: no host was marked failed and none excluded.
        assert mark_failed.call_count == 0
        assert manager.get_failed_host_count() == 0
        # The two propagated rotations were recorded as rotation datapoints.
        rotation_values = [
            c.args[1]
            for c in mock_collector.record_metric.call_args_list
            if c.args[0] == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        assert len(rotation_values) == 2
        assert all(v == 1.0 for v in rotation_values)

    def test_f_mixed_patience_and_connection_failures_only_genuine_count_to_cap(self, temp_dir):
        """Gap #2: interleave patience rotations and genuine connection failures in one
        acquisition. Only genuine failures count toward ``connection_failure_cap`` and
        mark hosts failed, while the rotation metric is recorded for ALL non-success
        attempts; termination is the connection-error message, NOT the deadline."""
        from test.utils.exceptions import QueuePatienceRotation
        from test.utils.metrics_collector import MetricName

        connection_failure_cap = 3
        # Enough hosts so genuine-failure exclusions never exhaust the pool.
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=6)
        mock_collector = MagicMock()

        # 2 patience rotations + 3 genuine failures (interleaved). Terminates on the
        # 3rd genuine failure (the cap), so all 5 outcomes are consumed.
        outcomes = ["patience", "oserror", "patience", "oserror", "oserror"]
        idx = {"i": 0}

        with patch.object(manager, "mark_host_unavailable", wraps=manager.mark_host_unavailable) as mark_failed:
            with pytest.raises(InferenceException) as exc_info:
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        connection_failure_cap=connection_failure_cap,
                        backoff_seconds=0,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:  # noqa: F841
                            kind = outcomes[idx["i"]]
                            idx["i"] += 1
                            if kind == "patience":
                                raise QueuePatienceRotation("queue ETA exceeds patience")
                            raise OSError("network unreachable")

        msg = str(exc_info.value)
        assert f"Connection error after {connection_failure_cap} attempts" in msg
        assert "deadline" not in msg.lower()
        # Only the 3 genuine failures marked hosts failed / counted toward the cap.
        assert mark_failed.call_count == connection_failure_cap
        assert manager.get_failed_host_count() == connection_failure_cap
        # All 5 non-success attempts (2 patience + 3 genuine) recorded a rotation datapoint.
        rotation_values = [
            c.args[1]
            for c in mock_collector.record_metric.call_args_list
            if c.args[0] == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        assert len(rotation_values) == len(outcomes)
        assert all(v == 1.0 for v in rotation_values)

    def test_g_patience_branch_sleeps_with_configured_backoff(self, temp_dir):
        """Gap #3: the patience branch must call ``time.sleep(backoff_seconds)`` with the
        configured backoff (guards against a busy-loop if the backoff is removed). Patch
        ``time.sleep`` with a mock and advance ``time.time`` independently so the loop
        still terminates at the deadline."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager_with_hosts(temp_dir, num_hosts=3)
        mock_collector = MagicMock()

        backoff = 5.0
        deadline_seconds = 10.0
        # time.time advances on its own (independent of the mocked sleep) so the
        # wall-clock deadline is reached regardless of whether sleep blocks.
        base = 1_700_000_000.0
        ticks = iter([base + i * 3.0 for i in range(1000)])
        sleep_mock = MagicMock()

        with (
            patch("test.utils.host_management.time.time", lambda: next(ticks)),
            patch("test.utils.host_management.time.sleep", sleep_mock),
        ):
            with pytest.raises(InferenceException) as exc_info:
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        deadline_seconds=deadline_seconds,
                        backoff_seconds=backoff,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:  # noqa: F841
                            raise QueuePatienceRotation("queue ETA exceeds patience")

        assert "deadline" in str(exc_info.value).lower()
        # The patience branch backed off at least once, always with the configured value.
        assert sleep_mock.call_count > 0
        assert all(call.args == (backoff,) for call in sleep_mock.call_args_list)

    def test_h_soft_join_over_patience_rotates_before_upload(self, temp_dir):
        """Integration seam: a soft-join over-patience rotation must propagate out of the
        ``with host_attempt as host:`` body BEFORE ``prepare_host`` (the artifact upload)
        runs, rotate to another host WITHOUT marking any host failed, and be counted as a
        rotation. This mirrors the orchestrator body order
        (``soft_join_queue`` -> ``prepare_host``): if soft-join raises
        ``QueuePatienceRotation``, ``prepare_host`` must never be reached."""
        from test.utils.exceptions import QueuePatienceRotation
        from test.utils.metrics_collector import MetricName

        num_hosts = 2
        manager = self._build_manager_with_hosts(temp_dir, num_hosts=num_hosts)
        mock_collector = MagicMock()

        # Every host's soft_join_queue raises over-patience; prepare_host is a shared spy
        # that must NEVER be called on the rotation path (proves no upload happened).
        prepare_spy = MagicMock(return_value=contextlib.nullcontext())

        def make_host(alias):
            host = MagicMock(get_host_id=MagicMock(return_value=alias))
            host.soft_join_queue.side_effect = QueuePatienceRotation("queue ETA exceeds patience")
            host.prepare_host = prepare_spy
            return host

        self._seed_hosts(manager, make_host)

        fake_time, fake_sleep = self._patched_clock()
        deadline_seconds = 50.0
        backoff = 5.0
        # ~9 rotations before the wall-clock deadline trips.
        expected_min_rotations = int(deadline_seconds / backoff) - 1

        attempted_hosts = []
        with (
            patch("test.utils.host_management.time.time", fake_time),
            patch("test.utils.host_management.time.sleep", fake_sleep),
        ):
            with pytest.raises(InferenceException) as exc_info:
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=1,
                        lnc_config=1,
                        collector=mock_collector,
                        deadline_seconds=deadline_seconds,
                        backoff_seconds=backoff,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:
                            attempted_hosts.append(host.get_host_id())
                            # Mirror the orchestrator body order exactly: soft-join the
                            # FIFO queue BEFORE uploading via prepare_host. soft_join
                            # raises over-patience, so prepare_host must be unreachable.
                            host.soft_join_queue(
                                collector=mock_collector,
                                collective_ranks=1,
                                lnc_config=2,
                            )
                            host.prepare_host(
                                target_directory="/tmp",
                                collector=mock_collector,
                            )

        # (1) The upload was NEVER attempted on the rotation path.
        prepare_spy.assert_not_called()
        # (2) An over-patience rotation is transient, not a host failure.
        assert manager.get_failed_host_count() == 0
        # (3) The rotation metric was recorded exactly once per rotation (each value 1.0).
        rotation_values = [
            c.args[1]
            for c in mock_collector.record_metric.call_args_list
            if c.args[0] == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        rotations = len(attempted_hosts)
        assert rotations >= expected_min_rotations
        assert len(rotation_values) == rotations
        assert all(v == 1.0 for v in rotation_values)
        # (4) Only real pool hosts were attempted and at least one stayed eligible and was
        # re-selected (rotation kept hosts in the pool, no exclusion).
        assert set(attempted_hosts).issubset(set(manager.target_hosts.keys()))
        assert max(attempted_hosts.count(h) for h in set(attempted_hosts)) > 1
        # Distinct deadline termination (not "No available hosts" / connection error).
        msg = str(exc_info.value)
        assert "deadline" in msg.lower()
        assert "No available hosts" not in msg
        assert "Connection error after" not in msg

    def _build_manager_with_mixed_cores(self, temp_dir, host_cores: dict[str, int]):
        """Build a HostManager over a state store whose TRN2 host rows carry the given
        persisted core counts (a heterogeneous pool with an ineligible/too-small host
        alongside eligible ones). SshHost is patched so claimed hosts are alias mocks."""
        target_hosts = [TargetHost(ssh_host=a, host_type=Platforms.TRN2) for a in host_cores]

        def fake_make(alias, **_kwargs):
            return MagicMock(get_host_id=MagicMock(return_value=alias), connection=MagicMock())

        patcher = patch("test.utils.host_management.SshHost", side_effect=fake_make)
        patcher.start()
        self._patchers.append(patcher)
        return HostManager(
            state_store=_initialized_store(temp_dir, target_hosts, cores_by_alias=dict(host_cores)),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )

    def test_rotation_reset_fires_with_ineligible_host_in_pool(self, temp_dir):
        """Heterogeneous pool: two eligible same-size hosts + one too-small
        (ineligible) host. Both eligible hosts must be attempted MORE THAN ONCE
        across rotations -- proving the busy-set reset fired and re-enabled them --
        rather than the loop sticking on one host. Under the OLD all-targets
        comparison the reset can never fire (the too-small host never enters
        ``busy_hosts``), so the loop would re-pick a single host every iteration."""
        from test.utils.exceptions import QueuePatienceRotation

        # big1/big2 eligible (>= 32 needed); small ineligible (8 < 32).
        manager = self._build_manager_with_mixed_cores(temp_dir, {"big1": 64, "big2": 64, "small": 8})
        mock_collector = MagicMock()

        fake_time, fake_sleep = self._patched_clock()
        deadline_seconds = 100.0
        backoff = 5.0

        attempted_hosts = []
        with (
            patch("test.utils.host_management.time.time", fake_time),
            patch("test.utils.host_management.time.sleep", fake_sleep),
        ):
            with pytest.raises(InferenceException):
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=32,
                        lnc_config=1,
                        collector=mock_collector,
                        deadline_seconds=deadline_seconds,
                        backoff_seconds=backoff,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:
                            attempted_hosts.append(host.get_host_id())
                            raise QueuePatienceRotation("queue ETA exceeds patience")

        # The too-small host is never eligible and must never be attempted.
        assert "small" not in attempted_hosts
        # BOTH eligible hosts were attempted more than once: the reset re-enabled
        # them so the fleet kept rotating instead of sticking on a single host.
        assert attempted_hosts.count("big1") > 1
        assert attempted_hosts.count("big2") > 1
        # No merely-busy host was ever marked failed.
        assert manager.get_failed_host_count() == 0

    def test_rotation_reset_ignores_ineligible_hosts(self, temp_dir):
        """Once both eligible hosts are busy, the reset clears ``busy_hosts`` even
        though an ineligible (too-small) host still exists in ``target_hosts`` --
        so the loop keeps rotating between the two eligible hosts until the
        deadline and never attempts the too-small host. Under the OLD all-targets
        comparison this would stick on one host."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager_with_mixed_cores(temp_dir, {"big1": 64, "big2": 64, "small": 8})
        mock_collector = MagicMock()

        fake_time, fake_sleep = self._patched_clock()
        deadline_seconds = 100.0
        backoff = 5.0

        attempted_hosts = []
        with (
            patch("test.utils.host_management.time.time", fake_time),
            patch("test.utils.host_management.time.sleep", fake_sleep),
        ):
            with pytest.raises(InferenceException):
                with closing(
                    manager.get_host_assignment_with_retry(
                        platform_target=Platforms.TRN2,
                        collective_ranks=32,
                        lnc_config=1,
                        collector=mock_collector,
                        deadline_seconds=deadline_seconds,
                        backoff_seconds=backoff,
                    )
                ) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt as host:
                            attempted_hosts.append(host.get_host_id())
                            raise QueuePatienceRotation("queue ETA exceeds patience")

        # The rotation stays entirely within the eligible set...
        assert set(attempted_hosts) == {"big1", "big2"}
        # ...and both eligible hosts get a roughly balanced share, proving the loop
        # re-rotates between them rather than deterministically re-picking one.
        assert attempted_hosts.count("big1") > 1
        assert attempted_hosts.count("big2") > 1


class TestSizeBasedHostRouting:
    """Explicit coverage for size-based host routing: hosts whose physical-core
    capacity is smaller than the requested ``collective_ranks x lnc_config`` are
    filtered out of host assignment so a request is only routed to a host big
    enough to satisfy it."""

    def setup_method(self):
        self._patchers = []

    def teardown_method(self):
        # Reverse order: patches stacked on the same target must be undone LIFO, or the
        # target is left pointing at an intermediate mock instead of the real object.
        for p in reversed(self._patchers):
            p.stop()

    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    def _build_manager(self, temp_dir, host_cores: dict[str, int]):
        """Build a HostManager over a state store whose TRN2 host rows carry the given
        persisted physical-core counts (the single source of truth capacity routing
        ranks by). Host construction is patched so claimed hosts are alias-carrying SshHost mocks."""
        target_hosts = [TargetHost(ssh_host=a, host_type=Platforms.TRN2) for a in host_cores]

        def fake_get_host(manager, alias):
            host = manager.target_hosts.get(alias)
            if host is None:
                host = create_autospec(SshHost, instance=True)
                host.get_host_id.return_value = alias
                manager.target_hosts[alias] = host
            return host

        patcher = patch.object(HostManager, "_get_host", fake_get_host)
        patcher.start()
        self._patchers.append(patcher)
        return HostManager(
            state_store=_initialized_store(temp_dir, target_hosts, cores_by_alias=dict(host_cores)),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )

    def _set_depths(self, manager, depths: dict[str, int]):
        """Directly set per-host work_queue_depth in the store (test seam)."""
        manager.state_store._update(
            lambda state: HostState(
                hosts=[
                    replace(rec, work_queue_depth=depths.get(rec.resolved.ssh_host, rec.work_queue_depth))
                    for rec in state.hosts
                ],
                poisoned=state.poisoned,
            )
        )

    def _depths(self, manager) -> dict[str, int]:
        return {rec.resolved.ssh_host: rec.work_queue_depth for rec in manager.state_store.read().hosts}

    # A whole deployment of four 128-core hosts: 256 logical ranks at LNC2, 512 physical cores.
    GROUP_RANKS = 256
    GROUP_LNC = 2
    GROUP_CORES = 512

    @staticmethod
    def _member(
        alias: str,
        logical_host_id: str,
        rank: int,
        *,
        size: int,
        depth: int = 0,
        cores: int = 128,
        address: str | None = None,
    ) -> HostRecord:
        """Build a ``cores``-core TRN2 HostRecord belonging to multi-node deployment ``logical_host_id``,
        with collective address ``address`` (unknown by default)."""
        resolved = ResolvedHost(
            ssh_host=alias,
            host_type=Platforms.TRN2,
            num_physical_cores=cores,
            logical_host_id=logical_host_id,
            logical_host_rank=rank,
            logical_host_size=size,
            collective_address=address,
        )
        return HostRecord(resolved=resolved, work_queue_depth=depth)

    @staticmethod
    def _deployment_rows(
        name: str, *, prefix: str | None = None, members: int = 4, size: int | None = None, depth: int = 0
    ) -> list[HostRecord]:
        """The first ``members`` hosts (ranks 0, 1, ...) of 128-core deployment ``name``, which has
        ``size`` hosts (default ``members``, so complete). Each has a collective address and is aliased
        ``{prefix}{rank}`` (``prefix`` defaults to ``name`` in lower case)."""
        alias_prefix = name.lower() if prefix is None else prefix
        return [
            TestSizeBasedHostRouting._member(
                f"{alias_prefix}{rank}",
                name,
                rank,
                size=members if size is None else size,
                depth=depth,
                address=f"{alias_prefix}{rank}.peer",
            )
            for rank in range(members)
        ]

    @staticmethod
    def _unaddressed_deployment() -> list[HostRecord]:
        """Deployment L of hosts m0-m3, unable to run multi-node work: m3 has no collective address."""
        return [
            *TestSizeBasedHostRouting._deployment_rows("L", prefix="m", members=3, size=4),
            TestSizeBasedHostRouting._member("m3", "L", 3, size=4),
        ]

    @staticmethod
    def _three_of_four() -> list[HostRecord]:
        return TestSizeBasedHostRouting._deployment_rows("T", members=3, size=4)

    def _group_retry_loop(self, manager):
        """The retry loop for a request that uses a whole deployment."""
        return manager.get_host_assignment_with_retry(
            platform_target=Platforms.TRN2,
            collector=MagicMock(),
            collective_ranks=self.GROUP_RANKS,
            lnc_config=self.GROUP_LNC,
            backoff_seconds=0,
        )

    def test_too_small_host_is_filtered_out(self, temp_dir):
        """A host with fewer physical cores than needed is never selected; the
        only sufficiently large host is returned."""
        manager = self._build_manager(temp_dir, {"small": 4, "big": 64})
        host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=16)
        assert host.get_host_id() == "big"

    def test_boundary_exactly_enough_is_eligible_one_short_is_not(self, temp_dir):
        """A host with exactly the needed core count is eligible; one core short is
        excluded (the filter is ``>=``)."""
        manager = self._build_manager(temp_dir, {"exact": 16, "short": 15})
        host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=16)
        assert host.get_host_id() == "exact"

    def test_all_hosts_too_small_raises_with_size_breakdown(self, temp_dir):
        """When every matching host is too small, the diagnostic distinguishes a
        sizing mismatch from a failure: it reports the requested core count and
        that the hosts are 'too small' (with the largest available), NOT 'unavailable'."""
        manager = self._build_manager(temp_dir, {"h1": 4, "h2": 8})
        with pytest.raises(FleetEmptyError, match="No available hosts") as exc:
            manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=16)
        msg = str(exc.value)
        assert "needing 16 physical cores" in msg
        assert "2 too small" in msg
        assert "largest available 8 cores" in msg
        assert "unavailable" not in msg

    def test_all_hosts_unavailable_raises_with_unavailable_breakdown(self, temp_dir):
        """When every matching, large-enough host has been marked unavailable, the
        diagnostic reports them as 'unavailable' and NOT as a sizing problem."""
        manager = self._build_manager(temp_dir, {"h1": 64, "h2": 64})
        manager.mark_host_unavailable("h1")
        manager.mark_host_unavailable("h2")
        with pytest.raises(FleetEmptyError, match="No available hosts") as exc:
            manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=16)
        msg = str(exc.value)
        assert "2 unavailable" in msg
        assert "too small" not in msg

    def test_mixed_unavailable_and_too_small_breakdown(self, temp_dir):
        """A pool where one host is unavailable and another is too small reports BOTH
        reasons distinctly rather than collapsing to a single cause."""
        manager = self._build_manager(temp_dir, {"down": 64, "tiny": 4})
        manager.mark_host_unavailable("down")
        with pytest.raises(FleetEmptyError, match="No available hosts") as exc:
            manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=16)
        msg = str(exc.value)
        assert "1 unavailable" in msg
        assert "1 too small" in msg

    def test_no_matching_platform_raises_distinct_message(self, temp_dir):
        """When no host of the requested platform exists, the diagnostic says the
        type is absent from the pool -- not that hosts were unavailable or too small."""
        manager = self._build_manager(temp_dir, {"h1": 64})
        with pytest.raises(FleetEmptyError, match="no host of platform trn1 exists") as exc:
            manager.__get_host_assignment__(Platforms.TRN1, num_of_physical_cores_needed=16)
        msg = str(exc.value)
        assert "unavailable" not in msg
        assert "too small" not in msg

    def test_retry_routes_using_ranks_times_lnc_requirement(self, temp_dir):
        """``get_host_assignment_with_retry`` derives the requirement as
        ``collective_ranks * lnc_config`` (8 * 2 = 16) and routes only to a host
        large enough; the 8-core host is excluded."""
        manager = self._build_manager(temp_dir, {"small": 8, "big": 64})
        mock_collector = MagicMock()

        chosen = []
        with closing(
            manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=mock_collector,
                collective_ranks=8,
                lnc_config=2,
                backoff_seconds=0,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    chosen.append(host.get_host_id())
        assert chosen == ["big"]

    def test_retry_lnc1_only_multiplies_by_one(self, temp_dir):
        """With lnc1 the requirement equals ``collective_ranks``; a host with that
        exact count is eligible."""
        manager = self._build_manager(temp_dir, {"small": 3, "exact": 4})
        mock_collector = MagicMock()

        chosen = []
        with closing(
            manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=mock_collector,
                collective_ranks=4,
                lnc_config=1,
                backoff_seconds=0,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    chosen.append(host.get_host_id())
        assert chosen == ["exact"]

    def test_assignment_and_release_account_for_full_core_count(self, temp_dir):
        """Assignment adds the requested physical-core count to the host's queue
        depth (proportional load, not a flat +1), and ``release_host`` subtracts
        exactly that amount."""
        manager = self._build_manager(temp_dir, {"big": 64})
        needed = 16

        host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=needed)
        assert self._depths(manager)["big"] == needed

        manager.release_host(host, needed)
        assert self._depths(manager)["big"] == 0

    def test_retry_releases_exactly_the_claimed_members(self, temp_dir):
        """A multi-node claim is released from the members it reserved, even if another host joins the
        same deployment while the attempt is held."""
        manager = self._build_manager(temp_dir, {})
        owner = OwnerHostStateStore(temp_dir)
        owner._update(lambda state: HostState(hosts=self._deployment_rows("L", prefix="m")))

        chosen = []
        with closing(self._group_retry_loop(manager)) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    chosen.append(host.get_host_id())
                    assert self._depths(manager) == dict.fromkeys(("m0", "m1", "m2", "m3"), self.GROUP_CORES)
                    owner._update(
                        lambda state: replace(state, hosts=[*state.hosts, self._member("m4", "L", 4, size=4, depth=64)])
                    )
        assert chosen == ["m0"]
        assert self._depths(manager) == {"m0": 0, "m1": 0, "m2": 0, "m3": 0, "m4": 64}

    def test_retry_releases_claim_when_host_construction_fails(self, temp_dir):
        """A claim is released even when building the host connection for it fails."""
        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(lambda state: HostState(hosts=self._deployment_rows("L", prefix="m")))

        with patch.object(HostManager, "_get_host", side_effect=ValueError("bad host config")):
            with pytest.raises(ValueError, match="bad host config"):
                with closing(self._group_retry_loop(manager)) as host_generator:
                    for host_attempt in host_generator:
                        with host_attempt:
                            pass
        assert self._depths(manager) == {"m0": 0, "m1": 0, "m2": 0, "m3": 0}

    def test_patience_rotation_excludes_busy_multinode_group(self, temp_dir):
        """A busy multi-node group is excluded from the next pick, and the busy set resets once
        every eligible group has been tried, so rotation alternates between the groups."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager(temp_dir, {})
        # B's seeded depth of 1 makes A the strict first pick whenever neither group is excluded;
        # each attempt's claim is released before the next pick, so it never affects the order.
        hosts = [*self._deployment_rows("A"), *self._deployment_rows("B", depth=1)]
        seeded = {rec.resolved.ssh_host: rec.work_queue_depth for rec in hosts}
        OwnerHostStateStore(temp_dir)._update(lambda state: HostState(hosts=hosts))

        chosen = []
        with closing(self._group_retry_loop(manager)) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as host:
                    chosen.append(host.get_host_id())
                    if len(chosen) <= 3:
                        raise QueuePatienceRotation("queue ETA exceeds patience")
        assert chosen == ["a0", "b0", "a0", "b0"]
        assert self._depths(manager) == seeded

    def test_retry_propagates_lnc_through_claim_and_rotation(self, temp_dir):
        """Deployments run only at LNC2, so the claim and the rotation's eligibility query both need
        the caller's LNC. With it, rotation alternates V, W, V, W. Dropping it from the claim rejects
        every deployment at once; dropping it from the eligibility query empties the eligible set, so
        the busy set is discarded after every rotation and the claim re-picks the less busy V."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(
            lambda state: HostState(hosts=[*self._deployment_rows("V", depth=1), *self._deployment_rows("W", depth=2)])
        )
        store = manager.state_store
        chosen = []
        with (
            patch.object(store, "eligible_host_aliases", wraps=store.eligible_host_aliases) as eligible,
            closing(self._group_retry_loop(manager)) as host_generator,
        ):
            for host_attempt in host_generator:
                with host_attempt as host:
                    chosen.append(host.get_host_id())
                    if len(chosen) <= 3:
                        raise QueuePatienceRotation("queue ETA exceeds patience")
        assert chosen == ["v0", "w0", "v0", "w0"]
        # The forwarded LNC is the caller's (one argument pin; the selection above is the behaviour).
        assert {call.kwargs["lnc_config"] for call in eligible.call_args_list} == {self.GROUP_LNC}

    def test_retry_reports_an_incomplete_deployment_as_unclaimable(self, temp_dir):
        """A deployment still missing a host is not a confirmed incompatibility: without recoverable
        hosts the claim fails as for any unclaimable pool, naming the missing hosts."""
        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(lambda state: HostState(hosts=self._three_of_four()))
        with pytest.raises(FleetEmptyError, match=r"1 incomplete \(3 of 4 hosts in the pool\)") as exc:
            with closing(self._group_retry_loop(manager)) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt:
                        pass
        assert not isinstance(exc.value, IncompatibleDeploymentsError)
        assert self._depths(manager) == {"t0": 0, "t1": 0, "t2": 0}

    @pytest.mark.parametrize("hosts_recoverable", [False, True], ids=["fixed_pool", "recoverable_pool"])
    def test_claim_fails_fast_when_every_deployment_is_incompatible(self, temp_dir, hosts_recoverable):
        """With every deployment confirmed unable to run the request, the claim fails at once with each
        deployment's reason instead of waiting for capacity that could not help."""
        manager = self._build_manager(temp_dir, {})
        manager.hosts_recoverable = hosts_recoverable
        OwnerHostStateStore(temp_dir)._update(
            lambda state: HostState(hosts=[*self._unaddressed_deployment(), *self._deployment_rows("K", members=2)])
        )
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", clock.sleep),
            pytest.raises(IncompatibleDeploymentsError) as exc,
        ):
            manager._claim_unit(Platforms.TRN2, self.GROUP_CORES, lnc_config=self.GROUP_LNC)
        assert set(exc.value.reasons) == {"L", "K"}
        assert "no collective address is recorded for m3" in exc.value.reasons["L"]
        assert clock.sleeps == []
        assert set(self._depths(manager).values()) == {0}

    def test_recoverable_wait_fails_fast_once_its_deployment_proves_incompatible(self, temp_dir):
        """The recoverable wait keeps polling an incomplete deployment; when its last host joins
        without a collective address, the next poll fails with that reason instead of waiting out
        the deadline."""
        manager = self._build_manager(temp_dir, {})
        manager.hosts_recoverable = True
        owner = OwnerHostStateStore(temp_dir)
        owner._update(lambda state: HostState(hosts=self._deployment_rows("L", prefix="m", members=3, size=4)))
        clock = _RecordingClock(start=_REALISTIC_EPOCH)

        def sleep(seconds: float) -> None:
            clock.sleep(seconds)
            if len(clock.sleeps) == 1:
                owner._update(lambda s: replace(s, hosts=[*s.hosts, self._member("m3", "L", 3, size=4)]))

        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", sleep),
            pytest.raises(IncompatibleDeploymentsError, match="no collective address is recorded for m3"),
        ):
            manager._claim_unit(Platforms.TRN2, self.GROUP_CORES, lnc_config=self.GROUP_LNC)
        assert clock.sleeps == [manager._RECOVERABLE_CLAIM_POLL_SECONDS]
        assert set(self._depths(manager).values()) == {0}

    def test_retry_loop_fails_fast_without_marking_hosts_unavailable(self, temp_dir):
        """Through the retry loop the failure is terminal: nothing is attempted, slept on, marked
        unavailable or left reserved."""
        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(lambda state: HostState(hosts=self._unaddressed_deployment()))
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        attempts = []
        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", clock.sleep),
            pytest.raises(IncompatibleDeploymentsError, match="deployment L"),
        ):
            with closing(self._group_retry_loop(manager)) as host_generator:
                for host_attempt in host_generator:
                    attempts.append(host_attempt)
                    break
        assert attempts == []
        assert clock.sleeps == []
        rows = manager.state_store.read().hosts
        assert [(rec.available, rec.work_queue_depth) for rec in rows] == [(True, 0)] * 4

    def test_recoverable_wait_claims_a_deployment_once_its_last_host_joins(self, temp_dir):
        """An incomplete deployment keeps the recoverable wait polling with the caller's LNC, and is
        claimed once its last host joins (at another LNC the wait would fail at once)."""
        manager = self._build_manager(temp_dir, {})
        manager.hosts_recoverable = True
        owner = OwnerHostStateStore(temp_dir)
        owner._update(lambda state: HostState(hosts=self._deployment_rows("V", members=3, size=4, depth=1)))
        clock = _RecordingClock(start=_REALISTIC_EPOCH)

        def sleep(seconds: float) -> None:
            clock.sleep(seconds)
            if len(clock.sleeps) == 1:
                owner._update(lambda s: replace(s, hosts=[*s.hosts, *self._deployment_rows("V", depth=1)[3:]]))

        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", sleep),
        ):
            unit = manager._claim_unit(Platforms.TRN2, self.GROUP_CORES, lnc_config=self.GROUP_LNC)
        assert unit.member_ids == ("v0", "v1", "v2", "v3")
        assert clock.sleeps == [manager._RECOVERABLE_CLAIM_POLL_SECONDS]
        assert self._depths(manager) == dict.fromkeys(("v0", "v1", "v2", "v3"), 1 + self.GROUP_CORES)

    def test_recoverable_timeout_explains_an_incomplete_deployment(self, temp_dir):
        """A wait that never completes names the placement reason, not only a stalled re-resolver."""
        manager = self._build_manager(temp_dir, {})
        manager.hosts_recoverable = True
        manager._RECOVERABLE_CLAIM_DEADLINE_SECONDS = 0
        OwnerHostStateStore(temp_dir)._update(lambda state: HostState(hosts=self._three_of_four()))
        with pytest.raises(TimeoutException, match=r"1 incomplete \(3 of 4 hosts in the pool\)"):
            manager._claim_unit(Platforms.TRN2, self.GROUP_CORES, lnc_config=self.GROUP_LNC)
        assert self._depths(manager) == {"t0": 0, "t1": 0, "t2": 0}

    def _record_patience_rotation_flags(self, manager, rotations: int) -> list[tuple[str, bool]]:
        """Run the retry loop, rotating on patience ``rotations`` times; return each attempt's
        (target id, rotate_on_patience)."""
        from test.utils.exceptions import QueuePatienceRotation

        real_get_target = manager._get_target
        flags: list[tuple[str, bool]] = []

        def get_target(unit, *, rotate_on_patience=True):
            flags.append((unit.host_id, rotate_on_patience))
            return real_get_target(unit, rotate_on_patience=rotate_on_patience)

        with patch.object(manager, "_get_target", side_effect=get_target):
            with closing(self._group_retry_loop(manager)) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt:
                        if len(flags) <= rotations:
                            raise QueuePatienceRotation("queue ETA exceeds patience")
        return flags

    def test_sole_deployment_joins_without_patience_rotation(self, temp_dir):
        """With no other eligible unit, a group never rotates on patience: it would re-pick itself."""
        manager = self._deployment_manager(temp_dir)
        assert self._record_patience_rotation_flags(manager, rotations=0) == [("m0", False)]

    def test_group_rotates_on_patience_only_while_another_unit_is_untried(self, temp_dir):
        """The first group rotates to the untried one; the last untried group joins. After a full
        sweep the busy set resets, so the next pass rotates once more before joining."""
        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(
            lambda state: HostState(hosts=[*self._deployment_rows("A"), *self._deployment_rows("B", depth=1)])
        )
        flags = self._record_patience_rotation_flags(manager, rotations=2)
        assert flags == [("a0", True), ("b0", False), ("a0", True)]

    def test_a_group_withdrawn_behind_a_lease_rotates_at_once_while_another_unit_is_untried(self, temp_dir):
        """Deployment A withdraws, naming 1000 s on as the earliest a retry on it could commit, while a member waits
        behind another caller's lease: B is untried, so the retry loop claims it at once, without backing off. B then
        withdraws the same way, naming 500 s on, and no eligible unit is left untried: the loop releases its claim,
        backs off until then, holding none, records how long, and only then claims again."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(
            lambda state: HostState(hosts=[*self._deployment_rows("A"), *self._deployment_rows("B", depth=1)])
        )
        seeded = self._depths(manager)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        collector = _RecordingCollector()
        # How long each sleep was, and the claims the host store held as it began.
        sleeps: list[tuple[float, dict[str, int]]] = []

        def sleep(seconds: float) -> None:
            sleeps.append((seconds, self._depths(manager)))
            clock.sleep(seconds)

        claims: list[tuple[str, float]] = []
        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", sleep),
            closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collector=collector,
                    collective_ranks=self.GROUP_RANKS,
                    lnc_config=self.GROUP_LNC,
                    backoff_seconds=0,
                )
            ) as host_generator,
        ):
            for host_attempt in host_generator:
                with host_attempt as host:
                    claims.append((host.get_host_id(), clock.time()))
                    if len(claims) == 1:
                        raise QueuePatienceRotation("A withdrew", retry_not_before=clock.time() + 1000)
                    if len(claims) == 2:
                        raise QueuePatienceRotation("B withdrew", retry_not_before=clock.time() + 500)

        assert claims == [("a0", _REALISTIC_EPOCH), ("b0", _REALISTIC_EPOCH), ("a0", _REALISTIC_EPOCH + 500)]
        # The rotation to B slept only the configured backoff; the one after B backed off holding no claim.
        assert [seconds for seconds, _ in sleeps] == [0, 500]
        assert sleeps[1][1] == seeded
        assert _recorded(collector, MetricName.GROUP_LEASE_BACKOFF_TIME) == [500]
        assert _recorded(collector, MetricName.CORE_LOCK_HOST_ROTATION_COUNT) == [1.0, 1.0]

    def test_a_group_withdrawn_behind_a_lease_once_it_is_no_longer_eligible_backs_off_as_after_any_busy_queue(
        self, temp_dir
    ):
        """Deployment A's queue is busy, so the retry loop rotates to B, the last untried unit. One of B's hosts is
        marked unavailable while B's attempt runs, and B then withdraws naming 1000 s on as the earliest a retry on it
        could commit. B is no longer eligible, so no retry on it is waited for: the loop backs off as after any busy
        queue and claims A again at once."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(
            lambda state: HostState(hosts=[*self._deployment_rows("A"), *self._deployment_rows("B", depth=1)])
        )
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        collector = _RecordingCollector()
        sleeps: list[float] = []

        def sleep(seconds: float) -> None:
            sleeps.append(seconds)
            clock.sleep(seconds)

        claims: list[tuple[str, float]] = []
        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", sleep),
            closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collector=collector,
                    collective_ranks=self.GROUP_RANKS,
                    lnc_config=self.GROUP_LNC,
                    backoff_seconds=0,
                )
            ) as host_generator,
        ):
            for host_attempt in host_generator:
                with host_attempt as host:
                    claims.append((host.get_host_id(), clock.time()))
                    if len(claims) == 1:
                        raise QueuePatienceRotation("A busy")
                    if len(claims) == 2:
                        manager.mark_host_unavailable("b1")
                        raise QueuePatienceRotation("B withdrew", retry_not_before=clock.time() + 1000)

        assert claims == [("a0", _REALISTIC_EPOCH), ("b0", _REALISTIC_EPOCH), ("a0", _REALISTIC_EPOCH)]
        assert sleeps == [0, 0]
        assert _recorded(collector, MetricName.GROUP_LEASE_BACKOFF_TIME) == []

    def _deployment_manager(self, temp_dir):
        manager = self._build_manager(temp_dir, {})
        OwnerHostStateStore(temp_dir)._update(
            lambda state: HostState(hosts=list(reversed(self._deployment_rows("L", prefix="m"))))
        )
        return manager

    def test_get_target_rejects_non_ssh_member(self, temp_dir):
        manager = self._build_manager(temp_dir, {})
        manager.target_hosts["m1"] = MagicMock(spec=LocalHost)
        group_unit = HostGroup(members=(self._member("m0", "L", 0, size=2), self._member("m1", "L", 1, size=2)))
        with pytest.raises(TypeError, match="m1"):
            manager._get_target(group_unit)

    def test_retry_marks_tagged_member_unavailable_not_primary(self, temp_dir):
        """A failure tagged with a member id marks that member unavailable, leaves the primary
        available, and the error history names the member."""
        manager = self._deployment_manager(temp_dir)
        error = OSError("connection reset")
        error.failed_host_id = "m1"  # ty: ignore[unresolved-attribute]
        with pytest.raises(InferenceException) as exc:
            with closing(self._group_retry_loop(manager)) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt:
                        raise error
        available = {rec.resolved.ssh_host: rec.available for rec in manager.state_store.read().hosts}
        assert available == {"m0": True, "m1": False, "m2": True, "m3": True}
        assert "m1: OSError: connection reset" in str(exc.value)

    def test_tagged_member_failure_clears_busy_primary(self, temp_dir):
        """After a busy group fails on a tagged member, its primary is no longer deprioritized."""
        from test.utils.exceptions import QueuePatienceRotation

        manager = self._build_manager(temp_dir, {})
        owner = OwnerHostStateStore(temp_dir)
        # L's lower depth makes it the first pick whenever it is not deprioritized.
        owner._update(
            lambda state: HostState(
                hosts=[*self._deployment_rows("L", prefix="m"), *self._deployment_rows("K", depth=1)]
            )
        )

        def set_available(aliases: set[str], available: bool) -> None:
            owner._update(
                lambda state: replace(
                    state,
                    hosts=[
                        replace(rec, available=available) if rec.resolved.ssh_host in aliases else rec
                        for rec in state.hosts
                    ],
                )
            )

        real_claim = manager.state_store.claim_least_busy
        excludes: list[set[str]] = []

        def claim(platform, cores, exclude=None, **kwargs):
            excludes.append(set(exclude or ()))
            if len(excludes) == 2:
                # K drops out after L rotated, so L is the only eligible pick despite being busy.
                set_available({"k0"}, False)
            elif len(excludes) == 3:
                # Both hosts come back before the next pick.
                set_available({"k0", "m1"}, True)
            return real_claim(platform, cores, exclude=exclude, **kwargs)

        error = OSError("connection reset")
        error.failed_host_id = "m1"  # ty: ignore[unresolved-attribute]
        chosen = []
        with patch.object(manager.state_store, "claim_least_busy", side_effect=claim):
            with closing(self._group_retry_loop(manager)) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as host:
                        chosen.append(host.get_host_id())
                        if len(chosen) == 1:
                            raise QueuePatienceRotation("queue ETA exceeds patience")
                        if len(chosen) == 2:
                            raise error
        assert excludes == [set(), {"m0"}, set()]
        assert chosen == ["m0", "m0", "m0"]

    def test_pick_prefers_lower_load_ratio_not_absolute_depth(self, temp_dir):
        """Selection picks the single least-loaded host by load ratio
        (``work_queue_depth / num_physical_cores``), not by absolute queue depth:
        a large host carrying a higher absolute depth but a lower ratio wins over a
        small host with a lower absolute depth but a higher ratio."""
        manager = self._build_manager(temp_dir, {"big1": 64, "big2": 64, "big3": 64, "small": 8})
        # big hosts: depth 32 -> ratio 0.5; small: depth 8 -> ratio 1.0. The bigs carry
        # MORE absolute work yet a LOWER ratio, so the ratio (not absolute depth) must win.
        self._set_depths(manager, {"big1": 32, "big2": 32, "big3": 32, "small": 8})

        host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=1)
        assert host.get_host_id() != "small"
        assert host.get_host_id() in {"big1", "big2", "big3"}
        # Deterministic: identical state resolves to the same host on repeat (no randomness).
        manager.release_host(host, 1)
        again = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=1)
        assert again.get_host_id() == host.get_host_id()

    def test_assignments_spread_in_proportion_to_capacity(self, temp_dir):
        """Repeated single-core assignments drain a large host proportionally more than a
        small one: with a 128-core and an 8-core host (16:1 capacity) the 128-core host
        receives ~16x the work -- its share of total capacity."""
        manager = self._build_manager(temp_dir, {"big": 128, "small": 8})
        counts = {"big": 0, "small": 0}
        for _ in range(136):  # one full capacity sweep (128 + 8)
            host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=1)
            counts[host.get_host_id()] += 1
        # big holds 128/136 = 94% of capacity -> it must absorb the large majority.
        assert counts["big"] > counts["small"] * 10
        # small still gets a fair, capacity-proportional (non-zero) slice.
        assert counts["small"] > 0

    def test_selection_spreads_across_tied_hosts_over_runs(self, temp_dir):
        """A pure tie (equal-size hosts all at depth 0, as right after startup) must NOT
        always resolve to the same host: initialize() shuffles the append order that the
        ranking falls back on, so first-claim load spreads across independent runs instead
        of hammering the first-listed host. Ranking itself is still deterministic once
        loads/capacities differ (see the capacity-proportional and release tests)."""
        picks = set()
        for _ in range(30):
            # Each iteration uses its own store dir so every run starts from identical
            # (fresh) tied state — the only variable is initialize()'s shuffle.
            with tempfile.TemporaryDirectory() as iter_dir:
                manager = self._build_manager(iter_dir, {"a": 64, "b": 64, "c": 64})
                host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=1)
                picks.add(host.get_host_id())
        # Over 30 runs across 3 hosts, a single-host result is astronomically unlikely
        # (3 * (1/3)^30) unless the shuffle regressed. All picks stay within the pool.
        assert len(picks) > 1, "tied-host selection should spread across runs, not pin to one host"
        assert picks <= {"a", "b", "c"}

    def test_idle_small_does_not_steal_from_spare_big(self, temp_dir):
        """An idle small host must NOT act as a "ratio-0 magnet". Ranking by the
        POST-placement load ratio, an idle 8-core host (post-ratio (0+2)/8=0.25)
        loses to a 128-core host already holding 6 cores (post-ratio
        (6+2)/128=0.0625), because the big host still has proportionally more
        headroom."""
        manager = self._build_manager(temp_dir, {"small": 8, "big": 128})
        self._set_depths(manager, {"big": 6, "small": 0})

        host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=2)
        assert host.get_host_id() == "big"

    def test_small_is_selected_once_big_is_sufficiently_loaded(self, temp_dir):
        """Smalls are not starved outright: once the big host is heavily loaded its
        post-placement ratio climbs past the small's, so the small host wins. Big at
        depth 120/128 -> post (120+2)/128=0.953 loses to small 0 -> (0+2)/8=0.25."""
        manager = self._build_manager(temp_dir, {"small": 8, "big": 128})
        self._set_depths(manager, {"big": 120, "small": 0})

        host = manager.__get_host_assignment__(Platforms.TRN2, num_of_physical_cores_needed=2)
        assert host.get_host_id() == "small"


class TestUniqueRemoteDirName:
    """The remote work directory is unique per client (16 random hex), bounded by NAME_MAX,
    and fails loudly for a test name that cannot take the suffix."""

    def test_16_hex_suffix(self):
        assert re.fullmatch(r"out-test_short_[0-9a-f]{16}", unique_remote_dir_name("out-test_short"))

    def test_two_calls_differ_even_in_the_same_process(self):
        # Two sandboxed clients share os.getpid(); the suffix must not depend on it.
        assert unique_remote_dir_name("out-test_short") != unique_remote_dir_name("out-test_short")

    def test_longest_possible_local_name_fits(self):
        # construct_test_output_directory_name caps the local name at 200 characters;
        # the L0-separation path appends "_l0_separated". Both must take the suffix.
        base = "x" * 200 + "_l0_separated"
        assert len(unique_remote_dir_name(base).encode()) <= 255

    def test_exactly_at_name_max(self):
        base = "x" * (255 - 1 - 16)
        assert len(unique_remote_dir_name(base).encode()) == 255

    def test_fails_when_suffix_does_not_fit(self):
        base = "x" * (255 - 16)  # one byte too many for "_" + 16 hex
        with pytest.raises(ValueError, match="Test name is too long") as e:
            unique_remote_dir_name(base)
        assert base in str(e.value) and "255" in str(e.value)

    def test_name_max_counts_bytes_not_characters(self):
        base = "\u00e9" * 120  # 120 characters but 240 bytes: no room for the suffix
        with pytest.raises(ValueError, match="Test name is too long"):
            unique_remote_dir_name(base)

    def test_prepare_host_uses_the_unique_name(self, tmp_path):
        host = _make_ssh_host(tmp_path)
        remote_dir = MagicMock()
        host._comm = MagicMock()
        host._comm.directory.return_value = remote_dir
        with patch.object(host, "__install_prerequisites__"):
            local = tmp_path / "out-test_some_case"
            local.mkdir()
            with host.prepare_host(str(local), MagicMock()) as remote_full_path:
                pass
        assert re.fullmatch(r"/tmp/neuronx-cc/tests/out-test_some_case_[0-9a-f]{16}", remote_full_path)
        assert "_pid" not in remote_full_path
        remote_dir.upload.assert_called_once()
        remote_dir.cleanup.assert_called_once()


class TestSshHostTotalPhysicalCores:
    """Explicit coverage for SshHost.get_total_physical_cores(): physical cores =
    sum over devices of ``len(neuroncore_ids) * logical_neuroncore_config``,
    computed once and cached."""

    def test_sums_cores_across_devices(self, tmp_path):
        host = _make_ssh_host(tmp_path)
        host._total_physical_cores = None  # force a fresh computation
        devices = [_make_mock_device([0, 1, 2, 3], lnc_config=2), _make_mock_device([0, 1], lnc_config=2)]
        with patch.object(host, "get_neuron_device_info", return_value=devices) as mock_info:
            # (4 cores * lnc2) + (2 cores * lnc2) = 8 + 4 = 12
            assert host.get_total_physical_cores() == 12
            mock_info.assert_called_once()

    def test_lnc1_devices(self, tmp_path):
        host = _make_ssh_host(tmp_path)
        host._total_physical_cores = None
        devices = [_make_mock_device([0, 1, 2, 3], lnc_config=1)]
        with patch.object(host, "get_neuron_device_info", return_value=devices):
            assert host.get_total_physical_cores() == 4

    def test_result_is_cached(self, tmp_path):
        """A second call reuses the cached value and does not re-query devices."""
        host = _make_ssh_host(tmp_path)
        host._total_physical_cores = None
        devices = [_make_mock_device([0, 1, 2, 3], lnc_config=2)]
        with patch.object(host, "get_neuron_device_info", return_value=devices) as mock_info:
            first = host.get_total_physical_cores()
            second = host.get_total_physical_cores()
        assert first == second == 8
        mock_info.assert_called_once()


SAMPLE_NEURON_LS_OUTPUT = json.dumps(
    [
        {
            "neuron_device": 0,
            "bdf": "00:1e.0",
            "cpu_affinity": "0-3",
            "numa_node": "0",
            "connected_to": None,
            "nc_count": 2,
            "memory_size": 34359738368,
            "neuroncore_ids": [0, 1],
            "neuron_processes": [],
            "instance_type": "trn2.48xlarge",
        }
    ]
)


# --output-format json carries instance_type once under instance_info, not on each device.
SAMPLE_NEURON_LS_INSTANCE_OUTPUT = json.dumps(
    {
        "instance_info": {
            "instance_type": "trn3-dev1.48xlarge",
            "instance_id": "i-05aa9dd8c8eba4ae4",
            "logical_neuroncore_config": 2,
            "ultraserver_info": {"ultraserver_id": "456", "ultraserver_size": 4, "ultraserver_instance_index": 2},
        },
        "devices": [
            {k: v for k, v in device.items() if k != "instance_type"} for device in json.loads(SAMPLE_NEURON_LS_OUTPUT)
        ],
    }
)


class TestLocalNeuronLsFlagFallback:
    """Most hosts run a neuron-ls that predates --output-format and exits non-zero on it, so the
    local invocation must retry with the legacy flag before giving up."""

    def setup_method(self):
        _run_neuron_ls.cache_clear()

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_uses_the_new_flag_when_supported(self, mock_run, _mock_isfile):
        mock_run.return_value = MagicMock(returncode=0, stdout=SAMPLE_NEURON_LS_INSTANCE_OUTPUT)
        devices = _run_neuron_ls("/opt/aws/neuron/bin")
        assert devices is not None and [d.neuron_device for d in devices] == [0]
        mock_run.assert_called_once()
        assert mock_run.call_args.args[0][1:] == ["--output-format", "json"]

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_falls_back_to_the_legacy_flag(self, mock_run, _mock_isfile):
        mock_run.side_effect = [
            MagicMock(returncode=2, stdout=""),  # older neuron-ls rejects --output-format
            MagicMock(returncode=0, stdout=SAMPLE_NEURON_LS_OUTPUT),
        ]
        devices = _run_neuron_ls("/opt/aws/neuron/bin")
        assert devices is not None and [d.neuron_device for d in devices] == [0]
        assert [c.args[0][1:] for c in mock_run.call_args_list] == [["--output-format", "json"], ["--json-output"]]

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_returns_none_when_no_flag_is_supported(self, mock_run, _mock_isfile):
        mock_run.return_value = MagicMock(returncode=2, stdout="")
        assert _run_neuron_ls("/opt/aws/neuron/bin") is None
        assert mock_run.call_count == 2

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_detects_devices_from_the_instance_format(self, mock_run, _mock_isfile):
        mock_run.return_value = MagicMock(returncode=0, stdout=SAMPLE_NEURON_LS_INSTANCE_OUTPUT)
        assert detect_local_neuron_devices("/opt/aws/neuron/bin") is True

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_new_flag_answer_behind_warning_lines_is_used(self, mock_run, _mock_isfile):
        # Leading WARNING: lines (CRLF ends) before the JSON are skipped, so the new format's
        # answer is taken without the legacy flag.
        stdout = "WARNING: a CPU warning\r\n" + SAMPLE_NEURON_LS_INSTANCE_OUTPUT.replace("\n", "\r\n")
        mock_run.return_value = MagicMock(returncode=0, stdout=stdout)
        devices = _run_neuron_ls("/opt/aws/neuron/bin")
        assert devices is not None and [d.neuron_device for d in devices] == [0]
        mock_run.assert_called_once()


class TestDetectLocalPlatform:
    """The local platform comes from instance_type, which the two neuron-ls formats place differently."""

    def setup_method(self):
        _run_neuron_ls.cache_clear()

    @pytest.mark.parametrize(
        "stdout,expected",
        [
            (SAMPLE_NEURON_LS_OUTPUT, Platforms.TRN2),  # legacy: per-device instance_type
            (SAMPLE_NEURON_LS_INSTANCE_OUTPUT, Platforms.TRN3),  # structured: instance_info only
        ],
    )
    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_detects_platform_in_either_format(self, mock_run, _mock_isfile, stdout, expected):
        mock_run.return_value = MagicMock(returncode=0, stdout=stdout)
        assert detect_local_platform("/opt/aws/neuron/bin") == expected

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_unknown_instance_type_yields_none(self, mock_run, _mock_isfile):
        stdout = json.dumps(
            {
                "instance_info": {"instance_type": "inf2.48xlarge"},
                "devices": json.loads(SAMPLE_NEURON_LS_INSTANCE_OUTPUT)["devices"],
            }
        )
        mock_run.return_value = MagicMock(returncode=0, stdout=stdout)
        assert detect_local_platform("/opt/aws/neuron/bin") is None


class TestDetectLocalNeuronDevices:
    """Tests for detect_local_neuron_devices()."""

    def setup_method(self):
        # Clear lru_cache between tests so each test gets a fresh call
        _run_neuron_ls.cache_clear()

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_returns_true_when_devices_found(self, mock_run, _mock_isfile):
        mock_run.return_value = MagicMock(returncode=0, stdout=SAMPLE_NEURON_LS_OUTPUT)
        assert detect_local_neuron_devices("/opt/aws/neuron/bin") is True

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_returns_false_when_no_devices(self, mock_run, _mock_isfile):
        mock_run.return_value = MagicMock(returncode=0, stdout="[]")
        assert detect_local_neuron_devices("/opt/aws/neuron/bin") is False

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_returns_false_when_neuron_ls_not_installed(self, mock_run, _mock_isfile):
        mock_run.side_effect = FileNotFoundError("neuron-ls not found")
        assert detect_local_neuron_devices("/opt/aws/neuron/bin") is False

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_returns_false_on_timeout(self, mock_run, _mock_isfile):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="neuron-ls", timeout=10)
        assert detect_local_neuron_devices("/opt/aws/neuron/bin") is False

    @patch("test.utils.host_management.os.path.isfile", return_value=True)
    @patch("test.utils.host_management.subprocess.run")
    def test_returns_false_on_nonzero_exit(self, mock_run, _mock_isfile):
        mock_run.return_value = MagicMock(returncode=1, stdout="")
        assert detect_local_neuron_devices("/opt/aws/neuron/bin") is False

    def test_returns_false_when_binary_missing(self):
        """Binary check should short-circuit without spawning subprocess."""
        with patch("test.utils.host_management.os.path.isfile", return_value=False):
            assert detect_local_neuron_devices("/nonexistent/path") is False


class TestTemporaryRandomSeed:
    """Tests for the temporary_random_seed context manager."""

    def setup_method(self) -> None:
        """Set a deterministic seed before each test."""
        random.seed(42)

    def teardown_method(self) -> None:
        """Reseed from system entropy so tests don't leak deterministic state."""
        random.seed()

    def test_restores_original_state(self) -> None:
        """RNG state before and after the context manager should be identical."""
        state_before = random.getstate()
        with temporary_random_seed(999):
            random.random()
        assert random.getstate() == state_before

    def test_choice_deterministic_with_same_seed(self) -> None:
        """Same temporary seed produces the same random.choice result."""
        items = ["host_a", "host_b", "host_c"]

        with temporary_random_seed(123):
            first = random.choice(items)

        with temporary_random_seed(123):
            second = random.choice(items)

        assert first == second

    def test_outer_sequence_unchanged_with_choice(self) -> None:
        """random.choice inside the context manager should not alter the outer RNG sequence."""
        expected_next = random.choice(["a", "b", "c"])

        random.seed(42)
        with temporary_random_seed(999):
            random.choice(["a", "b", "c"])
        assert random.choice(["a", "b", "c"]) == expected_next


def _make_mock_device(core_ids: list[int], lnc_config: int = 2) -> MagicMock:
    """Create a mock NeuronDeviceInfo with the given logical core IDs."""
    device = MagicMock()
    device.neuroncore_ids = core_ids
    device.nc_count = len(core_ids)
    device.logical_neuroncore_config = lnc_config
    return device


# =============================================================================
# SshHost.get_core_allocation poll-loop hardening + caller patience rotation.
#
# Covers: POLL_PERIOD as the poll-period default, the
# max_retryable_errors * (POLL_PERIOD + POLL_JITTER_MAX) <= STALE_THRESHOLD
# retry-budget invariant,
# the pure should_rotate predicate, QUEUED+ETA>patience -> dequeue + rotate,
# DRAINING stay-and-probe (no rotate), and dequeue-on-abandon (timeout/give-up).
# =============================================================================

import test.utils.host_management as host_management  # noqa: E402
import test.utils.remote_executor as remote_executor  # noqa: E402
from test.utils.core_lock.manager import (  # noqa: E402
    AllocationOutcome,
    AllocationStatus,
    CoreAllocation,
    CoreLockManager,
    LeaseBudget,
    LockAcquisitionError,
)
from test.utils.exceptions import QueuePatienceRotation  # noqa: E402
from test.utils.host_management import (  # noqa: E402
    DEFAULT_PATIENCE_SECONDS,
    FAST_POLL_PERIOD,
    POLL_JITTER_MAX,
    POLL_PERIOD,
    STALE_THRESHOLD,
    SshHost,
    select_poll_base,
    should_rotate,
    unique_remote_dir_name,
)
from test.utils.metrics_collector import NoopMetricsCollector  # noqa: E402
from test.utils.remote_executor import RemoteExecutorError, RemoteSourceUnavailableError  # noqa: E402
from test.utils.scripts import remote_lock_scripts  # noqa: E402

# A realistic unix epoch for the integration clock. Starting the fake clock here
# (rather than ~0) ensures the helper's RELATIVE worst_case_eta is exercised
# independent of the absolute wall clock: an absolute-timestamp ETA at this
# epoch (~1.7e9) would dwarf DEFAULT_PATIENCE_SECONDS and force instant rotation.
_REALISTIC_EPOCH = 1_700_000_000.0


class _FakeClock:
    """Deterministic clock: time() returns the current value; sleep() advances it.

    Patched over the global ``time`` module so BOTH the poll loop
    (host_management) and the real lock helper (remote_lock_scripts) observe the
    same monotonic, sleep-driven time. Integration tests start it at a realistic
    epoch (``_REALISTIC_EPOCH``) rather than ~0: the helper now returns
    ``worst_case_eta`` as a RELATIVE wait (seconds from now), so the absolute
    clock value must be irrelevant to the DEFAULT_PATIENCE_SECONDS threshold. Starting
    at a real epoch proves that (with an absolute-timestamp ETA every caller
    would instantly exceed patience and rotate).
    """

    def __init__(self, start: float = 0.0) -> None:
        self.t = float(start)

    def time(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


class _RecordingClock(_FakeClock):
    """A _FakeClock that records every sleep duration in call order.

    Lets wiring tests assert the exact base+jitter the poll loop passes to
    ``time.sleep`` per iteration while still advancing the clock so the loop
    terminates deterministically.
    """

    def __init__(self, start: float = 0.0) -> None:
        super().__init__(start)
        self.sleeps: list[float] = []

    def sleep(self, dt: float) -> None:
        self.sleeps.append(dt)
        super().sleep(dt)


def _cm_collector() -> MagicMock:
    """A MagicMock collector whose timer() is a usable context manager."""
    collector = MagicMock()
    collector.test_name = "test-poll-loop"
    collector.timer = MagicMock(return_value=MagicMock(__enter__=MagicMock(), __exit__=MagicMock(return_value=False)))
    return collector


# Locking version the fake hosts here require, and their infra_version.json, which names no lock mode: they are locked
# through the lock helper.
_FAKE_HOST_LOCKING_VERSION = 3
_FAKE_HOST_VERSION_FILE = {MIN_CLIENT_VERSION_KEY: _FAKE_HOST_LOCKING_VERSION}
_FAKE_HOST_LOCK_CONFIG = HostLockConfig(version=_FAKE_HOST_LOCKING_VERSION, mode=LockMode.LEGACY)


def _make_ssh_host(
    tmp_path,
    total_physical_cores: int = 8,
    patience_seconds: int = DEFAULT_PATIENCE_SECONDS,
    ssh_alias: str = "fakehost",
) -> SshHost:
    """Construct an SshHost without any real SSH; core count pre-seeded, and its lock helper counted as deployed, so
    an attempt only reads the host's lock config (``_FAKE_HOST_VERSION_FILE`` from the fake executors)."""
    ssh_config = tmp_path / "ssh_config"
    ssh_config.write_text("")
    host = SshHost(
        ssh_alias=ssh_alias,
        test_base_path=str(tmp_path),
        remote_neuron_install_dir="/opt/aws/neuron/bin",
        ssh_config_path=str(ssh_config),
        s3_config=MagicMock(),
        patience_seconds=patience_seconds,
    )
    host._total_physical_cores = total_physical_cores
    host._host_locking_version = _FAKE_HOST_LOCKING_VERSION
    host._lock_helper_deployed = True
    return host


def _mock_executor() -> MagicMock:
    """A mock executor that answers the read of the host's infra_version.json with ``_FAKE_HOST_VERSION_FILE``, for
    tests whose lock manager is faked."""
    executor = MagicMock()
    executor.call_function.side_effect = lambda func, **kwargs: (
        dict(_FAKE_HOST_VERSION_FILE) if func is _remote_read_version_file else MagicMock()
    )
    return executor


class _FakeManager:
    """Stand-in for CoreLockManager that replays a scripted outcome sequence.

    Once the sequence is exhausted it repeats the final outcome, so the test is
    robust to the exact number of poll iterations the loop performs.
    """

    def __init__(self, outcomes, probe_outcomes=None, release_error=None):
        self._outcomes = list(outcomes)
        # Set by _ctor_returning, like CoreLockManager binds its collector.
        self.collector = None
        # When set, release() raises this exception to exercise the best-effort
        # release teardown path (locks auto-expire, so a failed release is
        # swallowed after logging + recording a failure metric).
        self._release_error = release_error
        # Separate scripted sequence for the read-only probe pre-screen. When
        # None, probe returns a benign under-patience outcome so non-gate tests
        # fall through to acquire(ready=False).
        self._probe_outcomes = list(probe_outcomes) if probe_outcomes is not None else None
        self.acquire_calls = 0
        self.probe_calls = 0
        self.dequeue_calls = 0
        self.metrics_calls = 0
        # Whether a held refresh of a soft-joined slot was answered; a single host never holds its slot.
        self.slot_held = False
        # Lock timeout (hold window) each probe / acquire was sent, in call order.
        self.probe_timeouts: list[int | None] = []
        self.acquire_timeouts: list[int | None] = []
        self.released: list[list[int]] = []
        # Ordered log of terminal-teardown calls so tests can assert that the
        # abandon flush records metrics BEFORE the slot is freed.
        self.events: list[str] = []

    def probe(self, num_logical_cores, lnc_config, timeout_seconds=None):  # noqa: ARG002
        self.probe_calls += 1
        self.probe_timeouts.append(timeout_seconds)
        if self._probe_outcomes is None:
            return AllocationOutcome(status=AllocationStatus.QUEUED, worst_case_eta=0)
        item = self._probe_outcomes[0] if len(self._probe_outcomes) == 1 else self._probe_outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def acquire(  # noqa: ARG002
        self,
        num_logical_cores,
        lnc_config,
        timeout_seconds=None,
        ready=True,
        hold=False,
        hold_cap_seconds=None,
        *,
        soft_join=False,
    ):
        self.acquire_calls += 1
        self.acquire_timeouts.append(timeout_seconds)
        item = self._outcomes[0] if len(self._outcomes) == 1 else self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    @property
    def has_enqueued(self) -> bool:
        return self.acquire_calls > 0

    def dequeue(self) -> None:
        self.dequeue_calls += 1
        self.events.append("dequeue")

    def release(self, core_ids, *, clean_exit=True, name_entry=True) -> list[int]:  # noqa: ARG002
        self.released.append(list(core_ids))
        if self._release_error is not None:
            raise self._release_error
        return []

    def record_contention_metrics(self) -> None:
        self.metrics_calls += 1
        self.events.append("metrics")


def _ctor_returning(fake) -> MagicMock:
    """CoreLockManager stand-in returning ``fake`` bound to the collector it is built with."""

    def _build(ssh_alias, total_physical_cores, collector, **kwargs):  # noqa: ARG001
        fake.collector = collector
        return fake

    return MagicMock(side_effect=_build)


class TestShouldRotate:
    """The pure caller-patience predicate."""

    def test_patience_seconds_is_180(self) -> None:
        assert DEFAULT_PATIENCE_SECONDS == 180

    def test_rotate_when_eta_exceeds_patience_and_not_draining(self) -> None:
        assert (
            should_rotate(DEFAULT_PATIENCE_SECONDS + 1, draining=False, patience_seconds=DEFAULT_PATIENCE_SECONDS)
            is True
        )

    def test_no_rotate_when_draining_even_if_eta_large(self) -> None:
        # ETA is meaningless mid-drain; stay-and-probe, never rotate.
        assert (
            should_rotate(DEFAULT_PATIENCE_SECONDS + 1, draining=True, patience_seconds=DEFAULT_PATIENCE_SECONDS)
            is False
        )

    def test_no_rotate_when_eta_is_none(self) -> None:
        assert should_rotate(None, draining=False, patience_seconds=DEFAULT_PATIENCE_SECONDS) is False

    def test_no_rotate_when_eta_within_patience(self) -> None:
        assert (
            should_rotate(DEFAULT_PATIENCE_SECONDS - 1, draining=False, patience_seconds=DEFAULT_PATIENCE_SECONDS)
            is False
        )
        assert (
            should_rotate(DEFAULT_PATIENCE_SECONDS, draining=False, patience_seconds=DEFAULT_PATIENCE_SECONDS) is False
        )

    def test_configured_patience_threshold_is_honored(self) -> None:
        # A custom (non-default) threshold governs the rotate boundary.
        assert should_rotate(51, draining=False, patience_seconds=50) is True
        assert should_rotate(50, draining=False, patience_seconds=50) is False
        # An ETA above the default but below a larger configured patience must not rotate.
        assert should_rotate(DEFAULT_PATIENCE_SECONDS + 1, draining=False, patience_seconds=10_000) is False

    def test_negative_patience_disables_rotation(self) -> None:
        # Negative patience disables the mechanic entirely, regardless of ETA.
        assert should_rotate(10_000, draining=False, patience_seconds=-1) is False

    def test_zero_patience_disables_rotation(self) -> None:
        # Zero is not a positive threshold, so rotation stays disabled.
        assert should_rotate(10_000, draining=False, patience_seconds=0) is False


class TestPatienceConfiguration:
    """Plumbing for the configurable host-rotation patience threshold."""

    def _capture_ssh_host_kwargs(self, tmp_path, **manager_kwargs):
        """Build a HostManager (SshHost patched out) and lazily materialize one host, so
        the SshHost the manager constructs in _get_host is captured. Returns its kwargs."""
        target_hosts = [TargetHost(ssh_host="host1", host_type=Platforms.TRN2)]
        with patch("test.utils.host_management.SshHost") as mock_host:
            manager = HostManager(
                state_store=_initialized_store(str(tmp_path), target_hosts),
                neuron_installation_path="/opt/aws/neuron/bin",
                ssh_config_path="~/.ssh/config",
                testrun_uid="test-run",
                needs_local_host=False,
                **manager_kwargs,
            )
            manager._get_host("host1")  # lazily builds (and captures) the SshHost
        return mock_host.call_args.kwargs

    def test_configured_patience_propagates_to_ssh_host(self, tmp_path) -> None:
        kwargs = self._capture_ssh_host_kwargs(tmp_path, host_rotation_patience_seconds=42)
        assert kwargs["patience_seconds"] == 42

    def test_none_patience_falls_back_to_default(self, tmp_path) -> None:
        # Regression: the unset CLI flag resolves to None; HostManager must
        # coerce it to the default rather than propagating None (which would
        # crash should_rotate on the int>None comparison).
        kwargs = self._capture_ssh_host_kwargs(tmp_path, host_rotation_patience_seconds=None)
        assert kwargs["patience_seconds"] == DEFAULT_PATIENCE_SECONDS

    def test_default_when_arg_omitted(self, tmp_path) -> None:
        kwargs = self._capture_ssh_host_kwargs(tmp_path)
        assert kwargs["patience_seconds"] == DEFAULT_PATIENCE_SECONDS

    def test_ssh_host_stores_patience(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path, patience_seconds=99)
        assert host.patience_seconds == 99

    def test_transport_threads_into_ssh_host(self, tmp_path) -> None:
        # _get_host threads the manager's transport choice into each SshHost.
        kwargs = self._capture_ssh_host_kwargs(tmp_path, transport="ssh")
        assert kwargs["transport"] == "ssh"


class TestSelectPollBase:
    """The pure poll-cadence selector for a queued caller."""

    def test_unknown_position_uses_slow(self) -> None:
        assert select_poll_base(None) == POLL_PERIOD

    def test_front_position_uses_fast(self) -> None:
        assert select_poll_base(0) == FAST_POLL_PERIOD

    def test_one_slot_from_front_uses_fast(self) -> None:
        assert select_poll_base(1) == FAST_POLL_PERIOD

    def test_position_two_uses_slow(self) -> None:
        assert select_poll_base(2) == POLL_PERIOD

    def test_large_position_uses_slow(self) -> None:
        assert select_poll_base(50) == POLL_PERIOD

    def test_negative_position_uses_fast(self) -> None:
        # The rule is literal `position <= 1`, so a negative position is fast.
        assert select_poll_base(-1) == FAST_POLL_PERIOD

    def test_injectable_fast_and_slow(self) -> None:
        assert select_poll_base(0, fast=2, slow=9) == 2
        assert select_poll_base(5, fast=2, slow=9) == 9


class TestPollLoopConstants:
    """POLL_PERIOD is the single source of truth for the poll-period default."""

    def test_fast_poll_period_is_one_and_below_slow(self) -> None:
        assert FAST_POLL_PERIOD == 1
        assert FAST_POLL_PERIOD < POLL_PERIOD

    def test_poll_period_default_reflects_constant(self) -> None:
        import inspect

        for cls in (host_management.Host, host_management.LocalHost, SshHost):
            sig = inspect.signature(cls.get_core_allocation)
            assert sig.parameters["poll_period_seconds"].default == POLL_PERIOD

    def test_retry_budget_fits_within_stale_threshold(self) -> None:
        # The loop tolerates 10 consecutive retryable errors spaced at
        # POLL_PERIOD + up to POLL_JITTER_MAX (plus RPC latency); that full
        # budget must not exceed STALE_THRESHOLD, with headroom over jitter.
        max_retryable_errors = 10
        assert max_retryable_errors * (POLL_PERIOD + POLL_JITTER_MAX) <= STALE_THRESHOLD


class TestSshHostPollLoop:
    """Unit tests for the SshHost.get_core_allocation poll loop with a faked manager."""

    @contextlib.contextmanager
    def _run(self, host, fake_mgr, clock=None, **kwargs):
        clock = clock or _FakeClock()
        with (
            patch.object(host_management, "CoreLockManager", _ctor_returning(fake_mgr)),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            with host.get_core_allocation(collector=_cm_collector(), **kwargs) as alloc:
                yield alloc

    def test_draining_keeps_polling_then_allocates(self, tmp_path) -> None:
        """DRAINING does not abort, does not rotate, and is not a retryable error."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                # Large ETA while draining must NOT rotate (patience suppressed).
                AllocationOutcome(status=AllocationStatus.DRAINING, position=0, worst_case_eta=99999),
                AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=10),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0, 1],
                    physical_cores=[0, 1, 2, 3],
                ),
            ]
        )
        with self._run(host, fake_mgr, collective_ranks=2, lnc_config=2) as alloc:
            assert isinstance(alloc, CoreAllocation)
            assert alloc.logical_core_ids == [0, 1]
        # Polled through DRAINING + QUEUED before ALLOCATED; never dequeued (committed).
        assert fake_mgr.acquire_calls == 3
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.released == [[0, 1, 2, 3]]

    def test_queued_within_patience_keeps_polling_then_allocates(self, tmp_path) -> None:
        """QUEUED with ETA within patience must NOT rotate; it keeps polling."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.QUEUED, position=1, worst_case_eta=DEFAULT_PATIENCE_SECONDS),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        with self._run(host, fake_mgr, collective_ranks=1, lnc_config=2) as alloc:
            assert alloc.logical_core_ids == [0]
        assert fake_mgr.acquire_calls == 2
        assert fake_mgr.dequeue_calls == 0

    def test_poll_base_position_one_uses_fast_cadence(self, tmp_path) -> None:
        """Wiring: a near-front waiter (position=1) sleeps the FAST base + jitter."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.QUEUED, position=1, worst_case_eta=10),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        clock = _RecordingClock()
        with patch("random.uniform", return_value=POLL_JITTER_MAX):
            with self._run(host, fake_mgr, clock=clock, collective_ranks=1, lnc_config=2):
                pass
        assert clock.sleeps[0] == FAST_POLL_PERIOD + POLL_JITTER_MAX

    def test_poll_base_position_two_uses_slow_cadence(self, tmp_path) -> None:
        """Wiring: a deeper waiter (position=2) sleeps the SLOW base + jitter."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.QUEUED, position=2, worst_case_eta=10),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        clock = _RecordingClock()
        with patch("random.uniform", return_value=POLL_JITTER_MAX):
            with self._run(host, fake_mgr, clock=clock, collective_ranks=1, lnc_config=2):
                pass
        assert clock.sleeps[0] == POLL_PERIOD + POLL_JITTER_MAX

    def test_poll_base_draining_front_uses_fast_cadence_no_status_gating(self, tmp_path) -> None:
        """Wiring: a DRAINING front waiter (position=0) still fast-polls.

        Proves the fast cadence is driven purely by position and is NOT
        suppressed while the host is draining (no status gating).
        """
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.DRAINING, position=0, worst_case_eta=10),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        clock = _RecordingClock()
        with patch("random.uniform", return_value=POLL_JITTER_MAX):
            with self._run(host, fake_mgr, clock=clock, collective_ranks=1, lnc_config=2):
                pass
        assert clock.sleeps[0] == FAST_POLL_PERIOD + POLL_JITTER_MAX

    def test_poll_base_honors_caller_slow_period(self, tmp_path) -> None:
        """Wiring: a deep waiter's slow base honors the caller's poll_period_seconds,
        proving slow=poll_period_seconds is threaded into select_poll_base."""
        host = _make_ssh_host(tmp_path)
        custom_slow = POLL_PERIOD + 7
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.QUEUED, position=5, worst_case_eta=10),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        clock = _RecordingClock()
        with patch("random.uniform", return_value=POLL_JITTER_MAX):
            with self._run(
                host,
                fake_mgr,
                clock=clock,
                collective_ranks=1,
                lnc_config=2,
                poll_period_seconds=custom_slow,
            ):
                pass
        assert clock.sleeps[0] == custom_slow + POLL_JITTER_MAX

    def test_stale_outcome_does_not_fast_spin_on_retryable_error(self, tmp_path) -> None:
        """Regression: a successful near-front poll (QUEUED position=0) must NOT leave a
        stale near-front position that makes the NEXT (retryable-error) iteration
        fast-spin. The successful poll fast-polls; the post-error poll must use the
        SLOW cadence (an error is not evidence the caller is near the front).

        Before the fix the except branch did not reset ``outcome``, so sleeps[1]
        would be FAST+jitter, burning the 10-error budget ~3.6x faster.
        """
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=10),
                LockAcquisitionError("transient"),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        clock = _RecordingClock()
        with patch("random.uniform", return_value=POLL_JITTER_MAX):
            with self._run(host, fake_mgr, clock=clock, collective_ranks=1, lnc_config=2):
                pass
        # Successful near-front poll fast-polls (unchanged)...
        assert clock.sleeps[0] == FAST_POLL_PERIOD + POLL_JITTER_MAX
        # ...but the post-error iteration falls back to the SLOW cadence.
        assert clock.sleeps[1] == POLL_PERIOD + POLL_JITTER_MAX

    def test_none_position_routes_to_slow_through_loop(self, tmp_path) -> None:
        """Wiring: a QUEUED outcome with an unknown position (None) sleeps the SLOW
        base + jitter through the real loop (not just at the pure-helper level)."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.QUEUED, position=None, worst_case_eta=10),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        clock = _RecordingClock()
        with patch("random.uniform", return_value=POLL_JITTER_MAX):
            with self._run(host, fake_mgr, clock=clock, collective_ranks=1, lnc_config=2):
                pass
        assert clock.sleeps[0] == POLL_PERIOD + POLL_JITTER_MAX

    def test_dequeue_on_retryable_giveup(self, tmp_path) -> None:
        """After max_retryable_errors consecutive retryable errors, give up + dequeue."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager([LockAcquisitionError("transient") for _ in range(10)])
        with pytest.raises(OSError):
            with self._run(host, fake_mgr, collective_ranks=1, lnc_config=2):
                pass
        assert fake_mgr.acquire_calls == 10
        assert fake_mgr.dequeue_calls == 1
        assert fake_mgr.released == []  # never committed

    def test_full_retry_budget_elapses_within_stale_threshold(self, tmp_path) -> None:
        """The full retry budget (10 retryable errors spaced at the REAL max gap of
        POLL_PERIOD + POLL_JITTER_MAX + RPC latency) elapses strictly inside
        STALE_THRESHOLD, so an actively-retrying caller refreshes last_seen_ts
        before the prune could ever fire (F5 liveness guarantee)."""
        host = _make_ssh_host(tmp_path)
        clock = _FakeClock(start=0.0)
        rpc_latency = 0.3

        class _SlowFailingManager(_FakeManager):
            def acquire(self, *a, **k):
                clock.sleep(rpc_latency)  # simulate the RPC round-trip per poll
                return super().acquire(*a, **k)

        fake_mgr = _SlowFailingManager([LockAcquisitionError("transient") for _ in range(10)])
        # Force jitter to its ceiling so every inter-poll gap is the worst case.
        with patch("random.uniform", return_value=POLL_JITTER_MAX):
            with pytest.raises(OSError):
                with self._run(host, fake_mgr, clock=clock, collective_ranks=1, lnc_config=2):
                    pass
        assert fake_mgr.acquire_calls == 10
        assert fake_mgr.dequeue_calls == 1
        # Even at max jitter + RPC latency, the whole budget fits with headroom.
        assert clock.time() < STALE_THRESHOLD

    def test_dequeue_on_timeout(self, tmp_path) -> None:
        """A wall-clock timeout while still QUEUED (within patience) dequeues + raises."""
        host = _make_ssh_host(tmp_path)
        # ETA within patience so the loop does NOT rotate; it polls until the
        # injected clock advances past the timeout budget, then dequeues.
        fake_mgr = _FakeManager([AllocationOutcome(status=AllocationStatus.QUEUED, position=2, worst_case_eta=10)])
        with pytest.raises(TimeoutException, match="Unable to allocate"):
            with self._run(host, fake_mgr, collective_ranks=1, lnc_config=2, timeout_seconds=30):
                pass
        assert fake_mgr.acquire_calls >= 2  # polled repeatedly before timing out
        assert fake_mgr.dequeue_calls == 1
        assert fake_mgr.released == []  # never committed

    def test_no_dequeue_after_successful_commit(self, tmp_path) -> None:
        """A fast ALLOCATED must not trigger dequeue; only release on context exit."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED,
                    logical_cores=[0],
                    physical_cores=[0, 1],
                ),
            ]
        )
        with self._run(host, fake_mgr, collective_ranks=1, lnc_config=2) as alloc:
            assert alloc.logical_core_ids == [0]
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.released == [[0, 1]]

    def test_over_patience_queued_leaves_the_queue_and_rotates(self, tmp_path) -> None:
        """An over-patience QUEUED outcome during the acquisition ends it as the soft-join's patience check does: the
        attempt's contention metrics are flushed once, then its entry is dequeued, the manager is dropped and
        QueuePatienceRotation names the ETA and the patience. Nothing is polled after it."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(
                    status=AllocationStatus.QUEUED, position=5, worst_case_eta=DEFAULT_PATIENCE_SECONDS + 1
                ),
                AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1]),
            ]
        )
        with pytest.raises(
            QueuePatienceRotation,
            match=r"Queue ETA 181s exceeds patience 180s while acquiring, after its upload; rotating host",
        ):
            with self._run(host, fake_mgr, collective_ranks=1, lnc_config=2):
                raise pytest.fail.Exception("the body must not run once the caller rotated")
        assert fake_mgr.acquire_calls == 1
        assert fake_mgr.events == ["metrics", "dequeue"]
        assert host._core_lock_manager is None

    def test_retryable_giveup_and_timeout_abandons_flush_metrics(self, tmp_path) -> None:
        """F11: the retryable give-up and wall-clock timeout abandon paths also flush
        contention metrics before dequeuing."""
        # Retryable give-up.
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager([LockAcquisitionError("transient") for _ in range(10)])
        with pytest.raises(OSError):
            with self._run(host, fake_mgr, collective_ranks=1, lnc_config=2):
                pass
        assert fake_mgr.events == ["metrics", "dequeue"]
        assert fake_mgr.metrics_calls == 1

        # Wall-clock timeout (within-patience QUEUED that never gets cores).
        host2 = _make_ssh_host(tmp_path)
        fake_mgr2 = _FakeManager([AllocationOutcome(status=AllocationStatus.QUEUED, position=2, worst_case_eta=10)])
        with pytest.raises(TimeoutException, match="Unable to allocate"):
            with self._run(host2, fake_mgr2, collective_ranks=1, lnc_config=2, timeout_seconds=30):
                pass
        assert fake_mgr2.events == ["metrics", "dequeue"]
        assert fake_mgr2.metrics_calls == 1

    def test_success_flushes_metrics_once_without_dequeue(self, tmp_path) -> None:
        """The ALLOCATED success path still flushes metrics exactly once and never
        dequeues (success and abandon are mutually exclusive)."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1])]
        )
        with self._run(host, fake_mgr, collective_ranks=1, lnc_config=2) as alloc:
            assert alloc.logical_core_ids == [0]
        assert fake_mgr.events == ["metrics"]
        assert fake_mgr.metrics_calls == 1
        assert fake_mgr.dequeue_calls == 0

    @pytest.mark.parametrize(
        ("budget_kwargs", "expected_hold"),
        [
            pytest.param({}, DEFAULT_LOCK_TIMEOUT_SECONDS, id="default_budget"),
            pytest.param({"hold_budget_seconds": 120}, 120, id="explicit_budget"),
        ],
    )
    def test_hold_budget_is_the_lock_timeout_of_every_lock_call(self, tmp_path, budget_kwargs, expected_hold) -> None:
        """Contract: the hold budget is the lock timeout of the soft-join probe and of every
        soft-join and allocation poll, and the yielded allocation carries the committed lease."""
        host = _make_ssh_host(tmp_path)
        lease = LeaseBudget(expected_hold, remote_expiry_epoch=1_700_000_120, local_deadline_monotonic=500.0)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=10),
                AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=10),
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1], lease=lease
                ),
            ]
        )
        collector = _cm_collector()
        clock = _FakeClock()
        with (
            patch.object(host_management, "CoreLockManager", _ctor_returning(fake_mgr)),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            host.soft_join_queue(collector, collective_ranks=1, lnc_config=2, **budget_kwargs)
            with host.get_core_allocation(collector, collective_ranks=1, lnc_config=2, **budget_kwargs) as alloc:
                assert alloc.lease is lease
        assert fake_mgr.probe_timeouts == [expected_hold]
        assert fake_mgr.acquire_timeouts == [expected_hold] * 3


class TestSshHostReleaseFailureHandling:
    """Best-effort core release on context exit.

    Core reservations are time-bound (auto-expire), so a failed ``release`` on
    context teardown must never propagate out of ``get_core_allocation`` and
    mask the real work result. Instead it is logged at warning and a
    ``CoreLockReleaseFailedCount`` datapoint is recorded.
    """

    @contextlib.contextmanager
    def _run(self, host, fake_mgr, collector, clock=None, **kwargs):
        """Like TestSshHostPollLoop._run but with a caller-supplied collector so
        the test can assert on record_metric calls."""
        clock = clock or _FakeClock()
        with (
            patch.object(host_management, "CoreLockManager", _ctor_returning(fake_mgr)),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            with host.get_core_allocation(collector=collector, **kwargs) as alloc:
                yield alloc

    def _release_failed_count(self, collector) -> int:
        return sum(
            1
            for c in collector.record_metric.call_args_list
            if c.args and c.args[0] == MetricName.CORE_LOCK_RELEASE_FAILED_COUNT
        )

    def test_failed_run_releases_without_clean_exit(self, tmp_path) -> None:
        """A holder that cleared clean_exit reports it on release, so the host drops its lnc history."""
        outcome = AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1])
        fake_mgr = _FakeManager([outcome])
        fake_mgr.release = MagicMock(return_value=[])
        with self._run(_make_ssh_host(tmp_path), fake_mgr, _cm_collector(), collective_ranks=1, lnc_config=2) as alloc:
            alloc.clean_exit = False
        fake_mgr.release.assert_called_once_with([0, 1], clean_exit=False)

    def test_release_failure_is_swallowed_and_records_failure_metric(self, tmp_path) -> None:
        """A raising release() must not propagate; it records exactly one
        CoreLockReleaseFailedCount datapoint and still tears the manager down."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1])],
            release_error=RuntimeError("boom during unlock"),
        )
        collector = _cm_collector()
        # The context manager exits cleanly despite release() raising.
        with self._run(host, fake_mgr, collector, collective_ranks=1, lnc_config=2) as alloc:
            assert alloc.logical_core_ids == [0]
        # release was attempted with the committed physical cores...
        assert fake_mgr.released == [[0, 1]]
        # ...the failure was recorded exactly once...
        assert self._release_failed_count(collector) == 1
        # ...and the cached manager is dropped even though release failed.
        assert host._core_lock_manager is None

    def test_successful_release_records_no_failure_metric(self, tmp_path) -> None:
        """The happy path releases cores and records NO failure metric."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1])],
        )
        collector = _cm_collector()
        with self._run(host, fake_mgr, collector, collective_ranks=1, lnc_config=2) as alloc:
            assert alloc.logical_core_ids == [0]
        assert fake_mgr.released == [[0, 1]]
        assert self._release_failed_count(collector) == 0
        assert host._core_lock_manager is None

    def test_body_exception_propagates_and_release_failure_does_not_mask_it(self, tmp_path) -> None:
        """If the with-body raises AND release() also raises, the body's exception
        must surface (release failure is swallowed) while the failure metric is
        still recorded."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1])],
            release_error=RuntimeError("boom during unlock"),
        )
        collector = _cm_collector()
        with pytest.raises(ValueError, match="work failed"):
            with self._run(host, fake_mgr, collector, collective_ranks=1, lnc_config=2):
                raise ValueError("work failed")
        # release was still attempted on teardown and its failure recorded.
        assert fake_mgr.released == [[0, 1]]
        assert self._release_failed_count(collector) == 1
        assert host._core_lock_manager is None

    @pytest.mark.parametrize("body_raises", [False, True], ids=["body_returns", "body_raises"])
    def test_withheld_release_leaves_the_lease_to_expire(self, tmp_path, caplog, body_raises) -> None:
        """A withheld release sends no release RPC, still ends the attempt, logs an operational
        error naming the lease expiry and records one unconfirmed stop, whether the caller's
        block returns or raises."""
        host = _make_ssh_host(tmp_path)
        lease = LeaseBudget(hold_seconds=60, remote_expiry_epoch=1_700_000_060, local_deadline_monotonic=500.0)
        fake_mgr = _FakeManager(
            [
                AllocationOutcome(
                    status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1], lease=lease
                )
            ]
        )
        collector = _RecordingCollector()
        expectation = (
            pytest.raises(ValueError, match="capture outcome unknown") if body_raises else contextlib.nullcontext()
        )
        with caplog.at_level("ERROR"), expectation:
            with self._run(host, fake_mgr, collector, collective_ranks=1, lnc_config=2) as alloc:
                alloc.withhold_release()
                if body_raises:
                    raise ValueError("capture outcome unknown")
        assert fake_mgr.released == []
        assert host._core_lock_manager is None
        assert collector.metrics == [(MetricName.UNCONFIRMED_STOP_COUNT, 1, "Count")]
        assert "[fakehost]" in caplog.text and "1700000060" in caplog.text


# =============================================================================
# A host's network as the lock helper's rendezvous checks see it, in place of the socket module, so that no test opens
# a real socket or starts a real process.
# =============================================================================

import errno  # noqa: E402
import socket  # noqa: E402
from collections.abc import Callable, Iterable, Mapping, Sequence  # noqa: E402
from typing import Any, NamedTuple  # noqa: E402

from test.utils.core_lock.client import REMOTE_LOCK_DIR, _remote_helper_call  # noqa: E402


# What a connection attempt meets: a refusal, as at an address nothing listens on, or no answer in time.
def _refused() -> ConnectionRefusedError:
    return ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")


def _timed_out() -> TimeoutError:
    return TimeoutError("timed out")


class _SentCheck(NamedTuple):
    """A rendezvous check a host's executor sent: the lock helper verb, its arguments and keyword arguments, the RPC
    deadline it was given and when it was sent, on the patched clock."""

    verb: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    timeout: float | None
    sent_at: float


class _FakeChild:
    """A process the helper started, as ``subprocess.Popen`` reports it: running for its first ``running_polls`` polls,
    then ended. ``polls`` counts the polls."""

    def __init__(self, running_polls: int = 0) -> None:
        self._running_polls = running_polls
        self.polls = 0

    def poll(self) -> int | None:
        self.polls += 1
        return None if self.polls <= self._running_polls else 0


class _Spawned(NamedTuple):
    """A process the helper started: its argv, the options it was started with, whether every socket handed to it was
    still open, and listening, then, whether the file its error output went to was open then, and the process."""

    argv: list[str]
    options: dict[str, Any]
    passed_open: bool
    passed_listening: bool
    log_open: bool
    child: _FakeChild


class _FakeSocket:
    """A socket of a ``_FakeNet``: its bind and its connection attempts answer from the net's tables, and what is done
    with it is recorded."""

    def __init__(self, net: "_FakeNet", family: int, fd: int) -> None:
        self._net = net
        self.family = family
        self.fd = fd
        self.options: dict[tuple[int, int], int] = {}
        self.bound: tuple[str, int] | None = None
        self.backlog: int | None = None
        self.timeout: float | None = None
        self.closed = False

    def setsockopt(self, level: int, option: int, value: int) -> None:
        self.options[(level, option)] = value

    def settimeout(self, seconds: float | None) -> None:
        self.timeout = seconds

    def bind(self, sockaddr: tuple) -> None:
        address, port = sockaddr[0], sockaddr[1]
        self._net.binds.append((address, port))
        if "bind" in self._net.errors:
            raise self._net.errors["bind"]
        if address in self._net.unassignable:
            raise OSError(errno.EADDRNOTAVAIL, "Cannot assign requested address")
        reuses_address = self.options.get((socket.SOL_SOCKET, socket.SO_REUSEADDR), 0) != 0
        if (
            port in self._net.held
            or (port in self._net.closing and not reuses_address)
            or (port in self._net.taken_later and reuses_address)
        ):
            raise OSError(errno.EADDRINUSE, "Address already in use")
        self.bound = (address, port)

    def connect(self, sockaddr: tuple) -> None:
        self._net.attempt(sockaddr[0], sockaddr[1], self.timeout)

    def listen(self, backlog: int) -> None:
        self.backlog = backlog

    def fileno(self) -> int:
        return self.fd

    def close(self) -> None:
        self.closed = True


class _FakeNet:
    """A host's network as the lock helper's rendezvous checks reach it in place of the ``socket`` module, answering
    from tables, with ``spawn`` in place of ``subprocess.Popen``.

    Resolution: a name in ``unencodable`` fails as one that cannot even be encoded for resolution does (UnicodeError,
    a ValueError), one in ``unresolvable`` as one no name server knows (gaierror); a name in ``resolves`` resolves to
    its addresses in order, and any other name or address to itself, so that the tables name hosts and addresses
    alike. An address with a colon is IPv6.

    Sockets: none of a family in ``without_family`` can be opened. A bind of an address in ``unassignable`` fails as
    that of an address that is not the host's (EADDRNOTAVAIL), one of a port in ``held`` as that of a port another
    socket holds (EADDRINUSE), and one of a port in ``closing`` the same way unless address reuse is enabled, as for a
    port held only by connections still closing. A port in ``taken_later`` is free when checked and taken by the time
    the listener binds it: a bind with address reuse, as the listener's, fails as for a port another socket holds.
    Every bind is recorded in ``binds`` and every socket in ``sockets``. Each of ``getaddrinfo``, ``socket`` and
    ``bind`` named in ``errors`` raises its error there instead, as when the resolver or the host is short of something
    it needs. ``inherited`` holds the sockets a process rebuilds from a descriptor it inherited.

    Connections: an attempt to an address in ``answers`` meets its answer; any other meets the next of
    ``connect_answers``, and once they are used up ``cannot_connect``. An answer is None for a connection that opens
    and an error for one that cannot. An attempt that gets no answer in time waits its whole timeout, on ``sleep`` when
    one is given, and takes no time otherwise; every other answer comes at once. Every attempt is recorded in
    ``connects`` with its address, port and timeout.

    Each process the helper starts is recorded in ``spawned``; the k-th runs for ``running_polls[k]`` of its polls,
    and any later one ends by its first. As the host's executor delivers a check, it records the call in ``checks`` and
    takes the check's time on the patched clock: ``check_seconds`` for a port-bind check and ``listen_seconds`` for
    starting the listener, no time for any other.
    """

    AF_INET = socket.AF_INET
    AF_INET6 = socket.AF_INET6
    SOCK_STREAM = socket.SOCK_STREAM
    SOL_SOCKET = socket.SOL_SOCKET
    SO_REUSEADDR = socket.SO_REUSEADDR
    timeout = socket.timeout

    def __init__(
        self,
        *,
        held: Iterable[int] = (),
        closing: Iterable[int] = (),
        taken_later: Iterable[int] = (),
        unassignable: Iterable[str] = (),
        unresolvable: Iterable[str] = (),
        unencodable: Iterable[str] = (),
        without_family: Iterable[int] = (),
        resolves: dict[str, list[str]] | None = None,
        errors: Mapping[str, BaseException] | None = None,
        answers: Mapping[str, BaseException | None] | None = None,
        connect_answers: Sequence[BaseException | None] = (),
        cannot_connect: BaseException | None = None,
        sleep: Callable[[float], None] | None = None,
        running_polls: Sequence[int] = (),
        check_seconds: float = 0.0,
        listen_seconds: float = 0.0,
    ) -> None:
        self.held = set(held)
        self.closing = set(closing)
        self.taken_later = set(taken_later)
        self.unassignable = set(unassignable)
        self.unresolvable = set(unresolvable)
        self.unencodable = set(unencodable)
        self.without_family = set(without_family)
        self.resolves = dict(resolves or {})
        self.errors = dict(errors or {})
        self.answers = dict(answers or {})
        self.connect_answers = list(connect_answers)
        self.cannot_connect = cannot_connect
        self._sleep = sleep
        self._running_polls = list(running_polls)
        self.check_seconds = check_seconds
        self.listen_seconds = listen_seconds
        self.inherited: dict[int, Any] = {}
        self.sockets: list[_FakeSocket] = []
        self.binds: list[tuple[str, int]] = []
        self.connects: list[tuple[str, int, float | None]] = []
        self.spawned: list[_Spawned] = []
        self.checks: list[_SentCheck] = []

    @staticmethod
    def _family_of(address: str) -> int:
        return socket.AF_INET6 if ":" in address else socket.AF_INET

    def getaddrinfo(self, host: str, port: int, family: int = 0, kind: int = 0, proto: int = 0, flags: int = 0):
        if "getaddrinfo" in self.errors:
            raise self.errors["getaddrinfo"]
        if host in self.unencodable:
            raise UnicodeError("encoding with 'idna' codec failed (UnicodeError: label empty or too long)")
        if host in self.unresolvable:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [
            (
                self._family_of(address),
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                (address, port, 0, 0) if ":" in address else (address, port),
            )
            for address in self.resolves.get(host, [host])
        ]

    def socket(self, family: int = -1, kind: int = -1, proto: int = -1, fileno: int | None = None) -> Any:
        if fileno is not None:
            return self.inherited[fileno]
        if "socket" in self.errors:
            raise self.errors["socket"]
        if family in self.without_family:
            raise OSError(errno.EAFNOSUPPORT, "Address family not supported by protocol")
        self.sockets.append(_FakeSocket(self, family, fd=100 + len(self.sockets)))
        return self.sockets[-1]

    def attempt(self, address: str, port: int, timeout: float | None) -> None:
        """Meet a connection attempt to ``port`` at ``address`` waiting ``timeout`` for the other end."""
        self.connects.append((address, port, timeout))
        if address in self.answers:
            answer = self.answers[address]
        elif self.connect_answers:
            answer = self.connect_answers.pop(0)
        else:
            answer = self.cannot_connect
        if isinstance(answer, TimeoutError) and self._sleep is not None and timeout is not None:
            self._sleep(timeout)
        if answer is not None:
            raise answer

    def spawn(self, argv: list[str], **options: Any) -> _FakeChild:
        passed = [{sock.fd: sock for sock in self.sockets}[fd] for fd in options.get("pass_fds", ())]
        log = options.get("stderr")
        child = _FakeChild(self._running_polls.pop(0) if self._running_polls else 0)
        self.spawned.append(
            _Spawned(
                list(argv),
                dict(options),
                passed_open=all(not sock.closed for sock in passed),
                passed_listening=all(sock.backlog is not None for sock in passed),
                log_open=log is not None and not getattr(log, "closed", True),
                child=child,
            )
        )
        return child

    def deliver(self, kwargs: dict[str, Any], timeout: float | None) -> dict[str, Any]:
        """Record the check sent as ``_remote_helper_call`` keyword arguments ``kwargs`` with the RPC deadline
        ``timeout``, and return them with this net, and for a listener its ``spawn``, bound into the verb's own."""
        verb, verb_kwargs = kwargs["command"], dict(kwargs["kwargs"] or {})
        self.checks.append(_SentCheck(verb, tuple(kwargs["args"]), verb_kwargs, timeout, time.monotonic()))
        bound: dict[str, Any] = {"net": self}
        if verb == "start_rendezvous_listener":
            bound["spawn"] = self.spawn
        return {**kwargs, "kwargs": {**verb_kwargs, **bound}}

    def answer_seconds(self, verb: str) -> float:
        """Seconds a check of ``verb`` takes to answer."""
        return {"check_port_bindable": self.check_seconds, "start_rendezvous_listener": self.listen_seconds}.get(
            verb, 0.0
        )

    def sent(self, verb: str) -> list[tuple[Any, ...]]:
        """The arguments of each check of ``verb`` sent to the host, in order."""
        return [check.args for check in self.checks if check.verb == verb]


class _HelperExecutor:
    """Fake RemoteExecutor running the real lock helper against a temp locks.json.

    Mirrors RemoteExecutor.call_function: redirects helper/lock paths and the
    remote locks.json path (args[0]) to local temp files, then runs the real
    helper verb so the deployed helper module is genuinely exercised. An optional
    on_call hook can mutate the locks.json between polls.

    A rendezvous check runs the real helper's verb, without any lock, against ``net``, a ``_FakeNet`` on which every
    port is free and every connection opens unless one is given; a path in the host's lock directory among its keyword
    arguments, as the listener's helper file, is redirected to the directory of ``lock_file``. It is not counted in
    ``calls`` and does not run ``on_call``; one whose answer would take longer than its deadline raises as a call that
    ran out of time does, and an error the verb raises comes back as a remote error. The read of the host's
    infra_version.json answers ``version_file``, and is not counted in ``calls`` and does not run ``on_call`` either.
    """

    def __init__(
        self,
        helpers_file,
        lock_file,
        locks_json,
        on_call=None,
        net: _FakeNet | None = None,
        version_file: dict[str, Any] | None = None,
    ) -> None:
        self._helpers_file = helpers_file
        self._lock_file = lock_file
        self._locks_json = locks_json
        self._on_call = on_call
        self.calls = 0
        self.net = _FakeNet() if net is None else net
        self.version_file = dict(_FAKE_HOST_VERSION_FILE) if version_file is None else version_file

    @property
    def locks_json(self) -> str:
        """The temp locks.json the helper's calls run against."""
        return self._locks_json

    def _check(self, func, timeout: float | None, kwargs: dict[str, Any]) -> Any:
        verb = kwargs["command"]
        lock_dir = os.path.dirname(self._lock_file)
        verb_kwargs = {
            name: value.replace(REMOTE_LOCK_DIR, lock_dir) if isinstance(value, str) else value
            for name, value in (kwargs["kwargs"] or {}).items()
        }
        call = self.net.deliver({**kwargs, "helpers_file": self._helpers_file, "kwargs": verb_kwargs or None}, timeout)
        seconds = self.net.answer_seconds(verb)
        if timeout is not None and seconds > timeout:
            time.sleep(timeout)
            raise RemoteExecutorError(f"No response to the request within its {timeout}s deadline")
        try:
            answer = func(**call)
        except Exception as e:
            raise RemoteExecutorError(f"Remote error: {e!r}") from e
        if seconds:
            time.sleep(seconds)
        return answer

    def call_function(self, func, *, timeout: float | None = None, **kwargs):
        if func is _remote_helper_call:
            return self._check(func, timeout, kwargs)
        if func is _remote_read_version_file:
            return self.version_file
        self.calls += 1
        if self._on_call is not None:
            self._on_call(self.calls, self._locks_json)
        kwargs = dict(kwargs)
        kwargs["helpers_file"] = self._helpers_file
        kwargs["lock_file"] = self._lock_file
        args = list(kwargs["args"])
        args[0] = self._locks_json
        kwargs["args"] = args
        return func(**kwargs)


def _helper_committing_without_an_expiry(directory) -> str:
    """The path of a lock helper, written into ``directory``, that commits the cores as the real one does but reports no
    lock expiry, as no helper this client deploys does, and whose release fails."""
    path = directory / "helper_committing_without_an_expiry.py"
    path.write_text(
        "import dataclasses\n"
        "from test.utils.scripts import remote_lock_scripts as _helper\n"
        "from test.utils.scripts.remote_lock_scripts import *  # noqa: F403\n"
        "def poll(*args, **kwargs):\n"
        "    result = _helper.poll(*args, **kwargs)\n"
        "    if result.status == _helper.LockStatus.ALLOCATED:\n"
        "        return dataclasses.replace(result, expiry=None)\n"
        "    return result\n"
        "def release(*args, **kwargs):\n"
        "    raise OSError('the release failed')\n"
    )
    return str(path)


class TestSshHostPollLoopIntegration:
    """No-hardware integration: real helper + temp locks.json through get_core_allocation.

    A shared _FakeClock is patched over the global ``time`` module so both the
    poll loop and the real helper share one sleep-driven clock. It starts at a
    realistic epoch (``_REALISTIC_EPOCH``): the helper returns ``worst_case_eta``
    as a RELATIVE wait, so lock expiries are written epoch-relative and the
    DEFAULT_PATIENCE_SECONDS threshold is exercised independent of the absolute clock.
    """

    def _paths(self, tmp_path):
        return (
            str(remote_lock_scripts.__file__),
            str(tmp_path / "atomic_lock"),
            str(tmp_path / "locks.json"),
        )

    def _write_locks(self, locks_json, locked_until=None, draining_until=None, ncores=8):
        import json as _json

        state = {"version": 3, "physical_neuron_cores_lock_timeout": {}}
        if locked_until is not None:
            state["physical_neuron_cores_lock_timeout"] = {str(i): locked_until for i in range(ncores)}
        if draining_until is not None:
            state["draining_enabled_with_timeout"] = draining_until
        with open(locks_json, "w") as f:
            _json.dump(state, f)

    def _read_queue(self, locks_json):
        import json as _json

        with open(locks_json) as f:
            return _json.load(f).get("queue", [])

    def _read_events(self, locks_json) -> list:
        """Read the helper's daily-rotated event log(s) beside locks.json."""
        import glob
        import json as _json

        d = os.path.dirname(locks_json)
        events = []
        for fn in sorted(glob.glob(os.path.join(d, "events-*.log"))):
            with open(fn) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        events.append(_json.loads(line))
        return events

    def test_enqueues_polls_then_yields_once_cores_free(self, tmp_path) -> None:
        """Within-patience QUEUED caller stays, then commits once cores free."""
        import json as _json

        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # Cores busy only briefly (ETA ~100s <= patience) so the caller does not
        # rotate; freed before the second poll so the head commits. locked_until
        # is epoch-relative so the helper's RELATIVE ETA is ~100s regardless of
        # the (realistic) absolute wall clock.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 100)

        def free_cores_before_second_poll(call_n, path):
            if call_n == 2:
                with open(path) as f:
                    state = _json.load(f)
                state["physical_neuron_cores_lock_timeout"] = {}
                with open(path, "w") as f:
                    _json.dump(state, f)

        executor = _HelperExecutor(helpers_file, lock_file, locks_json, on_call=free_cores_before_second_poll)
        host = _make_ssh_host(tmp_path)

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            with host.get_core_allocation(
                collector=_cm_collector(), collective_ranks=2, lnc_config=2, timeout_seconds=300
            ) as alloc:
                assert isinstance(alloc, CoreAllocation)
                assert len(alloc.logical_core_ids) == 2

        assert executor.calls >= 2  # enqueued, polled, then committed
        assert self._read_queue(locks_json) == []  # committed + released -> empty

    def test_eta_over_patience_rotates_without_enqueue(self, tmp_path) -> None:
        """A deep queue pushes the soft-join caller's probed ETA past patience ->
        the read-only probe pre-screen in soft_join_queue raises
        QueuePatienceRotation BEFORE any enqueue (no dequeue, no churn): the
        queue keeps only the seeded waiters."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # All cores busy for a full hold window; helper uses the shared clock.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 60)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            # Seed three full-window waiters AHEAD of our caller so the forward
            # simulation stacks 3 x 60s -> our ETA (~240s) exceeds patience.
            ahead = [
                CoreLockManager(
                    "fakehost",
                    total_physical_cores=8,
                    collector=NoopMetricsCollector(),
                    executor=executor,
                    host_locking_version=3,
                )
                for _ in range(3)
            ]
            for mgr in ahead:
                assert mgr.acquire(num_logical_cores=4, lnc_config=2).status == AllocationStatus.QUEUED
            assert len(self._read_queue(locks_json)) == 3

            host = _make_ssh_host(tmp_path)
            with (
                patch.object(host, "_get_remote_executor", return_value=executor),
                patch.object(host, "get_instance_type", return_value="trn1"),
            ):
                with pytest.raises(QueuePatienceRotation, match="rotating host"):
                    host.soft_join_queue(collector=_cm_collector(), collective_ranks=4, lnc_config=2)

        # The probe is read-only: no enqueue, no dequeue -> only the three seeded
        # waiters remain (our caller never joined the queue).
        assert len(self._read_queue(locks_json)) == 3

    def test_stale_entry_pruned_then_reenqueued_records_reenqueue_not_bump(self, tmp_path) -> None:
        """F14 (no-hardware integration): an entry whose last_seen_ts goes stale (no
        poll for > STALE_THRESHOLD) is pruned by reconcile and transparently
        re-enqueued at the tail on its next poll with re_enqueued=True. The manager
        records a non-zero reenqueue count and a ZERO bump count -- proving a
        prune->re-enqueue is observable and distinct from a bump."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # All cores busy so the sole caller queues (no fast-path / commit) until
        # we free them, keeping it alive in the queue across the stale gap.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 100000)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            spy = _cm_collector()
            mgr = CoreLockManager(
                "fakehost",
                total_physical_cores=8,
                collector=spy,
                executor=executor,
                host_locking_version=3,
            )
            # Poll #1: enqueue at tail (first-ever -> not a re-enqueue).
            assert mgr.acquire(num_logical_cores=4, lnc_config=2).status == AllocationStatus.QUEUED
            assert mgr._reenqueue_count == 0
            assert len(self._read_queue(locks_json)) == 1

            # Let last_seen_ts go stale past STALE_THRESHOLD (a long upload).
            clock.sleep(STALE_THRESHOLD + POLL_PERIOD)

            # Poll #2: reconcile prunes the stale entry, then this poll re-enqueues
            # it at the tail with re_enqueued=True.
            assert mgr.acquire(num_logical_cores=4, lnc_config=2).status == AllocationStatus.QUEUED
            assert mgr._reenqueue_count == 1
            assert mgr._bump_count == 0

            # Free the cores; the caller re-enqueues and commits on a later poll
            # (the queue is rebuilt fresh), flushing the per-attempt metrics on commit.
            self._write_locks(locks_json, locked_until=None)
            final = None
            for _ in range(5):
                final = mgr.acquire(num_logical_cores=4, lnc_config=2)
                if final.status == AllocationStatus.ALLOCATED:
                    break
            assert final is not None and final.status == AllocationStatus.ALLOCATED

        reenqueue = [c for c in spy.record_metric.call_args_list if c.args[0] == MetricName.CORE_LOCK_REENQUEUE_COUNT]
        assert reenqueue and reenqueue[-1].args[1] == 1
        bump = [c for c in spy.record_metric.call_args_list if c.args[0] == MetricName.CORE_LOCK_BUMP_COUNT]
        assert bump and bump[-1].args[1] == 0

    def test_draining_stays_and_probes_no_rotate(self, tmp_path) -> None:
        """A draining host is never rotated; the caller stays and keeps probing."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # Drain far beyond the run; cores all busy so no fast-path either.
        self._write_locks(
            locks_json,
            locked_until=int(_REALISTIC_EPOCH) + 100000,
            draining_until=int(_REALISTIC_EPOCH) + 100000,
        )
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)
        host = _make_ssh_host(tmp_path)

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            with pytest.raises(TimeoutException, match="Unable to allocate"):
                with host.get_core_allocation(
                    collector=_cm_collector(), collective_ranks=4, lnc_config=2, timeout_seconds=30
                ):
                    pass

        # Stayed and probed repeatedly (not a single-shot rotation), then the
        # wall-clock timeout dequeued the slot.
        assert executor.calls >= 3
        assert self._read_queue(locks_json) == []

    def test_timeout_calls_dequeue_and_clears_queue(self, tmp_path) -> None:
        """Within-patience QUEUED caller that never gets cores times out + dequeues."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # Cores free at 120s (ETA ~120 <= patience, so no rotate) but the run
        # times out at 30s, so the caller never commits.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 120)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)
        host = _make_ssh_host(tmp_path)

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            with pytest.raises(TimeoutException, match="Unable to allocate"):
                with host.get_core_allocation(
                    collector=_cm_collector(), collective_ranks=2, lnc_config=2, timeout_seconds=30
                ):
                    pass

        # The poll enqueued us; the timeout path must dequeue so the entry is gone.
        assert self._read_queue(locks_json) == []

    def test_retrying_caller_within_budget_not_pruned_keeps_position(self, tmp_path) -> None:
        """A caller that misses several polls within the retry budget (its RPCs fail
        at the max gap, so last_seen_ts never refreshes) is NOT pruned by a
        concurrent reconcile and keeps its FIFO position behind the head (F5)."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # All cores busy so both callers queue rather than committing.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 100000)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            head = CoreLockManager(
                "fakehost",
                total_physical_cores=8,
                collector=NoopMetricsCollector(),
                executor=executor,
                host_locking_version=3,
            )
            ours = CoreLockManager(
                "fakehost",
                total_physical_cores=8,
                collector=NoopMetricsCollector(),
                executor=executor,
                host_locking_version=3,
            )
            assert head.acquire(num_logical_cores=4, lnc_config=2).status == AllocationStatus.QUEUED
            assert ours.acquire(num_logical_cores=4, lnc_config=2).status == AllocationStatus.QUEUED
            # FIFO: head enqueued first, ours behind it.
            assert [e["entry_id"] for e in self._read_queue(locks_json)] == [head.entry_id, ours.entry_id]

            # Simulate our caller missing its whole retry budget: advance the clock
            # by 10 errors at the REAL max spacing (POLL_PERIOD + POLL_JITTER_MAX)
            # WITHOUT our manager refreshing last_seen_ts. Stay strictly inside
            # STALE_THRESHOLD -- the prune must not fire for us mid-budget.
            max_retryable_errors = 10
            budget = max_retryable_errors * (POLL_PERIOD + POLL_JITTER_MAX)
            assert budget < STALE_THRESHOLD
            clock.t += budget

            # The head polls again -> runs reconcile/prune over the temp locks.json.
            head.acquire(num_logical_cores=4, lnc_config=2)

        # Our entry survived the reconcile and kept its FIFO position behind head.
        assert [e["entry_id"] for e in self._read_queue(locks_json)] == [head.entry_id, ours.entry_id]

    def test_transient_executor_reset_recovers_without_failing_host(self, tmp_path) -> None:
        """Poll-loop tolerance contract: a SINGLE transient executor error during
        acquisition (the kind a channel reset produces) surfaces as a retryable
        LockAcquisitionError; the loop retries, the next acquire succeeds, the
        attempt completes ALLOCATED, the host is NOT marked failed, and only a tiny
        slice of the 10-error retry budget is consumed.

        Scope note: this pins the poll-loop/retry-budget integration, not the
        executor's channel rebuild itself. The transient error is injected via a
        fake executor; the production RemoteExecutor self-heal (a nulled channel is
        rebuilt on the next call) is guarded directly at the unit level by
        test_remote_executor.test_call_reconnects_after_channel_crash. Together they
        cover the bench root cause: before the self-heal a reset left the cached
        executor permanently closed, so EVERY subsequent acquire raised and burned
        all 10 retries -> OSError -> failed host.
        """
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        # Cores free from the start so a healthy acquire commits immediately; the
        # only thing standing between the caller and ALLOCATED is the transient
        # reset on the first executor use.
        self._write_locks(locks_json, locked_until=None)
        real_executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        class _TransientResetExecutor:
            """Raises a channel-reset RemoteExecutorError on its FIRST call (a transient
            reset), then self-heals: every later call delegates to the real helper
            executor, exactly as RemoteExecutor.call() rebuilds a crashed channel on
            demand before serving the next request."""

            def __init__(self, inner) -> None:
                self._inner = inner
                self.calls = 0
                self.raises = 0

            def call_function(self, func, **kwargs):
                if func is _remote_read_version_file:
                    return self._inner.call_function(func, **kwargs)
                self.calls += 1
                if self.calls == 1:
                    self.raises += 1
                    raise RemoteExecutorError("Executor is closed")
                return self._inner.call_function(func, **kwargs)

        executor = _TransientResetExecutor(real_executor)
        host = _make_ssh_host(tmp_path)

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            # No OSError / TimeoutException escapes -> the host is never marked
            # failed by context_manager_wrapper; acquisition SUCCEEDS post-reset.
            with host.get_core_allocation(
                collector=_cm_collector(), collective_ranks=2, lnc_config=2, timeout_seconds=300
            ) as alloc:
                assert isinstance(alloc, CoreAllocation)
                assert len(alloc.logical_core_ids) == 2

        # The transient reset was injected exactly once.
        assert executor.raises == 1
        # The poll loop absorbed that single transient error with only a couple of
        # inter-poll sleeps (the recovered acquire enqueues then commits) -- nowhere
        # near the max_retryable_errors budget of 10. Had the channel stayed dead
        # (OLD behavior) every acquire would raise, forcing 10 retries -> OSError and
        # a failed host; reaching ALLOCATED at all proves recovery.
        assert len(clock.sleeps) < 10
        # Committed + released -> a clean FIFO slot (no abandoned dequeue).
        assert self._read_queue(locks_json) == []


class TestSshHostRefusedCommit:
    """A single host's commit that the lock helper made without reporting the lock's expiry is refused, against the real
    helper's queue and a temp locks.json."""

    _paths = TestSshHostPollLoopIntegration._paths
    _write_locks = TestSshHostPollLoopIntegration._write_locks

    def test_cores_a_refused_commit_left_locked_are_counted_on_the_callers_collector(self, tmp_path) -> None:
        """The host's lock helper commits the cores without reporting the lock's expiry, as none this client deploys
        does, and fails the release sent for them before the commit is refused: the acquisition fails as one that cannot
        go on on this host, and the cores left locked are counted once as a failed release on the caller's collector."""
        _helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)
        executor = _HelperExecutor(_helper_committing_without_an_expiry(tmp_path), lock_file, locks_json)
        host = _make_ssh_host(tmp_path)
        collector = _RecordingCollector()

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
            pytest.raises(LockProtocolError, match="no lock expiry"),
        ):
            with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2, timeout_seconds=300):
                raise pytest.fail.Exception("the body must not run once the commit was refused")

        assert len(_core_locks(locks_json)) == 4
        assert _release_failures(collector) == [1]


class TestSshHostHoldBudgetIntegration:
    """A single-host allocation's hold budget and lease against the real helper and a temp locks.json."""

    _paths = TestSshHostPollLoopIntegration._paths
    _write_locks = TestSshHostPollLoopIntegration._write_locks
    _read_events = TestSshHostPollLoopIntegration._read_events

    def test_hold_budget_sets_the_committed_lock_expiry_and_the_yielded_lease(self, tmp_path) -> None:
        """A 120 s hold budget locks the cores until commit time + 120 s and the yielded lease
        reports that expiry. Sharing one clock with the helper shows the local deadline never
        outlives the lock, even when the commit lands mid-second."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH + 0.75)
        self._write_locks(locks_json)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)
        host = _make_ssh_host(tmp_path)

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
            patch("time.monotonic", clock.time),
            patch("random.uniform", return_value=0.0),
        ):
            with host.get_core_allocation(
                collector=_cm_collector(),
                collective_ranks=2,
                lnc_config=2,
                timeout_seconds=300,
                hold_budget_seconds=120,
            ) as alloc:
                with open(locks_json) as f:
                    locked = json.load(f)["physical_neuron_cores_lock_timeout"]
                lease = alloc.lease

        (commit,) = [e for e in self._read_events(locks_json) if e["event"] == "COMMIT"]
        assert len(locked) == 4
        assert set(locked.values()) == {commit["ts"] + 120}
        assert lease is not None
        assert lease.hold_seconds == 120
        assert lease.remote_expiry_epoch == commit["ts"] + 120
        assert lease.local_deadline_monotonic <= commit["ts"] + 120


# =============================================================================
# Soft-join during artifact upload.
#
# Covers: SshHost.soft_join_queue enqueues via acquire(ready=False) and caches
# the manager; get_core_allocation reuses the SAME cached manager (same
# entry_id, no second construction); soft_join_queue swallows errors
# (best-effort); base/LocalHost soft_join_queue is a no-op; and an end-to-end,
# no-hardware integration proving the upload-window slot reservation preserves
# FIFO ordering against a real locks.json + helper.
# =============================================================================


class _RecordingManager:
    """Fake CoreLockManager that records acquire(ready=...) calls and replays outcomes."""

    def __init__(self, entry_id: str = "entry-abc") -> None:
        self.entry_id = entry_id
        # Mirrors CoreLockManager.collector so SshHost._ensure_core_lock_manager's
        # collector-identity reuse guard can be exercised with this fake.
        self.collector = None
        self.acquire_ready_args: list[bool] = []
        self.probe_calls = 0
        self._seq: list = []
        self.dequeue_calls = 0
        self.released: list[list[int]] = []

    def probe(self, num_logical_cores, lnc_config, timeout_seconds=None):  # noqa: ARG002
        # Benign under-patience peek so the caching/reuse tests proceed to
        # acquire(ready=False).
        self.probe_calls += 1
        return AllocationOutcome(status=AllocationStatus.QUEUED, worst_case_eta=0)

    def acquire(  # noqa: ARG002
        self,
        num_logical_cores,
        lnc_config,
        timeout_seconds=None,
        ready=True,
        hold=False,
        hold_cap_seconds=None,
        *,
        soft_join=False,
    ):
        self.acquire_ready_args.append(ready)
        if self._seq:
            item = self._seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=10)

    @property
    def has_enqueued(self) -> bool:
        return bool(self.acquire_ready_args)

    def record_contention_metrics(self) -> None:
        pass

    def release(self, core_ids, *, clean_exit=True, name_entry=True) -> list[int]:  # noqa: ARG002
        self.released.append(list(core_ids))
        return []

    def dequeue(self) -> None:
        self.dequeue_calls += 1


class TestSoftJoinQueue:
    """SshHost.soft_join_queue + manager caching."""

    def test_soft_join_enqueues_ready_false_and_caches_manager(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        rec = _RecordingManager()
        ctor = _ctor_returning(rec)
        with (
            patch.object(host_management, "CoreLockManager", ctor),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn1"),
        ):
            host.soft_join_queue(collector=_cm_collector(), collective_ranks=2, lnc_config=2)

        # Exactly one ready=False enqueue; manager cached on the host.
        assert rec.probe_calls == 1
        assert rec.acquire_ready_args == [False]
        assert ctor.call_count == 1
        assert host._core_lock_manager is rec

    def test_get_core_allocation_reuses_soft_joined_manager(self, tmp_path) -> None:
        """get_core_allocation must reuse the cached manager (same entry_id, no rebuild)."""
        host = _make_ssh_host(tmp_path)
        rec = _RecordingManager(entry_id="entry-xyz")
        ctor = MagicMock(return_value=rec)
        clock = _FakeClock()
        # Same collector across soft-join and the real allocation (one attempt):
        # the reuse guard binds the cached manager to its owning collector, so
        # rec must report that same collector to be reused.
        collector = _cm_collector()
        rec.collector = collector
        with (
            patch.object(host_management, "CoreLockManager", ctor),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            host.soft_join_queue(collector=collector, collective_ranks=1, lnc_config=2)
            soft_join_mgr = host._core_lock_manager
            assert soft_join_mgr is not None, "soft join caches a core lock manager"
            entry_after_soft_join = soft_join_mgr.entry_id
            # Now the real allocation commits ready=True on the SAME manager.
            rec._seq = [AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1])]
            with host.get_core_allocation(collector=collector, collective_ranks=1, lnc_config=2) as alloc:
                assert alloc.logical_core_ids == [0]

        # No second construction; same entry_id; first poll ready=False, then ready=True.
        assert ctor.call_count == 1
        assert entry_after_soft_join == "entry-xyz"
        assert rec.acquire_ready_args == [False, True]
        assert rec.released == [[0, 1]]
        # Cache cleared on teardown so the next attempt starts fresh.
        assert host._core_lock_manager is None

    def test_soft_join_swallows_exceptions(self, tmp_path) -> None:
        """Best-effort: any failure during soft-join is logged and swallowed."""
        host = _make_ssh_host(tmp_path)
        rec = _RecordingManager()
        rec._seq = [LockAcquisitionError("boom")]
        with (
            patch.object(host_management, "CoreLockManager", _ctor_returning(rec)),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn1"),
        ):
            # Must NOT raise even though acquire raises.
            host.soft_join_queue(collector=_cm_collector(), collective_ranks=1, lnc_config=2)
        assert rec.probe_calls == 1
        assert rec.acquire_ready_args == [False]

    def _soft_join(self, host, fake_mgr, **kwargs) -> None:
        """Drive soft_join_queue with a scripted fake manager (no real SSH)."""
        with (
            patch.object(host_management, "CoreLockManager", _ctor_returning(fake_mgr)),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn1"),
        ):
            host.soft_join_queue(collector=_cm_collector(), **kwargs)

    def test_soft_join_over_patience_queued_rotates_without_enqueue(self, tmp_path) -> None:
        """An over-patience QUEUED probe rotates the host BEFORE any enqueue: it
        raises QueuePatienceRotation (a TimeoutException) without ever calling
        acquire or dequeue, and no contention metrics are flushed (none have
        accrued yet — the host was never joined)."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [],
            probe_outcomes=[
                AllocationOutcome(status=AllocationStatus.QUEUED, worst_case_eta=DEFAULT_PATIENCE_SECONDS + 1)
            ],
        )
        with pytest.raises(QueuePatienceRotation, match="rotating host") as exc_info:
            self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert isinstance(exc_info.value, TimeoutException)
        # Exactly one probe, zero enqueue, zero dequeue, no contention flush.
        assert fake_mgr.probe_calls == 1
        assert fake_mgr.acquire_calls == 0
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.metrics_calls == 0

    def test_soft_join_over_patience_retains_cached_manager(self, tmp_path) -> None:
        """After an over-patience probe rotation the cached manager is RETAINED:
        a patience rotation does not mark the host failed, so a re-selection of
        this same host reuses the unused/enqueued entry (or transparently
        re-enqueues) on the next attempt — soft-join never drops the cache."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [],
            probe_outcomes=[
                AllocationOutcome(status=AllocationStatus.QUEUED, worst_case_eta=DEFAULT_PATIENCE_SECONDS + 1)
            ],
        )
        with pytest.raises(QueuePatienceRotation, match="rotating host"):
            self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        # No enqueue and no dequeue (probe never joined the queue) ...
        assert fake_mgr.acquire_calls == 0
        assert fake_mgr.dequeue_calls == 0
        # ... and the cached manager is retained for the next attempt.
        assert host._core_lock_manager is fake_mgr
        # The retry loop's end-of-attempt abandon keeps it too and sends no dequeue.
        host.abandon_queue()
        assert host._core_lock_manager is fake_mgr
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.metrics_calls == 0

    def test_soft_join_within_patience_queued_does_not_raise(self, tmp_path) -> None:
        """A QUEUED probe whose ETA is within patience falls through to a single
        ready=False enqueue (no dequeue, no raise)."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.QUEUED, position=1, worst_case_eta=DEFAULT_PATIENCE_SECONDS)],
            probe_outcomes=[AllocationOutcome(status=AllocationStatus.QUEUED, worst_case_eta=DEFAULT_PATIENCE_SECONDS)],
        )
        self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert fake_mgr.probe_calls == 1
        assert fake_mgr.acquire_calls == 1
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.metrics_calls == 0

    def test_soft_join_draining_over_patience_does_not_raise(self, tmp_path) -> None:
        """A DRAINING probe never rotates even with an over-patience ETA
        (should_rotate returns False while draining), so it falls through to
        acquire(ready=False)."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=DEFAULT_PATIENCE_SECONDS)],
            probe_outcomes=[
                AllocationOutcome(status=AllocationStatus.DRAINING, worst_case_eta=DEFAULT_PATIENCE_SECONDS + 1)
            ],
        )
        self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert fake_mgr.probe_calls == 1
        assert fake_mgr.acquire_calls == 1
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.metrics_calls == 0

    def test_soft_join_draining_invokes_should_rotate_with_draining_true(self, tmp_path) -> None:
        """A DRAINING probe outcome must route the draining state into
        should_rotate (draining=True), making should_rotate the single
        suppression point rather than the status guard short-circuiting."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=DEFAULT_PATIENCE_SECONDS)],
            probe_outcomes=[
                AllocationOutcome(status=AllocationStatus.DRAINING, worst_case_eta=DEFAULT_PATIENCE_SECONDS + 1)
            ],
        )
        calls: list[bool] = []

        def _spy(worst_case_eta, draining, patience_seconds):
            calls.append(draining)
            return should_rotate(worst_case_eta, draining, patience_seconds=patience_seconds)

        with patch.object(host_management, "should_rotate", _spy):
            self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert calls == [True]

    def test_soft_join_probe_error_is_swallowed_without_acquire(self, tmp_path) -> None:
        """A probe RPC error is swallowed (no raise) and never reaches acquire or
        dequeue — the hard acquire in get_core_allocation takes over."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager([], probe_outcomes=[LockAcquisitionError("boom")])
        self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert fake_mgr.probe_calls == 1
        assert fake_mgr.acquire_calls == 0
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.metrics_calls == 0

    def test_soft_join_acquire_error_is_swallowed_without_dequeue(self, tmp_path) -> None:
        """With an under-patience probe, an acquire RPC error is swallowed (no
        raise) and never triggers a dequeue."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [LockAcquisitionError("boom")],
            probe_outcomes=[AllocationOutcome(status=AllocationStatus.QUEUED, worst_case_eta=0)],
        )
        self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert fake_mgr.probe_calls == 1
        assert fake_mgr.acquire_calls == 1
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.metrics_calls == 0

    def test_soft_join_unexpected_status_probe_error_is_swallowed_without_acquire(self, tmp_path) -> None:
        """An ERROR/unexpected-status probe surfaces from CoreLockManager.probe as a
        LockAcquisitionError; soft-join ignores it best-effort (no raise) and,
        because probe and acquire share one try, the round never reaches acquire
        or dequeue."""
        host = _make_ssh_host(tmp_path)
        fake_mgr = _FakeManager(
            [],
            probe_outcomes=[LockAcquisitionError("[test-host] Unexpected lock status: LockStatus.ALLOCATED")],
        )
        # Must NOT raise even though probe raises.
        self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert fake_mgr.probe_calls == 1
        assert fake_mgr.acquire_calls == 0
        assert fake_mgr.dequeue_calls == 0
        assert fake_mgr.metrics_calls == 0

    def test_soft_join_patience_disabled_falls_through_to_acquire(self, tmp_path) -> None:
        """With patience disabled (patience_seconds <= 0) should_rotate returns
        False, so an over-patience probe ETA does NOT rotate: the round falls
        through to a single acquire(ready=False) with no QueuePatienceRotation
        and no dequeue."""
        host = _make_ssh_host(tmp_path, patience_seconds=-1)
        fake_mgr = _FakeManager(
            [AllocationOutcome(status=AllocationStatus.QUEUED, position=1, worst_case_eta=DEFAULT_PATIENCE_SECONDS)],
            probe_outcomes=[
                AllocationOutcome(status=AllocationStatus.QUEUED, worst_case_eta=DEFAULT_PATIENCE_SECONDS + 1)
            ],
        )
        # Over-patience ETA but rotation disabled: must NOT raise.
        self._soft_join(host, fake_mgr, collective_ranks=1, lnc_config=2)
        assert fake_mgr.probe_calls == 1
        assert fake_mgr.acquire_calls == 1
        assert fake_mgr.dequeue_calls == 0

    def test_base_and_local_soft_join_is_noop(self, tmp_path) -> None:
        """LocalHost inherits the base no-op; it must not enqueue or error."""
        # LocalHost does not override the base no-op (uses the file-lock path).
        assert LocalHost.soft_join_queue is host_management.Host.soft_join_queue
        local = LocalHost(
            "/opt/aws/neuron/bin",
            "localhost",
            str(tmp_path),
        )
        assert local.soft_join_queue(collector=MagicMock(), collective_ranks=2, lnc_config=2) is None

    def test_base_and_local_abandon_queue_is_noop(self, tmp_path) -> None:
        assert LocalHost.abandon_queue is host_management.Host.abandon_queue
        assert LocalHost("/opt/aws/neuron/bin", "localhost", str(tmp_path)).abandon_queue() is None

    def test_abandon_queue_swallows_metric_flush_error_and_drops_manager(self, tmp_path, caplog) -> None:
        host = _make_ssh_host(tmp_path)
        assert host.abandon_queue() is None
        manager = MagicMock()
        manager.record_contention_metrics.side_effect = RuntimeError("flush broke")
        host._core_lock_manager = manager
        with caplog.at_level("WARNING"):
            host.abandon_queue()
        assert any("flush broke" in r.getMessage() for r in caplog.records)
        assert host._core_lock_manager is None

    def test_lock_signal_counts_read_the_cached_manager(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        assert host._lock_signal_counts() == (0, 0)
        host._core_lock_manager = MagicMock(bump_count=2, reenqueue_count=1)
        assert host._lock_signal_counts() == (2, 1)


_UNKNOWN_KWARG_ERROR = "poll() got an unexpected keyword argument 'hold_cap_seconds'"


class _FailingFirstExecutor(_HelperExecutor):
    """A _HelperExecutor whose first ``failures`` calls raise like a helper that rejects an argument."""

    def __init__(self, *args, failures: int = 1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._failures = failures

    def call_function(self, func, **kwargs):
        if self._failures > 0 and func is not _remote_read_version_file:
            self._failures -= 1
            raise RemoteExecutorError(f"TypeError: {_UNKNOWN_KWARG_ERROR}")
        return super().call_function(func, **kwargs)


class TestSshHostHeldPoll:
    """Held ``_poll_queue`` against the real helper: hold cap, assembly signal, capability gate."""

    _paths = TestSshHostPollLoopIntegration._paths
    _write_locks = TestSshHostPollLoopIntegration._write_locks
    _read_queue = TestSshHostPollLoopIntegration._read_queue

    def _host(self, tmp_path, executor_cls=_HelperExecutor, patience_seconds=DEFAULT_PATIENCE_SECONDS, **kwargs):
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        executor = executor_cls(helpers_file, lock_file, locks_json, **kwargs)
        host = _make_ssh_host(tmp_path, patience_seconds=patience_seconds)
        return host, executor, locks_json

    @contextlib.contextmanager
    def _wired(self, host, executor, clock):
        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            yield

    def test_held_poll_sends_patience_as_hold_cap(self, tmp_path) -> None:
        host, executor, locks_json = self._host(tmp_path, patience_seconds=321)
        self._write_locks(locks_json)
        with self._wired(host, executor, _FakeClock(start=_REALISTIC_EPOCH)):
            host._poll_queue(_cm_collector(), 2, 2, ready=False, hold=True)
        (entry,) = self._read_queue(locks_json)
        assert entry["hold"] is True
        assert entry["hold_cap"] == 321

    @pytest.mark.parametrize("patience_seconds", [0, -1])
    def test_non_positive_patience_sends_default_hold_cap(self, tmp_path, patience_seconds) -> None:
        """Patience <= 0 disables rotation; it is not a usable cap, so the default patience is sent."""
        host, executor, locks_json = self._host(tmp_path, patience_seconds=patience_seconds)
        self._write_locks(locks_json)
        with self._wired(host, executor, _FakeClock(start=_REALISTIC_EPOCH)):
            host._poll_queue(_cm_collector(), 2, 2, ready=False, hold=True)
        (entry,) = self._read_queue(locks_json)
        assert entry["hold"] is True
        assert entry["hold_cap"] == DEFAULT_PATIENCE_SECONDS

    def test_non_held_poll_sends_no_hold_cap(self, tmp_path) -> None:
        host, executor, locks_json = self._host(tmp_path, patience_seconds=321)
        self._write_locks(locks_json)
        with self._wired(host, executor, _FakeClock(start=_REALISTIC_EPOCH)):
            host._poll_queue(_cm_collector(), 2, 2, ready=False)
        (entry,) = self._read_queue(locks_json)
        assert "hold_cap" not in entry

    def test_assembled_once_held_region_is_free(self, tmp_path) -> None:
        host, executor, locks_json = self._host(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 100)
        collector = _cm_collector()
        with self._wired(host, executor, clock):
            first = host._poll_queue(collector, 2, 2, ready=False, hold=True)
            clock.sleep(5)
            busy = host._poll_queue(collector, 2, 2, ready=False, hold=True)
            with open(locks_json) as f:
                state = json.load(f)
            state["physical_neuron_cores_lock_timeout"] = {}
            with open(locks_json, "w") as f:
                json.dump(state, f)
            clock.sleep(5)
            free = host._poll_queue(collector, 2, 2, ready=False, hold=True)
        assert (first.assembled, busy.assembled, free.assembled) == (False, False, True)
        assert free.status == AllocationStatus.QUEUED

    def test_unknown_argument_redeploys_once_and_retries(self, tmp_path, caplog) -> None:
        host, executor, locks_json = self._host(tmp_path, executor_cls=_FailingFirstExecutor, failures=1)
        self._write_locks(locks_json)
        init = MagicMock(return_value=_FAKE_HOST_LOCK_CONFIG)
        with (
            self._wired(host, executor, _FakeClock(start=_REALISTIC_EPOCH)),
            patch.object(host_management.lock_client, "initialize_and_deploy", init),
            caplog.at_level("WARNING"),
        ):
            outcome = host._poll_queue(_cm_collector(), 2, 2, ready=False, hold=True)
        init.assert_called_once_with(executor)
        assert outcome.status == AllocationStatus.QUEUED
        (entry,) = self._read_queue(locks_json)
        assert entry["hold"] is True
        assert any("fakehost" in r.getMessage() and "redeploy" in r.getMessage() for r in caplog.records)

    def test_second_unknown_argument_failure_propagates(self, tmp_path) -> None:
        host, executor, locks_json = self._host(tmp_path, executor_cls=_FailingFirstExecutor, failures=2)
        self._write_locks(locks_json)
        init = MagicMock(return_value=_FAKE_HOST_LOCK_CONFIG)
        with (
            self._wired(host, executor, _FakeClock(start=_REALISTIC_EPOCH)),
            patch.object(host_management.lock_client, "initialize_and_deploy", init),
            pytest.raises(LockAcquisitionError, match="unexpected keyword argument"),
        ):
            host._poll_queue(_cm_collector(), 2, 2, ready=False, hold=True)
        init.assert_called_once_with(executor)
        assert self._read_queue(locks_json) == []

    def test_non_held_unknown_argument_does_not_redeploy(self, tmp_path) -> None:
        host, executor, locks_json = self._host(tmp_path, executor_cls=_FailingFirstExecutor, failures=1)
        self._write_locks(locks_json)
        init = MagicMock(return_value=_FAKE_HOST_LOCK_CONFIG)
        with (
            self._wired(host, executor, _FakeClock(start=_REALISTIC_EPOCH)),
            patch.object(host_management.lock_client, "initialize_and_deploy", init),
            pytest.raises(LockAcquisitionError, match="unexpected keyword argument"),
        ):
            host._poll_queue(_cm_collector(), 2, 2, ready=False)
        init.assert_not_called()

    def test_other_lock_errors_do_not_redeploy(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        rec = _RecordingManager()
        rec._seq = [LockAcquisitionError("flock timed out after 30s")]
        init = MagicMock(return_value=_FAKE_HOST_LOCK_CONFIG)
        with (
            patch.object(host, "_attempt_manager", return_value=rec),
            patch.object(host_management.lock_client, "initialize_and_deploy", init),
            pytest.raises(LockAcquisitionError, match="flock timed out"),
        ):
            host._poll_queue(_cm_collector(), 2, 2, ready=False, hold=True)
        init.assert_not_called()


class TestSoftJoinIntegration(TestSshHostPollLoopIntegration):
    """No-hardware integration: soft-join slot reservation preserves FIFO order."""

    def test_soft_join_reserves_upload_window_slot_and_preserves_fifo(self, tmp_path) -> None:
        """A soft-joins (ready=False) at slot 0 without committing even though cores
        are free; B (ready=True) cannot jump ahead; A then commits (ready=True)."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=0.0)
        self._write_locks(locks_json)  # all 8 cores free
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            mgr_a = CoreLockManager(
                "fakehost",
                total_physical_cores=8,
                collector=NoopMetricsCollector(),
                executor=executor,
                host_locking_version=3,
            )
            mgr_b = CoreLockManager(
                "fakehost",
                total_physical_cores=8,
                collector=NoopMetricsCollector(),
                executor=executor,
                host_locking_version=3,
            )

            # A soft-joins during "upload": enqueues at position 0 but does NOT
            # commit, even though all cores are free (ready=False never grabs cores).
            out_a = mgr_a.acquire(num_logical_cores=4, lnc_config=2, ready=False)
            assert out_a.status == AllocationStatus.QUEUED
            assert out_a.position == 0
            queue = self._read_queue(locks_json)
            assert [e["entry_id"] for e in queue] == [mgr_a.entry_id]
            # No cores claimed by the soft-join (slot is metadata-only).
            import json as _json

            with open(locks_json) as f:
                assert _json.load(f).get("physical_neuron_cores_lock_timeout", {}) == {}

            # B arrives ready-to-commit but must NOT jump ahead of A's reserved slot.
            out_b = mgr_b.acquire(num_logical_cores=4, lnc_config=2, ready=True)
            assert out_b.status == AllocationStatus.QUEUED
            assert [e["entry_id"] for e in self._read_queue(locks_json)] == [mgr_a.entry_id, mgr_b.entry_id]

            # A finishes uploading and commits on the SAME entry_id -> ALLOCATED.
            out_a2 = mgr_a.acquire(num_logical_cores=4, lnc_config=2, ready=True)
            assert out_a2.status == AllocationStatus.ALLOCATED
            assert out_a2.logical_cores is not None, "an ALLOCATED outcome carries its logical cores"
            assert len(out_a2.logical_cores) == 4


class TestSshHostLockVersionCheck:
    """A host that requires a newer locking protocol than this client's is refused on every attempt."""

    def test_allocation_after_a_soft_join_refused_by_the_version_still_refuses_the_host(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        newer = host_management.lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION + 1
        read = MagicMock(return_value=HostLockConfig(version=newer, mode=LockMode.LEGACY))
        collector = _cm_collector()
        with (
            patch.object(host_management.lock_client, "read_host_lock_config", read),
            patch.object(host, "_get_remote_executor", return_value=_mock_executor()),
            patch.object(host, "get_instance_type", return_value="trn2.3xlarge"),
            patch.object(host_management, "CoreLockManager") as manager_cls,
        ):
            host.soft_join_queue(collector)
            # A zero timeout keeps a client that skips the check from polling: it would time out instead.
            with pytest.raises(LockVersionError):
                with host.get_core_allocation(collector, collective_ranks=1, lnc_config=2, timeout_seconds=0):
                    pytest.fail("no cores may be allocated on a host this client does not support")
        assert read.call_count == 2
        manager_cls.assert_not_called()


@dataclass(frozen=True)
class _ResolutionMocks:
    """The stand-ins for what a host resolves its lock backend with (see ``TestSshHostLockBackendSelection``)."""

    read: MagicMock
    deploy: MagicMock
    connect: MagicMock
    executor: MagicMock


class TestSshHostLockBackendSelection:
    """Each attempt reads the host's lock config and locks the host through the backend of its lock mode: its trn-lockd
    in the trn-lockd mode, the lock helper in the legacy one."""

    OWN = host_management.lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION
    TRN_LOCKD = HostLockConfig(version=OWN, mode=LockMode.TRN_LOCKD)
    LEGACY = HostLockConfig(version=OWN, mode=LockMode.LEGACY)

    @contextlib.contextmanager
    def _resolving(self, host, configs, *, connect: MagicMock | None = None):
        """Answer the host's config reads with ``configs`` in turn (an exception raised as the read's failure); the
        helper deploy answers the legacy config and ``connect`` defaults to a trn-lockd backend on the executor."""
        mocks = _ResolutionMocks(
            read=MagicMock(side_effect=list(configs)),
            deploy=MagicMock(return_value=self.LEGACY),
            connect=connect or MagicMock(side_effect=DaemonLockBackend),
            executor=MagicMock(),
        )
        with (
            patch.object(host_management.lock_client, "read_host_lock_config", mocks.read),
            patch.object(host_management.lock_client, "initialize_and_deploy", mocks.deploy),
            patch.object(host_management, "connect_daemon_backend", mocks.connect),
            patch.object(host, "_get_remote_executor", return_value=mocks.executor),
        ):
            yield mocks

    def test_a_host_in_the_trn_lockd_mode_is_locked_through_its_trn_lockd_and_nothing_is_deployed(
        self, tmp_path
    ) -> None:
        host = _make_ssh_host(tmp_path)
        host._lock_helper_deployed = False
        with self._resolving(host, [self.TRN_LOCKD]) as mocks:
            manager = host._ensure_core_lock_manager(_cm_collector())

        assert isinstance(manager._backend, DaemonLockBackend)
        assert not manager.uses_lock_helper
        mocks.connect.assert_called_once_with(mocks.executor)
        mocks.deploy.assert_not_called()
        assert host._host_lock_mode is LockMode.TRN_LOCKD

    def test_a_legacy_host_has_the_helper_deployed_on_its_first_attempt_only(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        host._lock_helper_deployed = False
        with self._resolving(host, [self.LEGACY, self.LEGACY]) as mocks:
            managers = [host._ensure_core_lock_manager(_cm_collector()) for _ in range(2)]

        assert [manager.uses_lock_helper for manager in managers] == [True, True]
        assert mocks.read.call_count == 2
        mocks.deploy.assert_called_once_with(mocks.executor)
        mocks.connect.assert_not_called()

    def test_a_host_without_a_version_file_is_initialized_in_the_legacy_mode(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        with self._resolving(host, [None]) as mocks:
            manager = host._ensure_core_lock_manager(_cm_collector())

        mocks.deploy.assert_called_once_with(mocks.executor)
        assert manager.uses_lock_helper
        assert host._host_lock_mode is LockMode.LEGACY

    def test_a_host_requiring_a_newer_protocol_is_refused_before_anything_is_deployed_or_connected(
        self, tmp_path
    ) -> None:
        host = _make_ssh_host(tmp_path)
        host._lock_helper_deployed = False
        newer = HostLockConfig(version=self.OWN + 1, mode=LockMode.TRN_LOCKD)
        with self._resolving(host, [newer]) as mocks, pytest.raises(LockVersionError):
            host._ensure_core_lock_manager(_cm_collector())

        mocks.deploy.assert_not_called()
        mocks.connect.assert_not_called()

    def test_a_host_in_an_unknown_mode_is_refused_before_anything_is_deployed_or_connected(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        host._lock_helper_deployed = False
        with (
            self._resolving(host, [UnsupportedLockModeError("trn-lockd-v2")]) as mocks,
            pytest.raises(UnsupportedLockModeError),
        ):
            host._ensure_core_lock_manager(_cm_collector())

        mocks.deploy.assert_not_called()
        mocks.connect.assert_not_called()

    def test_a_session_follows_its_host_to_trn_lockd_and_back(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        host._lock_helper_deployed = False
        with self._resolving(host, [self.LEGACY, self.TRN_LOCKD, self.LEGACY]) as mocks:
            managers = [host._ensure_core_lock_manager(_cm_collector()) for _ in range(3)]

        assert [manager.uses_lock_helper for manager in managers] == [True, False, True]
        # Back on the lock helper, the host has it deployed again: a revert leaves none deployed there.
        assert mocks.deploy.call_count == 2
        mocks.connect.assert_called_once_with(mocks.executor)

    def test_a_host_whose_trn_lockd_cannot_be_reached_is_not_locked_through_its_legacy_files(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        connect = MagicMock(side_effect=LockDaemonUnavailableError("lock daemon unavailable"))
        with (
            self._resolving(host, [self.TRN_LOCKD], connect=connect) as mocks,
            pytest.raises(LockDaemonUnavailableError),
        ):
            host._ensure_core_lock_manager(_cm_collector())

        mocks.deploy.assert_not_called()
        assert host._core_lock_manager is None

    def test_a_failed_read_is_sent_once_more(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        with self._resolving(host, [RemoteExecutorError("Executor is closed"), self.LEGACY]) as mocks:
            manager = host._ensure_core_lock_manager(_cm_collector())

        assert manager.uses_lock_helper
        assert mocks.read.call_count == 2

    def test_a_read_that_fails_twice_drops_the_host_as_unreachable(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        failures = [RemoteExecutorError("Executor is closed"), RemoteExecutorError("Channel I/O failed")]
        with self._resolving(host, failures), pytest.raises(OSError, match="failed twice"):
            host._ensure_core_lock_manager(_cm_collector())


class TestSshHostLockedThroughTrnLockd:
    """What a host locked through its trn-lockd does without the lock helper."""

    def test_the_post_lock_drain_check_asks_trn_lockd(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        host._host_lock_mode = LockMode.TRN_LOCKD
        executor = MagicMock()
        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host_management, "DaemonLockBackend") as daemon_cls,
        ):
            daemon_cls.return_value.is_host_draining.return_value = remote_lock_scripts.LockResult(
                status=remote_lock_scripts.LockStatus.DRAINING
            )
            assert host._should_run_post_lock() is False

        daemon_cls.assert_called_once_with(executor)

    def test_cores_trn_lockd_did_not_unlock_are_not_released_by_expiry_alone(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        executor = MagicMock()
        manager = CoreLockManager(
            "fakehost",
            8,
            _cm_collector(),
            executor=executor,
            host_locking_version=host_management.lock_client.DEFAULT_LOCKING_PROTOCOL_VERSION,
            backend=DaemonLockBackend(executor),
        )

        left = host._release_by_expiry_alone(manager, [0, 1])

        assert left.still_locked == (0, 1)
        assert "trn-lockd" in str(left)
        executor.call_function.assert_not_called()

    def test_a_held_poll_failing_on_an_argument_is_not_answered_with_a_helper_redeploy(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        manager = MagicMock(uses_lock_helper=False)
        manager.acquire.side_effect = LockAcquisitionError(_UNKNOWN_KWARG_ERROR)
        with (
            patch.object(host, "_attempt_manager", return_value=manager),
            patch.object(host, "_redeploy_lock_helper") as redeploy,
            pytest.raises(LockAcquisitionError),
        ):
            host._poll_queue(_cm_collector(), 2, 2, ready=False, hold=True)

        redeploy.assert_not_called()

    def test_a_release_failing_on_an_argument_is_not_answered_with_a_helper_redeploy(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        manager = MagicMock(uses_lock_helper=False)
        manager.release.side_effect = [RemoteExecutorError(f"TypeError: {_UNKNOWN_KWARG_ERROR}"), []]
        with patch.object(host, "_redeploy_lock_helper") as redeploy, patch.object(host, "_reconnect"):
            host._release_with_one_retry(manager, [0, 1])

        redeploy.assert_not_called()
        assert [call.kwargs.get("name_entry", True) for call in manager.release.call_args_list] == [True, True]


class TestSshHostPatienceWhileAcquiring:
    """A single host's acquisition leaves the queue and rotates once its worst-case wait has grown past its patience,
    as its soft-join would have, unless its slot is held; against the real lock helper on a fake clock."""

    _paths = TestSshHostPollLoopIntegration._paths
    _write_locks = TestSshHostPollLoopIntegration._write_locks
    _read_queue = TestSshHostPollLoopIntegration._read_queue
    _read_events = TestSshHostPollLoopIntegration._read_events

    @contextlib.contextmanager
    def _single_host_behind_a_group_member(self, tmp_path, *, hold_cap_seconds: int, host_joins_first: bool = True):
        """A single host ``host`` that soft-joined an 8-core host behind ``member``, another caller asking for every core
        of the host that joined first without a hold, as a group member uploading does, so that the host's probe passed
        it over. The member then holds its slot with ``hold_cap_seconds`` as its hold cap, as a member does once its own
        upload has ended, and the lock helper sets every core aside for it; from then on the member's slot is refreshed
        before each of the host's lock helper calls, as a member's held refreshes keep it while the group waits, so the
        lock helper never drops it as stale. Without ``host_joins_first`` the host has not soft-joined when the member
        holds its slot. Yields ``(host, member, locks_json, clock, collector)`` on the fake clock, ``collector`` being
        the one the host soft-joins for."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)
        member = CoreLockManager(
            "fakehost",
            8,
            NoopMetricsCollector(),
            executor=_HelperExecutor(helpers_file, lock_file, locks_json),
            host_locking_version=3,
        )
        holding = threading.Event()

        def refresh_the_held_member(_calls: int, _locks_json: str) -> None:
            if holding.is_set():
                assert member.refresh_slot() is not None

        executor = _HelperExecutor(helpers_file, lock_file, locks_json, on_call=refresh_the_held_member)
        host = _make_ssh_host(tmp_path)
        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
            patch("random.uniform", return_value=0.0),
        ):
            collector = _RecordingCollector()
            member.acquire(num_logical_cores=4, lnc_config=2, ready=False, soft_join=True)
            if host_joins_first:
                host.soft_join_queue(collector, collective_ranks=2, lnc_config=2)
                assert [entry["entry_id"] for entry in self._read_queue(locks_json)][0] == member.entry_id
            assert member.hold_slot(hold_cap_seconds)
            assert member.refresh_slot() is not None
            holding.set()
            yield host, member, locks_json, clock, collector

    def test_a_caller_whose_wait_grows_past_its_patience_while_it_waits_for_cores_leaves_the_queue_and_rotates(
        self, tmp_path
    ) -> None:
        """Once the group member ahead holds its slot, every core of the host is set aside for it for its 300 s hold cap,
        so the first poll of the single host's acquisition finds its worst-case wait past its 180 s patience: the host
        leaves the queue and rotates, as its soft-join would have, rather than wait for the whole group. The rotation
        says it came while acquiring, after the upload it throws away, and is counted as such."""
        with self._single_host_behind_a_group_member(tmp_path, hold_cap_seconds=300) as rig:
            host, member, locks_json, _clock, collector = rig
            joined = host._core_lock_manager
            assert joined is not None
            with pytest.raises(QueuePatienceRotation) as raised:
                with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2, timeout_seconds=900):
                    raise pytest.fail.Exception("the body must not run once the caller rotated")

        quoted = re.fullmatch(
            r"\[fakehost\] Queue ETA (\d+)s exceeds patience 180s while acquiring, after its upload; rotating host",
            str(raised.value),
        )
        assert quoted is not None, str(raised.value)
        assert int(quoted.group(1)) > DEFAULT_PATIENCE_SECONDS
        assert _recorded(collector, MetricName.CORE_LOCK_PATIENCE_ROTATION_AFTER_UPLOAD_COUNT) == [1]
        own_events = [e["event"] for e in self._read_events(locks_json) if e.get("entry_id") == joined.entry_id]
        assert own_events == ["ENQUEUE", "DEQUEUE"]
        assert [entry["entry_id"] for entry in self._read_queue(locks_json)] == [member.entry_id]
        assert host._core_lock_manager is None

    def test_a_caller_whose_probe_finds_its_wait_past_its_patience_rotates_before_it_joins_or_uploads(
        self, tmp_path
    ) -> None:
        """Control: the group member holds its slot before the single host soft-joins, so the host's probe already
        finds its worst-case wait past its patience. The host rotates before it joins the queue, with nothing uploaded
        to throw away: the rotation does not say it came while acquiring, nor is it counted as one after an upload."""
        with self._single_host_behind_a_group_member(tmp_path, hold_cap_seconds=300, host_joins_first=False) as rig:
            host, member, locks_json, _clock, collector = rig
            with pytest.raises(QueuePatienceRotation) as raised:
                host.soft_join_queue(collector, collective_ranks=2, lnc_config=2)

        quoted = re.fullmatch(r"\[fakehost\] Queue ETA (\d+)s exceeds patience 180s, rotating host", str(raised.value))
        assert quoted is not None, str(raised.value)
        assert _recorded(collector, MetricName.CORE_LOCK_PATIENCE_ROTATION_AFTER_UPLOAD_COUNT) == []
        assert [entry["entry_id"] for entry in self._read_queue(locks_json)] == [member.entry_id]

    def test_a_caller_whose_wait_stays_within_its_patience_keeps_polling_until_it_commits(self, tmp_path) -> None:
        """Control: the group member ahead holds its slot with a 60 s hold cap, so the single host's worst-case wait is
        within its patience. It keeps polling, without leaving the queue, and commits once the member's hold cap has
        lapsed, which moves the member's entry to the tail; the member's entry, refreshed all along, is never dropped as
        stale."""
        with self._single_host_behind_a_group_member(tmp_path, hold_cap_seconds=60) as rig:
            host, member, locks_json, clock, collector = rig
            joined = host._core_lock_manager
            assert joined is not None
            with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2, timeout_seconds=900):
                committed_at = clock.time()
                committed = len(_core_locks(locks_json))

        assert committed == 4
        assert _REALISTIC_EPOCH + 60 <= committed_at <= _REALISTIC_EPOCH + 60 + 2 * POLL_PERIOD
        events = self._read_events(locks_json)
        assert "DEQUEUE" not in [e["event"] for e in events]
        commits = [e for e in events if e["event"] == "COMMIT"]
        assert [e["caller"].split(":")[0] for e in commits] == [joined.entry_id]
        member_events = [e["event"] for e in events if e.get("entry_id") == member.entry_id]
        assert "PRUNE" not in member_events
        assert member_events[-2:] == ["RESERVE_EXPIRED", "BUMP"]

    def test_a_caller_whose_own_slot_is_held_waits_past_its_patience_without_rotating(self, tmp_path) -> None:
        """A slot the lock helper has answered a held refresh of keeps its place however long the wait it is quoted:
        the host waits behind another caller's 400 s lease, past its patience, and commits once the lease has ended."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)
        host = _make_ssh_host(tmp_path)
        lessee = CoreLockManager("fakehost", 8, NoopMetricsCollector(), executor=executor, host_locking_version=3)
        collector = _RecordingCollector()

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
            patch("random.uniform", return_value=0.0),
        ):
            host.soft_join_queue(collector, collective_ranks=2, lnc_config=2)
            # The lessee is placed past the unheld slot and commits every core for 400 s.
            lease = [lessee.acquire(4, 2, timeout_seconds=400) for _ in range(2)][-1].lease
            assert lease is not None and lease.remote_expiry_epoch is not None
            joined = host._core_lock_manager
            assert joined is not None and joined.hold_slot(300)
            assert joined.refresh_slot() is not None
            with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2, timeout_seconds=900):
                committed_at = clock.time()

        assert lease.remote_expiry_epoch - _REALISTIC_EPOCH > DEFAULT_PATIENCE_SECONDS
        assert lease.remote_expiry_epoch <= committed_at < lease.remote_expiry_epoch + POLL_PERIOD
        assert "DEQUEUE" not in [e["event"] for e in self._read_events(locks_json)]


# =============================================================================
# Per-attempt CoreLockManager lifetime (F2).
#
# The HostManager keeps ONE SshHost per alias for the whole pytest-worker
# session. Before the fix, SshHost cached its CoreLockManager once per host and
# never cleared it, so the manager's entry_id, captured collector, and latched
# fairness counters bled across every later test on the
# same host. These tests pin the fix: the cached manager is bound to its owning
# collector and dropped on teardown, so each allocation attempt gets a fresh
# manager (new entry_id, rebound collector, reset counters) while soft-join ->
# commit reuse within one attempt (same collector) is preserved.
# =============================================================================


class _RecordingCollector(NoopMetricsCollector):
    """Captures record_metric/record_timer calls so per-collector attribution is observable."""

    def __init__(self, test_name: str = "rec") -> None:
        self.test_name = test_name
        self.metrics: list[tuple] = []
        self.timers: list[tuple] = []

    def record_metric(self, name, value, unit: str = "None") -> None:  # noqa: D102
        self.metrics.append((name, value, unit))

    def record_timer(self, name, duration_seconds) -> None:  # noqa: D102
        self.timers.append((name, duration_seconds))


class TestManagerLifetimePerAttempt(TestSshHostPollLoopIntegration):
    """No-hardware integration proving per-attempt manager lifetime (F2)."""

    def _metric_values(self, collector, name):
        return [v for (n, v, _u) in collector.metrics if n == name]

    def test_manager_resets_across_attempts_on_same_host(self, tmp_path) -> None:
        """Two attempts on the SAME SshHost (different collectors) each get a fresh
        manager: distinct entry_id, rebound collector, and per-attempt counters
        recorded on the owning collector only.

        Before the fix this was impossible: the cached manager's fairness counters
        latched after attempt #1, attributing attempt #2's metrics onto
        attempt #1's collector. This exercises the exact cross-test bleed F2
        describes over the real helper + a temp locks.json.
        """
        import json as _json

        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # Attempt #1: cores busy with ETA ~100s (<= patience, so no rotation) ->
        # the caller enqueues, then cores are freed before the 2nd poll so it
        # commits THROUGH the queue.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 100)

        def free_cores_on_second_call(call_n, path):
            if call_n == 2:
                with open(path) as f:
                    state = _json.load(f)
                state["physical_neuron_cores_lock_timeout"] = {}
                with open(path, "w") as f:
                    _json.dump(state, f)

        executor = _HelperExecutor(helpers_file, lock_file, locks_json, on_call=free_cores_on_second_call)
        host = _make_ssh_host(tmp_path)
        col1 = _RecordingCollector("attempt-1")
        col2 = _RecordingCollector("attempt-2")

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            with host.get_core_allocation(collector=col1, collective_ranks=4, lnc_config=2, timeout_seconds=300) as a1:
                mgr1 = host._core_lock_manager
                assert mgr1 is not None, "an active allocation caches its core lock manager"
                entry1 = mgr1.entry_id
                assert mgr1.collector is col1
                assert len(a1.logical_core_ids) == 4
            # Teardown drops the cache so the next attempt cannot reuse it.
            assert host._core_lock_manager is None

            # Attempt #2: freed cores -> commits THROUGH the queue on a later poll.
            with host.get_core_allocation(collector=col2, collective_ranks=4, lnc_config=2, timeout_seconds=300) as a2:
                mgr2 = host._core_lock_manager
                assert mgr2 is not None, "an active allocation caches its core lock manager"
                entry2 = mgr2.entry_id
                assert mgr2.collector is col2
                assert len(a2.logical_core_ids) == 4
            assert host._core_lock_manager is None

        # Distinct entry_id minted per attempt (not once per host).
        assert entry1 != entry2
        # Each attempt's contention counter is recorded exactly once on its OWN
        # collector (proving the manager + collector binding reset per attempt).
        assert len(self._metric_values(col1, MetricName.CORE_LOCK_NO_CORES_COUNT)) == 1
        assert len(self._metric_values(col2, MetricName.CORE_LOCK_NO_CORES_COUNT)) == 1

    def test_distinct_collectors_get_distinct_managers_no_cross_attribution(self, tmp_path) -> None:
        """Two back-to-back attempts (different collectors) on the same host
        mint distinct managers/entry_ids; neither collector receives the other's metrics."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)  # all cores free -> instant ALLOCATED
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)
        host = _make_ssh_host(tmp_path)
        col1 = _RecordingCollector("attempt-1")
        col2 = _RecordingCollector("attempt-2")

        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn1"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
        ):
            with host.get_core_allocation(collector=col1, collective_ranks=4, lnc_config=2) as a1:
                mgr1 = host._core_lock_manager
                assert mgr1 is not None, "an active allocation caches its core lock manager"
                entry1 = mgr1.entry_id
                assert mgr1.collector is col1
                assert len(a1.logical_core_ids) == 4
            with host.get_core_allocation(collector=col2, collective_ranks=4, lnc_config=2) as a2:
                mgr2 = host._core_lock_manager
                assert mgr2 is not None, "an active allocation caches its core lock manager"
                entry2 = mgr2.entry_id
                assert mgr2.collector is col2
                assert len(a2.logical_core_ids) == 4

        assert mgr1 is not mgr2
        assert entry1 != entry2
        # Each attempt's metrics are attributed to its own collector only.
        assert len(self._metric_values(col1, MetricName.CORE_LOCK_NO_CORES_COUNT)) == 1
        assert len(self._metric_values(col2, MetricName.CORE_LOCK_NO_CORES_COUNT)) == 1


# =============================================================================
# End-to-end manager <-> helper integration under concurrent reservations (IT-4 / T9).
#
# These tests drive one or more REAL CoreLockManager instances (and, where the
# stay/rotate decision is under test, the real SshHost poll loop) against the
# REAL lock helper (remote_lock_scripts) over a single shared temp locks.json
# via _HelperExecutor. They prove the concurrent per-entry reservation model
# behaves correctly end-to-end: disjoint concurrent landing, soft-join entry_id
# reuse, manager-layer W-lazy (a ready waiter is not blocked by an uploading
# predecessor), patience that stays on a within-patience concurrent ETA,
# long-upload bump + eventual commit, RESERVE_EXPIRED observability in the event
# log, and drain-then-grant in FIFO order.
#
# T9: the manager consumes the SAME wire LockResult surface as before, so no
# manager source change is required -- these tests pass against the unmodified
# manager/poll loop, confirming transparency.
# =============================================================================


class TestManagerConcurrentReservationE2E(TestSshHostPollLoopIntegration):
    """Multiple managers over one shared locks.json under concurrent reservations."""

    def _mk_mgr(self, executor) -> CoreLockManager:
        """A real CoreLockManager bound to the shared helper executor (8-core host)."""
        return CoreLockManager(
            "fakehost",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=executor,
            host_locking_version=3,
        )

    def _free_all_cores(self, locks_json) -> None:
        """Clear all live core locks while preserving the queue/drain fields."""
        import json as _json

        with open(locks_json) as f:
            state = _json.load(f)
        state["physical_neuron_cores_lock_timeout"] = {}
        with open(locks_json, "w") as f:
            _json.dump(state, f)

    def _clear_drain(self, locks_json) -> None:
        """Disable drain while preserving the queue (does not wipe the file)."""
        import json as _json

        with open(locks_json) as f:
            state = _json.load(f)
        state.pop("draining_enabled_with_timeout", None)
        with open(locks_json, "w") as f:
            _json.dump(state, f)

    def _assert_disjoint(self, allocations) -> None:
        """No physical core may appear in two managers' allocations simultaneously."""
        seen: set[int] = set()
        for cores in allocations:
            block = set(cores or [])
            overlap = block & seen
            assert not overlap, f"physical core double-allocated across managers: {sorted(overlap)}"
            seen |= block

    def test_multiple_managers_land_concurrently_disjoint(self, tmp_path) -> None:
        """N managers (distinct entry_ids) over ONE locks.json each request w-cores
        that together fit (4 x 2 cores on an 8-core host). Each soft-joins
        (ready=False) then commits (ready=True). Every manager reaches ALLOCATED on
        DISJOINT physical cores, no core is double-allocated, and the helper event
        log contains only ENQUEUE/COMMIT (no ACQUIRE -- the fast path is gone)."""
        import random

        random.seed(42)
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)  # all 8 cores free
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            managers = [self._mk_mgr(executor) for _ in range(4)]
            # Soft-join: each anchors a FIFO slot (ready=False) without grabbing cores.
            for mgr in managers:
                out = mgr.acquire(num_logical_cores=1, lnc_config=2, ready=False)
                assert out.status == AllocationStatus.QUEUED
            # Four distinct entry_ids enqueued, no cores claimed by the soft-joins.
            queue = self._read_queue(locks_json)
            assert {e["entry_id"] for e in queue} == {m.entry_id for m in managers}
            import json as _json

            with open(locks_json) as f:
                assert _json.load(f).get("physical_neuron_cores_lock_timeout", {}) == {}

            # Commit: one ready=True poll per manager (the soft-joined entry already
            # exists, so reconcile reserves its block and it commits the same poll).
            allocations = []
            for mgr in managers:
                out = mgr.acquire(num_logical_cores=1, lnc_config=2, ready=True)
                assert out.status == AllocationStatus.ALLOCATED
                assert out.physical_cores is not None and len(out.physical_cores) == 2
                allocations.append(out.physical_cores)

        # Every manager landed on a disjoint pair; all 8 cores used exactly once.
        self._assert_disjoint(allocations)
        assert sorted(c for block in allocations for c in block) == list(range(8))

        # Event log: only ENQUEUE + COMMIT transitions -- the fast-path ACQUIRE is gone.
        events = self._read_events(locks_json)
        kinds = {e["event"] for e in events}
        assert "ACQUIRE" not in kinds
        assert kinds == {"ENQUEUE", "COMMIT"}
        assert sum(e["event"] == "ENQUEUE" for e in events) == 4
        assert sum(e["event"] == "COMMIT" for e in events) == 4

    def test_soft_join_reuses_entry_id_through_commit(self, tmp_path) -> None:
        """One manager soft-joins (ready=False -> QUEUED) then commits
        (ready=True -> ALLOCATED) on the SAME entry_id: no re-enqueue on the happy
        path (re_enqueued/bump counters stay 0) and the queue never holds two
        entries for it."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)  # all cores free
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            mgr = self._mk_mgr(executor)
            entry_id = mgr.entry_id

            # Poll #1: soft-join (ready=False) -> IN_QUEUE, exactly one queue entry.
            out1 = mgr.acquire(num_logical_cores=2, lnc_config=2, ready=False)
            assert out1.status == AllocationStatus.QUEUED
            queue = self._read_queue(locks_json)
            assert [e["entry_id"] for e in queue] == [entry_id]

            # Poll #2: commit (ready=True) on the SAME cached entry_id -> ALLOCATED.
            out2 = mgr.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out2.status == AllocationStatus.ALLOCATED
            assert out2.physical_cores is not None and len(out2.physical_cores) == 4

            # Same entry_id throughout; no re-enqueue and no bump on the happy path.
            assert mgr.entry_id == entry_id
            assert mgr._reenqueue_count == 0
            assert mgr._bump_count == 0
            # Committed + removed -> queue empty (never two entries for this id).
            assert self._read_queue(locks_json) == []

        # Event log: a single ENQUEUE for this entry_id then its COMMIT; no
        # second ENQUEUE, no BUMP/PRUNE/RESERVE_EXPIRED (no re-enqueue happened).
        events = self._read_events(locks_json)
        enqueues = [e for e in events if e["event"] == "ENQUEUE" and e.get("entry_id") == entry_id]
        commits = [e for e in events if e["event"] == "COMMIT" and str(e.get("caller", "")).startswith(entry_id)]
        assert len(enqueues) == 1
        assert len(commits) == 1
        assert not any(e["event"] in {"BUMP", "PRUNE", "RESERVE_EXPIRED"} for e in events)

    def test_ready_waiter_not_blocked_by_uploading_manager(self, tmp_path) -> None:
        """Manager A soft-joins and stays ready=False (a long upload); manager B
        (behind A) soft-joins then polls ready=True. B reaches ALLOCATED while A is
        still not-ready (manager-layer W-lazy: a ready waiter backfills past a
        not-ready predecessor), then A commits onto disjoint cores."""
        import random

        random.seed(42)
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)  # all cores free
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            mgr_a = self._mk_mgr(executor)
            mgr_b = self._mk_mgr(executor)

            # A soft-joins at the head and stays not-ready (uploading).
            out_a = mgr_a.acquire(num_logical_cores=2, lnc_config=2, ready=False)
            assert out_a.status == AllocationStatus.QUEUED
            assert out_a.position == 0
            # B soft-joins behind A, then commits ready=True.
            out_b0 = mgr_b.acquire(num_logical_cores=2, lnc_config=2, ready=False)
            assert out_b0.status == AllocationStatus.QUEUED
            assert out_b0.position == 1
            out_b = mgr_b.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_b.status == AllocationStatus.ALLOCATED
            assert out_b.physical_cores is not None and len(out_b.physical_cores) == 4

            # A is STILL in the queue and STILL not-ready: B backfilled past it.
            queue = self._read_queue(locks_json)
            a_entry = next(e for e in queue if e["entry_id"] == mgr_a.entry_id)
            assert a_entry.get("ready", False) is False

            # A finishes uploading and commits on the SAME entry_id -> disjoint cores.
            out_a2 = mgr_a.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_a2.status == AllocationStatus.ALLOCATED
            assert out_a2.physical_cores is not None and len(out_a2.physical_cores) == 4

        self._assert_disjoint([out_b.physical_cores, out_a2.physical_cores])

    def test_patience_stays_on_host_with_concurrent_eta(self, tmp_path) -> None:
        """A board where the OLD serial ETA would exceed patience (so the caller
        would rotate) but the NEW concurrent ETA is within patience because the
        caller fits alongside its predecessor. The manager stays (does not rotate)
        and eventually ALLOCATEs onto cores disjoint from its predecessor."""
        import random

        random.seed(42)
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # All 8 cores busy until +170s. Concurrent ETA for a 4-core caller that
        # backfills past a 4-core predecessor is ~170s (<= patience 180s). The OLD
        # serial model would stack the predecessor's 60s hold on top (~230s),
        # exceeding patience and forcing a rotation.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 170)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            pred = self._mk_mgr(executor)
            caller = self._mk_mgr(executor)

            # Predecessor anchors the head (4 cores). Caller enqueues behind it.
            assert pred.acquire(num_logical_cores=2, lnc_config=2, ready=True).status == AllocationStatus.QUEUED
            out = caller.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out.status == AllocationStatus.QUEUED
            assert out.position == 1
            # Concurrent-aware ETA is within patience -> the manager would NOT rotate.
            assert out.worst_case_eta is not None
            assert out.worst_case_eta <= DEFAULT_PATIENCE_SECONDS
            assert not should_rotate(out.worst_case_eta, draining=False, patience_seconds=DEFAULT_PATIENCE_SECONDS)
            # The serial-model ETA (predecessor hold stacked on the lock) would have
            # exceeded patience, proving the difference is the concurrent model.
            serial_eta = out.worst_case_eta + 60
            assert serial_eta > DEFAULT_PATIENCE_SECONDS

            # Cores free; both reserve disjoint blocks and commit in FIFO order.
            self._free_all_cores(locks_json)
            out_pred = pred.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            out_caller = caller.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_pred.status == AllocationStatus.ALLOCATED
            assert out_caller.status == AllocationStatus.ALLOCATED

        self._assert_disjoint([out_pred.physical_cores, out_caller.physical_cores])

    def test_long_upload_bumps_then_reenqueues(self, tmp_path) -> None:
        """A manager that stays ready=False past its one-shot readiness grace is
        bumped to the tail by reconcile (a sole-entry bump is a tail re-enqueue).
        The manager observes the bump (bump_count increments; reenqueue_count stays
        0 -- a bump is distinct from a stale-prune re-enqueue) and ultimately still
        commits once ready."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)  # all cores free
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            mgr = self._mk_mgr(executor)

            # Poll #1: soft-join at the head (ready=False); no grace opened yet.
            assert mgr.acquire(num_logical_cores=2, lnc_config=2, ready=False).status == AllocationStatus.QUEUED
            # Poll #2: reconcile opens the head's one-shot readiness grace.
            out2 = mgr.acquire(num_logical_cores=2, lnc_config=2, ready=False)
            assert out2.status == AllocationStatus.QUEUED
            assert mgr._bump_count == 0

            # Let the readiness grace lapse (still well within STALE_THRESHOLD so the
            # entry is bumped to the tail, NOT pruned).
            clock.sleep(remote_lock_scripts.COMMIT_WINDOW + 1)

            # Poll #3: reconcile bumps the stuck not-ready head to the tail.
            out3 = mgr.acquire(num_logical_cores=2, lnc_config=2, ready=False)
            assert out3.status == AllocationStatus.QUEUED
            assert mgr._bump_count >= 1
            assert mgr._reenqueue_count == 0

            # Poll #4: now ready -> reserve + commit on the same entry_id.
            out4 = mgr.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out4.status == AllocationStatus.ALLOCATED
            assert out4.physical_cores is not None and len(out4.physical_cores) == 4

        # The bump is observable in the event log; no prune occurred.
        events = self._read_events(locks_json)
        assert any(e["event"] == "BUMP" and e.get("entry_id") == mgr.entry_id for e in events)
        assert not any(e["event"] == "PRUNE" for e in events)
        # Single allocation -> trivially no double-allocation.
        self._assert_disjoint([out4.physical_cores])

    def test_vanished_reserver_reserve_expired_in_event_log(self, tmp_path) -> None:
        """A vanisher V is granted a reservation (by a follower's reconcile) then
        stops polling. Advancing the clock past its commit deadline makes reconcile
        reclaim the tiles and log RESERVE_EXPIRED (observability = event log, not a
        manager metric). A live manager B behind it then commits the freed cores
        once V is finally pruned."""
        import random

        random.seed(42)
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        self._write_locks(locks_json)  # all cores free
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            vanisher = self._mk_mgr(executor)  # wants ALL 8 cores -> blocks the follower
            follower = self._mk_mgr(executor)  # wants 4 cores, behind the vanisher

            # V enqueues at the head (ready, unreserved).
            assert vanisher.acquire(num_logical_cores=4, lnc_config=2, ready=True).status == AllocationStatus.QUEUED
            # B's poll runs reconcile, which reserves V its 8-core block; B is a
            # barrier behind it. V now holds a reservation it must commit soon.
            out_b = follower.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_b.status == AllocationStatus.QUEUED
            v_entry = next(e for e in self._read_queue(locks_json) if e["entry_id"] == vanisher.entry_id)
            assert v_entry.get("reserved_region")

            # V vanishes. Advance past its commit deadline; B's next poll reclaims
            # the reservation (RESERVE_EXPIRED) -- V keeps its FIFO slot for now.
            clock.sleep(remote_lock_scripts.COMMIT_WINDOW + 1)
            out_b2 = follower.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_b2.status == AllocationStatus.QUEUED
            events = self._read_events(locks_json)
            assert any(e["event"] == "RESERVE_EXPIRED" and e.get("entry_id") == vanisher.entry_id for e in events)

            # B keeps polling (refreshing its own liveness). V never polls, so once
            # it goes stale it is pruned and B commits the freed cores.
            out = out_b2
            for _ in range(20):
                clock.sleep(POLL_PERIOD)
                out = follower.acquire(num_logical_cores=2, lnc_config=2, ready=True)
                if out.status == AllocationStatus.ALLOCATED:
                    break
            assert out.status == AllocationStatus.ALLOCATED
            assert out.physical_cores is not None and len(out.physical_cores) == 4

        # V is gone from the queue and a PRUNE was logged for it.
        assert all(e["entry_id"] != vanisher.entry_id for e in self._read_queue(locks_json))
        events = self._read_events(locks_json)
        assert any(e["event"] == "PRUNE" and e.get("entry_id") == vanisher.entry_id for e in events)
        # The committed cores are B's alone (V vanished) -> no double-allocation.
        self._assert_disjoint([out.physical_cores])

    def test_drain_keeps_managers_polling_then_grants(self, tmp_path) -> None:
        """While draining, managers receive DRAINING and hold their FIFO positions;
        once drain is disabled they commit in FIFO order onto disjoint cores."""
        import random

        random.seed(42)
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # All cores free but the host is draining (far beyond the test).
        self._write_locks(locks_json, draining_until=int(_REALISTIC_EPOCH) + 100000)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)

        with patch("time.time", clock.time), patch("time.sleep", clock.sleep):
            mgr_a = self._mk_mgr(executor)
            mgr_b = self._mk_mgr(executor)

            # Both enqueue while draining: DRAINING (grants withheld), FIFO positions.
            out_a = mgr_a.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            out_b = mgr_b.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_a.status == AllocationStatus.DRAINING and out_a.position == 0
            assert out_b.status == AllocationStatus.DRAINING and out_b.position == 1

            # Re-poll: still draining, positions preserved (stay-and-probe, no grant).
            out_a2 = mgr_a.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            out_b2 = mgr_b.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_a2.status == AllocationStatus.DRAINING and out_a2.position == 0
            assert out_b2.status == AllocationStatus.DRAINING and out_b2.position == 1

            # Disable drain -> next polls commit in FIFO order (head first).
            self._clear_drain(locks_json)
            out_a3 = mgr_a.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            out_b3 = mgr_b.acquire(num_logical_cores=2, lnc_config=2, ready=True)
            assert out_a3.status == AllocationStatus.ALLOCATED
            assert out_b3.status == AllocationStatus.ALLOCATED

        self._assert_disjoint([out_a3.physical_cores, out_b3.physical_cores])


class _TimerRecordingCollector(NoopMetricsCollector):
    """Collector spy that captures timed metric names. The recoverable-host wait uses
    ``collector.timer(...)``, whose context records via ``record_timer`` on exit — a bare
    MagicMock's ``timer()`` wouldn't run that context, so we inherit the real ``timer`` (it
    returns a _TimerContext bound to this collector) and just capture the name."""

    def __init__(self):
        self.timed: list[str] = []

    def record_timer(self, name: str, duration_seconds: float) -> None:
        self.timed.append(name)


class TestHostStateAssignment:
    """Tests for HostManager assignment against the host-state store."""

    def setup_method(self):
        self._patchers = []

    def teardown_method(self):
        # Reverse order: patches stacked on the same target must be undone LIFO, or the
        # target is left pointing at an intermediate mock instead of the real object.
        for p in reversed(self._patchers):
            p.stop()

    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    def _make_manager(self, temp_dir, target_hosts, needs_local_host=None, hosts_recoverable=False):
        def fake_make(alias, **_kwargs):
            return MagicMock(get_host_id=MagicMock(return_value=alias), connection=MagicMock())

        # Patch SshHost so lazily-built hosts yield alias-carrying mocks rather
        # than opening real connections.
        patcher = patch("test.utils.host_management.SshHost", side_effect=fake_make)
        patcher.start()
        self._patchers.append(patcher)
        # Build + initialize the store and inject it, mirroring the factory (which needs a
        # local host when there are no static hosts — i.e. a local hardware run).
        resolved_needs_local = (len(target_hosts) < 1) if needs_local_host is None else needs_local_host
        return HostManager(
            state_store=_initialized_store(temp_dir, target_hosts),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=resolved_needs_local,
            hosts_recoverable=hosts_recoverable,
        )

    def _assign(self, manager, platform=Platforms.TRN2, collector=None, num_of_physical_cores_needed=1):
        # __get_host_assignment__ takes a real collector (Noop when metrics are off); default
        # to one rather than forwarding None so this helper matches the production contract.
        collector = collector or NoopMetricsCollector()
        return manager.__get_host_assignment__(platform, num_of_physical_cores_needed, collector=collector)

    def test_no_available_host_raises(self, temp_dir):
        # Non-recoverable pool (default): an empty claim fails immediately, no wait. The
        # no-hosts terminal is a FleetEmptyError (same kind as the poisoned path), not a
        # bare Exception.
        manager = self._make_manager(temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)])
        manager.mark_host_unavailable("h1")
        with patch("test.utils.host_management.time.sleep") as sleep:
            with pytest.raises(FleetEmptyError, match="No available hosts for platform trn2"):
                self._assign(manager)
        sleep.assert_not_called()  # recoverable=False → no waiting

    def test_recoverable_pool_waits_then_succeeds_when_host_appears(self, temp_dir):
        # Recoverable pool: empty claim waits; a background source adds a host during
        # the wait (simulated in the sleep stub), and the retry then succeeds.
        manager = self._make_manager(temp_dir, [], needs_local_host=False, hosts_recoverable=True)

        def add_host_during_wait(_seconds):
            _add_host(manager.state_store, "newhost", Platforms.TRN2)

        with patch("test.utils.host_management.time.sleep", side_effect=add_host_during_wait) as sleep:
            host = self._assign(manager)
        assert host.get_host_id() == "newhost"
        sleep.assert_called_once()  # appeared on the first wait

    def test_recoverable_pool_polls_until_poisoned_then_fails_fast(self, temp_dir):
        # Recoverable pool, nothing online yet: the worker polls (no per-worker deadline)
        # until the background re-resolver poisons the pool, then fails fast. Here that
        # re-resolver is simulated by poisoning on the 3rd poll's sleep.
        manager = self._make_manager(
            temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)], hosts_recoverable=True
        )
        manager.mark_host_unavailable("h1")

        polls = {"n": 0}

        def poison_on_third_poll(_seconds):
            polls["n"] += 1
            if polls["n"] >= 3:
                _poison_platform(temp_dir, Platforms.TRN2)

        with patch("test.utils.host_management.time.sleep", side_effect=poison_on_third_poll) as sleep:
            with pytest.raises(FleetEmptyError, match="perpetually empty"):
                self._assign(manager)
        # Polled repeatedly (no fixed attempt cap) until poison landed.
        assert sleep.call_count == 3

    def test_recoverable_wait_times_out_if_re_resolver_never_advances(self, temp_dir):
        # Backstop for a dead re-resolver: nothing ever comes online AND poison never lands
        # (the background re-resolver stopped advancing). The wait must not spin forever —
        # it hits the deadline and raises a DISTINCT TimeoutException (not FleetEmptyError:
        # the fleet was never declared empty). Drive a fake clock so the deadline trips
        # without real waiting; each sleep advances time past the budget.
        manager = self._make_manager(
            temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)], hosts_recoverable=True
        )
        manager.mark_host_unavailable("h1")  # never recovered; poison never set

        clock = {"t": 1000.0}

        def advance(seconds):
            clock["t"] += seconds

        with (
            patch("test.utils.host_management.time.time", side_effect=lambda: clock["t"]),
            patch("test.utils.host_management.time.sleep", side_effect=advance),
        ):
            with pytest.raises(TimeoutException, match="re-resolver likely stopped advancing"):
                self._assign(manager)
        # The pool was poisoned: a claim that finds no host must NOT wait — it raises
        # FleetEmptyError immediately (responsibility for availability moved to the
        # background re-resolver; workers stop rediscovering a known-empty fleet).
        manager = self._make_manager(
            temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)], hosts_recoverable=True
        )
        manager.mark_host_unavailable("h1")
        _poison_platform(temp_dir, Platforms.TRN2)
        with patch("test.utils.host_management.time.sleep") as sleep:
            with pytest.raises(FleetEmptyError, match="perpetually empty"):
                self._assign(manager)
        sleep.assert_not_called()  # poisoned -> no wait at all

    def test_poison_landing_mid_wait_short_circuits(self, temp_dir):
        # Not poisoned at claim time, so the worker starts waiting; the background
        # re-resolver poisons the fleet during the first wait (simulated in the sleep
        # stub). The next cycle's poison check short-circuits with FleetEmptyError instead
        # of burning the remaining wait budget.
        manager = self._make_manager(
            temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)], hosts_recoverable=True
        )
        manager.mark_host_unavailable("h1")

        def poison_during_wait(_seconds):
            _poison_platform(temp_dir, Platforms.TRN2)

        with patch("test.utils.host_management.time.sleep", side_effect=poison_during_wait) as sleep:
            with pytest.raises(FleetEmptyError, match="perpetually empty"):
                self._assign(manager)
        sleep.assert_called_once()  # bailed after the first wait, not the full budget

    def test_unpoisoned_recoverable_wait_still_succeeds(self, temp_dir):
        # Regression guard: the poison check must not break the normal recoverable
        # path — an un-poisoned pool that gets a host during the wait still succeeds.
        manager = self._make_manager(temp_dir, [], needs_local_host=False, hosts_recoverable=True)

        def add_host_during_wait(_seconds):
            _add_host(manager.state_store, "newhost", Platforms.TRN2)

        with patch("test.utils.host_management.time.sleep", side_effect=add_host_during_wait):
            host = self._assign(manager)
        assert host.get_host_id() == "newhost"

    def test_recoverable_wait_records_metrics_on_success(self, temp_dir):
        # The recoverable-wait path must record RECOVERABLE_HOST_WAIT_TIME and
        # _ATTEMPTS so a stuck pool is visible in metrics. Previously this branch
        # (guarded by `if collector is not None`) had zero test coverage. A host
        # appears on the first wait -> one attempt recorded.
        manager = self._make_manager(temp_dir, [], needs_local_host=False, hosts_recoverable=True)

        def add_host_during_wait(_seconds):
            _add_host(manager.state_store, "newhost", Platforms.TRN2)

        collector = _TimerRecordingCollector()
        with patch("test.utils.host_management.time.sleep", side_effect=add_host_during_wait):
            self._assign(manager, collector=collector)

        assert MetricName.RECOVERABLE_HOST_WAIT_TIME in collector.timed

    def test_recoverable_wait_records_metrics_when_poisoned(self, temp_dir):
        # When the wait ends by poisoning (fail fast), the wait-time metric is still recorded
        # (the timer records on __exit__, so it fires even though the wait raises).
        manager = self._make_manager(
            temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)], hosts_recoverable=True
        )
        manager.mark_host_unavailable("h1")
        collector = _TimerRecordingCollector()

        polls = {"n": 0}

        def poison_on_second_poll(_seconds):
            polls["n"] += 1
            if polls["n"] >= 2:
                _poison_platform(temp_dir, Platforms.TRN2)

        with patch("test.utils.host_management.time.sleep", side_effect=poison_on_second_poll):
            with pytest.raises(FleetEmptyError, match="perpetually empty"):
                self._assign(manager, collector=collector)
        assert MetricName.RECOVERABLE_HOST_WAIT_TIME in collector.timed

    def test_recoverable_request_over_ceiling_fails_fast_without_waiting(self, temp_dir):
        # The bug this fixes: on a recoverable pool whose largest host can never fit the request
        # (8-core hosts, 32-core request), the claim must fail fast with RequestTooLargeError
        # instead of polling until the 1800s deadline and then misreporting a dead re-resolver.
        # No sleep should happen — waiting is futile.
        manager = self._make_manager(
            temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)], hosts_recoverable=True
        )
        # The 8-core host IS present and available, just too small. Shrink it from the default 64
        # to match the fleet's 8-core ceiling.
        manager.state_store.set_physical_cores({"h1": 8})
        _set_ceiling(temp_dir, {Platforms.TRN2: 8})
        with patch("test.utils.host_management.time.sleep") as sleep:
            with pytest.raises(RequestTooLargeError, match="largest host the fleet can provision"):
                self._assign(manager, num_of_physical_cores_needed=32)
        sleep.assert_not_called()  # impossible request -> no wait at all

    def test_non_recoverable_request_over_ceiling_fails_fast(self, temp_dir):
        # Same guard on the non-recoverable path: a too-large request is a RequestTooLargeError
        # (a FleetEmptyError subtype) naming the sizing cause, not a generic "no available hosts".
        manager = self._make_manager(temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)])
        manager.state_store.set_physical_cores({"h1": 8})  # present but too small
        _set_ceiling(temp_dir, {Platforms.TRN2: 8})
        with pytest.raises(RequestTooLargeError, match="Request needs 32 physical cores"):
            self._assign(manager, num_of_physical_cores_needed=32)

    def test_recoverable_request_within_ceiling_still_waits(self, temp_dir):
        # Regression guard: the ceiling check must not disturb the normal recoverable wait. A
        # request that FITS the ceiling (8 <= 8) but has no host up yet still waits and succeeds
        # when the background re-resolver adds a host.
        manager = self._make_manager(temp_dir, [], needs_local_host=False, hosts_recoverable=True)
        _set_ceiling(temp_dir, {Platforms.TRN2: 8})

        def add_host_during_wait(_seconds):
            _add_host(manager.state_store, "newhost", Platforms.TRN2, num_physical_cores=8)

        with patch("test.utils.host_management.time.sleep", side_effect=add_host_during_wait) as sleep:
            host = self._assign(manager, num_of_physical_cores_needed=8)
        assert host.get_host_id() == "newhost"
        sleep.assert_called_once()

    def test_over_ceiling_reported_with_history_in_retry_loop(self, temp_dir):
        # Through the full retry entrypoint (get_host_assignment_with_retry), a too-large request
        # surfaces as the RequestTooLargeError (caught by the loop's `except FleetEmptyError` and
        # re-raised) — cleanly terminal, not retried across hosts until the deadline.
        manager = self._make_manager(
            temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)], hosts_recoverable=True
        )
        manager.state_store.set_physical_cores({"h1": 8})  # present but too small for 32 cores
        _set_ceiling(temp_dir, {Platforms.TRN2: 8})
        with patch("test.utils.host_management.time.sleep"):
            with pytest.raises(RequestTooLargeError):
                # 16 ranks x lnc2 = 32 cores, more than any 8-core host can serve.
                for _host_ctx in manager.get_host_assignment_with_retry(
                    Platforms.TRN2, NoopMetricsCollector(), collective_ranks=16, lnc_config=2
                ):
                    pass

    def test_lazily_builds_host_added_by_re_resolver(self, temp_dir):
        # Manager initialized with only h1; a background re-resolution later adds h2 to the file.
        manager = self._make_manager(temp_dir, [TargetHost(ssh_host="h1", host_type=Platforms.TRN2)])
        manager.mark_host_unavailable("h1")  # force selection onto h2
        _add_host(manager.state_store, "h2", Platforms.TRN2)
        host = self._assign(manager)
        # h2 wasn't in the original target_hosts; it must be built on demand.
        assert host.get_host_id() == "h2"
        assert manager.target_hosts["h2"] is host

    def test_needs_local_host_sets_up_the_local_host(self, temp_dir):
        # A local hardware run (needs_local_host=True) detects the platform, probes core count,
        # and adds the local host to the state store.
        with patch("test.utils.host_management.detect_local_platform", return_value=Platforms.TRN2):
            with patch("test.utils.host_management.LocalHost.get_total_physical_cores", return_value=8):
                manager = self._make_manager(temp_dir, [], needs_local_host=True)
        assert (
            HostRecord(resolved=ResolvedHost(manager.LOCAL_HOST_ID, Platforms.TRN2, num_physical_cores=8))
            in manager.state_store.read().hosts
        )

    def test_local_host_not_set_up_when_not_needed(self, temp_dir):
        # Compile-only / trace-only / simulation local run: the run never claims a host, so
        # make_host_manager passes needs_local_host=False. No local-host setup runs — so neuron-ls
        # is never invoked (it would fail on a non-hardware host) and no store row is added.
        with patch("test.utils.host_management.detect_local_platform") as detect:
            with patch("test.utils.host_management.LocalHost.get_total_physical_cores") as cores:
                manager = self._make_manager(temp_dir, [], needs_local_host=False)
        detect.assert_not_called()  # no platform detection...
        cores.assert_not_called()  # ...and no capacity probe (both run neuron-ls)
        assert manager.LOCAL_HOST_ID not in manager.target_hosts  # no local host registered
        assert manager.state_store.read() is None  # no store row initialized


def _add_host(store, alias, host_type, num_physical_cores=64):
    """Test seam: inject a host (as a background re-resolution would) via the store's private
    primitive. Defaults to 64 cores so the host is eligible for typical (small) requests.

    Preserves the existing fleet metadata (poisoned / under_capacity / provisionable_ceiling)
    so injecting a host mid-wait doesn't silently clear a verdict a test set up."""
    store._update(
        lambda state: HostState(
            hosts=[
                *state.hosts,
                HostRecord(
                    resolved=ResolvedHost(ssh_host=alias, host_type=host_type, num_physical_cores=num_physical_cores)
                ),
            ],
            poisoned=state.poisoned,
            under_capacity=state.under_capacity,
            provisionable_ceiling=state.provisionable_ceiling,
        )
    )


class TestNeuronEnvPassthrough:
    """Environment variables registered for passthrough reach the remote workload."""

    @pytest.fixture
    def local_host(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield LocalHost("/opt/aws/neuron/bin", "localhost", tmpdir)

    @staticmethod
    def _build_env(local_host):
        return local_host._build_neuron_env(
            core_allocation=CoreAllocation(host_id="localhost", logical_core_ids=[0], lnc_config=2),
            lnc_config=2,
            unique_port=61234,
            debug_output_dir="/tmp/debug",
            reset_cores=False,
        )

    def test_registered_variable_is_forwarded_when_set(self, local_host):
        with patch.dict(host_management.os.environ, {"NEURON_RT_TEST_PASSTHROUGH": "/some/path"}):
            with patch.object(host_management, "ENV_PASSTHROUGH", {"NEURON_RT_TEST_PASSTHROUGH"}):
                env = self._build_env(local_host)
        assert env["NEURON_RT_TEST_PASSTHROUGH"] == "/some/path"

    def test_registered_variable_is_omitted_when_unset(self, local_host):
        environ = {k: v for k, v in os.environ.items() if k != "NEURON_RT_TEST_PASSTHROUGH"}
        with patch.dict(host_management.os.environ, environ, clear=True):
            with patch.object(host_management, "ENV_PASSTHROUGH", {"NEURON_RT_TEST_PASSTHROUGH"}):
                env = self._build_env(local_host)
        assert "NEURON_RT_TEST_PASSTHROUGH" not in env

    def test_unregistered_variable_is_not_forwarded(self, local_host):
        with patch.dict(host_management.os.environ, {"NEURON_RT_TEST_PASSTHROUGH": "/some/path"}):
            with patch.object(host_management, "ENV_PASSTHROUGH", set()):
                env = self._build_env(local_host)
        assert "NEURON_RT_TEST_PASSTHROUGH" not in env
        assert env["NEURON_RT_VISIBLE_CORES"] == "0"


class TestLocalHostCoreAllocation:
    """LocalHost's file-lock allocation carries a lease budget and always frees its cores."""

    @contextlib.contextmanager
    def _allocation(self, tmp_path, collector, **kwargs):
        local = LocalHost("/opt/aws/neuron/bin", "localhost", str(tmp_path / "core_locks"))
        with (
            patch.object(host_management, "REMOTE_LOCKS_JSON", str(tmp_path / "absent_remote_locks.json")),
            patch.object(local, "get_neuron_device_info", return_value=[_make_mock_device([0, 1, 2, 3])]),
            patch.object(local, "get_total_physical_cores", return_value=8),
        ):
            with local.get_core_allocation(collector, collective_ranks=2, lnc_config=2, **kwargs) as allocation:
                yield local, allocation

    def test_lease_budget_starts_when_the_cores_are_locked(self, tmp_path) -> None:
        before = time.monotonic()
        with self._allocation(tmp_path, NoopMetricsCollector(), hold_budget_seconds=45) as (_local, allocation):
            after = time.monotonic()
            lease = allocation.lease
        assert lease is not None
        assert (lease.hold_seconds, lease.remote_expiry_epoch) == (45, None)
        assert before + 45 <= lease.local_deadline_monotonic <= after + 45

    def test_withheld_release_still_frees_the_local_cores(self, tmp_path, caplog) -> None:
        """A local lock has no expiry to fall back on, so a withheld release still frees the cores
        now; the unconfirmed stop is still logged and recorded."""
        collector = _RecordingCollector()
        with caplog.at_level("ERROR"):
            with self._allocation(tmp_path, collector) as (local, allocation):
                assert len(local._read_core_state(8)["in_use"]) == 4
                allocation.withhold_release()
        assert local._read_core_state(8)["in_use"] == []
        assert collector.metrics == [(MetricName.UNCONFIRMED_STOP_COUNT, 1, "Count")]
        assert "[localhost]" in caplog.text


# =============================================================================
# Capture-artifact presence: which declared artifacts a capture whose result was
# lost left behind. SshHost runs the check over its real transport, with only the
# SSH connection replaced by a local shell; LocalHost reads tmp_path directly.
# =============================================================================

from invoke.exceptions import CommandTimedOut, ThreadException  # noqa: E402
from invoke.util import ExceptionWrapper  # noqa: E402
from paramiko.ssh_exception import ChannelException, NoValidConnectionsError  # noqa: E402

from test.unit.test_host_communication import (  # noqa: E402
    _ClosedChannel,
    _LocalShellConnection,
    _paramiko_comm_on,
    _write_files,
)
from test.utils.host_communication import HostCommunication, SessionNotOpenedError  # noqa: E402
from test.utils.host_management import PRESENCE_CHECK_RETRY_DELAY_SECONDS  # noqa: E402
from test.utils.inference_execution import CaptureArtifactSet  # noqa: E402

_DECLARED_ARTIFACTS = CaptureArtifactSet(frozenset({"out", "out.2", "output_worker_0/out", "profile_rank_0.ntff"}))


class TestSshHostCaptureArtifactPresence:
    """SshHost reports the declared artifacts in its remote working directory, retrying a check that cannot
    complete until the deadline, and reports presence unknown (None) rather than missing when none does."""

    _START = 1_000.0  # monotonic time the fake clock starts at

    @staticmethod
    def _host(tmp_path, connection: _LocalShellConnection) -> SshHost:
        """An SshHost on ``connection``, prepared with tmp_path/remote as its remote working directory."""
        host = _make_ssh_host(tmp_path)
        host._comm = _paramiko_comm_on(connection, alias=host.ssh_alias)
        host.remote_full_path = str(tmp_path / "remote")
        return host

    def _present(self, tmp_path, connection: _LocalShellConnection, *, budget: float = 60.0) -> frozenset[str] | None:
        """Run the check on the fake clock with ``budget`` seconds to its deadline."""
        host = self._host(tmp_path, connection)
        clock = _FakeClock(start=self._START)
        with patch("time.monotonic", clock.time), patch("time.sleep", clock.sleep):
            return host._present_capture_artifacts(str(tmp_path / "local"), _DECLARED_ARTIFACTS, self._START + budget)

    @staticmethod
    def _write_all_declared(tmp_path) -> None:
        _write_files(tmp_path / "remote", dict.fromkeys(_DECLARED_ARTIFACTS.required, b"\x01"))

    def test_reports_the_declared_artifacts_found_and_leaves_out_missing_ones(self, tmp_path) -> None:
        """A check that completed is an answer: an empty or never-written artifact is missing, not unknown."""
        _write_files(tmp_path / "remote", {"out": b"\x01", "output_worker_0/out": b"\x01", "out.2": b""})
        present = self._present(tmp_path, _LocalShellConnection(cwd=tmp_path))
        assert present == {"out", "output_worker_0/out"}

    @pytest.mark.parametrize(
        "failure",
        [
            SSHException("Socket is closed"),
            EOFError(),
            ConnectionResetError("Connection reset by peer"),
            CommandTimedOut(MagicMock(), timeout=30),
            _ClosedChannel(partial_output="out\r\n"),
            ThreadException([ExceptionWrapper({}, EOFError, EOFError("socket closed while reading output"), None)]),
        ],
        ids=[
            "ssh_error",
            "eof",
            "socket_error",
            "wait_expired",
            "channel_closed_without_exit_status",
            "output_thread_error",
        ],
    )
    def test_check_that_did_not_complete_is_retried_after_a_reconnect(self, tmp_path, failure) -> None:
        """The connection stays broken until it is reopened, so only a reconnect lets the retry answer."""
        self._write_all_declared(tmp_path)
        present = self._present(tmp_path, _LocalShellConnection(failure, cwd=tmp_path))
        assert present == _DECLARED_ARTIFACTS.required

    def test_failed_reconnect_does_not_end_the_check(self, tmp_path) -> None:
        self._write_all_declared(tmp_path)
        refused = NoValidConnectionsError({("10.0.0.1", 22): ConnectionRefusedError("refused")})
        connection = _LocalShellConnection(SSHException("Socket is closed"), cwd=tmp_path, open_errors=[refused])
        assert self._present(tmp_path, connection) == _DECLARED_ARTIFACTS.required

    def test_presence_is_unknown_when_no_check_completes_before_the_deadline(self, tmp_path) -> None:
        """Checks are retried until the deadline and never after it; with no answer by then presence is
        unknown, even though no declared artifact exists to be found."""
        connection = _LocalShellConnection(SSHException("Socket is closed"), cwd=tmp_path, unreachable=True)
        deadline = self._START + 30
        assert self._present(tmp_path, connection, budget=30) is None
        last_contact = max([sent.sent_at for sent in connection.commands] + connection.opened_at)
        assert deadline - PRESENCE_CHECK_RETRY_DELAY_SECONDS <= last_contact < deadline

    def test_over_native_ssh_presence_on_a_host_that_does_not_answer_is_unknown_by_the_deadline(self, tmp_path) -> None:
        """Native ssh gives up on a check whose connection the host lets time out within the check's own wait, which
        ends by the deadline, so presence is unknown by then rather than once the transport's retries are spent."""
        host = _make_ssh_host(tmp_path)
        host._comm = SshCommunication(ssh_config_path=str(tmp_path / "ssh_config"), alias=host.ssh_alias)
        host.remote_full_path = str(tmp_path / "remote")
        clock = _SshClock(start=self._START)
        deadline = self._START + 30
        ssh = _UnopenedSsh(clock, _CONNECT_TIMED_OUT)
        with ssh.patched(), clock.patched():
            present = host._present_capture_artifacts(str(tmp_path / "local"), _DECLARED_ARTIFACTS, deadline)
        assert present is None
        assert clock.now <= deadline
        assert len(ssh.attempts) >= 1
        assert all(attempt.started + attempt.wait <= deadline for attempt in ssh.attempts)

    def test_no_check_is_sent_once_the_deadline_has_passed(self, tmp_path) -> None:
        self._write_all_declared(tmp_path)
        connection = _LocalShellConnection(cwd=tmp_path)
        assert self._present(tmp_path, connection, budget=0) is None
        assert (connection.commands, connection.opened_at) == ([], [])

    @pytest.mark.parametrize(
        ("budget", "expected_wait"),
        [(7.0, 7.0), (300.0, HostCommunication.CONTROL_COMMAND_TIMEOUT)],
        ids=["deadline_sooner", "control_budget_sooner"],
    )
    def test_each_check_waits_at_most_the_time_left(self, tmp_path, budget: float, expected_wait: float) -> None:
        """Contract: a check's wait never runs past the deadline, nor past the control-command budget."""
        connection = _LocalShellConnection(cwd=tmp_path)
        self._present(tmp_path, connection, budget=budget)
        assert [sent.timeout for sent in connection.commands] == [expected_wait]


class TestLocalHostCaptureArtifactPresence:
    """LocalHost reports the declared artifacts that are non-empty regular files in the local working directory."""

    @staticmethod
    def _present(tmp_path, artifacts: CaptureArtifactSet, deadline_monotonic: float) -> frozenset[str] | None:
        local = LocalHost("/opt/aws/neuron/bin", "localhost", str(tmp_path / "core_locks"))
        return local._present_capture_artifacts(str(tmp_path / "work"), artifacts, deadline_monotonic)

    def test_reports_the_non_empty_regular_files_whatever_the_deadline(self, tmp_path) -> None:
        """A local check cannot wait on a connection, so it runs even once the deadline has passed."""
        _write_files(
            tmp_path / "work",
            {
                "out": b"\x01",
                "out.2": b"",
                "profile_rank_0.ntff/part": b"\x01",  # a directory carrying a declared file's name
                "output_worker_0": b"\x01",  # a file where a rank directory was expected
            },
        )
        declared = CaptureArtifactSet(
            frozenset({"out", "out.2", "profile_rank_0.ntff", "output_worker_0/out", "never_written"})
        )
        assert self._present(tmp_path, declared, deadline_monotonic=0.0) == {"out"}

    def test_presence_is_unknown_when_an_artifact_cannot_be_checked(self, tmp_path) -> None:
        """A declared name longer than any file name the filesystem holds cannot be checked, whatever the user's
        permissions: the filesystem cannot say whether it exists, so presence is unknown, even though every other
        declared artifact is there, rather than the artifact being reported missing."""
        _write_files(tmp_path / "work", {"out": b"\x01", "output_worker_0/out": b"\x01"})
        too_long = "output_worker_0/" + "x" * 300
        declared = CaptureArtifactSet(frozenset({"out", "output_worker_0/out", too_long}))

        assert self._present(tmp_path, declared, time.monotonic() + 60) is None


# =============================================================================
# Capture phase: one submission per member inside the lease left on its
# committed cores, the outcome read from the reported exit status, a lost
# result resolved from the declared capture artifacts, and the release
# withheld only for a capture that may still be running. SshHost runs over its
# real transport and lock path with the real lock helper on a temp locks.json;
# only the SSH connection is replaced (the capture is scripted, every other
# command runs in a local shell). LocalHost runs its capture command for real
# with a stand-in explorer.
# =============================================================================

import shlex  # noqa: E402
from collections.abc import Callable, Iterable, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import fabric2  # noqa: E402

from test.unit.test_host_communication import _REAL_SUBPROCESS_RUN, _SentCommand  # noqa: E402
from test.utils.core_lock.manager import ReleaseDisposition  # noqa: E402
from test.utils.exceptions import CaptureStartRefused, CommandNotSubmittedException  # noqa: E402
from test.utils.hold_budget import MIN_HOLD_BUDGET_SECONDS, HoldBudget, HoldBudgetSource  # noqa: E402
from test.utils.host_management import ARTIFACT_PRESENCE_RECOVERY_SECONDS  # noqa: E402
from test.utils.inference_execution import (  # noqa: E402
    CompletionBasis,
    ExecutionFailed,
    ExecutionOutcome,
    ExecutionPhase,
    InferenceExecutionRequest,
    MemberExecutionSpec,
    MemberLaunchPlan,
    MemberOutcomeKind,
    RemoteDeadlineWindow,
    declared_capture_artifacts,
)
from test.utils.profiler_utils import (  # noqa: E402
    CAPTURE_START_REFUSED_EXIT_CODE,
    CLEANUP_MARGIN_SECONDS,
    KILL_GRACE_SECONDS,
    MIN_CAPTURE_SECONDS,
    RESPONSE_DELIVERY_ALLOWANCE_SECONDS,
    ProfilerCommands,
    logged_capture,
)

_CAPTURE_RANKS = 2
# What a two-rank capture with a profiled first worker is declared to write: each rank's output and the trace.
_CAPTURE_ARTIFACTS = declared_capture_artifacts(["out"], range(_CAPTURE_RANKS), 1, False, ["profile_rank_0.ntff"])
# The invocation by which the scripted host recognises the capture among the commands it receives.
_CAPTURE_INVOCATION = "neuron-explorer capture"
_HOLD_BUDGET = HoldBudget(effective_seconds=60, source=HoldBudgetSource.DEFAULT, requested_seconds=None)
_RECOVERED = MetricName.ARTIFACT_PRESENCE_RECOVERY_COUNT
_FAILED_MEMBERS = MetricName.MEMBER_CAPTURE_FAILURE_COUNT
_UNCONFIRMED = MetricName.UNCONFIRMED_STOP_COUNT


def _capture_request(
    target_directory: Path,
    *,
    skip_core_reset: bool = False,
    artifacts: CaptureArtifactSet = _CAPTURE_ARTIFACTS,
    post_lock_command: str | None = None,
    files_to_copy: Callable[[str], list[str]] = lambda stdout: [],
    hold_budget: HoldBudget = _HOLD_BUDGET,
) -> InferenceExecutionRequest:
    """A single-host request whose one member runs every rank and is declared to write ``artifacts``. The member
    picks the files to collect with ``files_to_copy`` and runs ``post_lock_command`` once its cores are released."""
    member = MemberExecutionSpec(
        member_index=0,
        global_rank_offset=0,
        workers=_CAPTURE_RANKS,
        profiled=True,
        kernel_input_args="input inp-input-000.bin",
        post_lock_command=post_lock_command,
        files_to_copy=files_to_copy,
        required_capture_artifacts=artifacts,
    )
    return InferenceExecutionRequest(
        collective_ranks=_CAPTURE_RANKS,
        lnc_config=2,
        hold_budget=hold_budget,
        skip_core_reset=skip_core_reset,
        env_vars={},
        members=(member,),
        target_directory=str(target_directory),
    )


class _RenderedCaptures:
    """``render_member`` in place of the kernel backend's: the plan's capture rendered by ``ProfilerCommands`` and
    logged as the kernel backend logs it. Keeps every plan it was given."""

    def __init__(self, explorer: str = "neuron-explorer") -> None:
        self._explorer = explorer
        self.plans: list[MemberLaunchPlan] = []

    def __call__(self, plan: MemberLaunchPlan) -> str:
        self.plans.append(plan)
        commands = ProfilerCommands(
            num_runs=1,
            profile_all_runs=False,
            profiler_binary_path=self._explorer,
            kernel_input_args="input inp-input-000.bin",
            metrics_enabled=False,
            collective_ranks=len(plan.global_rank_range),
            capture_timeout=plan.capture_timeout,
        )
        return logged_capture(commands.get_hardware_command())


class _InterruptedRender(_RenderedCaptures):
    """``render_member`` interrupted while it renders the capture, so nothing is sent."""

    def __init__(self, interrupt: BaseException) -> None:
        super().__init__()
        self._interrupt = interrupt

    def __call__(self, plan: MemberLaunchPlan) -> str:
        self.plans.append(plan)
        raise self._interrupt


def _capture_deadline(command: str) -> tuple[int, int]:
    """``(kill grace, TERM deadline)`` of the ``timeout`` that wraps the capture in ``command``. When the capture's
    duration is fixed on its host as it starts, the TERM deadline is the most that duration can be."""
    fixed_in_advance = re.search(r"timeout --kill-after=(\d+) (\d+) \S*explorer capture", command)
    if fixed_in_advance is not None:
        return int(fixed_in_advance.group(1)), int(fixed_in_advance.group(2))
    fixed_on_the_host = re.search(
        r'\[ "\$__D" -le (\d+) \] \|\| __D=\1; .*timeout --kill-after=(\d+) "\$__D" \S*explorer capture', command
    )
    assert fixed_on_the_host is not None, f"no timeout wraps the capture: {command}"
    return int(fixed_on_the_host.group(2)), int(fixed_on_the_host.group(1))


def _capture_lock_expiry(command: str) -> int | None:
    """Host-clock epoch second of the lock expiry the capture in ``command`` keeps its kill grace and cleanup margin
    before, fixing its duration from it as it starts; None for a capture whose duration is fixed in advance."""
    match = re.search(r"__D=\$\(\( (\d+) - __now - (\d+) - (\d+) \)\);", command)
    if match is None:
        return None
    assert (int(match.group(2)), int(match.group(3))) == (KILL_GRACE_SECONDS, CLEANUP_MARGIN_SECONDS), command
    return int(match.group(1))


def _capture_seconds_on_the_host(capture: str, host_epoch: int, cwd: Path) -> int | None:
    """Seconds the capture rendered as ``capture`` runs for when it starts at ``host_epoch`` on its host's clock, or
    None when it refuses to start.

    ``capture`` runs in bash, in ``cwd``, with ``date`` reading that clock and ``timeout`` printing the duration it is
    given instead of running the capture.
    """
    shims = f'date() {{ echo {host_epoch}; }}; timeout() {{ echo "capture-seconds $2"; }};'
    proc = _REAL_SUBPROCESS_RUN(
        ["bash", "-c", f"set -o pipefail; {shims} {capture}"], cwd=cwd, capture_output=True, text=True, check=False
    )
    if proc.returncode == CAPTURE_START_REFUSED_EXIT_CODE:
        return None
    assert proc.returncode == 0, proc
    (seconds,) = re.findall(r"capture-seconds (\d+)", proc.stdout)
    return int(seconds)


def _is_presence_check(command: str) -> bool:
    return '[ -f "$p" ] && [ -s "$p" ]' in command


def _result_settled_at(sent_at: float, plan: MemberLaunchPlan) -> float:
    """When the capture of ``plan``, sent at ``sent_at``, has been stopped by its remote deadline, kill grace included,
    and its result would have arrived."""
    timeout = plan.capture_timeout
    return sent_at + timeout.duration_seconds + timeout.kill_after_seconds + RESPONSE_DELIVERY_ALLOWANCE_SECONDS


def _phase_counts(collector: _RecordingCollector) -> dict[str, list[float]]:
    """Values recorded as counts under the capture phase's count metrics, in order."""
    return {
        name: [value for metric, value, unit in collector.metrics if metric == name and unit == "Count"]
        for name in (_RECOVERED, _FAILED_MEMBERS, _UNCONFIRMED)
    }


class _ScriptedCaptureHost(_LocalShellConnection):
    """A paramiko connection stand-in whose host plays a scripted capture and runs every other command in a local shell.

    The capture, recognised by its explorer invocation, is not run. It takes ``takes_seconds`` on the patched clock
    (None: the whole controller wait it was given), leaves ``writes`` non-empty in ``working_dir``, then ends as
    ``ends``: the exit status it reports, with ``reports`` as its output, or how its result is lost. A lost
    connection (an SSH error, or a channel that closed without an exit status) stays broken until it is reopened,
    and with ``unreachable_after`` it never reopens; an expired wait leaves the connection usable. With
    ``outlives_its_result`` the capture whose result is lost keeps running on the host until its remote deadline, kill
    grace included, stops it, and leaves ``writes`` only then: a command arriving before then finds none of them. That
    deadline is the one the capture's command plans, cut as the capture starts, as on a real host, to what its lock has
    left when the command names the lock's expiry.
    With ``refuses_sessions`` the session each of the first captures was to run in cannot be opened, failing with the
    next of those errors as fabric reports it (``SessionNotOpenedError``): that capture never reaches the host and is
    not recorded. A capture sent once they are used up runs as scripted.
    ``answered_checks`` records when each capture-artifact presence check was answered.
    """

    def __init__(
        self,
        working_dir: Path,
        *,
        writes: Iterable[str] = (),
        ends: int | BaseException | _ClosedChannel = 0,
        takes_seconds: float | None = 5.0,
        unreachable_after: bool = False,
        open_errors: Sequence[BaseException] = (),
        reports: str = "capture output\r\n",
        outlives_its_result: bool = False,
        refuses_sessions: Sequence[Exception] = (),
    ) -> None:
        working_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(cwd=working_dir, open_errors=open_errors)
        self._working_dir = working_dir
        self._writes = tuple(writes)
        self._ends = ends
        self._reports = reports
        self._takes_seconds = takes_seconds
        self._unreachable_after = unreachable_after
        self._outlives_its_result = outlives_its_result
        self._refused_sessions = list(refuses_sessions)
        # When a capture that outlives its result stops on the host and leaves its writes; None once it has.
        self._writes_due_at: float | None = None
        self.answered_checks: list[float] = []

    @property
    def captures(self) -> list[_SentCommand]:
        """Capture submissions the host received."""
        return [sent for sent in self.commands if _CAPTURE_INVOCATION in sent.command]

    def _refuse_the_session_if_scripted(self) -> None:
        """Fail the session of the capture being sent with the next of ``refuses_sessions``, while any is left."""
        if self._refused_sessions:
            refused = self._refused_sessions.pop(0)
            raise SessionNotOpenedError(refused) from refused

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if _CAPTURE_INVOCATION not in command:
            if self._writes_due_at is not None and time.monotonic() >= self._writes_due_at:
                self._writes_due_at = None
                _write_files(self._working_dir, dict.fromkeys(self._writes, b"\x01"))
            if _is_presence_check(command) and self._failure is None:
                self.answered_checks.append(time.monotonic())
            return super().run(command, hide=hide, warn=warn, timeout=timeout)
        self._refuse_the_session_if_scripted()
        self.commands.append(_SentCommand(command, timeout, time.monotonic()))
        if self._outlives_its_result:
            kill_after, duration = _capture_deadline(command)
            expiry = _capture_lock_expiry(command)
            if expiry is not None:
                duration = min(duration, expiry - int(time.time()) - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS)
            self._writes_due_at = time.monotonic() + duration + kill_after
        time.sleep(timeout if self._takes_seconds is None else self._takes_seconds)
        if not self._outlives_its_result:
            _write_files(self._working_dir, dict.fromkeys(self._writes, b"\x01"))
        if isinstance(self._ends, int):
            return fabric2.Result(connection=self, command=command, exited=self._ends, stdout=self._reports, stderr="")
        if not isinstance(self._ends, CommandTimedOut):
            self._failure = SSHException("Socket is closed")
            self._unreachable = self._unreachable_after
        if isinstance(self._ends, _ClosedChannel):
            return fabric2.Result(
                connection=self, command=command, exited=-1, stdout=self._ends.partial_output, stderr=""
            )
        raise self._ends


@dataclass(frozen=True)
class _CapturePhaseRun:
    """What one capture phase did, with the allocation it ran in and the lock state around it."""

    outcome: ExecutionOutcome | None  # None when the phase raised
    error: ExecutionFailed | None
    allocation: CoreAllocation
    lease_left_at_launch: float
    renders: _RenderedCaptures
    locked_at_launch: dict[str, int]  # locks.json core locks while the capture phase ran
    locked_after: dict[str, int]  # locks.json core locks once the allocation ended
    events: list[dict]
    raised: BaseException | None = None  # what the phase raised instead of an ExecutionFailed, if anything


@dataclass(frozen=True)
class _PlannedAfterCommit:
    """The capture planned as soon as its cores were committed, with the lock's expiry."""

    plans: tuple[MemberLaunchPlan, ...]  # empty when the capture was refused
    refused: ExecutionFailed | None
    lock_expiry: int  # host-clock epoch second at which locks.json says the committed cores' locks expire
    lease_left: float  # seconds left on the lease, as the controller counts them, when the capture was planned


class _PresenceCheckCrashes(_ScriptedCaptureHost):
    """A scripted capture host on which every capture-artifact presence check raises an error no check expects."""

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if _is_presence_check(command):
            self.commands.append(_SentCommand(command, timeout, time.monotonic()))
            raise RuntimeError("presence check crashed")
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


class TestSshHostCapturePhase:
    """SshHost launches one capture inside the lease left on its committed cores, submits it once, and decides from
    the reported exit status, or from the declared capture artifacts when the result was lost, whether it completed
    and whether its cores are released now or left locked until their lease expires."""

    _paths = TestSshHostPollLoopIntegration._paths
    _write_locks = TestSshHostPollLoopIntegration._write_locks
    _read_events = TestSshHostPollLoopIntegration._read_events

    @staticmethod
    def _host(tmp_path, **script) -> _ScriptedCaptureHost:
        """The scripted host, with tmp_path/remote as the working directory its capture writes to."""
        return _ScriptedCaptureHost(tmp_path / "remote", **script)

    def _run(
        self,
        tmp_path,
        connection: _ScriptedCaptureHost,
        collector: _RecordingCollector,
        *,
        launch_after_seconds: float = 0.0,
        artifacts: CaptureArtifactSet = _CAPTURE_ARTIFACTS,
        hold_budget_seconds: int = _HOLD_BUDGET.effective_seconds,
        clock: _FakeClock | None = None,
        renders: _RenderedCaptures | None = None,
        interrupt: BaseException | None = None,
    ) -> _CapturePhaseRun:
        """Commit two ranks for ``hold_budget_seconds`` through the real lock helper, let ``launch_after_seconds`` pass,
        then run the capture phase of a request declaring ``artifacts`` on ``connection``, its capture rendered by
        ``renders`` (by default as the kernel backend renders it); the allocation ends, releasing or withholding, before
        this returns. Everything runs on ``clock``, by default a fake clock starting at ``_REALISTIC_EPOCH``. What the
        phase raises is kept if it is an ``Exception`` or ``interrupt``, the interrupt the test injects; any other
        interrupt, as a real Ctrl-C or a test timeout's failure, ends the test."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        self._write_locks(locks_json)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json)
        host = _make_ssh_host(tmp_path)
        host._comm = _paramiko_comm_on(connection, alias=host.ssh_alias)
        host.remote_full_path = str(tmp_path / "remote")
        renders = renders if renders is not None else _RenderedCaptures()
        clock = clock if clock is not None else _FakeClock(start=_REALISTIC_EPOCH)
        outcome: ExecutionOutcome | None = None
        error: ExecutionFailed | None = None
        raised: BaseException | None = None
        allocation: CoreAllocation | None = None
        lease_left = 0.0
        locked_at_launch: dict[str, int] = {}
        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn2"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
            patch("time.monotonic", clock.time),
            patch("random.uniform", return_value=0.0),
        ):
            try:
                with host.get_core_allocation(
                    collector,
                    collective_ranks=_CAPTURE_RANKS,
                    lnc_config=2,
                    timeout_seconds=300,
                    hold_budget_seconds=hold_budget_seconds,
                ) as allocation:
                    clock.sleep(launch_after_seconds)
                    assert allocation.lease is not None
                    lease_left = allocation.lease.remaining_seconds(clock.time())
                    with open(locks_json) as f:
                        locked_at_launch = json.load(f)["physical_neuron_cores_lock_timeout"]
                    outcome = host._run_capture_phase(
                        _capture_request(tmp_path / "local", artifacts=artifacts), renders, allocation, collector
                    )
            except ExecutionFailed as e:
                error = e
            except BaseException as e:  # the interrupt the test injects included
                if not isinstance(e, Exception) and e is not interrupt:
                    raise
                raised = e
        assert allocation is not None
        with open(locks_json) as f:
            locked_after = json.load(f)["physical_neuron_cores_lock_timeout"]
        return _CapturePhaseRun(
            outcome,
            error,
            allocation,
            lease_left,
            renders,
            locked_at_launch,
            locked_after,
            self._read_events(locks_json),
            raised,
        )

    @staticmethod
    def _lnc_history(tmp_path) -> dict[str, int]:
        """The lnc_config each core last ran at cleanly, as the real lock helper records it on a clean release."""
        with open(tmp_path / "locks.json") as f:
            return json.load(f).get("last_lnc_config_per_core", {})

    @pytest.mark.parametrize(
        ("ends", "clean"),
        [
            pytest.param(0, True, id="succeeded"),
            pytest.param(1, False, id="exited-1"),
            pytest.param(124, False, id="stopped-at-its-deadline"),
        ],
    )
    def test_a_capture_that_ran_and_did_not_succeed_releases_its_cores_as_an_unclean_exit(
        self, tmp_path, ends, clean
    ) -> None:
        """A capture that ran and ended in anything but success may have left the runtime's state on its cores, as a
        killed or crashed process leaks its DMA queues: its cores are released as an unclean exit, so the lock helper
        drops their lnc history and the next holder resets them. A capture that succeeded is released clean and its
        cores' lnc history is recorded."""
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required, ends=ends)
        run = self._run(tmp_path, connection, _RecordingCollector())

        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert run.allocation.clean_exit is clean
        history = self._lnc_history(tmp_path)
        assert (sorted(history) == sorted(run.locked_at_launch)) is clean
        assert (history == {}) is not clean

    def _plan_after_commit(
        self, tmp_path, *, hold_budget_seconds: int, seconds_per_helper_call: float
    ) -> _PlannedAfterCommit:
        """Commit two ranks for ``hold_budget_seconds`` through the real lock helper, each call of which waits
        ``seconds_per_helper_call`` on the fake clock before the helper runs it, and plan the capture as soon as the
        commit has answered; the allocation ends before this returns."""
        helpers_file, lock_file, locks_json = self._paths(tmp_path)
        self._write_locks(locks_json)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        executor = _HelperExecutor(
            helpers_file, lock_file, locks_json, on_call=lambda _calls, _path: clock.sleep(seconds_per_helper_call)
        )
        connection = self._host(tmp_path)
        host = _make_ssh_host(tmp_path)
        host._comm = _paramiko_comm_on(connection, alias=host.ssh_alias)
        host.remote_full_path = str(tmp_path / "remote")
        plans: tuple[MemberLaunchPlan, ...] = ()
        refused: ExecutionFailed | None = None
        locked: dict[str, int] = {}
        lease_left = 0.0
        with (
            patch.object(host, "_get_remote_executor", return_value=executor),
            patch.object(host, "get_instance_type", return_value="trn2"),
            patch("time.sleep", clock.sleep),
            patch("time.time", clock.time),
            patch("time.monotonic", clock.time),
            patch("random.uniform", return_value=0.0),
        ):
            with host.get_core_allocation(
                _RecordingCollector(),
                collective_ranks=_CAPTURE_RANKS,
                lnc_config=2,
                timeout_seconds=300,
                hold_budget_seconds=hold_budget_seconds,
            ) as allocation:
                assert allocation.lease is not None
                lease_left = allocation.lease.remaining_seconds(clock.time())
                with open(locks_json) as f:
                    locked = json.load(f)["physical_neuron_cores_lock_timeout"]
                try:
                    plans = host._member_launch_plans(_capture_request(tmp_path / "local"), allocation, clock.time())
                except ExecutionFailed as e:
                    refused = e
        (lock_expiry,) = set(locked.values())
        return _PlannedAfterCommit(plans, refused, lock_expiry, lease_left)

    def test_capture_is_bounded_inside_the_lease_left_at_launch(self, tmp_path) -> None:
        """Contract: the capture is planned for the longest deadline that fits, with its kill grace and cleanup margin,
        in the hold budget, and the controller waits for its result for that deadline's remote cutoff plus delivery
        time. Launched 20 s after the commit, the capture does not get a fresh nominal window: on the host's clock it
        fixes its duration as it starts from the time left until its lock expires, so its kill grace and cleanup
        margin still end by that expiry."""
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required)
        run = self._run(tmp_path, connection, _RecordingCollector(), launch_after_seconds=20)

        (capture,) = connection.captures
        kill_after, duration = _capture_deadline(capture.command)
        reserved = kill_after + CLEANUP_MARGIN_SECONDS
        assert kill_after == KILL_GRACE_SECONDS
        assert duration == _HOLD_BUDGET.effective_seconds - reserved
        (lock_expiry,) = set(run.locked_at_launch.values())
        assert _capture_lock_expiry(capture.command) == lock_expiry
        (plan,) = run.renders.plans
        # The host, not the plan, decides how long the capture runs: what its lock has left as it starts.
        ran = _capture_seconds_on_the_host(_RenderedCaptures()(plan), int(capture.sent_at), tmp_path)
        assert ran == lock_expiry - int(capture.sent_at) - reserved < duration
        assert capture.timeout == duration + kill_after + RESPONSE_DELIVERY_ALLOWANCE_SECONDS
        assert run.outcome is not None
        assert (run.outcome.phase, run.outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.REPORTED_SUCCESS)

    def test_a_capture_that_reaches_its_host_late_runs_for_what_is_left_of_its_lease(self, tmp_path) -> None:
        """The capture sent is run on its host's clock as that host would run it. A start later than planned, by the
        time sending it and starting it took, is not refused: the capture runs for the time left until its lock
        expires, its kill grace and cleanup margin kept before the expiry, and never longer than planned. Only a start
        that leaves less than the shortest capture is refused."""
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required)
        run = self._run(tmp_path, connection, _RecordingCollector(), launch_after_seconds=20)

        (capture,) = connection.captures
        (plan,) = run.renders.plans
        rendered = _RenderedCaptures()(plan)
        assert capture.command.endswith(rendered)
        (lock_expiry,) = set(run.locked_at_launch.values())
        _, planned = _capture_deadline(capture.command)
        reserved = KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS
        # The last start from which the planned capture, kill grace and cleanup margin end by the lock's expiry.
        last_on_time = lock_expiry - reserved - planned
        last_start = lock_expiry - reserved - MIN_CAPTURE_SECONDS

        def seconds_starting_at(host_epoch: int) -> int | None:
            return _capture_seconds_on_the_host(rendered, host_epoch, tmp_path)

        assert seconds_starting_at(last_on_time - 30) == planned
        assert seconds_starting_at(last_on_time) == planned
        assert seconds_starting_at(last_on_time + 2) == planned - 2
        assert seconds_starting_at(last_start) == MIN_CAPTURE_SECONDS
        assert seconds_starting_at(last_start + 1) is None

    def test_successful_capture_is_the_only_command_and_runs_on_the_allocated_cores(self, tmp_path) -> None:
        """A capture that reports success is the one command sent: in the prepared working directory's environment,
        with the runtime pointed at the allocated cores and a rendezvous port derived from the first. Its cores are
        released when the allocation ends."""
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required)
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        assert connection.commands == connection.captures
        (capture,) = connection.captures
        remote = tmp_path / "remote"
        cores = run.allocation.logical_core_ids
        assert capture.command.startswith(f"source {remote}/.venv/bin/activate && set -o pipefail; cd {remote} && ")
        assert f'export NEURON_RT_VISIBLE_CORES="{",".join(map(str, cores))}"' in capture.command
        port = Host._get_unique_collectives_port(cores[0])
        assert f'export NEURON_RT_ROOT_COMM_ID="localhost:{port}"' in capture.command
        (plan,) = run.renders.plans
        # The plan's rendered capture is what runs last, as rendered.
        assert capture.command.endswith(_RenderedCaptures()(plan))
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.REPORTED_SUCCESS)
        assert [(member.exit_code, member.stdout) for member in outcome.member_outcomes] == [(0, "capture output\r\n")]
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}

    def test_lease_headroom_is_what_the_lease_has_left_when_the_capture_phase_ends(self, tmp_path) -> None:
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required, takes_seconds=12.0)
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        headroom = [duration for name, duration in collector.timers if name == MetricName.CAPTURE_LEASE_HEADROOM_TIME]
        assert headroom == [pytest.approx(run.lease_left_at_launch - 12.0)]

    @pytest.mark.parametrize(
        ("lost_by", "takes_seconds", "kind"),
        [
            (SSHException("Socket is closed"), 5.0, MemberOutcomeKind.CONNECTION_INTERRUPTED),
            (_ClosedChannel(partial_output="partial\r\n"), 5.0, MemberOutcomeKind.CONNECTION_INTERRUPTED),
            (CommandTimedOut(MagicMock(), timeout=62), None, MemberOutcomeKind.CONTROLLER_WAIT_EXPIRED),
            (
                ThreadException([ExceptionWrapper({}, ValueError, ValueError("output could not be decoded"), None)]),
                5.0,
                MemberOutcomeKind.CONNECTION_INTERRUPTED,
            ),
            (RuntimeError("controller failed"), 5.0, MemberOutcomeKind.CONTROLLER_ERROR),
        ],
        ids=[
            "connection_lost",
            "channel_closed_without_exit_status",
            "controller_wait_expired",
            "output_could_not_be_read",
            "controller_failed_after_sending",
        ],
    )
    def test_lost_result_with_every_declared_artifact_present_completes_and_releases(
        self, tmp_path, lost_by, takes_seconds, kind
    ) -> None:
        """With no reported failure and every declared artifact found, the capture counts as completed without its
        exit status and its cores are released now, even after a controller wait that outlived the lease. It is
        submitted only once."""
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required, ends=lost_by, takes_seconds=takes_seconds)
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        assert len(connection.captures) == 1
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis, outcome.recovered_members) == (
            ExecutionPhase.RECOVERY,
            CompletionBasis.RECOVERED_ARTIFACT_PRESENCE,
            (0,),
        )
        assert [member.kind for member in outcome.member_outcomes] == [kind]
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert _phase_counts(collector) == {_RECOVERED: [1], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}

    @pytest.mark.parametrize(
        ("lost_by", "takes_seconds"),
        [
            (SSHException("Socket is closed"), 5.0),
            (CommandTimedOut(MagicMock(), timeout=62), None),
            (ThreadException([ExceptionWrapper({}, ValueError, ValueError("output could not be decoded"), None)]), 5.0),
            (RuntimeError("controller failed"), 5.0),
        ],
        ids=[
            "connection_lost",
            "controller_wait_expired",
            "output_could_not_be_read",
            "controller_failed_after_sending",
        ],
    )
    def test_lost_result_with_a_declared_artifact_missing_fails_and_leaves_the_lease_to_expire(
        self, tmp_path, lost_by, takes_seconds
    ) -> None:
        """A missing declared artifact fails the capture. Its result was lost, so it may still be running: its cores
        stay locked until their lease expires and the unconfirmed stop is counted. It is submitted only once."""
        written = _CAPTURE_ARTIFACTS.required - {"output_worker_1/out"}
        connection = self._host(tmp_path, writes=written, ends=lost_by, takes_seconds=takes_seconds)
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        assert len(connection.captures) == 1
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis, outcome.unconfirmed_members) == (
            ExecutionPhase.RECOVERY,
            CompletionBasis.FAILED,
            (0,),
        )
        assert "output_worker_1/out" in (outcome.primary_cause or "")
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        assert run.locked_after == run.locked_at_launch != {}
        assert [event for event in run.events if event["event"] == "RELEASE"] == []
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: [1]}

    def test_presence_that_cannot_be_checked_leaves_the_capture_unconfirmed(self, tmp_path) -> None:
        """A host that cannot be reached after losing the result leaves presence unknown, not missing: the capture
        does not count as completed, its cores stay locked until their lease expires, and the checks, which start once
        the capture's remote deadline has passed, stop at the recovery deadline."""
        connection = self._host(
            tmp_path,
            writes=_CAPTURE_ARTIFACTS.required,
            ends=SSHException("Socket is closed"),
            takes_seconds=5.0,
            unreachable_after=True,
        )
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        (capture,) = connection.captures
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis, outcome.unconfirmed_members) == (
            ExecutionPhase.RECOVERY,
            CompletionBasis.UNKNOWN,
            (0,),
        )
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        assert run.locked_after == run.locked_at_launch != {}
        (plan,) = run.renders.plans
        recovery_deadline = _result_settled_at(capture.sent_at, plan) + ARTIFACT_PRESENCE_RECOVERY_SECONDS
        last_contact = max([sent.sent_at for sent in connection.commands] + connection.opened_at)
        assert recovery_deadline - PRESENCE_CHECK_RETRY_DELAY_SECONDS <= last_contact < recovery_deadline
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: [1]}

    def test_presence_check_that_fails_unexpectedly_leaves_the_capture_unconfirmed(self, tmp_path) -> None:
        """A check that raises an error no check is expected to raise leaves presence unknown, not missing: the capture
        whose result was lost keeps its cores locked until their lease expires."""
        connection = _PresenceCheckCrashes(
            tmp_path / "remote", writes=_CAPTURE_ARTIFACTS.required, ends=SSHException("Socket is closed")
        )
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        assert [_is_presence_check(sent.command) for sent in connection.commands[1:]] == [True]
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.basis, outcome.unconfirmed_members) == (CompletionBasis.UNKNOWN, (0,))
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        assert run.locked_after == run.locked_at_launch != {}
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: [1]}

    def test_a_lost_result_is_judged_once_its_capture_can_no_longer_be_running(self, tmp_path) -> None:
        """The connection drops 6 s into the capture, which keeps running on its host until its remote deadline stops it
        and writes its declared artifacts only then. They are not looked for while the capture may still be running:
        the check waits until that deadline, kill grace included, has passed and the result would have arrived, then
        finds every artifact at the one check that gets an answer, and the capture completes. Only then are its cores
        released."""
        connection = self._host(
            tmp_path,
            writes=_CAPTURE_ARTIFACTS.required,
            ends=SSHException("Socket is closed"),
            takes_seconds=6.0,
            outlives_its_result=True,
        )
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector, hold_budget_seconds=36)

        (capture,) = connection.captures
        (plan,) = run.renders.plans
        planned = plan.capture_timeout.duration_seconds
        settled = _result_settled_at(capture.sent_at, plan)
        assert min(sent.sent_at for sent in connection.commands if _is_presence_check(sent.command)) == settled
        assert len(connection.answered_checks) == 1
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis, outcome.recovered_members) == (
            ExecutionPhase.RECOVERY,
            CompletionBasis.RECOVERED_ARTIFACT_PRESENCE,
            (0,),
        )
        (lost,) = outcome.member_outcomes
        assert lost.remote_deadline_monotonic == capture.sent_at + planned + KILL_GRACE_SECONDS
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        (release,) = [event for event in run.events if event["event"] == "RELEASE"]
        assert release["ts"] >= int(connection.answered_checks[0])
        assert _phase_counts(collector) == {_RECOVERED: [1], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}

    def test_a_lost_result_whose_artifacts_never_appear_fails_on_one_check_once_its_capture_has_stopped(
        self, tmp_path
    ) -> None:
        """The connection drops 6 s into a capture that never writes its declared artifacts. Once its remote deadline has
        passed and the result would have arrived, the one check that gets an answer finds none of them, and nothing
        waits for them to appear: the capture fails on every artifact missing, and its cores stay locked until their
        lease expires, as for any lost result that is not recovered."""
        connection = self._host(
            tmp_path, ends=SSHException("Socket is closed"), takes_seconds=6.0, outlives_its_result=True
        )
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector, hold_budget_seconds=36)

        (capture,) = connection.captures
        (plan,) = run.renders.plans
        settled = _result_settled_at(capture.sent_at, plan)
        assert min(sent.sent_at for sent in connection.commands if _is_presence_check(sent.command)) == settled
        assert len(connection.answered_checks) == 1
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis, outcome.unconfirmed_members) == (
            ExecutionPhase.RECOVERY,
            CompletionBasis.FAILED,
            (0,),
        )
        declared = len(_CAPTURE_ARTIFACTS.required)
        assert f"is missing {declared} of {declared} capture artifacts" in (outcome.primary_cause or "")
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        assert run.locked_after == run.locked_at_launch != {}
        assert [event for event in run.events if event["event"] == "RELEASE"] == []
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: [1]}

    def test_a_result_lost_once_its_capture_can_no_longer_be_running_is_checked_at_once(self, tmp_path) -> None:
        """The controller's wait lasts through the capture's remote deadline and the time its result takes to arrive, so
        once that wait has expired nothing is left to wait for: the artifacts are checked as soon as the result is found
        lost."""
        connection = self._host(
            tmp_path,
            writes=_CAPTURE_ARTIFACTS.required,
            ends=CommandTimedOut(MagicMock(), timeout=62),
            takes_seconds=None,
            outlives_its_result=True,
        )
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        (capture,) = connection.captures
        expired = capture.sent_at + capture.timeout
        assert [sent.sent_at for sent in connection.commands if _is_presence_check(sent.command)] == [expired]
        assert connection.answered_checks == [expired]
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.basis, outcome.recovered_members) == (CompletionBasis.RECOVERED_ARTIFACT_PRESENCE, (0,))
        assert run.locked_after == {}

    @pytest.mark.parametrize(
        ("exit_code", "takes_seconds", "kind", "reads"),
        [
            (1, 5.0, MemberOutcomeKind.REMOTE_FAILURE, "capture exited with status 1"),
            (
                124,
                58.0,
                MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT,
                "capture was stopped at its remote deadline (exit 124; capture limit {limit}s)",
            ),
            (
                137,
                14.0,
                MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT,
                "capture was killed before its remote deadline (exit 137; capture limit {limit}s)",
            ),
        ],
        ids=["capture_failed", "stopped_at_deadline", "killed_before_deadline"],
    )
    def test_reported_failure_is_not_recovered_from_artifacts_and_releases(
        self, tmp_path, exit_code, takes_seconds, kind, reads
    ) -> None:
        """A capture that reported a failure fails although every declared artifact exists: presence is never
        checked and the stopped capture's cores are released now. Only a capture that failed while running gets
        the remote PATH diagnostic. A status `timeout` gives a capture it stopped is named as the remote deadline's,
        with the capture's planned duration, only once that deadline could have sent TERM, counted from the launch
        with the lease the launch had left: 58 s into the capture, not 14 s, as when the out-of-memory killer ends it."""
        connection = self._host(
            tmp_path, writes=_CAPTURE_ARTIFACTS.required, ends=exit_code, takes_seconds=takes_seconds
        )
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
        assert [(member.kind, member.exit_code) for member in outcome.member_outcomes] == [(kind, exit_code)]
        (plan,) = run.renders.plans
        timeout = plan.capture_timeout
        (member,) = outcome.member_outcomes
        assert member.describe() == f"member 0 (fakehost) {reads.format(limit=timeout.duration_seconds)}"
        assert member.deadline_window == RemoteDeadlineWindow(
            timeout.duration_seconds, timeout.earliest_term_seconds(run.lease_left_at_launch)
        )
        sent_after_capture = [sent.command for sent in connection.commands[1:]]
        assert not any(_is_presence_check(command) for command in sent_after_capture)
        diagnostic = ["echo DIAGNOSTIC: PATH=$PATH"] if kind is MemberOutcomeKind.REMOTE_FAILURE else []
        assert sent_after_capture == diagnostic
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: []}

    def test_capture_that_could_not_be_sent_is_released_and_raised_as_its_hosts_connection_failure(
        self, tmp_path
    ) -> None:
        """A connection that cannot be opened sends nothing, so the capture never started: its cores are released now,
        without a presence check, and the connection failure is raised, attributed to the host, for the retry loop to
        handle as that host failing."""
        refused = NoValidConnectionsError({("10.0.0.1", 22): ConnectionRefusedError("refused")})
        connection = self._host(tmp_path, open_errors=[refused])
        connection.is_connected = False
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        assert connection.commands == []
        assert (run.outcome, run.error) == (None, None)
        assert isinstance(run.raised, CommandNotSubmittedException)
        assert run.raised.__cause__ is refused
        assert getattr(run.raised, "failed_host_id", None) == "fakehost"
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: []}

    def test_capture_that_refused_to_start_is_released_and_raised_for_another_attempt(self, tmp_path) -> None:
        """A capture that refused to start never ran, so nothing went wrong with the host: its cores are released now,
        without a presence check or a diagnostic, and the request is handed back to be tried again, as for a busy
        host, with no host attributed."""
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required, ends=CAPTURE_START_REFUSED_EXIT_CODE)
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector)

        assert connection.commands == connection.captures
        assert (run.outcome, run.error) == (None, None)
        assert isinstance(run.raised, CaptureStartRefused)
        assert isinstance(run.raised, QueuePatienceRotation)
        assert getattr(run.raised, "failed_host_id", None) is None
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert _phase_counts(collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: []}

    @pytest.mark.parametrize(
        ("interrupt", "named"),
        [
            # Ctrl-C's KeyboardInterrupt takes the same path as a test timeout's failure.
            (pytest.fail.Exception("Timeout >600.0s"), "Failed: Timeout >600.0s"),
            (RuntimeError("controller defect"), "RuntimeError: controller defect"),
        ],
        ids=["test_timeout", "unexpected_error"],
    )
    def test_an_interrupt_while_a_lost_result_settles_leaves_the_cores_locked_until_their_lease_expires(
        self, tmp_path, caplog, interrupt: BaseException, named: str
    ) -> None:
        """The connection drops 6 s into a 31 s capture, which keeps running on its host until its remote deadline stops
        it, and the controller is interrupted, by a test timeout or an error no outcome is made of, while it waits for
        that deadline to judge the lost result. Nothing was decided and the capture may still be running, so its cores
        stay locked until their lease expires and the unconfirmed stop is counted, with neither the lease's headroom nor
        any other count of the phase recorded. The interrupt is raised unchanged, named with its message in the error
        logged; no artifact is checked and the capture is not sent again."""
        interrupted_at = _REALISTIC_EPOCH + 20
        connection = self._host(
            tmp_path,
            writes=_CAPTURE_ARTIFACTS.required,
            ends=SSHException("Socket is closed"),
            takes_seconds=6.0,
            outlives_its_result=True,
        )
        collector = _RecordingCollector()
        clock = _InterruptedClock(_REALISTIC_EPOCH, at=interrupted_at, interrupt=interrupt)
        with caplog.at_level("ERROR"):
            run = self._run(tmp_path, connection, collector, hold_budget_seconds=36, clock=clock, interrupt=interrupt)

        (capture,) = connection.captures
        (plan,) = run.renders.plans
        # Interrupted once the result was lost, and before the capture can have stopped.
        assert capture.sent_at + 6 < interrupted_at < _result_settled_at(capture.sent_at, plan)
        assert run.raised is interrupt
        assert (run.outcome, run.error) == (None, None)
        assert connection.commands == connection.captures
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        # A local host that releases anyway still reports the run as unclean.
        assert run.allocation.clean_exit is False
        assert run.locked_after == run.locked_at_launch != {}
        assert [event for event in run.events if event["event"] == "RELEASE"] == []
        assert _phase_counts(collector) == {_RECOVERED: [], _FAILED_MEMBERS: [], _UNCONFIRMED: [1]}
        assert MetricName.CAPTURE_LEASE_HEADROOM_TIME not in {name for name, _ in collector.timers}
        assert (
            "Capture phase ended before its outcome was decided; a capture sent may still be running, so every "
            f"member's release is withheld: {named}"
        ) in caplog.text

    def test_an_interrupt_while_the_capture_result_is_awaited_leaves_its_cores_locked_until_their_lease_expires(
        self, tmp_path
    ) -> None:
        """Ctrl-C reaches the controller 6 s into a 31 s capture, while it awaits the result, and the capture runs on
        until its remote deadline stops it. The stand-in connection raises the interrupt out of that wait, as the native
        ssh transport does; over paramiko, invoke would forward Ctrl-C to the remote command and go on waiting, but
        whatever ends the wait is handled alike. Nothing was decided and the capture may still be running, so its cores
        stay locked until their lease expires and the unconfirmed stop is counted; the interrupt is raised unchanged,
        with no artifact checked and the capture not sent again."""
        interrupt = KeyboardInterrupt()
        connection = self._host(
            tmp_path,
            writes=_CAPTURE_ARTIFACTS.required,
            ends=interrupt,
            takes_seconds=6.0,
            outlives_its_result=True,
        )
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector, hold_budget_seconds=36, interrupt=interrupt)

        assert len(connection.captures) == 1
        assert run.raised is interrupt
        assert (run.outcome, run.error) == (None, None)
        assert connection.commands == connection.captures
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        assert run.locked_after == run.locked_at_launch != {}
        assert [event for event in run.events if event["event"] == "RELEASE"] == []
        assert _phase_counts(collector) == {_RECOVERED: [], _FAILED_MEMBERS: [], _UNCONFIRMED: [1]}

    def test_an_interrupt_before_the_capture_is_sent_releases_the_cores_now(self, tmp_path) -> None:
        """Ctrl-C reaches the controller while it renders the capture, before anything is sent, so no capture can be
        running: the cores are released now and the interrupt is raised unchanged, with no unconfirmed stop counted."""
        interrupt = KeyboardInterrupt()
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required)
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector, renders=_InterruptedRender(interrupt), interrupt=interrupt)

        assert len(run.renders.plans) == 1
        assert run.raised is interrupt
        assert (connection.commands, connection.opened_at) == ([], [])
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert [event["event"] for event in run.events].count("RELEASE") == 1
        assert _phase_counts(collector) == {_RECOVERED: [], _FAILED_MEMBERS: [], _UNCONFIRMED: []}

    def test_a_capture_whose_command_cannot_be_built_is_reported_as_not_sent(self, tmp_path) -> None:
        """An error before the capture is handed to the connection leaves it unsent, carrying that error and no remote
        deadline."""
        connection = self._host(tmp_path)
        host = _make_ssh_host(tmp_path)
        host._comm = _paramiko_comm_on(connection, alias=host.ssh_alias)
        host.remote_full_path = str(tmp_path / "remote")
        lease = LeaseBudget(hold_seconds=60, remote_expiry_epoch=1_700_000_060, local_deadline_monotonic=159.0)
        allocation = CoreAllocation(host_id="fakehost", logical_core_ids=[0, 1], lnc_config=2, lease=lease)
        request = _capture_request(tmp_path / "local")
        plans = host._member_launch_plans(request, allocation, 100.0)
        commands = [_RenderedCaptures()(plan) for plan in plans]
        host.remote_full_path = None  # as if the host were never prepared

        (outcome,) = host._launch_members(plans, commands, request, _RecordingCollector())

        assert (outcome.kind, outcome.exit_code) == (MemberOutcomeKind.NOT_SUBMITTED, None)
        assert isinstance(outcome.submission_error, AssertionError)
        assert outcome.remote_deadline_monotonic is None
        assert (connection.commands, connection.opened_at) == ([], [])

    def test_a_slow_commit_does_not_shorten_the_capture(self, tmp_path) -> None:
        """Each call of the real lock helper waits 5 s before the helper runs it, as it would for the helper's file lock,
        so the commit answers 5 s after the lease the controller counts had started. That wait came before the lock's
        expiry was stamped and is not taken from the capture: the capture is planned for the whole budget, and on its
        host, starting the second after the commit, it runs for the time left until that expiry."""
        planned = self._plan_after_commit(tmp_path, hold_budget_seconds=60, seconds_per_helper_call=5.0)

        reserved = KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS
        # The controller's count of the lease has already lost the commit's 5 s.
        assert planned.lease_left <= 60 - 5
        (plan,) = planned.plans
        assert plan.capture_timeout.duration_seconds == 60 - reserved
        rendered = _RenderedCaptures()(plan)
        assert _capture_lock_expiry(rendered) == planned.lock_expiry
        committed_at = planned.lock_expiry - 60
        assert _capture_seconds_on_the_host(rendered, committed_at + 1, tmp_path) == 60 - 1 - reserved

    @pytest.mark.parametrize(
        ("hold_budget_seconds", "fits"),
        [(MIN_HOLD_BUDGET_SECONDS, True), (MIN_HOLD_BUDGET_SECONDS - 1, False)],
        ids=["shortest_budget", "a_second_shorter"],
    )
    def test_the_shortest_hold_budget_fits_the_shortest_capture_once_the_cores_are_committed(
        self, tmp_path, hold_budget_seconds: int, fits: bool
    ) -> None:
        """Each call of the real lock helper takes a quarter of a second, so the poll that commits the cores answers a
        little after it started, which is when the lease starts counting. A lease of the shortest budget a request may
        declare still fits the shortest capture once the cores are committed, and the capture is planned for the whole
        budget; one a second shorter fits none, and the capture is refused."""
        planned = self._plan_after_commit(
            tmp_path, hold_budget_seconds=hold_budget_seconds, seconds_per_helper_call=0.25
        )

        if fits:
            assert planned.refused is None
            assert [plan.capture_timeout.duration_seconds for plan in planned.plans] == [
                hold_budget_seconds - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS
            ]
        else:
            assert planned.refused is not None and planned.refused.outcome.phase is ExecutionPhase.PRE_LAUNCH

    def test_too_little_lease_left_fails_before_anything_is_sent_and_releases(self, tmp_path) -> None:
        connection = self._host(tmp_path, writes=_CAPTURE_ARTIFACTS.required)
        collector = _RecordingCollector()
        run = self._run(tmp_path, connection, collector, launch_after_seconds=50)

        assert run.lease_left_at_launch < MIN_CAPTURE_SECONDS + KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS
        assert run.error is not None
        assert (run.error.outcome.phase, run.error.outcome.basis) == (ExecutionPhase.PRE_LAUNCH, CompletionBasis.FAILED)
        assert run.error.outcome.hold_budget == _HOLD_BUDGET
        assert (connection.commands, connection.opened_at, run.renders.plans) == ([], [], [])
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.locked_after == {}
        assert _phase_counts(collector)[_UNCONFIRMED] == []

    def test_allocation_without_a_lease_fails_before_anything_is_sent(self, tmp_path) -> None:
        connection = self._host(tmp_path)
        host = _make_ssh_host(tmp_path)
        host._comm = _paramiko_comm_on(connection, alias=host.ssh_alias)
        host.remote_full_path = str(tmp_path / "remote")
        allocation = CoreAllocation(host_id="fakehost", logical_core_ids=[0, 1], lnc_config=2)

        with pytest.raises(ExecutionFailed) as raised:
            host._run_capture_phase(
                _capture_request(tmp_path / "local"), _RenderedCaptures(), allocation, _RecordingCollector()
            )
        assert raised.value.outcome.phase is ExecutionPhase.PRE_LAUNCH
        assert (connection.commands, connection.opened_at) == ([], [])

    @pytest.mark.parametrize(
        ("skip_core_reset", "allocation_needs_reset", "expected_reset"),
        [(False, False, "1"), (True, False, "0"), (True, True, "1")],
        ids=["reset_by_default", "reset_skipped", "allocation_requires_reset"],
    )
    def test_capture_environment_is_the_single_host_runtime_environment(
        self, tmp_path, skip_core_reset, allocation_needs_reset, expected_reset
    ) -> None:
        """The capture gets the runtime environment single-host execution has always used: its cores and LNC, a
        rendezvous port derived from its first core, its debug output, the reset policy with the allocation's
        reset requirement, the forwarded variables and the request tags."""
        host = _make_ssh_host(tmp_path)
        host.remote_full_path = str(tmp_path / "remote")
        lease = LeaseBudget(hold_seconds=60, remote_expiry_epoch=1_700_000_060, local_deadline_monotonic=159.0)
        allocation = CoreAllocation(
            host_id="fakehost",
            logical_core_ids=[2, 3],
            lnc_config=2,
            should_reset_cores=allocation_needs_reset,
            lease=lease,
        )
        environ = {name: value for name, value in os.environ.items() if not name.startswith("NEURON_TAG_")}
        environ |= {"NEURON_TAG_SUITE": "nightly", "NEURON_RT_TEST_PASSTHROUGH": "/some/path"}
        with (
            patch.dict(host_management.os.environ, environ, clear=True),
            patch.object(host_management, "ENV_PASSTHROUGH", {"NEURON_RT_TEST_PASSTHROUGH"}),
        ):
            (plan,) = host._member_launch_plans(
                _capture_request(tmp_path, skip_core_reset=skip_core_reset), allocation, 100.0
            )
            env = host._build_member_env(plan, "$(pwd)/debug_output")

        assert env == {
            "NEURON_RT_ENABLE_OCP": "1",
            "NEURON_RT_ENABLE_OCP_SATURATION": "1",
            "NEURON_RT_VISIBLE_CORES": "2,3",
            "NEURON_LOGICAL_NC_CONFIG": "2",
            "NEURON_RT_ROOT_COMM_ID": "localhost:61236",
            "NEURON_RT_DEBUG_OUTPUT_DIR": "$(pwd)/debug_output",
            "NEURON_RT_RESET_CORES": expected_reset,
            "NEURON_RT_TEST_PASSTHROUGH": "/some/path",
            "NEURON_TAG_SUITE": "nightly",
            "NEURON_TAG_REQUEST_ID": env["NEURON_TAG_REQUEST_ID"],
        }


class _LocalCaptureRunner:
    """Stands in for ``subprocess.Popen`` while LocalHost captures: starts each command for real and records it with
    the wait its result was given. With ``lose_result`` that wait then expires, its whole time passing on the patched
    clock: the command ran, but no result returns. With ``start_error`` no command starts, the error raised in its
    place; with ``read_error`` each command runs to its end, and reading its result raises that error."""

    def __init__(
        self,
        *,
        lose_result: bool = False,
        start_error: OSError | None = None,
        read_error: BaseException | None = None,
    ) -> None:
        self._lose_result = lose_result
        self._start_error = start_error
        self._read_error = read_error
        self.calls: list[tuple[str, float | None]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> "_RecordedProcess":
        if self._start_error is not None:
            raise self._start_error
        return _RecordedProcess(self, argv, **kwargs)

    def communicated(self, argv: list[str], stdout: object, timeout: float | None) -> None:
        """Record that the command ``argv`` ran to its end, printing ``stdout``, while its result was awaited for
        ``timeout`` seconds, and raise as this runner says reading the result does."""
        self.calls.append((argv[-1], timeout))
        if self._read_error is not None:
            raise self._read_error
        if self._lose_result:
            time.sleep(timeout or 0)
            output = stdout.encode() if isinstance(stdout, str) else None
            raise subprocess.TimeoutExpired(argv, timeout or 0, output=output)


class _RecordedProcess(subprocess.Popen[str]):
    """A process ``_LocalCaptureRunner`` started for real; awaiting its result runs it to its end first."""

    def __init__(self, runner: _LocalCaptureRunner, argv: list[str], **kwargs: Any) -> None:
        super().__init__(argv, **kwargs)
        self._runner = runner
        self._argv = argv

    def communicate(self, input: Any = None, timeout: float | None = None) -> tuple[Any, Any]:
        stdout, stderr = super().communicate(input)
        self._runner.communicated(self._argv, stdout, timeout)
        return stdout, stderr


def _stand_in_explorer(directory: Path, writes: Iterable[str], exit_code: int, reports: Iterable[str] = ()) -> str:
    """An explorer stand-in that saves its environment to ``capture_env.txt``, writes each of ``writes`` (relative
    to its working directory) non-empty, prints each line of ``reports`` and exits with ``exit_code``. Returns its
    path."""
    lines = ["#!/bin/bash", "env > capture_env.txt"]
    lines += [f'mkdir -p "$(dirname {shlex.quote(path)})" && printf x > {shlex.quote(path)}' for path in sorted(writes)]
    lines += [f"echo {shlex.quote(line)}" for line in reports]
    lines.append(f"exit {exit_code}")
    script = directory / "explorer"
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    return str(script)


@dataclass(frozen=True)
class _LocalCapturePhaseRun:
    """What one LocalHost capture phase did, and the local core locks once its allocation ended."""

    outcome: ExecutionOutcome | None  # None when the phase raised
    error: ExecutionFailed | None
    allocation: CoreAllocation
    renders: _RenderedCaptures
    runner: _LocalCaptureRunner
    collector: _RecordingCollector
    working_dir: Path
    in_use_after: list[int]
    ended_at: float  # when the phase ended, on the patched clock, which reads _LAUNCHED_AT as the cores are locked
    raised: BaseException | None = None  # what the phase raised instead of an ExecutionFailed, if anything


# When LocalHost locks its cores, on the patched clock the capture phase runs on; it launches its capture then too,
# unless told to launch it later.
_LAUNCHED_AT = 1_000.0


class TestLocalHostCapturePhase:
    """LocalHost runs its capture for real under a deadline that fits in its hold budget, resolves a result lost to an
    expired wait from the declared capture artifacts, and always frees its local core locks."""

    def _run(
        self,
        tmp_path,
        *,
        writes: Iterable[str],
        exit_code: int = 0,
        lose_result: bool = False,
        hold_budget_seconds: int = 60,
        launch_after_seconds: float = 0.0,
        runner: _LocalCaptureRunner | None = None,
        interrupt: BaseException | None = None,
    ) -> _LocalCapturePhaseRun:
        """Lock local cores for ``hold_budget_seconds`` and, ``launch_after_seconds`` later, run LocalHost's capture phase
        on them with a stand-in explorer that writes ``writes`` and exits ``exit_code``, started by ``runner`` (by
        default one that loses the capture's result when ``lose_result``). What the phase raises is kept if it is an
        ``Exception`` or ``interrupt``, the interrupt the test injects; any other interrupt, as a real Ctrl-C or a test
        timeout's failure, ends the test."""
        working_dir = tmp_path / "work"
        working_dir.mkdir()
        local = LocalHost("/opt/aws/neuron/bin", "localhost", str(tmp_path / "core_locks"))
        renders = _RenderedCaptures(explorer=_stand_in_explorer(tmp_path, writes, exit_code))
        runner = runner if runner is not None else _LocalCaptureRunner(lose_result=lose_result)
        collector = _RecordingCollector()
        clock = _FakeClock(start=_LAUNCHED_AT)
        outcome: ExecutionOutcome | None = None
        error: ExecutionFailed | None = None
        raised: BaseException | None = None
        allocation: CoreAllocation | None = None
        with (
            patch.object(host_management, "REMOTE_LOCKS_JSON", str(tmp_path / "absent_remote_locks.json")),
            patch.object(local, "get_neuron_device_info", return_value=[_make_mock_device([0, 1, 2, 3])]),
            patch.object(local, "get_total_physical_cores", return_value=8),
            patch.object(host_management.subprocess, "Popen", runner),
            patch("time.monotonic", clock.time),
            patch("time.sleep", clock.sleep),
        ):
            try:
                with local.get_core_allocation(
                    collector, collective_ranks=_CAPTURE_RANKS, lnc_config=2, hold_budget_seconds=hold_budget_seconds
                ) as allocation:
                    clock.sleep(launch_after_seconds)
                    outcome = local._run_capture_phase(_capture_request(working_dir), renders, allocation, collector)
            except ExecutionFailed as e:
                error = e
            except BaseException as e:  # the interrupt the test injects included
                if not isinstance(e, Exception) and e is not interrupt:
                    raise
                raised = e
        assert allocation is not None
        in_use_after = local._read_core_state(8)["in_use"]
        return _LocalCapturePhaseRun(
            outcome, error, allocation, renders, runner, collector, working_dir, in_use_after, clock.time(), raised
        )

    def test_capture_runs_under_its_deadline_on_the_allocated_cores(self, tmp_path) -> None:
        """Contract: the controller waits for the deadline plus delivery time. The capture runs once under a TERM
        then KILL deadline that, with its cleanup margin, takes the whole hold budget, fixed in advance since the local
        lock has no expiry of its own, so launching it a moment after its cores were locked takes nothing from it. Its
        runtime sees the allocated cores and their rendezvous port."""
        run = self._run(tmp_path, writes=_CAPTURE_ARTIFACTS.required, launch_after_seconds=0.5)

        (plan,) = run.renders.plans
        ((command, wait),) = run.runner.calls
        assert wait == plan.capture_timeout.controller_wait_seconds
        kill_after, duration = _capture_deadline(command)
        assert duration + kill_after + CLEANUP_MARGIN_SECONDS == 60
        assert _capture_lock_expiry(command) is None
        lines = (run.working_dir / "capture_env.txt").read_text().splitlines()
        capture_env = dict(line.split("=", 1) for line in lines if "=" in line)
        cores = run.allocation.logical_core_ids
        assert capture_env["NEURON_RT_VISIBLE_CORES"] == ",".join(map(str, cores))
        assert capture_env["NEURON_RT_ROOT_COMM_ID"] == f"localhost:{Host._get_unique_collectives_port(cores[0])}"
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.REPORTED_SUCCESS)
        assert run.in_use_after == []
        assert _phase_counts(run.collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}

    def test_expired_wait_with_every_declared_artifact_present_completes(self, tmp_path) -> None:
        """The wait lasted through the capture's remote deadline and the time its result takes to arrive, so the
        declared artifacts are checked as soon as it expired, and all found."""
        run = self._run(tmp_path, writes=_CAPTURE_ARTIFACTS.required, lose_result=True)

        ((_command, wait),) = run.runner.calls
        assert wait is not None and run.ended_at == _LAUNCHED_AT + wait
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.RECOVERY, CompletionBasis.RECOVERED_ARTIFACT_PRESENCE)
        assert [member.kind for member in outcome.member_outcomes] == [MemberOutcomeKind.CONTROLLER_WAIT_EXPIRED]
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.in_use_after == []
        assert _phase_counts(run.collector) == {_RECOVERED: [1], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}

    def test_expired_wait_with_a_declared_artifact_missing_fails_and_counts_an_unconfirmed_stop(self, tmp_path) -> None:
        """The capture fails and its release is withheld; the local lock has no expiry to wait for, so the cores
        are freed anyway, but the unconfirmed stop is counted."""
        run = self._run(tmp_path, writes=_CAPTURE_ARTIFACTS.required - {"profile_rank_0.ntff"}, lose_result=True)

        assert len(run.runner.calls) == 1
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis, outcome.unconfirmed_members) == (
            ExecutionPhase.RECOVERY,
            CompletionBasis.FAILED,
            (0,),
        )
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        assert run.in_use_after == []
        assert _phase_counts(run.collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: [1]}

    def test_an_interrupt_while_the_capture_result_is_awaited_frees_the_local_cores_and_counts_an_unconfirmed_stop(
        self, tmp_path
    ) -> None:
        """Ctrl-C reaches the controller while it awaits the capture's result. Nothing was decided, so the release is
        withheld and the unconfirmed stop counted, as for a lost result that is not recovered; the local lock has no
        expiry to wait for, so the cores are freed anyway. The interrupt is raised unchanged."""
        interrupt = KeyboardInterrupt()
        runner = _LocalCaptureRunner(read_error=interrupt)
        run = self._run(tmp_path, writes=_CAPTURE_ARTIFACTS.required, runner=runner, interrupt=interrupt)

        assert len(runner.calls) == 1
        assert run.raised is interrupt
        assert (run.outcome, run.error) == (None, None)
        assert run.allocation.release_disposition is ReleaseDisposition.LET_LEASE_EXPIRE
        assert run.in_use_after == []
        assert _phase_counts(run.collector) == {_RECOVERED: [], _FAILED_MEMBERS: [], _UNCONFIRMED: [1]}

    def test_reported_failure_with_every_declared_artifact_present_is_not_recovered(self, tmp_path) -> None:
        run = self._run(tmp_path, writes=_CAPTURE_ARTIFACTS.required, exit_code=1)

        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
        assert [(member.kind, member.exit_code) for member in outcome.member_outcomes] == [
            (MemberOutcomeKind.REMOTE_FAILURE, 1)
        ]
        assert run.allocation.release_disposition is ReleaseDisposition.RELEASE_NOW
        assert run.in_use_after == []
        assert _phase_counts(run.collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: []}

    def test_a_shell_that_cannot_be_started_fails_the_request_before_launch_without_blaming_the_host(
        self, tmp_path
    ) -> None:
        """The controller could not start the shell that runs the capture, as when it has no process to spare. No
        capture ran, and the host is not to blame: the attempt fails in phase PRE_LAUNCH, attributed to no host, rather
        than with an error the retry loop would take for the host failing, and the local cores are freed."""
        runner = _LocalCaptureRunner(start_error=BlockingIOError(11, "Resource temporarily unavailable"))
        run = self._run(tmp_path, writes=_CAPTURE_ARTIFACTS.required, runner=runner)

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.PRE_LAUNCH, CompletionBasis.FAILED)
        assert [member.kind for member in outcome.member_outcomes] == [MemberOutcomeKind.NOT_SUBMITTED]
        assert "Resource temporarily unavailable" in (outcome.primary_cause or "")
        assert getattr(run.error, "failed_host_id", None) is None
        assert not (run.working_dir / "capture_env.txt").exists()
        assert run.in_use_after == []
        assert _phase_counts(run.collector)[_UNCONFIRMED] == []

    def test_a_result_that_cannot_be_read_once_the_shell_started_is_a_lost_result(self, tmp_path) -> None:
        """Reading the result failed only once the shell had started, so the capture may have run: its result is lost,
        rather than taken for a capture that was never sent, and here recovered from its declared capture artifacts,
        checked once its remote deadline has passed and its result would have arrived."""
        runner = _LocalCaptureRunner(read_error=OSError(5, "Input/output error"))
        run = self._run(tmp_path, writes=_CAPTURE_ARTIFACTS.required, runner=runner)

        assert len(runner.calls) == 1
        outcome = run.outcome
        assert outcome is not None
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.RECOVERY, CompletionBasis.RECOVERED_ARTIFACT_PRESENCE)
        assert [member.kind for member in outcome.member_outcomes] == [MemberOutcomeKind.CONTROLLER_ERROR]
        (plan,) = run.renders.plans
        (lost,) = outcome.member_outcomes
        timeout = plan.capture_timeout
        assert lost.remote_deadline_monotonic == _LAUNCHED_AT + timeout.duration_seconds + timeout.kill_after_seconds
        assert run.ended_at == _result_settled_at(_LAUNCHED_AT, plan)
        assert (run.working_dir / "capture_env.txt").exists()
        assert run.in_use_after == []
        assert _phase_counts(run.collector) == {_RECOVERED: [1], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}


# =============================================================================
# Inference on one host from start to end: the capture phase on locked cores,
# then, once the cores are released (or left locked until their lease expires),
# post-lock profile processing and artifact collection. A failure in any phase
# is final for the request, so the retry loop never runs the capture again.
# SshHost runs over its real transport and lock path; only the SSH connection (a
# scripted capture, every other command in a local shell), the lock helper's RPC
# channel (the real helper on a temp locks.json) and the file transfer (a local
# copy) are replaced. LocalHost runs everything for real with a stand-in
# explorer.
# =============================================================================

import shutil  # noqa: E402
from collections.abc import Iterator  # noqa: E402

from test.utils.common_dataclasses import INF_ARTIFACT_DIR_NAME  # noqa: E402
from test.utils.core_lock import client as core_lock_client  # noqa: E402
from test.utils.exceptions import (  # noqa: E402
    LocalExecutionException,
    RemoteExecutionException,
    RemoteFileTransferException,
)
from test.utils.host_io import HostDirectory, UploadSelection  # noqa: E402
from test.utils.host_management import COLLECTION_ATTEMPTS  # noqa: E402
from test.utils.metrics_collector import IMetricsCollector  # noqa: E402
from test.utils.profiler_utils import extract_and_filter_output_files  # noqa: E402

# Marks the post-lock processing among the commands the scripted host receives.
_POST_LOCK_MARKER = "convert-profile"
# Post-lock processing that derives a file from the trace, as the profile viewer does, and appends to the log.
_POST_LOCK_COMMAND = f"( : {_POST_LOCK_MARKER}; printf x > show_session_0.json ) 2>&1 | tee -a log-infer.txt"
# Post-lock processing that fails after logging why.
_FAILING_POST_LOCK_COMMAND = (
    f"( : {_POST_LOCK_MARKER}; echo cannot read the trace; exit 3 ) 2>&1 | tee -a log-infer.txt"
)
# The outputs the capture reports saving, as the explorer prints them.
_REPORTED_OUTPUTS = 'saved output "out" as "output_worker_0/out"\r\nsaved output "out" as "output_worker_1/out"\r\n'
# What the capture leaves in its working directory: every declared artifact, and the log its output is written to.
_CAPTURE_WRITES = _CAPTURE_ARTIFACTS.required | {"log-infer.txt"}
# What a completed capture leaves in the local artifact directory: its writes, and the file post-lock processing
# derived from its trace.
_COLLECTED = _CAPTURE_WRITES | {"show_session_0.json"}


def _select_files(stdout: str) -> list[str]:
    """The files a test run collects: the outputs the capture reported saving, its trace and log, the file post-lock
    processing derives and the runtime's debug output."""
    outputs = extract_and_filter_output_files(stdout, False)
    return [*outputs, "profile_rank_0.ntff", "log-infer.txt", "show_session_0.json", "debug_output"]


def _core_locks(locks_json: str) -> dict[str, int]:
    """The core locks in ``locks_json``: each locked core's expiry."""
    with open(locks_json) as f:
        return json.load(f)["physical_neuron_cores_lock_timeout"]


def _files_under(directory: Path) -> set[str]:
    """Files under ``directory``, relative to it; none when it does not exist."""
    return {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}


def _release_failures(collector: _RecordingCollector) -> list[float]:
    """Values recorded as failed core releases, in order."""
    return [value for name, value, _unit in collector.metrics if name == MetricName.CORE_LOCK_RELEASE_FAILED_COUNT]


class _Timeline:
    """A logical clock the stand-ins share: each event they stamp gets the next tick, so ticks order the events."""

    def __init__(self) -> None:
        self._ticks = itertools.count(1)
        self.events: list[tuple[str, int]] = []

    def stamp(self, event: str) -> None:
        self.events.append((event, next(self._ticks)))

    def ticks(self, event: str) -> list[int]:
        """Ticks of every ``event``, in order."""
        return [tick for name, tick in self.events if name == event]


class _InferenceHost(_ScriptedCaptureHost):
    """The scripted host of an inference attempt.

    The capture plays as ``_ScriptedCaptureHost`` plays it, and ``on_capture`` runs as it arrives; with
    ``drops_after_capture`` the connection breaks once the capture's result has arrived. Post-lock processing runs
    in the local shell, inside the working directory's (empty) virtual environment, unless ``post_lock_lost_by``
    says how its result is lost. The capture and the post-lock processing are stamped on ``timeline`` as they
    arrive.
    """

    def __init__(
        self,
        working_dir: Path,
        timeline: _Timeline,
        *,
        drops_after_capture: bool = False,
        post_lock_lost_by: BaseException | None = None,
        **script,
    ) -> None:
        super().__init__(working_dir, **script)
        _write_files(working_dir, {".venv/bin/activate": b""})
        self._timeline = timeline
        self._drops_after_capture = drops_after_capture
        self._post_lock_lost_by = post_lock_lost_by
        self.on_capture: Callable[[], None] = lambda: None

    @property
    def connection_lost(self) -> bool:
        """Whether the connection broke and has not been reopened since."""
        return self._failure is not None

    @property
    def post_locks(self) -> list[_SentCommand]:
        """Post-lock processing commands the host received."""
        return [sent for sent in self.commands if _POST_LOCK_MARKER in sent.command]

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if _CAPTURE_INVOCATION in command:
            # A capture whose session cannot be opened never arrives.
            self._refuse_the_session_if_scripted()
            self._timeline.stamp("capture")
            self.on_capture()
            result = super().run(command, hide=hide, warn=warn, timeout=timeout)
            if self._drops_after_capture:
                self._failure = SSHException("Socket is closed")
            return result
        if _POST_LOCK_MARKER in command:
            self._timeline.stamp("post_lock")
            if self._post_lock_lost_by is not None:
                self.commands.append(_SentCommand(command, timeout, time.monotonic()))
                raise self._post_lock_lost_by
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


class _LockHelperOverConnection:
    """The lock helper as a host reaches it: the real helper on a temp locks.json, called over an RPC channel that,
    like the remote executor's, lives on the connection it was opened on.

    The channel dies when its connection breaks or a reconnect replaces it. A call on a dead channel fails, and the
    call after that opens a channel on the connection as it is then, which fails while that connection is broken.
    The next ``failing_releases`` releases fail as if their channel had just died, and with ``unreachable`` every
    call fails. With ``release_answer_lost`` the first release is applied but its answer is lost with its channel,
    and before it fails another caller commits every core of the host until the released lock's expiry, as one with
    a shorter hold budget polling at the head of the queue can; that lock is ``successor``. Each call the helper
    answered is stamped on ``timeline`` with its verb; ``failed`` lists the verbs of the calls that failed.
    """

    def __init__(
        self,
        helper: _HelperExecutor,
        connection: _InferenceHost,
        timeline: _Timeline,
        *,
        failing_releases: int = 0,
        unreachable: bool = False,
        release_answer_lost: bool = False,
    ) -> None:
        self.helper = helper
        self._connection = connection
        self._timeline = timeline
        self._failing_releases = failing_releases
        self._unreachable = unreachable
        self._release_answer_lost = release_answer_lost
        # How many times the connection had been opened when the channel was opened; None without a channel.
        self._channel_opens: int | None = None
        self.failed: list[str] = []
        self.successor: remote_lock_scripts.LockResult | None = None

    def _failure(self, verb: str, detail: str) -> RemoteExecutorError:
        self.failed.append(verb)
        return RemoteExecutorError(detail)

    def _commit_another_caller_until(self, expiry: int, version: int) -> remote_lock_scripts.LockResult:
        """Commit every core of the host for another caller until ``expiry``, as one whose hold budget ends then."""
        successor = None
        for _ in range(3):
            successor = remote_lock_scripts.poll(
                self.helper.locks_json, 8, 8, expiry - int(time.time()), version, "another-caller", True, 2
            )
            if successor.status == remote_lock_scripts.LockStatus.ALLOCATED:
                break
        assert successor is not None and successor.status == remote_lock_scripts.LockStatus.ALLOCATED
        assert successor.expiry == expiry, "the other caller's lock ends in the same second as the released one"
        return successor

    def call_function(self, func, **kwargs):
        if func is _remote_read_version_file:
            return self.helper.call_function(func, **kwargs)
        verb = kwargs["command"]
        opens = len(self._connection.opened_at)
        if self._unreachable or (self._channel_opens is None and self._connection.connection_lost):
            raise self._failure(verb, "Failed to open remote executor channel")
        if self._channel_opens is not None and (self._channel_opens != opens or self._connection.connection_lost):
            self._channel_opens = None
            raise self._failure(verb, "Channel I/O failed: Socket is closed")
        if verb == "release" and self._failing_releases > 0:
            self._failing_releases -= 1
            self._channel_opens = None
            raise self._failure(verb, "Channel I/O failed: Socket is closed")
        self._channel_opens = opens
        result = self.helper.call_function(func, **kwargs)
        self._timeline.stamp(verb)
        if verb == "release" and self._release_answer_lost:
            self._release_answer_lost = False
            self.successor = self._commit_another_caller_until(kwargs["kwargs"]["expected_expiry"], kwargs["args"][2])
            self._channel_opens = None
            raise self._failure(verb, "Channel I/O failed: Socket is closed")
        return result


class _ArtifactTransfer(HostDirectory):
    """File transfer from a host's working directory, as the host's connection carries it.

    A download copies the files it names that exist, from the stand-in working directory into the local
    destination, as a tar of them would. It fails while the connection is broken, and the first downloads raise
    ``failures`` instead. Each download is stamped on ``timeline`` and records the files it asked for and the core
    locks in force on the host when it started.
    """

    def __init__(
        self,
        working_dir: Path,
        connection: _InferenceHost,
        timeline: _Timeline,
        locks_json: str,
        *,
        failures: Sequence[BaseException] = (),
    ) -> None:
        super().__init__(str(working_dir), NoopMetricsCollector())
        self._connection = connection
        self._timeline = timeline
        self._locks_json = locks_json
        self._failures = list(failures)
        self.requests: list[list[str] | None] = []
        self.locks_at_start: list[dict[str, int]] = []

    def directory(self, path: str, collector: IMetricsCollector) -> HostDirectory:
        """Stands in for the transport's ``directory``."""
        assert path == self.target_path, f"transfer from {path}, not the working directory {self.target_path}"
        return self

    def upload(
        self,
        local_path: str,
        force_local_cleanup: bool = False,
        excluded_paths: list[str] | None = None,
        *,
        selection: UploadSelection | None = None,
    ) -> None:
        raise AssertionError("an inference attempt uploads nothing")

    def download(
        self, destination_dir_path: str, list_of_files: list[str] | None = None, force_clean_destination: bool = False
    ) -> str:
        self._timeline.stamp("download")
        self.requests.append(None if list_of_files is None else list(list_of_files))
        self.locks_at_start.append(_core_locks(self._locks_json))
        if self._failures:
            raise self._failures.pop(0)
        if self._connection.connection_lost:
            raise RemoteFileTransferException("Failed to open remote channel", SSHException("Socket is closed"))
        assert not os.path.exists(destination_dir_path), "a download never writes into an existing directory"
        os.makedirs(destination_dir_path)
        for name in list_of_files if list_of_files is not None else ["."]:
            source, target = Path(self.target_path) / name, Path(destination_dir_path) / name
            if source.is_dir():
                shutil.copytree(source, target, dirs_exist_ok=True)
            elif source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        return destination_dir_path

    def cleanup(self) -> None:
        raise AssertionError("an inference attempt leaves removing the working directory to its preparation")


@dataclass(frozen=True)
class _InferenceRig:
    """An SshHost prepared in a stand-in working directory and wired to its stand-in connection, lock helper and
    file transfer."""

    host: SshHost
    connection: _InferenceHost
    helper: _LockHelperOverConnection
    transfer: _ArtifactTransfer
    locks_json: str

    @contextlib.contextmanager
    def wired(self) -> Iterator[None]:
        with (
            patch.object(self.host, "_get_remote_executor", return_value=self.helper),
            patch.object(self.host, "get_instance_type", return_value="trn2"),
            patch.object(self.host._comm, "directory", self.transfer.directory),
        ):
            yield

    def core_locks(self) -> dict[str, int]:
        return _core_locks(self.locks_json)


def _inference_rig(
    base: Path,
    timeline: _Timeline,
    *,
    alias: str = "fakehost",
    failing_releases: int = 0,
    unreachable_helper: bool = False,
    release_answer_lost: bool = False,
    transfer_failures: Sequence[BaseException] = (),
    post_lock_lost_by: BaseException | None = None,
    drops_after_capture: bool = False,
    connection_type: type[_InferenceHost] = _InferenceHost,
    **script,
) -> _InferenceRig:
    """An SshHost ``alias`` with its stand-ins under ``base``, on 8 free cores; ``script`` scripts its capture as
    ``_ScriptedCaptureHost`` takes it, by default one that writes every declared artifact and reports its outputs.
    Its connection is a ``connection_type``."""
    base.mkdir(parents=True, exist_ok=True)
    locks_json = str(base / "locks.json")
    Path(locks_json).write_text(json.dumps({"version": 3, "physical_neuron_cores_lock_timeout": {}}))
    script = {"writes": _CAPTURE_WRITES, "reports": _REPORTED_OUTPUTS, **script}
    connection = connection_type(
        base / "remote",
        timeline,
        drops_after_capture=drops_after_capture,
        post_lock_lost_by=post_lock_lost_by,
        **script,
    )
    helper = _LockHelperOverConnection(
        _HelperExecutor(str(remote_lock_scripts.__file__), str(base / "atomic_lock"), locks_json),
        connection,
        timeline,
        failing_releases=failing_releases,
        unreachable=unreachable_helper,
        release_answer_lost=release_answer_lost,
    )
    transfer = _ArtifactTransfer(base / "remote", connection, timeline, locks_json, failures=transfer_failures)
    host = _make_ssh_host(base, ssh_alias=alias)
    host._comm = _paramiko_comm_on(connection, alias=alias)
    host.remote_full_path = str(base / "remote")
    return _InferenceRig(host, connection, helper, transfer, locks_json)


@contextlib.contextmanager
def _on_fake_time(clock: _FakeClock) -> Iterator[None]:
    """Run the host, its lock helper and the retry loop on ``clock``, without poll jitter."""
    with (
        patch("time.sleep", clock.sleep),
        patch("time.time", clock.time),
        patch("time.monotonic", clock.time),
        patch("random.uniform", return_value=0.0),
    ):
        yield


@dataclass(frozen=True)
class _InferenceRun:
    """What one execute_inference call did, with the stand-ins it ran over."""

    artifact_dir: str | None  # what it returned; None when it raised
    error: ExecutionFailed | None
    rig: _InferenceRig
    timeline: _Timeline
    collector: _RecordingCollector
    locks_at_capture: dict[str, int]  # core locks while the capture ran
    target_directory: Path

    @property
    def collected(self) -> set[str]:
        """Files in the local artifact directory."""
        return _files_under(self.target_directory / INF_ARTIFACT_DIR_NAME)


class TestExecuteInferencePhases:
    """SshHost runs a request's capture on cores locked for its hold budget and releases them, or leaves them locked
    until their lease expires when the capture may still be running, before anything else. A completed capture's
    post-lock processing then runs unless the host is draining, and the artifacts are collected whatever the outcome,
    a failed download being retried after a reconnect. Each later failure is raised in its phase, after collection.

    The completed capture, a failed post-lock processing, a reported capture failure and downloads that fail are run
    end to end, from the orchestrator through the host manager, in test_single_host_inference_integration.py."""

    def _run(
        self,
        tmp_path,
        *,
        hold_budget: HoldBudget = _HOLD_BUDGET,
        drain_during_capture: bool = False,
        **rig_options,
    ) -> _InferenceRun:
        timeline = _Timeline()
        rig = _inference_rig(tmp_path, timeline, **rig_options)
        locks_at_capture: dict[str, int] = {}

        def on_capture() -> None:
            locks_at_capture.update(rig.core_locks())
            if drain_during_capture:
                # An operator drains the host over its own connection while the capture runs.
                core_lock_client.drain(rig.helper.helper, 600, 3)

        rig.connection.on_capture = on_capture
        target_directory = tmp_path / "local"
        target_directory.mkdir()
        request = _capture_request(
            target_directory, post_lock_command=_POST_LOCK_COMMAND, files_to_copy=_select_files, hold_budget=hold_budget
        )
        collector = _RecordingCollector()
        artifact_dir: str | None = None
        error: ExecutionFailed | None = None
        with _on_fake_time(_FakeClock(start=_REALISTIC_EPOCH)), rig.wired():
            try:
                artifact_dir = rig.host.execute_inference(request, _RenderedCaptures(), collector)
            except ExecutionFailed as e:
                error = e
        return _InferenceRun(artifact_dir, error, rig, timeline, collector, locks_at_capture, target_directory)

    def test_recovered_capture_is_released_before_post_lock_processing_and_collects_its_declared_artifacts(
        self, tmp_path
    ) -> None:
        """A capture whose result was lost but whose declared artifacts were all found completes: its cores are
        released before post-lock processing and download, and with no reported output to select outputs from, its
        declared artifacts are collected along with the rest of the selection."""
        run = self._run(tmp_path, ends=SSHException("Socket is closed"))

        assert run.error is None
        assert len(run.rig.connection.captures) == 1
        assert _phase_counts(run.collector)[_RECOVERED] == [1]
        (released,) = run.timeline.ticks("release")
        (post_lock,) = run.timeline.ticks("post_lock")
        (download,) = run.timeline.ticks("download")
        assert released < post_lock < download
        assert run.rig.transfer.locks_at_start == [{}]
        (requested,) = run.rig.transfer.requests
        assert set(requested or ()) == set(_select_files("")) | _CAPTURE_ARTIFACTS.required
        assert run.collected == _COLLECTED

    @pytest.mark.parametrize(
        "script",
        [{"ends": SSHException("Socket is closed")}, {"drops_after_capture": True}],
        ids=["replaced_by_the_reconnect_of_the_artifact_check", "lost_when_the_connection_dropped_after_the_result"],
    )
    def test_release_whose_rpc_channel_died_with_its_connection_is_retried_after_a_reconnect(
        self, tmp_path, script
    ) -> None:
        """The lock helper's channel lives on the connection: the reconnect that let the artifact check of a lost
        result run replaced it, or it was lost when the connection dropped after the capture reported, so the first
        release fails. The release is sent once more after a reconnect: the cores are unlocked at once instead of
        staying locked until their lease expires, and no failed release is counted."""
        run = self._run(tmp_path, **script)

        assert run.error is None
        assert run.rig.helper.failed == ["release"]
        assert len(run.timeline.ticks("release")) == 1
        assert run.locks_at_capture != {}
        assert run.rig.core_locks() == {}
        assert _release_failures(run.collector) == []

    def test_release_that_fails_again_after_the_reconnect_is_counted_once(self, tmp_path) -> None:
        """A release that fails on its retry too leaves the cores locked until their lease expires and is counted
        once; the request still completes."""
        run = self._run(tmp_path, failing_releases=2)

        assert run.error is None
        assert run.rig.helper.failed == ["release", "release"]
        assert run.rig.core_locks() == run.locks_at_capture != {}
        assert _release_failures(run.collector) == [1]
        assert run.collected == _COLLECTED

    def test_release_whose_answer_was_lost_is_sent_again_without_unlocking_a_lock_taken_until_the_same_second(
        self, tmp_path, caplog
    ) -> None:
        """The first release is applied, but its answer is lost with its channel, and before it is sent again another
        caller commits every core of the host until the second the released lock would have ended. The release sent
        again names the attempt's queue entry as well as its lock's expiry, so it unlocks nothing: the other caller's
        lock is left whole, and since nothing failed, no failed release is counted."""
        with caplog.at_level(logging.INFO):
            run = self._run(tmp_path, release_answer_lost=True)

        successor = run.rig.helper.successor
        assert run.error is None
        assert run.rig.helper.failed == ["release"]
        assert len(run.timeline.ticks("release")) == 2
        assert successor is not None and set(run.locks_at_capture.values()) == {successor.expiry}
        assert run.rig.core_locks() == {str(core): successor.expiry for core in range(8)}
        assert _release_failures(run.collector) == []
        assert "are not locked under this attempt's entry" in caplog.text

    def test_draining_host_skips_post_lock_processing_without_failing(self, tmp_path, caplog) -> None:
        """A host that started draining during the capture skips post-lock processing. That is not a failure: the
        capture's artifacts are collected and their directory returned, without the file the processing derives."""
        with caplog.at_level("ERROR"):
            run = self._run(tmp_path, drain_during_capture=True)

        assert run.error is None
        assert run.artifact_dir == str(run.target_directory / INF_ARTIFACT_DIR_NAME)
        assert run.rig.connection.post_locks == []
        assert run.collected == _CAPTURE_WRITES
        assert "Skipping post-lock commands: host is draining" in caplog.text

    def test_collection_error_other_than_a_failed_transfer_is_not_retried(self, tmp_path) -> None:
        """An error that is not a failed transfer ends the collection at once and fails the request in phase
        ARTIFACT_COLLECTION."""
        unpack_failed = LocalExecutionException(
            "Unable to unpack the artifacts", subprocess.CompletedProcess(["tar"], 2, "", "tar: Unexpected EOF")
        )
        run = self._run(tmp_path, transfer_failures=[unpack_failed])

        assert run.error is not None
        assert run.error.outcome.phase is ExecutionPhase.ARTIFACT_COLLECTION
        assert run.error.__cause__ is unpack_failed
        assert len(run.rig.transfer.requests) == 1

    def test_unresolved_lost_result_is_raised_with_the_failed_collection_noted(self, tmp_path) -> None:
        """A lost result whose artifacts could not be checked leaves the capture unconfirmed: its cores stay locked
        through collection until their lease expires, nothing is processed after the lock, and the collection that
        failed on the unreachable host is noted on the capture's failure instead of replacing it."""
        run = self._run(tmp_path, ends=SSHException("Socket is closed"), unreachable_after=True)

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.RECOVERY, CompletionBasis.UNKNOWN)
        (note,) = run.error.__notes__
        assert "RemoteFileTransferException" in note
        assert run.rig.transfer.locks_at_start == [run.locks_at_capture] * COLLECTION_ATTEMPTS
        assert run.rig.core_locks() == run.locks_at_capture != {}
        assert run.rig.connection.post_locks == []
        assert _phase_counts(run.collector)[_UNCONFIRMED] == [1]

    def test_capture_that_does_not_fit_the_hold_budget_fails_before_anything_is_sent(self, tmp_path) -> None:
        """Nothing launched, so nothing is processed or collected: the cores are released and the pre-launch failure
        is raised."""
        budget = HoldBudget(effective_seconds=9, source=HoldBudgetSource.TEST, requested_seconds=9)
        run = self._run(tmp_path, hold_budget=budget)

        assert run.error is not None
        assert run.error.outcome.phase is ExecutionPhase.PRE_LAUNCH
        assert run.rig.connection.commands == []
        assert run.rig.transfer.requests == []
        assert run.rig.core_locks() == {}


class TestLocalHostExecuteInference:
    """LocalHost runs the same phases for real: its local core locks are freed before post-lock processing runs, and
    the artifacts are moved into the local artifact directory even when that processing fails."""

    def _run(self, tmp_path, post_lock_command: str) -> tuple[str | None, ExecutionFailed | None, Path]:
        working_dir = tmp_path / "work"
        working_dir.mkdir()
        local = LocalHost("/opt/aws/neuron/bin", "localhost", str(tmp_path / "core_locks"))
        reports = _REPORTED_OUTPUTS.replace("\r", "").splitlines()
        explorer = _stand_in_explorer(tmp_path, _CAPTURE_ARTIFACTS.required, 0, reports=reports)
        request = _capture_request(working_dir, post_lock_command=post_lock_command, files_to_copy=_select_files)
        artifact_dir: str | None = None
        error: ExecutionFailed | None = None
        with (
            patch.object(host_management, "REMOTE_LOCKS_JSON", str(tmp_path / "absent_remote_locks.json")),
            patch.object(local, "get_neuron_device_info", return_value=[_make_mock_device([0, 1, 2, 3])]),
            patch.object(local, "get_total_physical_cores", return_value=8),
            patch.object(host_management.subprocess, "Popen", _LocalCaptureRunner()),
        ):
            try:
                artifact_dir = local.execute_inference(
                    request, _RenderedCaptures(explorer=explorer), _RecordingCollector()
                )
            except ExecutionFailed as e:
                error = e
        return artifact_dir, error, working_dir

    def test_cores_are_freed_before_post_lock_processing_and_the_artifacts_are_moved(self, tmp_path) -> None:
        core_locks = tmp_path / "core_locks" / "local_core_locks.json"
        snapshot_locks = f"cp {core_locks} post_lock_core_locks.json"
        post_lock = (
            f"( : {_POST_LOCK_MARKER}; {snapshot_locks}; printf x > show_session_0.json ) 2>&1 | tee -a log-infer.txt"
        )
        artifact_dir, error, working_dir = self._run(tmp_path, post_lock)

        assert error is None
        assert artifact_dir == str(working_dir / INF_ARTIFACT_DIR_NAME)
        assert json.loads((working_dir / "post_lock_core_locks.json").read_text())["in_use"] == []
        assert _files_under(working_dir / INF_ARTIFACT_DIR_NAME) == _COLLECTED

    def test_post_lock_failure_is_raised_after_the_artifacts_are_moved(self, tmp_path) -> None:
        artifact_dir, error, working_dir = self._run(tmp_path, _FAILING_POST_LOCK_COMMAND)

        assert artifact_dir is None
        assert error is not None
        assert (error.outcome.phase, error.outcome.basis) == (
            ExecutionPhase.POST_LOCK,
            CompletionBasis.REPORTED_SUCCESS,
        )
        assert isinstance(error.__cause__, LocalExecutionException)
        assert _files_under(working_dir / INF_ARTIFACT_DIR_NAME) == _CAPTURE_WRITES


class TestHostManagerRetryOverExecuteInference:
    """The retry loop around execute_inference on two real SshHosts. A failure an attempt reports once its capture may
    have run ends the request, whatever its underlying error type, so the capture runs once and no host is marked
    unavailable. An attempt in which no capture ran is tried again: a connection failure before anything was launched,
    the capture's own sending included, rotates to the next host, and a capture that refused to start is retried as
    for a busy host."""

    _ALIASES = ("host1", "host2")
    _read_events = TestSshHostPollLoopIntegration._read_events

    @staticmethod
    def _manager(tmp_path, rigs: dict[str, _InferenceRig]) -> HostManager:
        """A HostManager over ``rigs``' hosts, which claims the first one first: it has the most cores to spare."""
        state_dir = tmp_path / "state"
        state_dir.mkdir()
        targets = [TargetHost(ssh_host=alias, host_type=Platforms.TRN2) for alias in rigs]
        cores = {alias: 128 // (position + 1) for position, alias in enumerate(rigs)}
        manager = HostManager(
            state_store=_initialized_store(str(state_dir), targets, cores),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )
        manager.target_hosts = {alias: rig.host for alias, rig in rigs.items()}
        return manager

    @staticmethod
    def _serve(
        tmp_path,
        manager: HostManager,
        rigs: dict[str, _InferenceRig],
        *,
        collector: _RecordingCollector | None = None,
        deadline_seconds: float = 9000,
        clock: _FakeClock | None = None,
        **request_options,
    ) -> str:
        """Run one request through the retry loop as a test run does, for up to ``deadline_seconds`` on ``clock``, by
        default a fake clock starting at ``_REALISTIC_EPOCH``, and return its artifact directory."""
        target_directory = tmp_path / "local"
        target_directory.mkdir()
        request = _capture_request(target_directory, files_to_copy=_select_files, **request_options)
        collector = collector if collector is not None else _RecordingCollector()
        with contextlib.ExitStack() as stack:
            stack.enter_context(_on_fake_time(clock if clock is not None else _FakeClock(start=_REALISTIC_EPOCH)))
            for rig in rigs.values():
                stack.enter_context(rig.wired())
            attempts = manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=collector,
                collective_ranks=_CAPTURE_RANKS,
                lnc_config=2,
                deadline_seconds=deadline_seconds,
                backoff_seconds=0,
            )
            with closing(attempts):
                for attempt in attempts:
                    with attempt as host:
                        return host.execute_inference(request, _RenderedCaptures(), collector)
        raise AssertionError("the retry loop ended without an attempt that served the request")

    def _commits_and_releases(self, rig: _InferenceRig) -> tuple[int, int]:
        """How many allocations the host's lock helper committed, and how many it released."""
        events = [event["event"] for event in self._read_events(rig.locks_json)]
        return events.count("COMMIT"), events.count("RELEASE")

    @staticmethod
    def _availability(manager: HostManager) -> dict[str, bool]:
        """Whether each host is available, as the host-state store records it."""
        state = manager.state_store.read()
        assert state is not None
        return {row.resolved.ssh_host: row.available for row in state.hosts}

    @pytest.mark.parametrize(
        ("failure", "request_options", "phase"),
        [
            (
                {"transfer_failures": [OSError("Connection reset by peer")] * COLLECTION_ATTEMPTS},
                {},
                ExecutionPhase.ARTIFACT_COLLECTION,
            ),
            (
                {"post_lock_lost_by": CommandTimedOut(MagicMock(), timeout=900)},
                {"post_lock_command": _POST_LOCK_COMMAND},
                ExecutionPhase.POST_LOCK,
            ),
            (
                {"ends": SSHException("Socket is closed"), "unreachable_after": True},
                {},
                ExecutionPhase.RECOVERY,
            ),
        ],
        ids=["artifact_download_keeps_failing", "post_lock_processing_times_out", "lost_result_cannot_be_resolved"],
    )
    def test_failure_after_the_capture_may_have_run_ends_the_request(
        self, tmp_path, failure, request_options, phase
    ) -> None:
        """Contract: each failure here surfaces from an error type the loop treats as a connection failure when it
        escapes an attempt (an OSError, a timeout, a lost connection). Reported as the attempt's failure in its phase,
        it is final: whichever host is claimed fails the same way, yet the capture is submitted once, and no host is
        marked unavailable."""
        rigs = {alias: _inference_rig(tmp_path / alias, _Timeline(), alias=alias, **failure) for alias in self._ALIASES}
        manager = self._manager(tmp_path, rigs)

        with pytest.raises(ExecutionFailed) as raised:
            self._serve(tmp_path, manager, rigs, **request_options)

        assert raised.value.outcome.phase is phase
        assert sum(len(rig.connection.captures) for rig in rigs.values()) == 1
        assert manager.get_failed_host_count() == 0
        assert self._availability(manager) == {"host1": True, "host2": True}

    @pytest.mark.parametrize(
        "interrupt",
        [KeyboardInterrupt(), OSError("No space left on device")],
        ids=["ctrl_c", "error_the_loop_takes_for_a_failed_host"],
    )
    def test_an_interrupt_once_the_capture_was_sent_ends_the_request_without_sending_it_again(
        self, tmp_path, interrupt: BaseException
    ) -> None:
        """Host 1 loses the capture's result while the capture runs on until its remote deadline, and Ctrl-C, or an
        error the loop otherwise takes for a failure of the host, reaches the controller while it waits for that
        deadline. The error is raised unchanged out of the retry loop, which sends the capture nowhere again and marks
        no host unavailable; host 1's cores stay locked until their lease expires."""
        interrupted_at = _REALISTIC_EPOCH + 20
        lost: dict[str, Any] = {"ends": SSHException("Socket is closed"), "outlives_its_result": True}
        rigs = {
            alias: _inference_rig(tmp_path / alias, _Timeline(), alias=alias, **(lost if alias == "host1" else {}))
            for alias in self._ALIASES
        }
        manager = self._manager(tmp_path, rigs)
        clock = _InterruptedClock(_REALISTIC_EPOCH, at=interrupted_at, interrupt=interrupt)

        with pytest.raises(type(interrupt)) as raised:
            self._serve(tmp_path, manager, rigs, clock=clock)

        assert [len(rig.connection.captures) for rig in rigs.values()] == [1, 0]
        (capture,) = rigs["host1"].connection.captures
        # Interrupted once the result was lost, and before the capture can have stopped: the controller's wait for its
        # result lasts until then.
        assert capture.sent_at + 5 < interrupted_at < capture.sent_at + capture.timeout
        assert raised.value is interrupt
        assert manager.get_failed_host_count() == 0
        assert self._availability(manager) == {"host1": True, "host2": True}
        assert [self._commits_and_releases(rig) for rig in rigs.values()] == [(1, 0), (0, 0)]
        assert rigs["host1"].core_locks() != {}

    def test_lock_failure_before_launch_still_marks_the_host_unavailable_and_rotates(self, tmp_path) -> None:
        """Unchanged: a host whose lock helper cannot be reached fails its allocation with an OSError before anything
        is launched, so it is marked unavailable and the next host serves the request with the only capture sent."""
        rigs = {
            alias: _inference_rig(tmp_path / alias, _Timeline(), alias=alias, unreachable_helper=alias == "host1")
            for alias in self._ALIASES
        }
        manager = self._manager(tmp_path, rigs)

        artifact_dir = self._serve(tmp_path, manager, rigs)

        assert _files_under(Path(artifact_dir)) == _CAPTURE_WRITES
        assert [len(rig.connection.captures) for rig in rigs.values()] == [0, 1]
        assert self._availability(manager) == {"host1": False, "host2": True}

    @pytest.mark.parametrize(
        ("script", "disconnected"),
        [
            ({"open_errors": [NoValidConnectionsError({("10.0.0.1", 22): ConnectionRefusedError("refused")})]}, True),
            ({"refuses_sessions": [ChannelException(1, "Administratively prohibited")]}, False),
        ],
        ids=["connection_refused", "session_refused"],
    )
    def test_capture_that_could_not_be_sent_marks_its_host_unavailable_and_runs_on_the_next(
        self, tmp_path, script, disconnected: bool
    ) -> None:
        """Host 1's capture never reached it: its connection could not be opened, or the connection was open but the
        session the capture was to run in could not be, once; either would succeed if tried again. Its cores are released
        at once, with no wait for a deadline and no presence check, it is marked unavailable as a host whose connection
        fails before a capture always was, which counts as one of the request's connection failures, and host 2 runs the
        only capture sent."""
        rigs = {
            alias: _inference_rig(tmp_path / alias, _Timeline(), alias=alias, **(script if alias == "host1" else {}))
            for alias in self._ALIASES
        }
        rigs["host1"].connection.is_connected = not disconnected
        manager = self._manager(tmp_path, rigs)
        collector = _RecordingCollector()

        artifact_dir = self._serve(tmp_path, manager, rigs, collector=collector)

        assert _files_under(Path(artifact_dir)) == _CAPTURE_WRITES
        assert rigs["host1"].connection.commands == []
        assert [len(rig.connection.captures) for rig in rigs.values()] == [0, 1]
        assert self._availability(manager) == {"host1": False, "host2": True}
        assert manager.get_failed_host_count() == 1
        assert [value for name, value, _unit in collector.metrics if name == MetricName.FAILED_HOSTS_COUNT] == [1.0]
        assert [self._commits_and_releases(rig) for rig in rigs.values()] == [(1, 1), (1, 1)]
        assert [rig.core_locks() for rig in rigs.values()] == [{}, {}]

    def test_capture_that_refused_to_start_is_tried_again_without_marking_a_host_unavailable(self, tmp_path) -> None:
        """Host 1's capture refused to start, so nothing ran there: its cores are released at once and the request is
        tried again, as when a host is busy, with every host left available. Host 2 then serves it."""
        rigs = {
            alias: _inference_rig(
                tmp_path / alias,
                _Timeline(),
                alias=alias,
                **({"ends": CAPTURE_START_REFUSED_EXIT_CODE} if alias == "host1" else {}),
            )
            for alias in self._ALIASES
        }
        manager = self._manager(tmp_path, rigs)
        collector = _RecordingCollector()

        artifact_dir = self._serve(tmp_path, manager, rigs, collector=collector)

        assert _files_under(Path(artifact_dir)) == _CAPTURE_WRITES
        assert [len(rig.connection.captures) for rig in rigs.values()] == [1, 1]
        assert self._availability(manager) == {"host1": True, "host2": True}
        assert [self._commits_and_releases(rig) for rig in rigs.values()] == [(1, 1), (1, 1)]
        rotations = [
            value for name, value, _unit in collector.metrics if name == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        assert rotations == [1.0]

    def test_captures_that_keep_refusing_to_start_are_tried_again_only_until_the_deadline(
        self, tmp_path, caplog
    ) -> None:
        """Every capture on every host refuses to start. The retry is bounded as for busy hosts: attempts stop at the
        acquisition deadline, each one having released its cores, and no host is ever marked unavailable. Unlike a busy
        queue, each such attempt is warned about and counted on a metric of its own, and the error that ends the
        request names the last refusal."""
        rigs = {
            alias: _inference_rig(tmp_path / alias, _Timeline(), alias=alias, ends=CAPTURE_START_REFUSED_EXIT_CODE)
            for alias in self._ALIASES
        }
        manager = self._manager(tmp_path, rigs)
        collector = _RecordingCollector()

        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(InferenceException, match=r"Core allocation deadline \(30s\) exceeded") as raised,
        ):
            self._serve(tmp_path, manager, rigs, collector=collector, deadline_seconds=30)

        # Each attempt's capture takes 5 s on the fake clock, so the 30 s deadline leaves room for 6 at most.
        captures = [len(rig.connection.captures) for rig in rigs.values()]
        assert min(captures) >= 1
        assert sum(captures) <= 30 // 5
        rotations = [
            value for name, value, _unit in collector.metrics if name == MetricName.CORE_LOCK_HOST_ROTATION_COUNT
        ]
        assert rotations == [1.0] * sum(captures)
        refusals = [
            value for name, value, _unit in collector.metrics if name == MetricName.CAPTURE_START_REFUSED_ROTATION_COUNT
        ]
        assert refusals == [1.0] * sum(captures)
        warned = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.WARNING and "launched no capture (capture start refused" in record.getMessage()
        ]
        assert len(warned) == sum(captures)
        assert all("refused to start" in message for message in warned)
        assert "capture start refused" in str(raised.value) and "refused to start" in str(raised.value)
        assert [self._commits_and_releases(rig) for rig in rigs.values()] == [(n, n) for n in captures]
        assert manager.get_failed_host_count() == 0
        assert self._availability(manager) == {"host1": True, "host2": True}


class TestHostManagerRetryOverLocalHost:
    """The retry loop around execute_inference on the local host, the only host of a local run: an attempt the
    controller itself could not launch ends the request without taking the local host out of the pool."""

    def test_a_shell_that_cannot_be_started_ends_the_request_and_leaves_the_local_host_available(
        self, tmp_path
    ) -> None:
        """Starting the capture's shell failed on the controller, which no host caused and no other attempt would
        avoid: the request fails in phase PRE_LAUNCH after its one attempt, its cores freed, and the local host stays
        available to every later request instead of being marked unavailable for the rest of the session."""
        state_dir = tmp_path / "state"
        state_dir.mkdir()
        working_dir = tmp_path / "work"
        working_dir.mkdir()
        manager = HostManager(
            state_store=_initialized_store(
                str(state_dir), [TargetHost(ssh_host="localhost", host_type=Platforms.TRN2)], {"localhost": 8}
            ),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )
        local = LocalHost("/opt/aws/neuron/bin", "localhost", str(tmp_path / "core_locks"))
        manager.target_hosts = {"localhost": local}
        runner = _LocalCaptureRunner(start_error=BlockingIOError(11, "Resource temporarily unavailable"))
        attempted: list[str] = []

        with (
            patch.object(host_management, "REMOTE_LOCKS_JSON", str(tmp_path / "absent_remote_locks.json")),
            patch.object(local, "get_neuron_device_info", return_value=[_make_mock_device([0, 1, 2, 3])]),
            patch.object(local, "get_total_physical_cores", return_value=8),
            patch.object(host_management.subprocess, "Popen", runner),
            pytest.raises(ExecutionFailed) as raised,
        ):
            attempts = manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=_RecordingCollector(),
                collective_ranks=_CAPTURE_RANKS,
                lnc_config=2,
                backoff_seconds=0,
            )
            with closing(attempts):
                for attempt in attempts:
                    with attempt as host:
                        attempted.append(host.get_host_id())
                        host.execute_inference(
                            _capture_request(working_dir), _RenderedCaptures(), _RecordingCollector()
                        )

        assert raised.value.outcome.phase is ExecutionPhase.PRE_LAUNCH
        assert attempted == ["localhost"]
        assert manager.get_failed_host_count() == 0
        assert TestHostManagerRetryOverExecuteInference._availability(manager) == {"localhost": True}
        assert local._read_core_state(8)["in_use"] == []


# =============================================================================
# SshHostGroup: a Host over a multi-node deployment's SshHost members
# =============================================================================

import threading  # noqa: E402


def _fake_member(alias: str, events: list, cores: int = 64, devices: list | None = None) -> MagicMock:
    """Autospec SshHost member that records the group-facing calls in the shared ``events`` list."""
    member = create_autospec(SshHost, instance=True)
    member.get_host_id.return_value = alias
    member.get_total_physical_cores.return_value = cores
    member.get_neuron_device_info.return_value = list(devices) if devices is not None else [f"{alias}-dev"]
    member._check_patience.side_effect = lambda *a, **k: events.append(("check", alias, a, k))
    member._join_queue.side_effect = lambda *a, **k: events.append(("join", alias, a, k))
    member._lock_signal_counts.return_value = (0, 0)
    member._soft_join_held_seconds.return_value = None
    member.patience_seconds = DEFAULT_PATIENCE_SECONDS
    return member


def _recording_prepare(alias: str, events: list, barrier: threading.Barrier | None = None, error=None):
    """Return a ``prepare_host`` side effect whose context manager records enter/exit and can fail on enter."""

    @contextlib.contextmanager
    def _prepare(*args, **kwargs):  # noqa: ARG001
        if barrier is not None:
            barrier.wait()
        if error is not None:
            events.append(("enter-failed", alias))
            raise error
        events.append(("enter", alias))
        try:
            yield f"/remote/{alias}"
        except BaseException as e:
            events.append(("exit-error", alias, e))
            raise
        finally:
            events.append(("exit", alias))

    return _prepare


def _prepare_at_the_upload_barrier(member: MagicMock, events: list, error: BaseException | None = None):
    """Return a ``prepare_host`` side effect for ``member`` that, as a member with a soft-joined slot does once its
    upload has ended, arrives at the group's upload barrier and waits for its release before it enters; with ``error``
    it fails before its upload starts, without arriving. Records its arrival, then whether the barrier was released
    within 10 seconds and whether it was aborted, its entry and its exit."""
    alias = member.get_host_id()

    @contextlib.contextmanager
    def _prepare(*args, keep_slot_until, **kwargs):  # noqa: ARG001
        if error is not None:
            events.append(("enter-failed", alias))
            raise error
        keep_slot_until.arrive(member)
        events.append(("arrived", alias))
        released = keep_slot_until.released.wait(timeout=10)
        events.append(("released", alias, released, keep_slot_until.aborted))
        events.append(("enter", alias))
        try:
            yield f"/remote/{alias}"
        finally:
            events.append(("exit", alias))

    return _prepare


def _prepare_noting_the_barrier_cap(caps: list) -> Callable[..., contextlib.AbstractContextManager[str]]:
    """Return a ``prepare_host`` side effect that notes the hold cap of the upload barrier it is given in ``caps``."""

    @contextlib.contextmanager
    def _prepare(*args, keep_slot_until, **kwargs):  # noqa: ARG001
        caps.append(keep_slot_until.hold_cap_seconds)
        yield "/remote"

    return _prepare


def _prepare_uploading_for(member: MagicMock, seconds: float) -> Callable[..., contextlib.AbstractContextManager[str]]:
    """Return a ``prepare_host`` side effect for ``member`` whose upload takes ``seconds`` on the patched clock, after
    which it arrives at the group's upload barrier and waits for its release before it enters."""

    @contextlib.contextmanager
    def _prepare(*args, keep_slot_until, **kwargs):  # noqa: ARG001
        host_management.time.sleep(seconds)
        keep_slot_until.arrive(member)
        assert keep_slot_until.released.wait(timeout=10)
        yield f"/remote/{member.get_host_id()}"

    return _prepare


class TestSshHostGroup:
    """SshHostGroup identity, two-phase soft-join, and concurrent prepare."""

    @staticmethod
    def _group(*members):
        return host_management.SshHostGroup(tuple(members))

    def test_rejects_empty_members(self) -> None:
        with pytest.raises(ValueError):
            self._group()

    def test_rejects_duplicate_members(self) -> None:
        events: list = []
        with pytest.raises(ValueError):
            self._group(_fake_member("a", events), _fake_member("a", events))

    def test_identity_cores_and_devices(self) -> None:
        events: list = []
        a = _fake_member("a", events, cores=64, devices=["a0", "a1"])
        b = _fake_member("b", events, cores=32, devices=["b0"])
        group = self._group(a, b)
        assert group.hosts == (a, b)
        assert group.get_host_id() == "a"
        assert group.get_total_physical_cores() == 96
        assert group.get_neuron_device_info() == ["a0", "a1", "b0"]

    def test_base_host_spans_itself(self) -> None:
        local = LocalHost.__new__(LocalHost)
        assert local.hosts == (local,)

    def test_soft_join_passes_ranks_per_member_and_hold_budget_without_a_hold(self) -> None:
        events: list = []
        collector = _cm_collector()
        group = self._group(_fake_member("a", events), _fake_member("b", events))
        group.soft_join_queue(collector, collective_ranks=8, lnc_config=1, hold_budget_seconds=120)
        checks = [e for e in events if e[0] == "check"]
        joins = [e for e in events if e[0] == "join"]
        assert all(args[1:] == (4, 1) and kwargs == {"hold_budget_seconds": 120} for _, _, args, kwargs in checks)
        # Every member joins as a single host does, with no hold or hold cap, so nothing is set aside for it yet.
        assert [(alias, args[1:], kwargs) for _, alias, args, kwargs in joins] == [
            ("a", (4, 1), {"hold_budget_seconds": 120}),
            ("b", (4, 1), {"hold_budget_seconds": 120}),
        ]

    def test_soft_join_without_patience_rotation_joins_every_member_unprobed(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        a._check_patience.side_effect = QueuePatienceRotation("over patience")
        group = host_management.SshHostGroup((a, b), rotate_on_patience=False)
        group.soft_join_queue(_cm_collector(), collective_ranks=8, lnc_config=1)
        a._check_patience.assert_not_called()
        b._check_patience.assert_not_called()
        joins = [e for e in events if e[0] == "join"]
        assert [alias for _, alias, _, _ in joins] == ["a", "b"]
        assert all(args[1:] == (4, 1) for _, _, args, _ in joins)

    def test_soft_join_patience_error_is_logged_and_that_member_is_not_joined(self, caplog) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        a._check_patience.side_effect = OSError("probe down")
        with caplog.at_level("WARNING"):
            self._group(a, b).soft_join_queue(_cm_collector(), collective_ranks=2, lnc_config=2)
        assert "[a] Best-effort patience check failed: probe down" in caplog.text
        assert [alias for kind, alias, *_ in events if kind == "join"] == ["b"]
        a._join_queue.assert_not_called()

    def test_soft_join_member_join_error_is_logged_and_others_join(self, caplog) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        a._join_queue.side_effect = OSError("ssh down")
        with caplog.at_level("WARNING"):
            self._group(a, b).soft_join_queue(_cm_collector(), collective_ranks=2, lnc_config=2)
        assert "[a] Best-effort soft-join failed: ssh down" in caplog.text
        assert [alias for kind, alias, *_ in events if kind == "join"] == ["b"]
        a._join_queue.assert_called_once()

    def test_prepare_host_yields_paths_in_rank_order_and_exits_every_member(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        a.prepare_host.side_effect = _recording_prepare("a", events)
        b.prepare_host.side_effect = _recording_prepare("b", events)
        with self._group(a, b).prepare_host("/local/dir", _cm_collector()) as paths:
            assert paths == ("/remote/a", "/remote/b")
            assert {e for e in events if e[0] == "exit"} == set()
        assert sorted(e for e in events if e[0] == "exit") == [("exit", "a"), ("exit", "b")]

    def test_prepare_host_enters_members_concurrently(self) -> None:
        events: list = []
        barrier = threading.Barrier(3, timeout=5)
        members = [_fake_member(alias, events) for alias in ("a", "b", "c")]
        for member in members:
            member.prepare_host.side_effect = _recording_prepare(member.get_host_id(), events, barrier=barrier)
        # Sequential entry would block on the barrier and time out with BrokenBarrierError.
        with self._group(*members).prepare_host("/local/dir", _cm_collector()) as paths:
            assert paths == ("/remote/a", "/remote/b", "/remote/c")

    def test_prepare_host_body_error_reaches_every_member_exit_and_propagates(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        a.prepare_host.side_effect = _recording_prepare("a", events)
        b.prepare_host.side_effect = _recording_prepare("b", events)
        error = RuntimeError("body failed")
        with pytest.raises(RuntimeError) as excinfo:
            with self._group(a, b).prepare_host("/local/dir", _cm_collector()):
                raise error
        assert excinfo.value is error
        # An error that only passes through the members' exits is not attributed to any of them.
        assert getattr(error, "failed_host_id", None) is None
        assert sorted((e[1], e[2]) for e in events if e[0] == "exit-error") == [("a", error), ("b", error)]
        assert sorted(e for e in events if e[0] == "exit") == [("exit", "a"), ("exit", "b")]

    def test_prepare_host_forwards_arguments(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        a.prepare_host.side_effect = _recording_prepare("a", events)
        collector = _cm_collector()
        with self._group(a).prepare_host("/local/dir", collector, skip_remote_cleanup=True, force_local_cleanup=False):
            pass
        a.prepare_host.assert_called_once_with(
            "/local/dir",
            collector,
            True,
            False,
            upload_selection=None,
            keep_slot_until=ANY,
            cleanup_failure_collector=collector,
        )

    def test_prepare_host_partial_failure_exits_entered_and_reraises_original(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        error = OSError("upload failed")
        a.prepare_host.side_effect = _recording_prepare("a", events)
        b.prepare_host.side_effect = _recording_prepare("b", events, error=error)
        with pytest.raises(OSError) as excinfo:
            with self._group(a, b).prepare_host("/local/dir", _cm_collector()):
                raise pytest.fail.Exception("body must not run when a member fails to prepare")
        assert excinfo.value is error
        assert excinfo.value.failed_host_id == "b"
        assert ("exit", "a") in events

    def test_prepare_host_reraises_first_failure_in_rank_order(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        first, second = OSError("a failed"), OSError("b failed")
        b_failed = threading.Event()

        @contextlib.contextmanager
        def a_fails_after_b(*args, **kwargs):  # noqa: ARG001
            # Completion order (b, then a) differs from rank order (a, then b).
            assert b_failed.wait(timeout=5)
            events.append(("enter-failed", "a"))
            raise first
            yield  # pragma: no cover

        @contextlib.contextmanager
        def b_fails(*args, **kwargs):  # noqa: ARG001
            events.append(("enter-failed", "b"))
            try:
                raise second
            finally:
                b_failed.set()
            yield  # pragma: no cover

        a.prepare_host.side_effect = a_fails_after_b
        b.prepare_host.side_effect = b_fails
        with pytest.raises(OSError) as excinfo:
            with self._group(a, b).prepare_host("/local/dir", _cm_collector()):
                pass
        assert [e[1] for e in events if e[0] == "enter-failed"] == ["b", "a"]
        assert excinfo.value is first
        assert excinfo.value.failed_host_id == "a"  # ty: ignore[unresolved-attribute]

    def test_prepare_host_logs_every_member_error_and_notes_secondary_ones(self, caplog) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        c = _fake_member("c", events)
        first, second = OSError("a failed"), OSError("c failed")
        a.prepare_host.side_effect = _recording_prepare("a", events, error=first)
        b.prepare_host.side_effect = _recording_prepare("b", events)
        c.prepare_host.side_effect = _recording_prepare("c", events, error=second)
        with caplog.at_level("WARNING"):
            with pytest.raises(OSError) as excinfo:
                with self._group(a, b, c).prepare_host("/local/dir", _cm_collector()):
                    pass
        assert excinfo.value is first
        assert any("[c]" in note and "c failed" in note for note in excinfo.value.__notes__)
        assert "[a]" in caplog.text and "a failed" in caplog.text
        assert "[c]" in caplog.text and "c failed" in caplog.text
        assert ("exit", "b") in events

    def test_an_interrupted_group_preparation_aborts_the_barrier_so_waiting_members_go_on(self) -> None:
        """The group's wait for its members is interrupted while members a and b wait at the upload barrier for member
        c, whose preparation has not ended. The interrupt aborts the barrier, so a and b go on at once, and every member
        that entered is exited before the interrupt propagates."""
        events: list = []
        a, b, c = (_fake_member(alias, events) for alias in ("a", "b", "c"))
        a.prepare_host.side_effect = _prepare_at_the_upload_barrier(a, events)
        b.prepare_host.side_effect = _prepare_at_the_upload_barrier(b, events)

        def gone_on(alias: str) -> bool:
            return any(e[:2] == ("released", alias) for e in events)

        @contextlib.contextmanager
        def c_prepares_until_a_and_b_have_gone_on(*args, **kwargs):  # noqa: ARG001
            events.append(("started", "c"))
            _wait_until(lambda: gone_on("a") and gone_on("b"), "a and b to go on")
            events.append(("enter", "c"))
            try:
                yield "/remote/c"
            finally:
                events.append(("exit", "c"))

        c.prepare_host.side_effect = c_prepares_until_a_and_b_have_gone_on

        def interrupted_once_every_member_started(*args, **kwargs):  # noqa: ARG001
            started = {("arrived", "a"), ("arrived", "b"), ("started", "c")}
            _wait_until(lambda: started <= {e[:2] for e in events}, "every member to start")
            raise KeyboardInterrupt

        with patch.object(host_management, "wait", side_effect=interrupted_once_every_member_started):
            with pytest.raises(KeyboardInterrupt):
                with self._group(a, b, c).prepare_host("/local/dir", _cm_collector()):
                    raise pytest.fail.Exception("body must not run after an interrupt")

        assert ("released", "a", True, True) in events and ("released", "b", True, True) in events
        entered = sorted(e for e in events if e[0] == "enter")
        assert entered == [("enter", "a"), ("enter", "b"), ("enter", "c")]
        assert sorted(e for e in events if e[0] == "exit") == [("exit", "a"), ("exit", "b"), ("exit", "c")]

    def test_prepare_host_a_member_that_fails_before_its_upload_aborts_the_barrier(self) -> None:
        """A member whose preparation fails before its upload starts never reaches the group's upload barrier; its
        failure aborts the barrier, so a member waiting there goes on at once, and the failure is the one raised."""
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        error = ValueError("S3-based artifact transfer requires a bucket in the S3 configuration")
        a.prepare_host.side_effect = _prepare_at_the_upload_barrier(a, events)
        b.prepare_host.side_effect = _prepare_at_the_upload_barrier(b, events, error=error)

        with pytest.raises(ValueError) as excinfo:
            with self._group(a, b).prepare_host("/local/dir", _cm_collector()):
                raise pytest.fail.Exception("body must not run when a member fails to prepare")

        assert excinfo.value is error
        assert ("released", "a", True, True) in events and ("enter", "a") in events and ("exit", "a") in events

    def test_upload_barrier_counts_a_member_once_however_often_it_arrives(self) -> None:
        """A member arrives when its upload ends and again when its preparation ends; only every member arriving
        releases the barrier."""
        a, b = object(), object()
        barrier = host_management._UploadBarrier(2, hold_cap_seconds=180)

        barrier.arrive(a)
        barrier.arrive(a)
        released_before_b = barrier.released.is_set()
        barrier.arrive(b)

        assert (released_before_b, barrier.released.is_set(), barrier.aborted) == (False, True, False)

    def test_a_single_command_is_not_run_across_members(self) -> None:
        """A group runs a capture only as an inference request, which plans and launches each member's own command, so a
        single command is refused."""
        events: list = []
        group = self._group(_fake_member("a", events), _fake_member("b", events))

        with pytest.raises(NotImplementedError, match="execute_inference"):
            group.execute_command("cmd", "/local/dir", _cm_collector(), collective_ranks=2, lnc_config=2)

    def test_tag_failed_host_keeps_existing_attribution(self) -> None:
        error = OSError("boom")
        host_management.tag_failed_host(error, "inner")
        host_management.tag_failed_host(error, "outer")
        assert error.failed_host_id == "inner"  # ty: ignore[unresolved-attribute]

    def test_attempt_manager_rebuilds_when_cached_manager_has_another_collector(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        stale, fresh = MagicMock(), MagicMock()
        stale.collector = _cm_collector()
        host._core_lock_manager = stale
        collector = _cm_collector()
        with patch.object(host, "_ensure_core_lock_manager", return_value=fresh) as ensure:
            assert host._attempt_manager(collector) is fresh
        ensure.assert_called_once_with(collector)

    def test_attempt_manager_reuses_cached_manager_for_same_collector(self, tmp_path) -> None:
        host = _make_ssh_host(tmp_path)
        collector = _cm_collector()
        cached = MagicMock()
        cached.collector = collector
        host._core_lock_manager = cached
        with patch.object(host, "_ensure_core_lock_manager") as ensure:
            assert host._attempt_manager(collector) is cached
        ensure.assert_not_called()


# =============================================================================
# SshHostGroup coordinated core allocation
# =============================================================================

from types import SimpleNamespace  # noqa: E402

from test.utils.core_lock.client import COMMIT_WINDOW  # noqa: E402
from test.utils.core_lock.manager import GroupCoreAllocation, LockProtocolError  # noqa: E402
from test.utils.host_management import MAX_RETRYABLE_LOCK_ERRORS  # noqa: E402


def _queued(eta: int, position: int | None = 0) -> AllocationOutcome:
    return AllocationOutcome(status=AllocationStatus.QUEUED, position=position, worst_case_eta=eta)


# Queued with a region set aside and none of its cores locked: ready to commit.
_ASSEMBLED = AllocationOutcome(status=AllocationStatus.QUEUED, position=0, worst_case_eta=0, assembled=True)
_DRAINING = AllocationOutcome(status=AllocationStatus.DRAINING, position=0, worst_case_eta=0)


def _allocated(physical: list[int], should_reset: bool | None = False) -> AllocationOutcome:
    return AllocationOutcome(
        status=AllocationStatus.ALLOCATED,
        logical_cores=[core // 2 for core in physical[::2]],
        physical_cores=physical,
        should_reset_cores=should_reset,
    )


def _next_step(script: list):
    """Consume the next scripted step; the last step repeats forever. Callables are evaluated per poll."""
    step = script.pop(0) if len(script) > 1 else script[0]
    if callable(step):
        step = step()
    if isinstance(step, BaseException):
        raise step
    return step


def _alloc_member(alias: str, events: list, wait: list, commit: list) -> MagicMock:
    """Member whose ``ready=False``/``ready=True`` polls follow the ``wait``/``commit`` scripts."""
    member = _fake_member(alias, events)
    member.get_instance_type.return_value = "trn2.48xlarge"

    def _poll(collector, ranks, lnc_config, *, ready, hold=False, hold_cap_seconds=None, hold_budget_seconds=None):  # noqa: ARG001
        events.append(("poll", alias, ranks, lnc_config, ready, hold))
        return _next_step(commit if ready else wait)

    member._poll_queue.side_effect = _poll
    member._release_cores.side_effect = lambda collector, cores, **kwargs: events.append(("release", alias, cores))
    # A rollback's release, which keeps the member's manager.
    member._release.side_effect = lambda cores, **kwargs: events.append(("release", alias, cores))
    member._abandon_queue.side_effect = lambda: events.append(("abandon", alias))
    member._record_contention_metrics.side_effect = lambda: events.append(("contention", alias))
    return member


class _SleepAdvancedClock:
    """Deterministic clock whose ``sleep`` advances ``time`` and records the sleep in ``events``; threads may sleep on
    it at once, as the members of a group's preparation do."""

    def __init__(self, events: list):
        self.now = 1_000.0
        self._events = events
        self._lock = threading.Lock()

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._events.append(("sleep", seconds))
            self.now += seconds


@pytest.fixture
def group_timed_clock():
    """Patch the clock and jitter used by host_management; yields the shared event list and the clock."""
    events: list = []
    clock = _SleepAdvancedClock(events)
    with (
        patch.object(host_management, "time", SimpleNamespace(time=clock.time, sleep=clock.sleep)),
        patch.object(host_management, "random", SimpleNamespace(uniform=lambda low, high: 0.0)),  # noqa: ARG005
    ):
        yield events, clock


@pytest.fixture
def group_clock(group_timed_clock):
    """``group_timed_clock`` without the clock: yields the shared event list."""
    return group_timed_clock[0]


def _polls(events: list, *, ready: bool | None = None) -> list[tuple]:
    return [e for e in events if e[0] == "poll" and (ready is None or e[4] is ready)]


def _kinds(events: list, kind: str) -> list[tuple]:
    return [e for e in events if e[0] == kind]


def _non_retryable_lock_error() -> LockAcquisitionError:
    error = LockAcquisitionError("corrupt lock state")
    error.retryable = False
    return error


class TestSshHostGroupCoreAllocation:
    """Coordinated wait/commit core allocation across SshHostGroup members."""

    @staticmethod
    def _group(*members):
        return host_management.SshHostGroup(tuple(members))

    def test_waits_with_hold_and_commits_only_when_all_assembled_in_same_cycle(self, group_clock) -> None:
        events = group_clock
        # a is assembled in cycles 1 and 3, b in cycles 2 and 3: only cycle 3 has both.
        a = _alloc_member("a", events, wait=[_ASSEMBLED, _queued(5), _ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(30), _ASSEMBLED, _ASSEMBLED], commit=[_allocated([4, 5])])
        with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=8, lnc_config=2):
            pass
        waits = _polls(events, ready=False)
        assert all(e[2:] == (4, 2, False, True) for e in waits)
        # Members are polled concurrently, so each cycle's polls are compared as a set.
        assert [sorted(e[1] for e in waits[i : i + 2]) for i in range(0, len(waits), 2)] == [["a", "b"]] * 3
        first_commit = events.index(_polls(events, ready=True)[0])
        assert events.index(waits[-1]) < first_commit
        assert len(_kinds(events[:first_commit], "sleep")) == 2
        assert [(e[1], e[5]) for e in _polls(events, ready=True)] == [("a", True), ("b", True)]

    def test_queued_with_zero_eta_but_not_assembled_is_not_ready(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(0), _queued(0), _ASSEMBLED], commit=[_allocated([2, 3])])
        with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
            pass
        first_commit = events.index(_polls(events, ready=True)[0])
        assert len(_polls(events[:first_commit], ready=False)) == 6

    def test_success_yields_group_allocation_and_releases_each_member_after_body(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1], should_reset=False)])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([6, 7], should_reset=None)])
        collector = _cm_collector()
        with self._group(a, b).get_core_allocation(collector, collective_ranks=2, lnc_config=2) as allocation:
            assert isinstance(allocation, GroupCoreAllocation)
            assert isinstance(allocation, CoreAllocation)
            assert allocation.host_id == "a"
            assert allocation.logical_core_ids == [0]
            assert allocation.lnc_config == 2
            assert allocation.should_reset_cores is True
            assert [m.logical_core_ids for m in allocation.member_allocations] == [[0], [3]]
            assert [m.host_id for m in allocation.member_allocations] == ["a", "b"]
            assert _kinds(events, "release") == []
            assert _kinds(events, "contention") == [("contention", "a"), ("contention", "b")]
        assert _kinds(events, "release") == [("release", "a", [0, 1]), ("release", "b", [6, 7])]
        assert _kinds(events, "abandon") == []
        a._ensure_core_lock_manager.assert_called_once_with(collector)
        b._ensure_core_lock_manager.assert_called_once()
        collector.timer.assert_called_once_with(MetricName.CORE_ALLOCATION_TIME)
        collector.add_dimension.assert_called_once_with({MetricName.INSTANCE_TYPE: "trn2.48xlarge"})

    def test_releases_every_member_when_body_raises(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        with pytest.raises(RuntimeError, match="body failed"):
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise RuntimeError("body failed")
        assert _kinds(events, "release") == [("release", "a", [0, 1]), ("release", "b", [2, 3])]

    def test_draining_member_is_never_ready(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_DRAINING, _DRAINING, _ASSEMBLED], commit=[_allocated([2, 3])])
        with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
            pass
        first_commit = events.index(_polls(events, ready=True)[0])
        assert len(_polls(events[:first_commit], ready=False)) == 6

    def test_missed_commit_releases_committed_and_returns_to_wait(self, group_clock, caplog) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        # b's region is reclaimed between polls: its first commit poll finds it queued again.
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_ASSEMBLED, _allocated([2, 3])])
        with caplog.at_level("WARNING"):
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                releases_before_success = list(_kinds(events, "release"))
        assert releases_before_success == [("release", "a", [0, 1])]
        rollback = events.index(releases_before_success[0])
        first_commit = events.index(_polls(events, ready=True)[0])
        # One commit round with no re-poll window: one poll per member, no sleep.
        assert [e[1] for e in _polls(events[first_commit:rollback], ready=True)] == ["a", "b"]
        assert _kinds(events[first_commit:rollback], "sleep") == []
        after = events[rollback:]
        assert sorted(e[1] for e in _polls(after, ready=False)) == ["a", "b"]
        assert [e[1] for e in _polls(after, ready=True)] == ["a", "b"]
        assert _kinds(after[: after.index(_polls(after, ready=False)[0])], "sleep") != []
        assert _kinds(events, "abandon") == []
        assert "did not commit" in caplog.text

    def test_retryable_error_in_commit_round_releases_committed_then_succeeds(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[LockAcquisitionError("ssh blip"), _allocated([2, 3])])
        with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2) as allocation:
            releases_before_success = list(_kinds(events, "release"))
            assert [m.host_id for m in allocation.member_allocations] == ["a", "b"]
        assert releases_before_success == [("release", "a", [0, 1])]
        assert [e[1] for e in _polls(events, ready=True)] == ["a", "b", "a", "b"]
        assert _kinds(events, "abandon") == []

    def test_retryable_errors_in_commit_rounds_count_as_failed_cycles(self, group_clock) -> None:
        events = group_clock
        error = LockAcquisitionError("ssh blip")
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[error])
        with pytest.raises(OSError) as excinfo:
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        assert excinfo.value.__cause__ is error
        assert excinfo.value.failed_host_id == "b"
        assert _kinds(events, "release") == [("release", "a", [0, 1])] * MAX_RETRYABLE_LOCK_ERRORS
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]

    @pytest.mark.parametrize(
        "make_error",
        [
            pytest.param(_non_retryable_lock_error, id="non_retryable_lock_error"),
            pytest.param(lambda: RuntimeError("unexpected"), id="unexpected_error"),
        ],
    )
    def test_non_retryable_error_releases_committed_abandons_all_and_tags_member(self, group_clock, make_error) -> None:
        events = group_clock
        error = make_error()
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[error])
        with pytest.raises(type(error)) as excinfo:
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        assert excinfo.value is error
        assert excinfo.value.failed_host_id == "b"
        assert _kinds(events, "release") == [("release", "a", [0, 1])]
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]

    def test_ten_consecutive_retryable_error_cycles_raise_oserror(self, group_clock) -> None:
        events = group_clock
        error = LockVersionError(required_version=99, current_version=3)
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[error], commit=[_allocated([2, 3])])
        with pytest.raises(OSError) as excinfo:
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        assert excinfo.value.__cause__ is error
        assert excinfo.value.failed_host_id == "b"
        assert len(_polls(events, ready=False)) == 20
        assert _polls(events, ready=True) == []
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]

    def test_clean_cycle_resets_retryable_error_budget(self, group_clock) -> None:
        events = group_clock
        errors = [LockAcquisitionError("ssh blip") for _ in range(9)]
        b_wait = [*errors, _queued(30), *errors, _ASSEMBLED]
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=b_wait, commit=[_allocated([2, 3])])
        with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2) as allocation:
            assert len(allocation.member_allocations) == 2

    def test_timeout_is_tagged_with_member_not_ready_in_last_cycle(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(300)], commit=[_allocated([2, 3])])
        with pytest.raises(TimeoutException) as excinfo:
            with self._group(a, b).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2, timeout_seconds=20
            ):
                raise pytest.fail.Exception("body must not run")
        assert excinfo.value.failed_host_id == "b"

    def test_timeout_after_commit_phase_is_tagged_with_first_uncommitted_member(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_ASSEMBLED])
        with pytest.raises(TimeoutException) as excinfo:
            with self._group(a, b).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2, timeout_seconds=COMMIT_WINDOW
            ):
                raise pytest.fail.Exception("body must not run")
        assert excinfo.value.failed_host_id == "b"

    def test_timeout_before_any_cycle_is_untagged(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        with pytest.raises(TimeoutException) as excinfo:
            with self._group(a).get_core_allocation(
                _cm_collector(), collective_ranks=1, lnc_config=2, timeout_seconds=0
            ):
                raise pytest.fail.Exception("body must not run")
        assert getattr(excinfo.value, "failed_host_id", None) is None

    def test_setup_failure_on_later_member_abandons_every_member(self, group_clock) -> None:
        events = group_clock
        error = OSError("ssh down")
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        b._ensure_core_lock_manager.side_effect = error
        with pytest.raises(OSError) as excinfo:
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        assert excinfo.value is error
        assert excinfo.value.failed_host_id == "b"
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]

    def test_instance_type_failure_abandons_every_member(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        a.get_instance_type.side_effect = OSError("neuron-ls failed")
        with pytest.raises(OSError, match="neuron-ls failed"):
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]

    def test_abandon_failure_on_one_member_does_not_skip_others_or_mask_error(self, group_clock, caplog) -> None:
        events = group_clock
        error = LockAcquisitionError("corrupt lock state")
        error.retryable = False
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[error], commit=[_allocated([2, 3])])
        a._abandon_queue.side_effect = RuntimeError("dequeue exploded")
        with caplog.at_level("WARNING"):
            with pytest.raises(LockAcquisitionError) as excinfo:
                with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                    raise pytest.fail.Exception("body must not run")
        assert excinfo.value is error
        b._abandon_queue.assert_called_once_with()
        assert "dequeue exploded" in caplog.text

    def test_release_failure_on_one_committed_member_does_not_skip_others(self, group_clock, caplog) -> None:
        events = group_clock
        error = LockAcquisitionError("corrupt lock state")
        error.retryable = False
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        c = _alloc_member("c", events, wait=[_ASSEMBLED], commit=[error])
        a._release_cores.side_effect = RuntimeError("release exploded")
        with caplog.at_level("WARNING"):
            with pytest.raises(LockAcquisitionError) as excinfo:
                with self._group(a, b, c).get_core_allocation(_cm_collector(), collective_ranks=3, lnc_config=2):
                    raise pytest.fail.Exception("body must not run")
        assert excinfo.value is error
        assert _kinds(events, "release") == [("release", "b", [2, 3])]
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b"), ("abandon", "c")]
        assert "release exploded" in caplog.text

    def test_wait_cycle_logs_every_member_retryable_error(self, group_clock, caplog) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[LockAcquisitionError("a blip"), _ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[LockAcquisitionError("b blip"), _ASSEMBLED], commit=[_allocated([2, 3])])
        with caplog.at_level("WARNING"):
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                pass
        assert "a blip" in caplog.text
        assert "b blip" in caplog.text

    def test_allocated_without_cores_releases_committed_and_abandons_all(self, group_clock) -> None:
        events = group_clock
        no_cores = AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=None, physical_cores=None)
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[no_cores])
        with pytest.raises(TimeoutException, match="without a core assignment"):
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        assert _kinds(events, "release") == [("release", "a", [0, 1])]
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]

    def test_group_lease_is_the_member_lease_that_ends_first(self, group_clock) -> None:
        events = group_clock
        late = LeaseBudget(60, remote_expiry_epoch=1_700_000_061, local_deadline_monotonic=160.0)
        early = LeaseBudget(60, remote_expiry_epoch=1_700_000_060, local_deadline_monotonic=158.5)
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[replace(_allocated([0, 1]), lease=late)])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[replace(_allocated([2, 3]), lease=early)])
        with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2) as allocation:
            assert [member.lease for member in allocation.member_allocations] == [late, early]
            assert allocation.lease is early

    @pytest.mark.parametrize("entry_point", ["soft_join_queue", "get_core_allocation"])
    def test_uneven_ranks_raise_before_any_member_call(self, group_clock, entry_point) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        group = self._group(a, b)

        def call() -> None:
            if entry_point == "soft_join_queue":
                group.soft_join_queue(_cm_collector(), collective_ranks=3, lnc_config=2)
            else:
                with group.get_core_allocation(_cm_collector(), collective_ranks=3, lnc_config=2):
                    raise pytest.fail.Exception("body must not run")

        with pytest.raises(ValueError, match="3 collective ranks cannot be split evenly across 2 hosts"):
            call()
        assert events == []
        for member in (a, b):
            member._ensure_core_lock_manager.assert_not_called()


class _FractionRng(random.Random):
    """A ``random.Random`` whose ``uniform`` returns the next fraction of each range, cycling."""

    def __init__(self, *fractions: float) -> None:
        super().__init__()
        self._fractions = list(fractions)
        self._next = 0

    def uniform(self, a: float, b: float) -> float:
        fraction = self._fractions[self._next % len(self._fractions)]
        self._next += 1
        return a + fraction * (b - a)


class TestSshHostGroupAttemptPolicy:
    """Per-attempt hold cap and the partial-readiness withdrawal of SshHostGroup."""

    @staticmethod
    def _group(*members, rng=None):
        return host_management.SshHostGroup(tuple(members), rng=rng)

    @staticmethod
    def _caps(*members) -> list:
        """The hold cap each allocation poll of ``members`` sent."""
        return [c.kwargs.get("hold_cap_seconds") for m in members for c in m._poll_queue.call_args_list]

    def test_sampled_bounds_keep_partial_wait_below_cap(self) -> None:
        for fraction in (0.0, 1.0):
            policy = host_management.sample_group_attempt_policy(180, _FractionRng(fraction))
            assert policy.hold_cap_seconds == (162 if fraction == 0.0 else 198)
            assert policy.partial_wait_seconds == (90.0 if fraction == 0.0 else 135.0)
            assert policy.retry_backoff_seconds == (POLL_PERIOD if fraction == 0.0 else 2 * POLL_PERIOD)

    def test_default_policy_is_independent_of_the_global_random_seed(self) -> None:
        events: list = []
        policies = []
        for _ in range(2):
            random.seed(42)
            group = self._group(_fake_member("a", events), _fake_member("b", events))
            policies.append(group._attempt_policy())
        assert policies[0] != policies[1]
        for policy in policies:
            assert 162 <= policy.hold_cap_seconds <= 198
            assert 90 <= policy.partial_wait_seconds <= 135

    def test_one_cap_per_attempt_across_preparation_wait_and_commit_then_resampled(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(5), _ASSEMBLED], commit=[_allocated([2, 3])])
        a.patience_seconds = 200
        barrier_caps: list[int] = []
        for member in (a, b):
            member.prepare_host.side_effect = _prepare_noting_the_barrier_cap(barrier_caps)
        group = self._group(a, b, rng=_FractionRng(0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
        collector = _cm_collector()
        group.soft_join_queue(collector, collective_ranks=2, lnc_config=2)
        with group.prepare_host("/local/dir", collector):
            with group.get_core_allocation(collector, collective_ranks=2, lnc_config=2):
                pass
        # The smallest positive member patience (b's 180s) is the base. The upload barrier, with whose cap each member
        # holds its slot once its upload has ended, and every held poll carry the attempt's one cap.
        assert barrier_caps == [162, 162]
        assert set(self._caps(a, b)) == {162}
        assert len(self._caps(a, b)) == len(_polls(events))
        # All members assembled: committed on the first attempt with no withdrawal.
        assert _kinds(events, "abandon") == []
        for member in (a, b):
            member._poll_queue.reset_mock()
        with group.get_core_allocation(collector, collective_ranks=2, lnc_config=2):
            pass
        assert set(self._caps(a, b)) == {198}

    def test_non_positive_patience_falls_back_to_default_base(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        a.patience_seconds = b.patience_seconds = 0
        with self._group(a, b, rng=_FractionRng(1.0)).get_core_allocation(
            _cm_collector(), collective_ranks=2, lnc_config=2
        ):
            pass
        assert set(self._caps(a, b)) == {round(1.1 * DEFAULT_PATIENCE_SECONDS)}

    def test_partial_readiness_withdraws_every_member_then_backs_off_then_rotates(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(30, position=1)], commit=[_allocated([2, 3])])
        start = host_management.time.time()
        with pytest.raises(QueuePatienceRotation, match="stalled waiting on another queue entry for 90s") as excinfo:
            with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2
            ):
                raise pytest.fail.Exception("body must not run")
        # Partial since the first cycle; withdrawn in the first cycle at least 90s later.
        assert host_management.time.time() - start == 90 + POLL_PERIOD
        abandons = [events.index(e) for e in _kinds(events, "abandon")]
        assert [events[i][1] for i in abandons] == ["a", "b"]
        # Both entries are dequeued before the backoff sleep, which is the last thing before the rotation.
        assert events[-1] == ("sleep", POLL_PERIOD) and max(abandons) < len(events) - 1
        assert _polls(events, ready=True) == []
        assert getattr(excinfo.value, "failed_host_id", None) is None

    @pytest.mark.parametrize(
        ("b_wait", "b_cores", "waits", "started_at"),
        [
            pytest.param(
                [_queued(30, position=1)],
                64,
                "is behind a predecessor (queue position 1, worst-case ETA 30s)",
                0,
                id="behind_a_predecessor",
            ),
            pytest.param(
                [_queued(0)],
                2,
                "is crossed at the queue head (queue position 0, worst-case ETA 0s)",
                5,
                id="crossed_at_the_queue_head",
            ),
        ],
    )
    def test_each_stall_withdrawal_is_counted_and_logged_with_how_the_stalled_member_waits(
        self, group_clock, caplog, b_wait, b_cores, waits, started_at
    ) -> None:
        """B waits at position 1 behind a predecessor, or heads its queue with its cores set aside for an entry behind it
        (its second such answer stalls the group). The stall clock's start is logged once, naming B, how it waits, its
        position and its ETA; the withdrawal 90 s later is counted once on the caller's collector and logged with the
        same reason."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=b_wait, commit=[_allocated([2, 3])])
        b.get_total_physical_cores.return_value = b_cores
        collector = _RecordingCollector()
        start = host_management.time.time()
        with caplog.at_level("INFO"), pytest.raises(QueuePatienceRotation):
            with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
                collector, collective_ranks=2, lnc_config=2
            ):
                raise pytest.fail.Exception("body must not run")

        assert host_management.time.time() - start == started_at + 90 + POLL_PERIOD
        assert _recorded(collector, MetricName.GROUP_STALL_WITHDRAWAL_COUNT) == [1]
        assert [r.getMessage() for r in caplog.records if "Stall clock started" in r.getMessage()] == [
            f"[a] Stall clock started: [b] {waits}; the group withdraws unless a lagging member reaches a new best queue "
            "position within 90s"
        ]
        (withdrew,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[a] Group stalled waiting")]
        assert f"[b] {waits.split(' (')[0]}" in withdrew

    def test_partial_wait_is_not_restarted_when_readiness_is_lost(self, group_clock) -> None:
        """Stalled at 0s, all unready from 5s to 120s (past the 90s budget), stalled again at 125s."""
        events = group_clock
        a_wait = [_ASSEMBLED, *[_queued(30)] * 24, _ASSEMBLED]
        a = _alloc_member("a", events, wait=a_wait, commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(30, position=1)], commit=[_allocated([2, 3])])
        start = host_management.time.time()
        with pytest.raises(QueuePatienceRotation):
            with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2
            ):
                raise pytest.fail.Exception("body must not run")
        # All-unready cycles do not withdraw; the resumed stall uses the clock started at 0s.
        assert host_management.time.time() - start == 125 + POLL_PERIOD

    def test_stalled_member_back_at_queue_head_waits_on_an_old_stall_clock(self, group_clock) -> None:
        """B heads its queue, stalls behind a predecessor from 5s, then heads it again past the budget."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b_wait = [_queued(30), *[_queued(30, position=1)] * 4, *[_queued(150)] * 40, _ASSEMBLED]
        b = _alloc_member("b", events, wait=b_wait, commit=[_allocated([2, 3])])
        start = host_management.time.time()
        with self._group(a, b, rng=_FractionRng(1.0)).get_core_allocation(
            _cm_collector(), collective_ranks=2, lnc_config=2
        ):
            committed_at = host_management.time.time()
        # Position 0 again is not a new best, but a lagging member at the head is not stalled.
        assert committed_at - start == 225
        assert _kinds(events, "abandon") == []

    @pytest.mark.parametrize(
        ("a_wait", "b_wait"),
        [
            pytest.param([_queued(30)], [_queued(30)], id="all_unready"),
            pytest.param([_ASSEMBLED], [_DRAINING], id="member_draining"),
        ],
    )
    def test_no_partial_withdrawal_while_all_unready_or_draining(self, group_clock, a_wait, b_wait) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=a_wait, commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=b_wait, commit=[_allocated([2, 3])])
        # Past the largest partial wait (135s) and cap (198s): only the deadline ends the wait.
        with pytest.raises(TimeoutException, match="within 400s") as excinfo:
            with self._group(a, b, rng=_FractionRng(1.0)).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2, timeout_seconds=400
            ):
                raise pytest.fail.Exception("body must not run")
        assert not isinstance(excinfo.value, QueuePatienceRotation)
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]

    @staticmethod
    def _slow_abandon(
        member, events: list, clock: _SleepAdvancedClock, seconds: float, error: Exception | None = None
    ) -> None:
        """Make ``member``'s abandon advance the shared fake clock by ``seconds`` (and optionally fail)."""

        def abandon() -> None:
            events.append(("abandon", member.get_host_id()))
            clock.now += seconds
            if error is not None:
                raise error

        member._abandon_queue.side_effect = abandon

    def _withdrawn(self, events: list, a, b, timeout_seconds: int = 9000) -> None:
        with pytest.raises(QueuePatienceRotation):
            with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2, timeout_seconds=timeout_seconds
            ):
                raise pytest.fail.Exception("body must not run")

    def _stalled_pair(self, events: list):
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(30, position=1)], commit=[_allocated([2, 3])])
        return a, b

    def test_backoff_never_extends_past_the_allocation_timeout(self, group_clock) -> None:
        events = group_clock
        a, b = self._stalled_pair(events)
        start = host_management.time.time()
        self._withdrawn(events, a, b, timeout_seconds=92)
        assert events[-1] == ("sleep", 2)
        assert host_management.time.time() - start == 92

    def test_backoff_is_the_budget_left_after_cleanup(self, group_timed_clock) -> None:
        events, clock = group_timed_clock
        a, b = self._stalled_pair(events)
        for member in (a, b):
            self._slow_abandon(member, events, clock, 1.0)
        start = host_management.time.time()
        # Withdrawal starts at 90s of a 94s budget; cleanup takes 2s, leaving 2s of the 5s backoff.
        self._withdrawn(events, a, b, timeout_seconds=94)
        assert events[-1] == ("sleep", 2)
        assert host_management.time.time() - start == 94

    def test_no_backoff_once_cleanup_passes_the_deadline(self, group_timed_clock) -> None:
        events, clock = group_timed_clock
        a, b = self._stalled_pair(events)
        for member in (a, b):
            self._slow_abandon(member, events, clock, 2.0)
        start = host_management.time.time()
        # Cleanup runs from 90s to 94s, past the 92s deadline: it completes, then no sleep is added.
        self._withdrawn(events, a, b, timeout_seconds=92)
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]
        assert events[-1] == ("sleep", 0)
        assert host_management.time.time() - start == 94

    def test_failed_withdrawal_cleanup_attempts_every_member_and_is_not_reported_as_done(
        self, group_timed_clock, caplog
    ) -> None:
        events, clock = group_timed_clock
        a, b = self._stalled_pair(events)
        self._slow_abandon(a, events, clock, 0.0, error=OSError("ssh dropped"))
        with caplog.at_level("INFO"):
            self._withdrawn(events, a, b)
        # The failing first member does not skip the second.
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]
        assert "[a] Abandoning the core queue entry failed: ssh dropped" in caplog.text
        assert "withdrawal incomplete on a" in caplog.text
        assert "withdrew every queue entry" not in caplog.text

    def test_lagging_member_at_queue_head_waits_without_withdrawing(self, group_clock) -> None:
        """B at the head of its queue waits for active work to release, past the largest partial wait."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[*[_queued(150)] * 30, _ASSEMBLED], commit=[_allocated([2, 3])])
        # B asks for every core of its host, which a lock still holds (an ETA of 150 s).
        b.get_total_physical_cores.return_value = 2
        start = host_management.time.time()
        with self._group(a, b, rng=_FractionRng(1.0)).get_core_allocation(
            _cm_collector(), collective_ranks=2, lnc_config=2
        ):
            committed_at = host_management.time.time()
        assert committed_at - start == 150
        assert _kinds(events, "abandon") == []

    @pytest.mark.parametrize(
        ("b_wait", "withdrawn_at"),
        [
            pytest.param([_queued(0)], 95, id="from-its-second-answer"),
            pytest.param([_queued(0), *[_queued(30)] * 20, _queued(0)], 200, id="not-from-one-answer-alone"),
        ],
    )
    def test_a_member_at_its_queue_head_whose_cores_are_set_aside_for_an_entry_behind_it_stalls_the_group(
        self, group_clock, b_wait, withdrawn_at
    ) -> None:
        """B asks for every core of its host and heads its queue with none of them locked (an ETA of 0), yet is not
        assembled: its cores are set aside for an entry behind it, as when two groups held their entries in opposite
        orders. From the second such answer in a row the group is stalled, and it withdraws once the 90 s stall budget
        has run from there. One such answer alone stalls nothing, since the answer to the poll that appends an entry
        anew, as after a rollback or a prune, never shows its region yet: after B's first one and 100 s at its queue head
        behind a lock, which is ordinary progress, the stall clock starts only at the second of its next two."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=b_wait, commit=[_allocated([2, 3])])
        # One logical rank at lnc=2 on each member: every core of b's 2-core host.
        b.get_total_physical_cores.return_value = 2
        start = host_management.time.time()
        with pytest.raises(QueuePatienceRotation, match="stalled"):
            with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2
            ):
                raise pytest.fail.Exception("body must not run")
        assert host_management.time.time() - start == withdrawn_at + POLL_PERIOD
        assert _kinds(events, "abandon") == [("abandon", "a"), ("abandon", "b")]
        assert _polls(events, ready=True) == []

    def test_a_members_own_retryable_error_drops_what_its_answer_before_it_showed(self, group_clock, caplog) -> None:
        """B asks for every core of its host and heads its queue with its cores set aside for an entry behind it; its
        next poll fails with a retryable error, after which its entry may have been dropped and appended anew. Its next
        such answer, 10 s in, is then a first one again, which may be the answer to the poll that appended the entry
        anew: the stall clock starts only at the answer after it, 15 s in, and the group withdraws 90 s later."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b_wait = [_queued(0), LockAcquisitionError("blip"), _queued(0)]
        b = _alloc_member("b", events, wait=b_wait, commit=[_allocated([2, 3])])
        # One logical rank at lnc=2 on each member: every core of b's 2-core host.
        b.get_total_physical_cores.return_value = 2
        start = host_management.time.time()
        with caplog.at_level("INFO"), pytest.raises(QueuePatienceRotation):
            with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2
            ):
                raise pytest.fail.Exception("body must not run")

        assert host_management.time.time() - start == 15 + 90 + POLL_PERIOD
        assert len([r for r in caplog.records if "Stall clock started" in r.getMessage()]) == 1
        assert _polls(events, ready=True) == []

    def test_another_members_retryable_error_keeps_what_a_members_answers_showed(self, group_clock, caplog) -> None:
        """C is assembled; A and B each ask for every core of their hosts and head their queues with their cores set
        aside for an entry behind them. A's second poll fails with a retryable error, which drops what A's first answer
        showed, while B's second answer counts as it would had A answered: B's third, 10 s in, stalls the group on B's
        own answers, not on A's, and the group withdraws 90 s later."""
        events = group_clock
        a = _alloc_member(
            "a", events, wait=[_queued(0), LockAcquisitionError("blip"), _queued(0)], commit=[_allocated([0, 1])]
        )
        b = _alloc_member("b", events, wait=[_queued(0)], commit=[_allocated([2, 3])])
        c = _alloc_member("c", events, wait=[_ASSEMBLED], commit=[_allocated([4, 5])])
        # One logical rank at lnc=2 on each member: every core of a's and b's 2-core hosts.
        for member in (a, b):
            member.get_total_physical_cores.return_value = 2
        start = host_management.time.time()
        with caplog.at_level("INFO"), pytest.raises(QueuePatienceRotation):
            with self._group(a, b, c, rng=_FractionRng(0.0)).get_core_allocation(
                _cm_collector(), collective_ranks=3, lnc_config=2
            ):
                raise pytest.fail.Exception("body must not run")

        assert host_management.time.time() - start == 10 + 90 + POLL_PERIOD
        assert [r.getMessage() for r in caplog.records if "Stall clock started" in r.getMessage()] == [
            "[a] Stall clock started: [b] is crossed at the queue head (queue position 0, worst-case ETA 0s); the "
            "group withdraws unless a lagging member reaches a new best queue position within 90s"
        ]
        assert _polls(events, ready=True) == []

    @pytest.mark.parametrize("flag", ["re_enqueued", "bumped"])
    def test_an_answer_the_lock_helper_flags_as_requeuing_the_entry_drops_what_the_answer_before_it_showed(
        self, group_clock, caplog, flag
    ) -> None:
        """B asks for every core of its host and heads its queue with its cores set aside for an entry behind it. Its
        next answer reads the same, but the lock helper flags it as having appended B's entry anew or moved it to the
        tail, so it says nothing of where the entry stood: it is not a second such answer, and it drops the first. The
        stall clock starts only at the second of B's next two such answers, 15 s in, and the group withdraws 90 s
        later."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        requeued = replace(_queued(0), **{flag: True})
        b = _alloc_member("b", events, wait=[_queued(0), requeued, _queued(0)], commit=[_allocated([2, 3])])
        # One logical rank at lnc=2 on each member: every core of b's 2-core host.
        b.get_total_physical_cores.return_value = 2
        start = host_management.time.time()
        with caplog.at_level("INFO"), pytest.raises(QueuePatienceRotation):
            with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
                _cm_collector(), collective_ranks=2, lnc_config=2
            ):
                raise pytest.fail.Exception("body must not run")

        assert host_management.time.time() - start == 15 + 90 + POLL_PERIOD
        assert len([r for r in caplog.records if "Stall clock started" in r.getMessage()]) == 1
        assert _polls(events, ready=True) == []

    def test_a_retry_that_prepared_nothing_takes_no_earlier_upload_off_the_lease_it_waits_behind(
        self, group_clock
    ) -> None:
        """B heads its queue behind another caller's lock, quoted 1000 s at every poll, while C waits behind a
        predecessor, so the group withdraws once its 90 s stall budget has run out, naming as the earliest a retry could
        commit when that lock ends, less the 40 s B's upload took. The withdrawal ends the attempt, which forgets that
        upload time, so an allocation retried without preparing again names the lock's end itself. In production every
        retry prepares again before it allocates, measuring its own upload, so this pins ``_end_attempt``'s clearing
        as defence in depth."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_queued(1000)], commit=[_allocated([2, 3])])
        c = _alloc_member("c", events, wait=[_queued(30, position=1)], commit=[_allocated([4, 5])])
        for member, upload_seconds in ((a, 0), (b, 40), (c, 0)):
            member.prepare_host.side_effect = _prepare_uploading_for(member, upload_seconds)
        group = self._group(a, b, c, rng=_FractionRng(0.0))
        collector = _cm_collector()
        start = host_management.time.time()
        rotations: list[tuple[float, float | None]] = []

        def withdraw() -> None:
            with pytest.raises(QueuePatienceRotation) as raised:
                with group.get_core_allocation(collector, collective_ranks=3, lnc_config=2):
                    raise pytest.fail.Exception("body must not run")
            rotations.append((host_management.time.time() - start, raised.value.retry_not_before))

        with group.prepare_host("/local/dir", collector):
            withdraw()
        withdraw()

        # Withdrawn 90 s after each allocation began, each rotation follows its 5 s backoff.
        assert rotations == [(40 + 90 + 5, start + 40 + 90 + 1000 - 40), (135 + 90 + 5, start + 135 + 90 + 1000)]

    def test_a_member_asking_for_part_of_its_host_waits_at_its_queue_head_without_stalling(self, group_clock) -> None:
        """B heads its queue unassembled past the largest stall budget while enough of its host's cores to cover its
        request are unlocked (an ETA of 0). It asks for only part of its host, whose unlocked cores may lie in aligned
        blocks that each hold a locked core, so it may be waiting for a lock: the group never withdraws, and commits once
        B is assembled."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[*[_queued(0)] * 30, _ASSEMBLED], commit=[_allocated([2, 3])])
        start = host_management.time.time()
        with self._group(a, b, rng=_FractionRng(1.0)).get_core_allocation(
            _cm_collector(), collective_ranks=2, lnc_config=2
        ):
            committed_at = host_management.time.time()
        assert committed_at - start == 150
        assert _kinds(events, "abandon") == []

    def test_queue_position_progress_restarts_the_stall_budget(self, group_clock) -> None:
        """B moves up within every 90s budget, so a 180s stall behind predecessors never withdraws."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        steps = [_queued(240 - 60 * step, position=3 - step) for step in range(3) for _ in range(12)]
        b = _alloc_member("b", events, wait=[*steps, _queued(30), _ASSEMBLED], commit=[_allocated([2, 3])])
        start = host_management.time.time()
        with self._group(a, b, rng=_FractionRng(0.0)).get_core_allocation(
            _cm_collector(), collective_ranks=2, lnc_config=2
        ):
            committed_at = host_management.time.time()
        assert committed_at - start == 185
        assert _kinds(events, "abandon") == []

    @pytest.mark.parametrize(
        ("a_wait", "b_wait"),
        [
            pytest.param([_ASSEMBLED], [_queued(30, position=1)], id="frozen"),
            pytest.param(
                [_ASSEMBLED],
                [*[_queued(30, position=1)] * 6, *[_queued(30, position=2)] * 6, _queued(30, position=1)],
                id="worsened_then_back_to_best",
            ),
            pytest.param(
                [*[_ASSEMBLED] * 6, *[_queued(30, position=1)] * 6],
                [*[_queued(30, position=1)] * 6, _ASSEMBLED],
                id="crossed_swap_after_cap_bump",
            ),
            pytest.param(
                [_ASSEMBLED],
                [*[_queued(30, position=1)] * 3, LockAcquisitionError("blip"), _queued(30, position=1)],
                id="retryable_error",
            ),
            pytest.param([_ASSEMBLED], [_queued(30, position=None)], id="unknown_position"),
        ],
    )
    def test_stall_budget_is_not_restarted_without_a_new_best_position(self, group_clock, a_wait, b_wait) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=a_wait, commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=b_wait, commit=[_allocated([2, 3])])
        start = host_management.time.time()
        self._withdrawn(events, a, b)
        assert host_management.time.time() - start == 90 + POLL_PERIOD
        assert _polls(events, ready=True) == []


class _HeldBack:
    """A member's lock helper executor that, once armed, holds back each call ``holds(verb, ready)`` matches, as a host
    that has stopped answering does: the call goes on only once ``release`` is called, and then fails as one whose
    deadline passed (``fail``) or reaches the lock helper late. With ``once`` only the first matching call is held.
    ``ready`` is a poll's readiness and None for any other verb. With ``reaches_helper`` a held call reaches the lock
    helper at once and only its answer is held back, and lost, with ``fail``, as when a connection drops after the
    request was delivered.

    A call counts as held, for ``holding``, from when it is held until ``release`` lets it go. One still held after
    ``_GIVE_UP_SECONDS`` of real time fails the test: whatever was to let it go never did. Every call made since arming
    is listed as ``(verb, ready)`` in ``sent``, and the clock's time at which each held call was held in ``held_at``.
    """

    _GIVE_UP_SECONDS = 10.0

    def __init__(
        self,
        inner: Any,
        clock: _FakeClock,
        holds: Callable[[str | None, bool | None], bool],
        *,
        fail: bool,
        once: bool,
        reaches_helper: bool = False,
    ) -> None:
        self._inner = inner
        self._clock = clock
        self._holds = holds
        self._fail = fail
        self._once = once
        self._reaches_helper = reaches_helper
        self._armed = False
        self._lock = threading.Lock()
        self._release: threading.Event | None = None
        self.sent: list[tuple[str | None, bool | None]] = []
        self.held_at: list[float] = []

    def arm(self) -> None:
        self._armed = True

    def holding(self) -> int | None:
        """The number of the call held now, counting from 0, or None while no call is held."""
        with self._lock:
            return len(self.held_at) - 1 if self._release is not None else None

    def release(self, hold: int | None = None) -> None:
        """Let the call held now go on, if it is the ``hold``-th one or ``hold`` is None."""
        with self._lock:
            if self._release is not None and hold in (None, len(self.held_at) - 1):
                self._release.set()
                self._release = None

    def call_function(self, func: Callable[..., Any], *, timeout: float | None = None, **kwargs: Any) -> Any:
        if func is _remote_read_version_file:
            return self._inner.call_function(func, timeout=timeout, **kwargs)
        verb = kwargs.get("command")
        ready = kwargs["args"][6] if verb == "poll" else None
        if self._armed:
            self.sent.append((verb, ready))
            if self._holds(verb, ready) and not (self._once and self.held_at):
                if self._reaches_helper:
                    answer = self._inner.call_function(func, timeout=timeout, **kwargs)
                    self._hold(timeout or 0.0)
                    return answer
                self._hold(timeout or 0.0)
        return self._inner.call_function(func, timeout=timeout, **kwargs)

    def _hold(self, deadline_seconds: float) -> None:
        released = threading.Event()
        with self._lock:
            self.held_at.append(self._clock.time())
            self._release = released
        try:
            if not released.wait(self._GIVE_UP_SECONDS):
                raise pytest.fail.Exception(f"a held call was not let go within {self._GIVE_UP_SECONDS:g}s")
        finally:
            with self._lock:
                if self._release is released:
                    self._release = None
        if self._fail:
            raise RemoteExecutorError(f"No response to the request within its {deadline_seconds:g}s deadline")


# Taken before any test patches time.monotonic.
_REAL_MONOTONIC = time.monotonic

from concurrent.futures import Future  # noqa: E402


class _HeldCallsDoNotAnswer:
    """How a group's allocation waits for its members' lock helper calls (see ``host_management.CallWait``) without
    waiting on real time: a call ``held`` holds back, by member index, is one no answer wait would see answered, and
    every other call is answered however long its thread takes. So the wait returns as soon as every awaited call has
    ended, as the real one does, and otherwise once every call in flight has ended or is held back, when the answer
    wait would have passed. A wait that has not returned after ``_GIVE_UP_SECONDS`` of real time fails the test."""

    _GIVE_UP_SECONDS = 30.0

    def __init__(self, held: Mapping[int, _HeldBack]) -> None:
        self._held = held

    def _held_back(self, index: int) -> bool:
        held = self._held.get(index)
        return held is not None and held.holding() is not None

    def __call__(
        self, awaited: Mapping[int, Future[Any]], in_flight: Mapping[int, Future[Any]], seconds: float
    ) -> None:
        give_up = _REAL_MONOTONIC() + self._GIVE_UP_SECONDS
        while not all(future.done() for future in awaited.values()):
            if all(future.done() or self._held_back(index) for index, future in in_flight.items()):
                return
            if _REAL_MONOTONIC() > give_up:
                raise pytest.fail.Exception("a lock helper call that is not held back did not end")
            threading.Event().wait(0.001)


class _ReleasesHeld:
    """A member's lock helper executor that lets the call ``held`` holds go on once this member has had
    ``after_polls`` polls answered since that call was held, or has a poll answered ``after_seconds`` or more after it
    was held, whichever comes first. The clock's time of each of its polls answered while a call is held is listed in
    ``polled_while_held``."""

    def __init__(
        self,
        inner: Any,
        clock: _FakeClock,
        held: _HeldBack,
        *,
        after_polls: int | None = None,
        after_seconds: float | None = None,
    ) -> None:
        self._inner = inner
        self._clock = clock
        self._held = held
        self._after_polls = after_polls
        self._after_seconds = after_seconds
        self._answered: collections.Counter[int] = collections.Counter()
        self.polled_while_held: list[float] = []

    def call_function(self, func: Callable[..., Any], *, timeout: float | None = None, **kwargs: Any) -> Any:
        answer = self._inner.call_function(func, timeout=timeout, **kwargs)
        hold = self._held.holding()
        if kwargs.get("command") == "poll" and hold is not None:
            now = self._clock.time()
            self.polled_while_held.append(now)
            self._answered[hold] += 1
            if (self._after_polls is not None and self._answered[hold] >= self._after_polls) or (
                self._after_seconds is not None and now - self._held.held_at[hold] >= self._after_seconds
            ):
                self._held.release(hold)
        return answer


class TestMemberPolls:
    """A group's member polls keep every commit until the allocation has recorded what it locked. No call the tests
    fake runs between taking a commit's answer and recording it, so an interrupt there is pinned at this level: the
    polls hand the commit over on close, for its cores to be released with the other committed members'."""

    def test_a_commit_whose_answer_was_taken_but_not_recorded_is_handed_over_on_close(self) -> None:
        polls = host_management._MemberPolls(
            ("a", "b", "c"), "member-polls", poll_period_seconds=5, answer_wait_seconds=5.0
        )
        locked = AllocationOutcome(status=AllocationStatus.ALLOCATED, logical_cores=[0], physical_cores=[0, 1])
        missed = AllocationOutcome(status=AllocationStatus.QUEUED, position=0)
        refreshed = AllocationOutcome(status=AllocationStatus.QUEUED, position=1)
        polls.send(0, lambda: locked, commit=True)
        polls.send(1, lambda: missed, commit=True)
        polls.send(2, lambda: refreshed)
        polls.wait_for_answers()
        taken = polls.take_answers()
        # The commit that locked nothing is settled; the interrupt lands before the one that locked cores is.
        polls.settle_commit(1)

        handed_over = polls.close()

        assert sorted(taken) == [0, 1, 2]
        assert {index: future.result() for index, future in handed_over.items()} == {0: locked}
        assert polls.close() == {}


class TestSshHostGroupIntegration(TestSshHostPollLoopIntegration):
    """No-hardware integration: an SshHostGroup of real SshHosts, each running the real lock
    helper against its own locks.json, sharing one fake clock."""

    _ALIASES = ("host-a", "host-b")
    # A complete deployment the retry loop can claim for multi-node work.
    _DEPLOYMENT_ALIASES = ("host-a", "host-b", "host-c", "host-d")

    def _member_setup(
        self, tmp_path, alias, total_physical_cores=8, on_call=None, patience_seconds=DEFAULT_PATIENCE_SECONDS
    ):
        """Build a real SshHost with its own helper executor and locks.json under tmp_path/alias."""
        root = tmp_path / alias
        root.mkdir()
        helpers_file, lock_file, locks_json = self._paths(root)
        executor = _HelperExecutor(helpers_file, lock_file, locks_json, on_call=on_call)
        host = _make_ssh_host(
            root, total_physical_cores=total_physical_cores, patience_seconds=patience_seconds, ssh_alias=alias
        )
        return host, executor, locks_json

    @contextlib.contextmanager
    def _wired(self, clock, members):
        """Route each member's lock calls to its own helper and patch the shared clock."""
        with contextlib.ExitStack() as stack:
            for host, executor in members:
                stack.enter_context(patch.object(host, "_get_remote_executor", return_value=executor))
                stack.enter_context(patch.object(host, "get_instance_type", return_value="trn1"))
            stack.enter_context(patch("time.sleep", clock.sleep))
            stack.enter_context(patch("time.time", clock.time))
            yield

    def _locked(self, locks_json) -> dict:
        with open(locks_json) as f:
            return json.load(f).get("physical_neuron_cores_lock_timeout", {})

    def _live_locks(self, locks_json, now) -> dict:
        return {core: until for core, until in self._locked(locks_json).items() if until > now}

    def test_soft_join_then_lock_commits_both_members_together(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        for path in (locks_a, locks_b):
            self._write_locks(path)
        group = SshHostGroup((host_a, host_b))
        collector = _RecordingCollector()

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            entry_ids = [[e["entry_id"] for e in self._read_queue(p)] for p in (locks_a, locks_b)]
            assert all(len(ids) == 1 for ids in entry_ids)

            with group.get_core_allocation(
                collector, collective_ranks=4, lnc_config=2, timeout_seconds=300
            ) as allocation:
                assert isinstance(allocation, GroupCoreAllocation)
                assert [m.host_id for m in allocation.member_allocations] == list(self._ALIASES)
                assert all(len(m.logical_core_ids) == 2 for m in allocation.member_allocations)
                # 2 logical cores at lnc=2 hold 4 physical cores on each member.
                for path in (locks_a, locks_b):
                    assert len(self._live_locks(path, clock.time())) == 4
                    assert self._read_queue(path) == []
                # The soft-joined entries are the ones that committed.
                for path, ids in zip((locks_a, locks_b), entry_ids, strict=True):
                    commits = [e for e in self._read_events(path) if e["event"] == "COMMIT"]
                    assert len(commits) == 1
                    assert [e["entry_id"] for e in self._read_events(path) if e["event"] == "ENQUEUE"] == ids

        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []
            assert self._live_locks(path, clock.time()) == {}
        # One datapoint per allocation, which counts none of its polls as unanswered.
        assert _recorded(collector, MetricName.GROUP_UNANSWERED_POLL_COUNT) == [0]

    def test_cores_a_later_members_refused_commit_left_locked_are_counted_on_the_callers_collector(
        self, tmp_path
    ) -> None:
        """The lock helper of the third member commits its cores without reporting the lock's expiry, as none this
        client deploys does, and fails the release sent for them before the commit is refused. The group's allocation
        fails and releases the members that committed; the cores left locked are counted once as a failed release on
        the caller's collector, although that member's own calls record their metrics on a collector that discards
        them."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        members = [self._member_setup(tmp_path, alias) for alias in ("host-a", "host-b", "host-c")]
        for _host, _executor, path in members:
            self._write_locks(path)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b), (host_c, _exec_c, locks_c) = members
        exec_c = _HelperExecutor(
            _helper_committing_without_an_expiry(tmp_path), str(tmp_path / "host-c" / "atomic_lock"), locks_c
        )
        group = SshHostGroup((host_a, host_b, host_c))
        collector = _RecordingCollector()

        with (
            self._wired(clock, [(host_a, exec_a), (host_b, exec_b), (host_c, exec_c)]),
            pytest.raises(LockProtocolError, match="no lock expiry"),
        ):
            group.soft_join_queue(collector, collective_ranks=6, lnc_config=2)
            with group.get_core_allocation(collector, collective_ranks=6, lnc_config=2, timeout_seconds=300):
                raise pytest.fail.Exception("the body must not run once a member's commit was refused")

        assert [len(self._live_locks(path, clock.time())) for path in (locks_a, locks_b, locks_c)] == [0, 0, 4]
        assert _release_failures(collector) == [1]

    def test_withheld_member_keeps_its_lock_until_expiry_while_the_other_releases(self, tmp_path) -> None:
        """Under a 120 s hold budget each member's cores stay locked until its commit + 120 s. The
        member whose release is withheld keeps them past the caller's block and a successor gets
        them only once that lease expires; the other member releases as usual. The caller's
        collector records one unconfirmed stop and both members end the attempt."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # Two logical cores at lnc=2 take the whole 4-core host.
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a", total_physical_cores=4)
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b", total_physical_cores=4)
        for path in (locks_a, locks_b):
            self._write_locks(path)
        group = SshHostGroup((host_a, host_b))
        collector = _RecordingCollector()

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]), patch("time.monotonic", clock.time):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2, hold_budget_seconds=120)
            with group.get_core_allocation(
                collector, collective_ranks=4, lnc_config=2, timeout_seconds=300, hold_budget_seconds=120
            ) as allocation:
                leases = [member.lease for member in allocation.member_allocations if member.lease is not None]
                allocation.member_allocations[1].withhold_release()
            commits = {
                path: [e for e in self._read_events(path) if e["event"] == "COMMIT"] for path in (locks_a, locks_b)
            }
            expiry_b = commits[locks_b][0]["ts"] + 120
            assert self._live_locks(locks_a, clock.time()) == {}
            assert self._live_locks(locks_b, clock.time()) == dict.fromkeys("0123", expiry_b)

            successor = CoreLockManager(
                "host-b",
                total_physical_cores=4,
                collector=NoopMetricsCollector(),
                executor=exec_b,
                host_locking_version=3,
            )
            granted_at = None
            for _ in range(60):
                if successor.acquire(num_logical_cores=2, lnc_config=2).status == AllocationStatus.ALLOCATED:
                    granted_at = clock.time()
                    break
                clock.sleep(POLL_PERIOD)

        assert [lease.hold_seconds for lease in leases] == [120, 120]
        assert [lease.remote_expiry_epoch for lease in leases] == [
            commits[locks_a][0]["ts"] + 120,
            commits[locks_b][0]["ts"] + 120,
        ]
        assert granted_at is not None and expiry_b <= granted_at < expiry_b + POLL_PERIOD
        assert [e["event"] for e in self._read_events(locks_a)].count("RELEASE") == 1
        assert "RELEASE" not in [e["event"] for e in self._read_events(locks_b)]
        unconfirmed = [m for m in collector.metrics if m[0] == MetricName.UNCONFIRMED_STOP_COUNT]
        assert unconfirmed == [(MetricName.UNCONFIRMED_STOP_COUNT, 1, "Count")]
        assert host_a._core_lock_manager is None and host_b._core_lock_manager is None

    def test_member_waits_in_queue_with_hold_until_sibling_is_ready(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # Long past the readiness grace, but within patience.
        b_free_at = int(_REALISTIC_EPOCH) + 6 * COMMIT_WINDOW
        assert b_free_at - _REALISTIC_EPOCH < DEFAULT_PATIENCE_SECONDS
        snapshots: list[tuple[int, float, list, dict]] = []
        b_snapshots: list[tuple[float, dict]] = []

        def record_a(call_n, path):
            # Taken before the call is made, so it shows what the calls before it left.
            snapshots.append((call_n, clock.time(), self._read_queue(path), self._locked(path)))

        def record_b(_call_n, path):
            # Read from B's own hook: wait-phase polls run concurrently, so A's hook could race B's write.
            b_snapshots.append((clock.time(), self._locked(path)))

        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a", on_call=record_a)
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b", on_call=record_b)
        self._write_locks(locks_a)
        self._write_locks(locks_b, locked_until=b_free_at)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            first_wait_poll = exec_a.calls + 1
            (entry_a,) = self._read_queue(locks_a)
            with group.get_core_allocation(
                collector, collective_ranks=4, lnc_config=2, timeout_seconds=300
            ) as allocation:
                assert clock.time() >= b_free_at
                assert len(allocation.member_allocations) == 2
                for path in (locks_a, locks_b):
                    assert len(self._live_locks(path, clock.time())) == 4

        waiting = [s for s in snapshots if s[1] < b_free_at and s[2]]
        # A was polled across many readiness grace windows while B was busy.
        assert waiting and waiting[-1][1] - waiting[0][1] > 2 * COMMIT_WINDOW
        assert [e for e in self._read_events(locks_a) if e["event"] == "BUMP"] == []
        # A joined without a hold, as the first wait-phase poll found it, and was held from that poll on.
        assert waiting[0][0] == first_wait_poll
        for call_n, _t, queue_a, locked_a in waiting:
            assert [(e["entry_id"], e.get("hold", False)) for e in queue_a] == [
                (entry_a["entry_id"], call_n > first_wait_poll)
            ]
            assert locked_a == {}
        b_waiting = [(t, locked_b) for t, locked_b in b_snapshots if t < b_free_at]
        # B was polled across the same span as A and stayed locked by its holder throughout.
        assert b_waiting and b_waiting[-1][0] - b_waiting[0][0] > 2 * COMMIT_WINDOW
        assert all(set(locked_b.values()) == {b_free_at} for _t, locked_b in b_waiting)
        commits_a = [e for e in self._read_events(locks_a) if e["event"] == "COMMIT"]
        commits_b = [e for e in self._read_events(locks_b) if e["event"] == "COMMIT"]
        assert len(commits_a) == len(commits_b) == 1
        assert commits_a[0]["ts"] >= b_free_at
        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []

    def test_rotation_on_one_member_leaves_no_entry_on_any_member(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        self._write_locks(locks_a)
        self._write_locks(locks_b, locked_until=int(_REALISTIC_EPOCH) + 100000)
        group = SshHostGroup((host_a, host_b))

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]):
            with pytest.raises(QueuePatienceRotation, match="host-b"):
                group.soft_join_queue(_cm_collector(), collective_ranks=4, lnc_config=2)

        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []
            assert [e for e in self._read_events(path) if e["event"] == "ENQUEUE"] == []

    def test_timeout_abandons_both_queues(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        self._write_locks(locks_a)
        # Within patience, so the join succeeds, but past the allocation timeout.
        self._write_locks(locks_b, locked_until=int(_REALISTIC_EPOCH) + 120)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            assert [len(self._read_queue(p)) for p in (locks_a, locks_b)] == [1, 1]
            with pytest.raises(TimeoutException, match=r"\[host-a\] Unable to allocate 4 logical cores across 2"):
                with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=30):
                    raise pytest.fail.Exception("body must not run")

        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []
            # Never committed, as opposed to committed and then released.
            assert [e for e in self._read_events(path) if e["event"] == "COMMIT"] == []
        assert self._live_locks(locks_a, clock.time()) == {}

    def test_ssh_host_soft_join_is_unheld_and_held_join_persists_hold(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        solo, exec_solo, locks_solo = self._member_setup(tmp_path, "host-a")
        held, exec_held, locks_held = self._member_setup(tmp_path, "host-b")
        for path in (locks_solo, locks_held):
            self._write_locks(path)
        collector = _cm_collector()

        with self._wired(clock, [(solo, exec_solo), (held, exec_held)]):
            solo.soft_join_queue(collector, collective_ranks=2, lnc_config=2)
            held._join_queue(collector, 2, 2, hold=True)

        (solo_entry,) = self._read_queue(locks_solo)
        assert "hold" not in solo_entry
        assert "hold_cap" not in solo_entry
        (held_entry,) = self._read_queue(locks_held)
        assert held_entry["hold"] is True
        assert held_entry["hold_cap"] == held.patience_seconds

    def test_retry_loop_yields_group_that_locks_every_member(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        manager, members, paths = self._deployment_manager(tmp_path)
        collector = _cm_collector()

        def depths() -> dict[str, int]:
            state = manager.state_store.read()
            assert state is not None
            return {rec.resolved.ssh_host: rec.work_queue_depth for rec in state.hosts}

        targets = []
        with self._wired(clock, members):
            # 256 ranks at lnc=2 is 512 physical cores: every core of the four 128-core hosts.
            with closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collector=collector,
                    collective_ranks=256,
                    lnc_config=2,
                    backoff_seconds=0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as target:
                        targets.append(target)
                        assert isinstance(target, SshHostGroup)
                        assert target.hosts == tuple(host for host, _executor in members)
                        assert depths() == dict.fromkeys(self._DEPLOYMENT_ALIASES, 512)
                        # prepare_host needs a real transport (unit-tested separately), so it is skipped.
                        target.soft_join_queue(collector, collective_ranks=256, lnc_config=2)
                        with target.get_core_allocation(
                            collector, collective_ranks=256, lnc_config=2, timeout_seconds=300
                        ) as allocation:
                            assert [m.host_id for m in allocation.member_allocations] == list(self._DEPLOYMENT_ALIASES)
                            for path in paths:
                                assert len(self._live_locks(path, clock.time())) == 128

        assert len(targets) == 1
        for path in paths:
            assert self._read_queue(path) == []
            assert self._live_locks(path, clock.time()) == {}
        assert depths() == dict.fromkeys(self._DEPLOYMENT_ALIASES, 0)

    def _retry_manager(self, tmp_path, records, hosts) -> HostManager:
        """A HostManager over ``records`` that serves the given real SshHosts from its connection cache."""
        store_dir = tmp_path / "store"
        store_dir.mkdir()
        manager = HostManager(
            state_store=_initialized_store(str(store_dir), []),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )
        OwnerHostStateStore(str(store_dir))._update(lambda state: HostState(hosts=list(records)))
        manager.target_hosts.update({host.get_host_id(): host for host in hosts})
        return manager

    def _deployment_manager(self, tmp_path):
        """A HostManager over a complete deployment of four real 128-core SshHosts, its rows listed
        out of rank order. Returns the manager, each member's (host, executor) in rank order, and
        their locks.json paths."""
        members = []
        paths = []
        for alias in self._DEPLOYMENT_ALIASES:
            host, executor, locks_json = self._member_setup(tmp_path, alias, total_physical_cores=128)
            self._write_locks(locks_json, ncores=128)
            members.append((host, executor))
            paths.append(locks_json)
        records = [
            TestSizeBasedHostRouting._member(alias, "L", rank, size=4, address=f"{alias}.peer")
            for rank, alias in enumerate(self._DEPLOYMENT_ALIASES)
        ]
        manager = self._retry_manager(tmp_path, list(reversed(records)), [host for host, _executor in members])
        return manager, members, tuple(paths)

    def _single_host_manager(self, tmp_path):
        host, executor, locks_json = self._member_setup(tmp_path, "host-a")
        self._write_locks(locks_json)
        record = HostRecord(resolved=ResolvedHost(ssh_host="host-a", host_type=Platforms.TRN2, num_physical_cores=8))
        manager = self._retry_manager(tmp_path, [record], (host,))
        return manager, host, executor, locks_json

    @staticmethod
    def _run_attempt(manager, collector, collective_ranks, body) -> None:
        """Run ``body(target)`` inside one retry-loop attempt; exceptions from ``body`` propagate."""
        with closing(
            manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=collector,
                collective_ranks=collective_ranks,
                lnc_config=2,
                backoff_seconds=0,
            )
        ) as host_generator:
            for host_attempt in host_generator:
                with host_attempt as target:
                    body(target)

    def test_retry_loop_abandons_group_entries_when_the_attempt_fails(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        manager, members, paths = self._deployment_manager(tmp_path)
        collector = _cm_collector()

        def body(target):
            target.soft_join_queue(collector, collective_ranks=256, lnc_config=2)
            assert [len(self._read_queue(p)) for p in paths] == [1, 1, 1, 1]
            target.execute_command("cmd", "/remote", collector, 256, 2)

        with self._wired(clock, members), pytest.raises(NotImplementedError, match="multi-node"):
            self._run_attempt(manager, collector, 256, body)
        for path in paths:
            assert self._read_queue(path) == []

    def test_retry_loop_abandons_single_host_entry_when_the_attempt_fails(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        manager, host, executor, locks_json = self._single_host_manager(tmp_path)
        collector = _cm_collector()

        def body(target):
            target.soft_join_queue(collector, collective_ranks=2, lnc_config=2)
            assert len(self._read_queue(locks_json)) == 1
            raise RuntimeError("upload failed")

        with self._wired(clock, [(host, executor)]), pytest.raises(RuntimeError, match="upload failed"):
            self._run_attempt(manager, collector, 2, body)
        assert self._read_queue(locks_json) == []

    def test_retry_loop_abandon_after_successful_allocation_is_a_noop(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        manager, host, executor, locks_json = self._single_host_manager(tmp_path)
        collector = _cm_collector()
        real_dequeue = CoreLockManager.dequeue

        def body(target):
            target.soft_join_queue(collector, collective_ranks=2, lnc_config=2)
            with target.get_core_allocation(collector, collective_ranks=2, lnc_config=2, timeout_seconds=300):
                pass

        with (
            self._wired(clock, [(host, executor)]),
            patch.object(CoreLockManager, "dequeue", autospec=True, side_effect=real_dequeue) as dequeue,
        ):
            self._run_attempt(manager, collector, 2, body)
        dequeue.assert_not_called()
        assert self._read_queue(locks_json) == []
        assert [e for e in self._read_events(locks_json) if e["event"] == "COMMIT"] != []

    def test_retry_loop_abandon_failure_does_not_mask_the_attempt_error(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        manager, host, executor, _locks_json = self._single_host_manager(tmp_path)

        def body(_target):
            raise RuntimeError("upload failed")

        with (
            self._wired(clock, [(host, executor)]),
            patch.object(host, "abandon_queue", side_effect=ValueError("abandon broke")) as abandon,
            pytest.raises(RuntimeError, match="upload failed"),
        ):
            self._run_attempt(manager, _cm_collector(), 2, body)
        abandon.assert_called_once_with()

    @staticmethod
    @contextlib.contextmanager
    def _counting_teardown():
        """Count real ``record_contention_metrics`` and ``dequeue`` calls per manager host."""
        flushes: collections.Counter = collections.Counter()
        dequeues: collections.Counter = collections.Counter()
        real_flush = CoreLockManager.record_contention_metrics
        real_dequeue = CoreLockManager.dequeue

        def flush(manager):
            flushes[manager.host] += 1
            return real_flush(manager)

        def dequeue(manager):
            dequeues[manager.host] += 1
            return real_dequeue(manager)

        with (
            patch.object(CoreLockManager, "record_contention_metrics", autospec=True, side_effect=flush),
            patch.object(CoreLockManager, "dequeue", autospec=True, side_effect=dequeue),
        ):
            yield flushes, dequeues

    def test_single_host_timeout_then_abandon_flushes_metrics_once(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host, executor, locks_json = self._member_setup(tmp_path, "host-a")
        # Within patience, so the host keeps polling, but past the allocation timeout.
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 120)
        collector = _cm_collector()

        with self._wired(clock, [(host, executor)]), self._counting_teardown() as (flushes, dequeues):
            with pytest.raises(TimeoutException, match="Unable to allocate"):
                with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2, timeout_seconds=30):
                    raise pytest.fail.Exception("body must not run")
            host.abandon_queue()

        no_cores = [
            c for c in collector.record_metric.call_args_list if c.args[0] == MetricName.CORE_LOCK_NO_CORES_COUNT
        ]
        assert len(no_cores) == 1
        assert flushes == {"host-a": 1}
        assert dequeues == {"host-a": 1}
        assert host._core_lock_manager is None
        assert self._read_queue(locks_json) == []

    def test_group_acquire_failure_then_abandon_tears_down_each_member_once(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        self._write_locks(locks_a)
        self._write_locks(locks_b, locked_until=int(_REALISTIC_EPOCH) + 120)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()

        with (
            self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]),
            self._counting_teardown() as (flushes, dequeues),
        ):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            with pytest.raises(TimeoutException):
                with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=30):
                    raise pytest.fail.Exception("body must not run")
            group.abandon_queue()

        assert flushes == {"host-a": 1, "host-b": 1}
        assert dequeues == {"host-a": 1, "host-b": 1}
        assert host_a._core_lock_manager is None and host_b._core_lock_manager is None
        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []

    def test_patience_rotation_then_abandon_keeps_the_manager_and_sends_no_dequeue(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host, executor, locks_json = self._member_setup(tmp_path, "host-a")
        self._write_locks(locks_json, locked_until=int(_REALISTIC_EPOCH) + 100000)

        with self._wired(clock, [(host, executor)]), self._counting_teardown() as (flushes, dequeues):
            with pytest.raises(QueuePatienceRotation):
                host.soft_join_queue(_cm_collector(), collective_ranks=2, lnc_config=2)
            manager = host._core_lock_manager
            assert manager is not None
            host.abandon_queue()

        assert host._core_lock_manager is manager
        assert flushes == {}
        assert dequeues == {}

    def test_group_rotation_then_abandon_sends_no_dequeue(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        self._write_locks(locks_a)
        self._write_locks(locks_b, locked_until=int(_REALISTIC_EPOCH) + 100000)
        group = SshHostGroup((host_a, host_b))

        with (
            self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]),
            self._counting_teardown() as (flushes, dequeues),
        ):
            with pytest.raises(QueuePatienceRotation):
                group.soft_join_queue(_cm_collector(), collective_ranks=4, lnc_config=2)
            group.abandon_queue()

        assert flushes == {}
        assert dequeues == {}

    def test_member_release_failure_is_recorded_on_the_caller_collector(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        for path in (locks_a, locks_b):
            self._write_locks(path)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()
        real_release = CoreLockManager.release

        def release(manager, cores, clean_exit=True):
            if manager.host == "host-b":
                raise LockAcquisitionError("ssh blip")
            return real_release(manager, cores, clean_exit=clean_exit)

        with (
            self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]),
            patch.object(CoreLockManager, "release", autospec=True, side_effect=release),
        ):
            with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=300):
                pass
        failures = [
            c.args[1:]
            for c in collector.record_metric.call_args_list
            if c.args[0] == MetricName.CORE_LOCK_RELEASE_FAILED_COUNT
        ]
        assert failures == [(1,)]

    def _competitor(self, tmp_path, alias, locks_json) -> CoreLockManager:
        """A single-host caller on ``alias``'s helper files, outside the group."""
        helpers_file, lock_file, _ = self._paths(tmp_path / alias)
        return CoreLockManager(
            alias,
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=_HelperExecutor(helpers_file, lock_file, locks_json),
            host_locking_version=3,
        )

    @pytest.mark.parametrize(
        "locked_cores",
        [
            pytest.param(tuple(range(8)), id="all_cores_locked"),
            # Free cores cover the request by count, but no aligned 4-core block is free.
            pytest.param((2, 3, 4, 5), id="lock_straddles_aligned_blocks"),
        ],
    )
    def test_group_beats_ready_backfill_on_busy_member_host(self, tmp_path, locked_cores) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # Past the readiness grace, within patience.
        b_free_at = int(_REALISTIC_EPOCH) + 6 * COMMIT_WINDOW
        assert b_free_at - _REALISTIC_EPOCH < DEFAULT_PATIENCE_SECONDS
        competitor: list[CoreLockManager] = []
        s1_polls: list[tuple[float, AllocationStatus]] = []

        def poll_s1(_call_n, _path):
            # S1 is ready and wants all 8 cores of host B; it polls just before each group call on B.
            if competitor and not any(status == AllocationStatus.ALLOCATED for _t, status in s1_polls):
                outcome = competitor[0].acquire(num_logical_cores=4, lnc_config=2, ready=True)
                s1_polls.append((clock.time(), outcome.status))

        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b", on_call=poll_s1)
        self._write_locks(locks_a)
        self._write_locks(locks_b)
        with open(locks_b) as f:
            state = json.load(f)
        # S0 holds these cores of B until b_free_at.
        state["physical_neuron_cores_lock_timeout"] = {str(core): b_free_at for core in locked_cores}
        with open(locks_b, "w") as f:
            json.dump(state, f)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            (entry_a,) = self._read_queue(locks_a)
            (entry_b,) = self._read_queue(locks_b)
            # S1 enqueues on B after the group member joined.
            competitor.append(self._competitor(tmp_path, "host-b", locks_b))
            with group.get_core_allocation(
                collector, collective_ranks=4, lnc_config=2, timeout_seconds=300
            ) as allocation:
                assert len(allocation.member_allocations) == 2
                for path in (locks_a, locks_b):
                    assert len(self._live_locks(path, clock.time())) == 4
                events_a_in_body = self._read_events(locks_a)
                events_b_in_body = self._read_events(locks_b)

        s1_id = competitor[0].entry_id
        # S1 polled ready=True both while S0 held B and after S0's lock expired, and never got cores.
        assert any(t < b_free_at for t, _s in s1_polls) and any(t >= b_free_at for t, _s in s1_polls)
        assert all(status == AllocationStatus.QUEUED for _t, status in s1_polls)

        def commits(events, entry_id=None):
            return [
                e
                for e in events
                if e["event"] == "COMMIT" and (entry_id is None or e["caller"].startswith(f"{entry_id}:"))
            ]

        # B's region went to the group member: the only COMMIT on B is the group's.
        assert commits(events_b_in_body) == commits(events_b_in_body, entry_b["entry_id"])
        # A did not commit while B's cores were still locked.
        assert [e["ts"] for e in commits(events_a_in_body) if e["ts"] < b_free_at] == []
        # Exactly one commit per member, in the same cycle.
        assert len(commits(events_a_in_body)) == len(commits(events_b_in_body)) == 1
        ((commit_a,), (commit_b,)) = (commits(events_a_in_body), commits(events_b_in_body))
        assert commit_a["caller"].startswith(f"{entry_a['entry_id']}:")
        assert abs(commit_a["ts"] - commit_b["ts"]) < POLL_PERIOD
        # No rollback: A held nothing it had to give back, and no group entry lost its place.
        assert [e for e in events_a_in_body if e["event"] == "RELEASE"] == []
        for events, entry in ((events_a_in_body, entry_a), (events_b_in_body, entry_b)):
            assert [e for e in events if e.get("entry_id") == entry["entry_id"] and e["event"] == "BUMP"] == []

        assert self._read_queue(locks_a) == []
        assert [e["entry_id"] for e in self._read_queue(locks_b)] == [s1_id]
        for path in (locks_a, locks_b):
            assert self._live_locks(path, clock.time()) == {}
            assert len(commits(self._read_events(path))) == 1
            assert len([e for e in self._read_events(path) if e["event"] == "RELEASE"]) == 1

    def test_hold_cap_lapse_bumps_member_then_group_still_completes(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        # A's patience is the base of the hold cap; B stays locked well past it, within B's patience.
        a_hold_cap = 2 * COMMIT_WINDOW
        b_free_at = int(_REALISTIC_EPOCH) + 6 * COMMIT_WINDOW
        assert b_free_at - _REALISTIC_EPOCH > 2 * a_hold_cap
        assert b_free_at - _REALISTIC_EPOCH < DEFAULT_PATIENCE_SECONDS
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a", patience_seconds=a_hold_cap)
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        self._write_locks(locks_a)
        self._write_locks(locks_b, locked_until=b_free_at)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()
        # Pin the cap at A's patience and disable the partial-readiness withdrawal, which would
        # otherwise end the attempt before the cap lapses, to isolate the helper's cap behaviour.
        policy = host_management.GroupAttemptPolicy(
            hold_cap_seconds=a_hold_cap, partial_wait_seconds=float("inf"), retry_backoff_seconds=0.0
        )

        with (
            self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]),
            patch.object(host_management, "sample_group_attempt_policy", return_value=policy),
        ):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            (entry_a,) = self._read_queue(locks_a)
            # The soft-join holds nothing; the wait phase's held polls carry the cap.
            assert "hold_cap" not in entry_a
            with group.get_core_allocation(
                collector, collective_ranks=4, lnc_config=2, timeout_seconds=300
            ) as allocation:
                assert len(allocation.member_allocations) == 2
                for path in (locks_a, locks_b):
                    assert len(self._live_locks(path, clock.time())) == 4

        events_a = self._read_events(locks_a)
        entry_events_a = [e for e in events_a if e.get("entry_id") == entry_a["entry_id"]]
        # A's assembled region was reclaimed and A bumped once its cap lapsed, while B was still locked.
        expired_ts = [e["ts"] for e in entry_events_a if e["event"] == "RESERVE_EXPIRED"]
        bump_ts = [e["ts"] for e in entry_events_a if e["event"] == "BUMP"]
        assert bump_ts and bump_ts == expired_ts
        assert _REALISTIC_EPOCH + a_hold_cap < bump_ts[0] < b_free_at
        # The group kept waiting on the same entry: one join, no commit until B freed.
        assert [e for e in events_a if e["event"] == "ENQUEUE"] == [entry_events_a[0]]
        commits_a = [e for e in events_a if e["event"] == "COMMIT"]
        commits_b = [e for e in self._read_events(locks_b) if e["event"] == "COMMIT"]
        assert len(commits_a) == len(commits_b) == 1
        assert commits_a[0]["caller"].startswith(f"{entry_a['entry_id']}:")
        assert commits_a[0]["ts"] >= b_free_at
        assert abs(commits_a[0]["ts"] - commits_b[0]["ts"]) < POLL_PERIOD
        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []
            assert self._live_locks(path, clock.time()) == {}

    def test_members_share_one_set_of_lock_metrics_and_keep_their_managers(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        for path in (locks_a, locks_b):
            self._write_locks(path)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            joined = (host_a._core_lock_manager, host_b._core_lock_manager)
            assert joined[0] is not None and joined[1] is not None
            assert joined[0].collector is collector
            secondary = joined[1].collector
            assert secondary is not collector
            assert isinstance(secondary, NoopMetricsCollector)
            assert secondary.test_name == collector.test_name
            with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=300):
                assert (host_a._core_lock_manager, host_b._core_lock_manager) == joined

        queue_waits = [
            c for c in collector.record_timer.call_args_list if c.args[0] == MetricName.CORE_LOCK_QUEUE_WAIT_TIME
        ]
        assert len(queue_waits) == 1
        # The secondary's lock-helper events still name the test.
        commits_b = [e for e in self._read_events(locks_b) if e["event"] == "COMMIT"]
        assert commits_b and commits_b[0]["caller"].endswith(f":{collector.test_name}")

    def test_missed_commit_rollback_keeps_entry_and_counts_once(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        for path in (locks_a, locks_b):
            self._write_locks(path)
        group = SshHostGroup((host_a, host_b))
        collector = _cm_collector()
        real_poll_a = host_a._poll_queue
        reclaimed: list[float] = []

        def poll_a(*args, ready, hold=False, **kwargs):
            outcome = real_poll_a(*args, ready=ready, hold=hold, **kwargs)
            if ready and outcome.status == AllocationStatus.ALLOCATED and not reclaimed:
                # B's region is taken between its wait and commit polls, so B misses this commit round.
                reclaimed.append(clock.time())
                with open(locks_b) as f:
                    state = json.load(f)
                until = int(clock.time()) + 2 * POLL_PERIOD
                state["physical_neuron_cores_lock_timeout"] = {str(core): until for core in range(8)}
                with open(locks_b, "w") as f:
                    json.dump(state, f)
            return outcome

        with self._wired(clock, [(host_a, exec_a), (host_b, exec_b)]):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            (entry_a,) = self._read_queue(locks_a)
            with patch.object(host_a, "_poll_queue", side_effect=poll_a):
                with group.get_core_allocation(
                    collector, collective_ranks=4, lnc_config=2, timeout_seconds=300
                ) as allocation:
                    assert reclaimed
                    assert len(allocation.member_allocations) == 2

        rollbacks = [
            c for c in collector.record_metric.call_args_list if c.args[0] == MetricName.GROUP_COMMIT_ROLLBACK_COUNT
        ]
        assert [c.args[1:] for c in rollbacks] == [(1.0, "Count")]
        commits_a = [e for e in self._read_events(locks_a) if e["event"] == "COMMIT"]
        assert len(commits_a) == 2
        # The rolled-back member re-joined under the same entry id.
        assert all(e["caller"].startswith(f"{entry_a['entry_id']}:") for e in commits_a)
        enqueues_a = [e for e in self._read_events(locks_a) if e["event"] == "ENQUEUE"]
        assert len(enqueues_a) >= 2
        assert {e["entry_id"] for e in enqueues_a} == {entry_a["entry_id"]}
        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []
            assert self._live_locks(path, clock.time()) == {}

    def _free_members(self, tmp_path, *aliases):
        """Members ``aliases``, each with every core of its host free, as ``(host, executor, locks_json)``."""
        members = [self._member_setup(tmp_path, alias) for alias in aliases]
        for _host, _executor, locks_json in members:
            self._write_locks(locks_json)
        return members

    def _event_names(self, locks_json) -> list[str]:
        return [event["event"] for event in self._read_events(locks_json)]

    @pytest.mark.timeout(60)
    def test_a_member_whose_wait_poll_is_not_answered_does_not_cost_the_other_member_its_entry(
        self, tmp_path, caplog
    ) -> None:
        """Member a's first wait-phase poll is not answered until the clock has run past STALE_THRESHOLD since it was
        sent, and then fails, as a call whose deadline passed does. Meanwhile b is polled every cycle, so its entry is
        never dropped, while a's, refreshed by nothing all that time, is dropped and appended again by a's next poll, as
        a single host's would be. The group then commits both, b under the entry it joined with. a's call is reported
        as unanswered once."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        held = _HeldBack(exec_a, clock, lambda verb, ready: verb == "poll" and not ready, fail=True, once=True)
        b = _ReleasesHeld(exec_b, clock, held, after_seconds=STALE_THRESHOLD + POLL_PERIOD)
        group = SshHostGroup((host_a, host_b), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()

        with self._wired(clock, [(host_a, held), (host_b, b)]), patch("random.uniform", return_value=0.0):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            (joined_b,) = self._read_queue(locks_b)
            held.arm()
            with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=600):
                pass

        events = {path: self._event_names(path) for path in (locks_a, locks_b)}
        assert b.polled_while_held[-1] - held.held_at[0] > STALE_THRESHOLD
        assert len(b.polled_while_held) >= STALE_THRESHOLD // (2 * (POLL_PERIOD + POLL_JITTER_MAX))
        assert (events[locks_b].count("PRUNE"), events[locks_b].count("ENQUEUE")) == (0, 1)
        assert (events[locks_a].count("PRUNE"), events[locks_a].count("ENQUEUE")) == (1, 2)
        (commit_b,) = [e for e in self._read_events(locks_b) if e["event"] == "COMMIT"]
        assert commit_b["caller"].startswith(f"{joined_b['entry_id']}:")
        assert events[locks_a].count("COMMIT") == 1
        assert _recorded(collector, MetricName.GROUP_MEMBER_MAX_REENQUEUE_COUNT) == [1]
        unanswered = [r.getMessage() for r in caplog.records if "has not answered" in r.getMessage()]
        assert sum(message.startswith("[host-a] ") for message in unanswered) == 1

    @pytest.mark.timeout(60)
    def test_a_member_whose_commit_is_not_answered_does_not_cost_the_members_after_it_their_entries(
        self, tmp_path, caplog
    ) -> None:
        """Member a's commit is not answered until the clock has run past STALE_THRESHOLD since it was sent, and then
        fails. Meanwhile b, which waits for its turn to commit, is polled held once a poll period, so its entry is
        neither dropped nor bumped, while a's is dropped and appended again by a's next poll. The group then commits
        both, b under the entry it joined with. That a's commit is waited for, and b polled meanwhile, is warned about
        once, however many cycles the commit stays unanswered."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        held = _HeldBack(exec_a, clock, lambda verb, ready: verb == "poll" and bool(ready), fail=True, once=True)
        b = _ReleasesHeld(exec_b, clock, held, after_seconds=STALE_THRESHOLD + POLL_PERIOD)
        group = SshHostGroup((host_a, host_b), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()

        with (
            self._wired(clock, [(host_a, held), (host_b, b)]),
            patch("random.uniform", return_value=0.0),
            caplog.at_level("WARNING"),
        ):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            (joined_b,) = self._read_queue(locks_b)
            held.arm()
            with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=600):
                pass

        events = {path: self._event_names(path) for path in (locks_a, locks_b)}
        assert b.polled_while_held[-1] - held.held_at[0] > STALE_THRESHOLD
        assert len(b.polled_while_held) >= STALE_THRESHOLD // (2 * (POLL_PERIOD + POLL_JITTER_MAX))
        assert [events[locks_b].count(event) for event in ("PRUNE", "BUMP", "ENQUEUE")] == [0, 0, 1]
        assert (events[locks_a].count("PRUNE"), events[locks_a].count("ENQUEUE")) == (1, 2)
        (commit_b,) = [e for e in self._read_events(locks_b) if e["event"] == "COMMIT"]
        assert commit_b["caller"].startswith(f"{joined_b['entry_id']}:")
        assert events[locks_a].count("COMMIT") == 1
        answer_wait = min(host_management.GROUP_POLL_ANSWER_WAIT_SECONDS, POLL_PERIOD)
        assert [r.getMessage() for r in caplog.records if "has not answered" in r.getMessage()] == [
            f"[host-a] Lock helper has not answered within {answer_wait:g}s; waiting for it, and polling any member "
            "after it meanwhile"
        ]

    @pytest.mark.timeout(60)
    def test_the_members_after_one_whose_poll_is_outstanding_when_its_turn_to_commit_comes_keep_their_entries(
        self, tmp_path, caplog
    ) -> None:
        """While member a's commit is not answered, b and c are polled held, and b's poll is not answered either: a's
        commit then locks a's cores, but b's poll fails only once the clock has run past STALE_THRESHOLD since it was
        sent. b's commit waits for that poll, and meanwhile c is polled once a poll period, so c's entry is never
        dropped, while b's is, and b's commit finds b queued again: the round is rolled back, and the next one commits
        all three, c under the entry it joined with. The failure of b's poll, whose outcome is not used, is warned about
        once, and so is each of the two calls waited for."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        members = self._free_members(tmp_path, "host-a", "host-b", "host-c")
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b), (host_c, exec_c, locks_c) = members
        a = _HeldBack(exec_a, clock, lambda verb, ready: verb == "poll" and bool(ready), fail=False, once=True)
        b = _HeldBack(
            exec_b,
            clock,
            lambda verb, ready: verb == "poll" and not ready and a.holding() is not None,
            fail=True,
            once=True,
        )
        # c's second poll while a's commit is held lets it go on, so b's poll is under way when b's turn comes.
        c = _ReleasesHeld(
            _ReleasesHeld(exec_c, clock, a, after_polls=2), clock, b, after_seconds=STALE_THRESHOLD + POLL_PERIOD
        )
        group = SshHostGroup((host_a, host_b, host_c), call_wait=_HeldCallsDoNotAnswer({0: a, 1: b}))
        collector = _RecordingCollector()

        with (
            self._wired(clock, [(host_a, a), (host_b, b), (host_c, c)]),
            patch("random.uniform", return_value=0.0),
            caplog.at_level("WARNING"),
        ):
            group.soft_join_queue(collector, collective_ranks=6, lnc_config=2)
            (joined_c,) = self._read_queue(locks_c)
            for held in (a, b):
                held.arm()
            with group.get_core_allocation(collector, collective_ranks=6, lnc_config=2, timeout_seconds=600):
                pass

        events = {path: self._event_names(path) for path in (locks_a, locks_b, locks_c)}
        assert c.polled_while_held[-1] - b.held_at[0] > STALE_THRESHOLD
        assert len(c.polled_while_held) >= STALE_THRESHOLD // (2 * (POLL_PERIOD + POLL_JITTER_MAX))
        assert (events[locks_c].count("PRUNE"), events[locks_c].count("ENQUEUE")) == (0, 1)
        (commit_c,) = [e for e in self._read_events(locks_c) if e["event"] == "COMMIT"]
        assert commit_c["caller"].startswith(f"{joined_c['entry_id']}:")
        assert (events[locks_b].count("PRUNE"), events[locks_b].count("ENQUEUE")) == (1, 2)
        assert (events[locks_a].count("COMMIT"), events[locks_a].count("RELEASE")) == (2, 2)
        assert _recorded(collector, MetricName.GROUP_COMMIT_ROLLBACK_COUNT) == [1]
        waited_for = "waiting for it, and polling any member after it meanwhile"
        assert [r.getMessage().split(" ", 1)[0] for r in caplog.records if waited_for in r.getMessage()] == [
            "[host-a]",
            "[host-b]",
        ]
        assert [
            r.getMessage() for r in caplog.records if "Polling while the commit round waited" in r.getMessage()
        ] == [
            "[host-b] Polling while the commit round waited for another member's call failed: No response to the "
            f"request within its {LOCK_RPC_TIMEOUT_SECONDS:g}s deadline"
        ]

    @pytest.mark.timeout(60)
    def test_a_commit_answered_late_is_followed_by_the_next_members_commit(self, tmp_path) -> None:
        """Member a's commit is answered only once b, waiting for its turn, has had three held polls answered. The round
        then goes on as it would have at once: b commits next, under the entry it joined with, nothing is rolled back
        and neither entry is dropped."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        held = _HeldBack(exec_a, clock, lambda verb, ready: verb == "poll" and bool(ready), fail=False, once=True)
        b = _ReleasesHeld(exec_b, clock, held, after_polls=3)
        group = SshHostGroup((host_a, host_b), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()

        with self._wired(clock, [(host_a, held), (host_b, b)]), patch("random.uniform", return_value=0.0):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            (joined_b,) = self._read_queue(locks_b)
            held.arm()
            with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=600):
                pass

        ((commit_a,), (commit_b,)) = [
            [e for e in self._read_events(path) if e["event"] == "COMMIT"] for path in (locks_a, locks_b)
        ]
        released_at = b.polled_while_held[-1]
        assert len(b.polled_while_held) == 3
        # a's commit reaches its lock helper once let go, in that cycle or as the next begins; b's follows it.
        assert released_at <= commit_a["ts"] <= commit_b["ts"] <= released_at + POLL_PERIOD
        assert commit_b["caller"].startswith(f"{joined_b['entry_id']}:")
        assert _recorded(collector, MetricName.GROUP_COMMIT_ROLLBACK_COUNT) == []
        for path in (locks_a, locks_b):
            names = self._event_names(path)
            assert (names.count("PRUNE"), names.count("ENQUEUE")) == (0, 1)

    @pytest.mark.timeout(60)
    def test_a_member_that_has_not_answered_is_sent_nothing_more_and_its_late_answer_counts(
        self, tmp_path, caplog
    ) -> None:
        """Member a's first wait-phase poll is answered only once b has had four polls answered. Until then a is sent no
        other poll and counts as not ready, so nothing commits; the cycle that takes a's late answer counts it, and the
        group commits both members on it without polling a again. Neither entry is dropped. The poll is counted once as
        unanswered, and its answer is logged with how long it took."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        held = _HeldBack(exec_a, clock, lambda verb, ready: verb == "poll" and not ready, fail=False, once=True)
        b = _ReleasesHeld(exec_b, clock, held, after_polls=4)
        group = SshHostGroup((host_a, host_b), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()

        with (
            self._wired(clock, [(host_a, held), (host_b, b)]),
            patch("random.uniform", return_value=0.0),
            caplog.at_level("INFO"),
        ):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            held.arm()
            with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=600):
                polls_of_a = [ready for verb, ready in held.sent if verb == "poll"]

        released_at = b.polled_while_held[-1]
        commits = {
            path: [e["ts"] for e in self._read_events(path) if e["event"] == "COMMIT"] for path in (locks_a, locks_b)
        }
        assert len(b.polled_while_held) == 4
        assert polls_of_a == [False, True]
        assert commits == {locks_a: [released_at], locks_b: [released_at]}
        for path in (locks_a, locks_b):
            assert "PRUNE" not in self._event_names(path)
        assert _recorded(collector, MetricName.GROUP_UNANSWERED_POLL_COUNT) == [1]
        late = [
            r.getMessage() for r in caplog.records if "answered the poll that had not been answered" in r.getMessage()
        ]
        assert late == [
            f"[host-a] Lock helper answered the poll that had not been answered, {released_at - held.held_at[0]:.1f}s "
            "after it was sent"
        ]

    @pytest.mark.timeout(60)
    def test_a_member_whose_polls_keep_failing_late_is_given_up_on_and_never_withdraws_the_group(
        self, tmp_path
    ) -> None:
        """Every wait-phase poll of member a fails, each only once b has had three polls answered, as a call that runs
        to its deadline does, for longer than the largest stall budget an attempt can draw. A cycle in which a has not
        answered neither counts towards the retry budget nor resets it, and is not stalled: the group gives up after
        MAX_RETRYABLE_LOCK_ERRORS of a's errors, blaming a, and never withdraws."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        held = _HeldBack(exec_a, clock, lambda verb, ready: verb == "poll" and not ready, fail=True, once=False)
        b = _ReleasesHeld(exec_b, clock, held, after_polls=3)
        group = SshHostGroup((host_a, host_b), rng=_FractionRng(0.0), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()

        with self._wired(clock, [(host_a, held), (host_b, b)]), patch("random.uniform", return_value=0.0):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            held.arm()
            started = clock.time()
            with pytest.raises(OSError) as excinfo:
                with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=9000):
                    raise pytest.fail.Exception("body must not run")

        assert excinfo.value.failed_host_id == "host-a"
        assert isinstance(excinfo.value.__cause__, LockAcquisitionError)
        assert clock.time() - started > 0.75 * DEFAULT_PATIENCE_SECONDS
        assert [ready for verb, ready in held.sent if verb == "poll"] == [False] * MAX_RETRYABLE_LOCK_ERRORS
        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []

    @pytest.mark.timeout(60)
    def test_cycles_in_which_a_member_has_not_answered_leave_the_stall_clock_running(self, tmp_path) -> None:
        """b waits behind a predecessor that never commits while a is assembled, so the group is stalled from its first
        cycle. a's poll sent 80 s in is answered only 30 s later, once the 90 s stall budget has run out. The cycles
        without a's answer neither withdraw the group nor restart its stall clock, so the group withdraws both entries
        in the cycle that takes a's late answer, not a stall budget later."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        t0 = int(_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        with open(locks_b) as f:
            state = json.load(f)
        # Ready for every core of b's host, never polled again and never dropped.
        state["queue"] = [
            {
                "entry_id": "predecessor",
                "request_cores": 8,
                "enqueued_ts": t0 - 10,
                "last_seen_ts": t0 + 100_000,
                "ready": True,
            }
        ]
        with open(locks_b, "w") as f:
            json.dump(state, f)
        held = _HeldBack(
            exec_a,
            clock,
            lambda verb, ready: verb == "poll" and not ready and clock.time() >= t0 + 80,
            fail=False,
            once=True,
        )
        b = _ReleasesHeld(exec_b, clock, held, after_seconds=30)
        # The stall budget drawn is 90 s.
        group = SshHostGroup((host_a, host_b), rng=_FractionRng(0.0), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()

        with self._wired(clock, [(host_a, held), (host_b, b)]), patch("random.uniform", return_value=0.0):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            held.arm()
            with pytest.raises(QueuePatienceRotation):
                with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=600):
                    raise pytest.fail.Exception("body must not run")

        released_at = b.polled_while_held[-1]
        dequeued = {
            path: [e["ts"] for e in self._read_events(path) if e["event"] == "DEQUEUE"] for path in (locks_a, locks_b)
        }
        assert released_at - t0 > 90 + 2 * POLL_PERIOD
        assert dequeued == {locks_a: [released_at], locks_b: [released_at]}

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("refused", [False, True], ids=["commit-locked", "commit-refused-without-a-lock-expiry"])
    def test_a_commit_that_reaches_its_helper_after_an_interrupt_ended_its_round_is_waited_for(
        self, tmp_path, refused
    ) -> None:
        """An interrupt arrives while the commit round waits for member a's commit, which reaches a's lock helper only
        afterwards. The allocation waits for that commit before it ends, so what it did is accounted for as the
        interrupt propagates rather than left until the lease expires: the cores a helper locked are released, and the
        cores a helper that commits without reporting the lock's expiry, as none this client deploys does, and fails
        the release sent for them before the commit is refused, left locked are counted once as a failed release on the
        caller's collector. Once as in
        ``test_cores_a_later_members_refused_commit_left_locked_are_counted_on_the_callers_collector``, where the round
        takes the refused commit's answer and settles it, so that the polls hand it over to no second count; here the
        round never took it. b never commits and neither member keeps a queue entry."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        if refused:
            exec_a = _HelperExecutor(
                _helper_committing_without_an_expiry(tmp_path), str(tmp_path / "host-a" / "atomic_lock"), locks_a
            )
        held = _HeldBack(exec_a, clock, lambda verb, ready: verb == "poll" and bool(ready), fail=False, once=True)
        coordinator = threading.current_thread()

        def sleep(seconds: float) -> None:
            # The interrupt reaches the allocating thread in its sleep while a's commit is held; the commit goes on.
            if threading.current_thread() is coordinator and held.holding() is not None:
                held.release()
                raise KeyboardInterrupt
            clock.sleep(seconds)

        group = SshHostGroup((host_a, host_b), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()
        with (
            self._wired(clock, [(host_a, held), (host_b, exec_b)]),
            patch("time.sleep", sleep),
            patch("random.uniform", return_value=0.0),
        ):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            held.arm()
            with pytest.raises(KeyboardInterrupt):
                with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=600):
                    raise pytest.fail.Exception("body must not run")

        events = {path: self._event_names(path) for path in (locks_a, locks_b)}
        assert events[locks_a].count("COMMIT") == 1
        if refused:
            assert len(self._live_locks(locks_a, clock.time())) == 4
            assert _release_failures(collector) == [1]
        else:
            assert events[locks_a].count("RELEASE") == 1
            assert self._live_locks(locks_a, clock.time()) == {}
            assert _release_failures(collector) == []
        assert "COMMIT" not in events[locks_b]
        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []

    def test_each_cycle_sleeps_only_what_is_left_of_its_poll_period(self, tmp_path) -> None:
        """Member a's wait-phase polls each take 3 s by the clock, and b's host stays busy until 12 s after the first
        cycle began. Each cycle begins a poll period after the one before it began, so the group sleeps only the 2 s
        left of the period after a's poll, and commits both members once b's cores are free."""
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        host_a, exec_a, locks_a = self._member_setup(tmp_path, "host-a")
        host_b, exec_b, locks_b = self._member_setup(tmp_path, "host-b")
        self._write_locks(locks_a)
        self._write_locks(locks_b, locked_until=int(_REALISTIC_EPOCH) + 12)
        call_seconds = 3

        class _SlowWaitPolls:
            def call_function(self, func: Callable[..., Any], *, timeout: float | None = None, **kwargs: Any) -> Any:
                answer = exec_a.call_function(func, timeout=timeout, **kwargs)
                if kwargs.get("command") == "poll" and not kwargs["args"][6]:
                    clock.t += call_seconds
                return answer

        group = SshHostGroup((host_a, host_b))
        with (
            self._wired(clock, [(host_a, _SlowWaitPolls()), (host_b, exec_b)]),
            patch("random.uniform", return_value=0.0),
        ):
            with group.get_core_allocation(
                _RecordingCollector(), collective_ranks=4, lnc_config=2, timeout_seconds=300
            ):
                pass

        assert clock.sleeps[:2] == [POLL_PERIOD - call_seconds] * 2
        for path in (locks_a, locks_b):
            assert self._event_names(path).count("COMMIT") == 1

    # Four logical ranks at lnc=2 on each of two members: every core of each 8-core host.
    _WHOLE_HOST_RANKS = 8

    @staticmethod
    def _lock_every_core(locks_json: str, until: int) -> None:
        """Lock every core of the 8-core host of ``locks_json`` until ``until``, as another caller's commit does, and
        keep its queue as it is."""
        with open(locks_json) as f:
            state = json.load(f)
        state["physical_neuron_cores_lock_timeout"] = {str(core): until for core in range(8)}
        with open(locks_json, "w") as f:
            json.dump(state, f)

    def _shared_hosts(self, tmp_path) -> dict[str, tuple[str, str, str]]:
        """The lock helper files of host-a and host-b, every core free, by alias; members of several groups share them."""
        files = {}
        for alias in self._ALIASES:
            root = tmp_path / alias
            root.mkdir()
            files[alias] = self._paths(root)
            self._write_locks(files[alias][2])
        return files

    def _group_over(
        self, tmp_path, name: str, files: dict[str, tuple[str, str, str]], rng: random.Random
    ) -> tuple[SshHostGroup, list[tuple[SshHost, _HelperExecutor]]]:
        """Group ``name`` of a member on host-a and one on host-b, each calling the lock helper of ``files`` for its host,
        and each member with its executor."""
        wiring = []
        for alias in self._ALIASES:
            root = tmp_path / name / alias
            root.mkdir(parents=True)
            wiring.append(
                (_make_ssh_host(root, total_physical_cores=8, ssh_alias=alias), _HelperExecutor(*files[alias]))
            )
        return SshHostGroup(tuple(host for host, _executor in wiring), rng=rng), wiring

    @pytest.mark.timeout(120)
    def test_groups_crossed_at_their_queue_heads_withdraw_one_and_the_other_commits_on_its_next_poll(
        self, tmp_path
    ) -> None:
        """g1 and g2 each have a member on host-a and one on host-b, each asking for every core of its host. g1 joined
        host-a first and g2 host-b, but g2's member on host-a and g1's on host-b held their entries first, as members do
        once their own upload ends, and took those hosts' cores while the member ahead of each still uploaded unheld.
        Each group is then assembled on one host and heads the other host's queue with none of its cores locked, all
        of them set aside for the other group's member behind it. Both groups are stalled; g1, whose 90 s stall budget
        runs out before g2's 135 s, withdraws both its entries, and g2 commits on its next poll, before any hold cap
        lapses. Nothing commits before the withdrawal, and g1 commits fresh entries once g2 is done."""
        clock = _LockstepClock(start=_REALISTIC_EPOCH)
        files = self._shared_hosts(tmp_path)
        g1, g1_wiring = self._group_over(tmp_path, "g1", files, _FractionRng(0.0))
        g2, g2_wiring = self._group_over(tmp_path, "g2", files, _FractionRng(1.0))
        collectors = {"g1": _cm_collector(), "g2": _cm_collector()}
        log: list[tuple[str, str, float]] = []

        def allocate(group: SshHostGroup, name: str) -> Callable[[], None]:
            def attempts() -> None:
                for attempt in range(3):
                    if attempt:
                        group.soft_join_queue(collectors[name], collective_ranks=self._WHOLE_HOST_RANKS, lnc_config=2)
                    try:
                        with group.get_core_allocation(
                            collectors[name], collective_ranks=self._WHOLE_HOST_RANKS, lnc_config=2, timeout_seconds=900
                        ):
                            log.append(("committed", name, clock.time()))
                            clock.sleep(30)
                        return
                    except QueuePatienceRotation:
                        log.append(("withdrew", name, clock.time()))
                raise AssertionError(f"{name} never committed")

            return attempts

        with self._wired(clock, [*g1_wiring, *g2_wiring]), patch("random.uniform", return_value=0.0):
            # host-a queues [g1, g2] and host-b [g2, g1], every entry unheld, as members join before they upload.
            for group, name, index in ((g1, "g1", 0), (g2, "g2", 0), (g2, "g2", 1), (g1, "g1", 1)):
                group.hosts[index]._join_queue(group._member_collectors(collectors[name])[index], 4, 2)
            entries = {name: _member_entry_ids(group) for name, group in (("g1", g1), ("g2", g2))}
            for group, index in ((g2, 0), (g1, 1), (g1, 0), (g2, 1)):
                manager = group.hosts[index]._core_lock_manager
                assert manager is not None and manager.hold_slot(group._attempt_policy().hold_cap_seconds)
                manager.refresh_slot()
            regions = {
                alias: [(e["entry_id"], len(e.get("reserved_region", []))) for e in self._read_queue(files[alias][2])]
                for alias in self._ALIASES
            }
            assert regions == {
                "host-a": [(entries["g1"][0], 0), (entries["g2"][0], 8)],
                "host-b": [(entries["g2"][1], 0), (entries["g1"][1], 8)],
            }
            started = clock.time()
            results = clock.run([allocate(g1, "g1"), allocate(g2, "g2")])

        assert results == [None, None]
        # g1 alone withdrew, once; g2 committed on its first attempt.
        attempts = {name: [kind for kind, logged, _at in log if logged == name] for name in ("g1", "g2")}
        assert attempts == {"g1": ["withdrew", "committed"], "g2": ["committed"]}
        for index, alias in enumerate(self._ALIASES):
            events = self._read_events(files[alias][2])
            (dequeue,) = [e for e in events if e["event"] == "DEQUEUE"]
            commits = [e for e in events if e["event"] == "COMMIT"]
            # g1 withdrew its entry once its stall budget, counted from its second cycle, ran out, before g2's could.
            assert dequeue["entry_id"] == entries["g1"][index]
            assert started + 90 <= dequeue["ts"] < started + 135
            # g2 committed the entry it joined with on its next poll; g1 committed a fresh one later.
            assert [e["caller"].split(":")[0] for e in commits][0] == entries["g2"][index]
            assert dequeue["ts"] <= commits[0]["ts"] <= dequeue["ts"] + POLL_PERIOD
            assert len(commits) == 2 and commits[1]["caller"].split(":")[0] not in entries["g1"]
            assert [e for e in events if e["event"] == "BUMP"] == []
            assert self._read_queue(files[alias][2]) == []
            assert self._live_locks(files[alias][2], clock.time()) == {}

    def test_a_member_heading_its_queue_behind_a_committed_lease_is_not_stalled_and_commits_once_the_lease_ends(
        self, tmp_path
    ) -> None:
        """Control: another caller committed every core of host-a for 150 s, longer than the group's 90 s stall budget,
        while host-b is free. The group's member on host-b is assembled, and its member on host-a heads host-a's queue
        waiting for that lock, which is ordinary progress: the group never withdraws, and commits both members once the
        lease ends."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        files = self._shared_hosts(tmp_path)
        group, wiring = self._group_over(tmp_path, "group", files, _FractionRng(0.0))
        holder = CoreLockManager(
            "host-a",
            total_physical_cores=8,
            collector=NoopMetricsCollector(),
            executor=_HelperExecutor(*files["host-a"]),
            host_locking_version=3,
        )
        collector = _cm_collector()

        with self._wired(clock, wiring), patch("random.uniform", return_value=0.0):
            # Enqueued by its first poll, committed by its second.
            assert holder.acquire(4, 2, timeout_seconds=150).status == AllocationStatus.QUEUED
            lease = holder.acquire(4, 2, timeout_seconds=150).lease
            assert lease is not None and lease.remote_expiry_epoch is not None
            group.soft_join_queue(collector, collective_ranks=self._WHOLE_HOST_RANKS, lnc_config=2)
            assert [e["entry_id"] for e in self._read_queue(files["host-a"][2])] == _member_entry_ids(group)[:1]
            with group.get_core_allocation(
                collector, collective_ranks=self._WHOLE_HOST_RANKS, lnc_config=2, timeout_seconds=600
            ):
                pass

        expiry = lease.remote_expiry_epoch
        assert expiry - _REALISTIC_EPOCH > 135
        for alias in self._ALIASES:
            events = self._read_events(files[alias][2])
            assert [e for e in events if e["event"] == "DEQUEUE"] == []
            (commit,) = [e for e in events if e["event"] == "COMMIT" and not e["caller"].startswith(holder.entry_id)]
            assert expiry <= commit["ts"] < expiry + POLL_PERIOD

    @pytest.mark.timeout(60)
    def test_a_rolled_back_members_release_that_runs_to_its_deadline_costs_no_queued_member_its_entry(
        self, tmp_path
    ) -> None:
        """a and b commit, and c's region is taken before its turn, so the round is rolled back. b's release, and the one
        sent again after the reconnect, each reach b's lock helper at once, which unlocks b's cores, but neither answer
        arrives before its deadline. Both members' releases are sent at once, each from its member's own thread, and
        while b's run to their deadlines c, which waits with its held entry, is polled once a poll period, so its entry
        is never dropped. Both committed members' cores are released together, b's release is counted as failed once,
        on the caller's collector although b is not the member that collector follows, and the next round commits all
        three."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        members = self._free_members(tmp_path, "host-a", "host-b", "host-c")
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b), (host_c, exec_c, locks_c) = members
        b = _HeldBack(
            exec_b,
            clock,
            lambda verb, _ready: verb == "release" and len(b.held_at) < 2,
            fail=True,
            once=False,
            reaches_helper=True,
        )
        c = _ReleasesHeld(exec_c, clock, b, after_seconds=LOCK_RPC_TIMEOUT_SECONDS)
        group = SshHostGroup((host_a, host_b, host_c), call_wait=_HeldCallsDoNotAnswer({1: b}))
        collector = _RecordingCollector()
        real_poll_a = host_a._poll_queue
        taken: list[float] = []

        def poll_a(*args: Any, ready: bool, **kwargs: Any) -> AllocationOutcome:
            outcome = real_poll_a(*args, ready=ready, **kwargs)
            if ready and outcome.status == AllocationStatus.ALLOCATED and not taken:
                # Another caller locks c's cores between c's wait and commit polls, so c misses this round.
                taken.append(clock.time())
                self._lock_every_core(locks_c, int(clock.time()) + 2 * POLL_PERIOD)
            return outcome

        with (
            self._wired(clock, [(host_a, exec_a), (host_b, b), (host_c, c)]),
            patch("random.uniform", return_value=0.0),
            patch.object(host_a, "_poll_queue", side_effect=poll_a),
        ):
            group.soft_join_queue(collector, collective_ranks=6, lnc_config=2)
            b.arm()
            with group.get_core_allocation(collector, collective_ranks=6, lnc_config=2, timeout_seconds=600):
                pass

        events = {path: self._read_events(path) for path in (locks_a, locks_b, locks_c)}
        assert taken
        assert [self._event_names(locks_c).count(event) for event in ("PRUNE", "ENQUEUE")] == [0, 1]
        assert c.polled_while_held[-1] - b.held_at[0] >= 2 * LOCK_RPC_TIMEOUT_SECONDS
        assert len(c.polled_while_held) >= 2 * LOCK_RPC_TIMEOUT_SECONDS // (2 * (POLL_PERIOD + POLL_JITTER_MAX))
        # The rolled-back members' releases reached their lock helpers together, each unlocking what its commit locked.
        released_a, released_b = (
            [e for e in events[path] if e["event"] == "RELEASE"][0] for path in (locks_a, locks_b)
        )
        committed_a, committed_b = (
            [e for e in events[path] if e["event"] == "COMMIT"][0] for path in (locks_a, locks_b)
        )
        assert abs(released_a["ts"] - released_b["ts"]) < POLL_PERIOD
        assert (released_a["cores"], released_b["cores"]) == (committed_a["cores"], committed_b["cores"])
        assert _recorded(collector, MetricName.GROUP_COMMIT_ROLLBACK_COUNT) == [1]
        assert _recorded(collector, MetricName.CORE_LOCK_RELEASE_FAILED_COUNT) == [1]
        for path in (locks_a, locks_b, locks_c):
            assert self._event_names(path).count("COMMIT") == (2 if path != locks_c else 1)
            assert self._read_queue(path) == []
            assert self._live_locks(path, clock.time()) == {}

    @pytest.mark.timeout(60)
    def test_a_rollback_release_an_interrupt_left_in_flight_is_waited_for_before_the_allocation_ends(
        self, tmp_path
    ) -> None:
        """b's region is taken before its turn, so the round is rolled back, and an interrupt reaches the allocating
        thread while a's release is held back, to go on half a second later. The allocation waits for that release, so
        a's cores are unlocked by the time the interrupt propagates; a is released once more, which unlocks nothing,
        and neither member keeps a queue entry."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        (host_a, exec_a, locks_a), (host_b, exec_b, locks_b) = self._free_members(tmp_path, "host-a", "host-b")
        held = _HeldBack(exec_a, clock, lambda verb, _ready: verb == "release", fail=False, once=True)
        coordinator = threading.current_thread()
        real_poll_a = host_a._poll_queue
        taken: list[float] = []

        def poll_a(*args: Any, ready: bool, **kwargs: Any) -> AllocationOutcome:
            outcome = real_poll_a(*args, ready=ready, **kwargs)
            if ready and outcome.status == AllocationStatus.ALLOCATED and not taken:
                # Another caller locks b's cores between b's wait and commit polls, so b misses this round.
                taken.append(clock.time())
                self._lock_every_core(locks_b, int(clock.time()) + 2 * POLL_PERIOD)
            return outcome

        def sleep(seconds: float) -> None:
            if threading.current_thread() is coordinator and held.holding() is not None:
                threading.Timer(0.5, held.release).start()
                raise KeyboardInterrupt
            clock.sleep(seconds)

        group = SshHostGroup((host_a, host_b), call_wait=_HeldCallsDoNotAnswer({0: held}))
        collector = _RecordingCollector()
        with (
            self._wired(clock, [(host_a, held), (host_b, exec_b)]),
            patch("time.sleep", sleep),
            patch("random.uniform", return_value=0.0),
            patch.object(host_a, "_poll_queue", side_effect=poll_a),
        ):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            held.arm()
            with pytest.raises(KeyboardInterrupt):
                with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=600):
                    raise pytest.fail.Exception("body must not run")
            released = [e["cores"] for e in self._read_events(locks_a) if e["event"] == "RELEASE"]

        (commit_a,) = [e for e in self._read_events(locks_a) if e["event"] == "COMMIT"]
        assert taken
        assert released == [commit_a["cores"], []]
        assert self._live_locks(locks_a, clock.time()) == {}
        assert "COMMIT" not in self._event_names(locks_b)
        for path in (locks_a, locks_b):
            assert self._read_queue(path) == []


def _member_entry_ids(group: SshHostGroup) -> list[str]:
    """The queue entry id of each of ``group``'s members, in rank order."""
    managers = [member._core_lock_manager for member in group.hosts]
    assert all(manager is not None for manager in managers)
    return [manager.entry_id for manager in managers if manager is not None]


# Taken before any test patches time.sleep.
_REAL_SLEEP = time.sleep


class _LockstepClock(_FakeClock):
    """A fake clock that runs its participants, the workers ``run`` is given, one at a time, each until it sleeps, in the
    order they are due to wake: a participant's sleep hands over to the one due first and moves the time on to when it
    is due, so concurrent allocations interleave deterministically on one clock. Any other thread, as a member's poll
    thread, reads the same time, and its sleeps are short real ones that move nothing."""

    _GIVE_UP_SECONDS = 120.0

    def __init__(self, start: float) -> None:
        super().__init__(start)
        self._turns = threading.Condition()
        # (time due, order of the hand-over, participant)
        self._due: list[tuple[float, int, int]] = []
        self._order = 0
        self._running: int | None = None
        self._participants: dict[int, int] = {}

    def sleep(self, dt: float) -> None:
        participant = self._participants.get(threading.get_ident())
        if participant is None:
            _REAL_SLEEP(min(max(dt, 0.0), 0.01))
            return
        with self._turns:
            self._due_at(participant, self.t + max(dt, 0.0))
            self._hand_over()
            self._await_turn(participant)

    def run(self, workers: Sequence[Callable[[], Any]]) -> list[Any]:
        """Run each of ``workers`` as a participant, every one due now; return what each returned, or raised, in order."""
        results: list[Any] = [None] * len(workers)

        def participate(participant: int, worker: Callable[[], Any]) -> None:
            with self._turns:
                self._participants[threading.get_ident()] = participant
                self._await_turn(participant)
            try:
                results[participant] = worker()
            except BaseException as e:  # noqa: BLE001
                results[participant] = e
            finally:
                with self._turns:
                    del self._participants[threading.get_ident()]
                    self._hand_over()

        with self._turns:
            for participant in range(len(workers)):
                self._due_at(participant, self.t)
        threads = [threading.Thread(target=participate, args=item, daemon=True) for item in enumerate(workers)]
        for thread in threads:
            thread.start()
        with self._turns:
            self._hand_over()
        for thread in threads:
            thread.join(timeout=300)
            assert not thread.is_alive(), "a participant of the lockstep clock did not finish"
        return results

    def _due_at(self, participant: int, at: float) -> None:
        heapq.heappush(self._due, (at, self._order, participant))
        self._order += 1

    def _hand_over(self) -> None:
        """Give the turn to the participant due first, moving the time on to when it is due."""
        self._running = None
        if self._due:
            at, _order, self._running = heapq.heappop(self._due)
            self.t = max(self.t, at)
        self._turns.notify_all()

    def _await_turn(self, participant: int) -> None:
        give_up = time.monotonic() + self._GIVE_UP_SECONDS
        while self._running != participant:
            if not self._turns.wait(timeout=1.0) and time.monotonic() > give_up:
                raise RuntimeError("the lockstep clock stalled")


class TestSshHostGroupMemberCollectorsAndConcurrency:
    """Per-member collectors, rollback accounting and concurrent wait-phase polls."""

    @staticmethod
    def _group(*members):
        return host_management.SshHostGroup(tuple(members))

    @staticmethod
    def _collectors(mock_method) -> list:
        return [c.args[0] for c in mock_method.call_args_list]

    def test_primary_gets_caller_collector_and_others_one_stable_discarding_collector(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        c = _alloc_member("c", events, wait=[_ASSEMBLED], commit=[_allocated([4, 5])])
        collector = _cm_collector()
        group = self._group(a, b, c)
        group.soft_join_queue(collector, collective_ranks=3, lnc_config=2)
        with group.get_core_allocation(collector, collective_ranks=3, lnc_config=2):
            pass
        member_collectors = []
        for member in (b, c):
            used = {
                id(x)
                for method in (
                    member._check_patience,
                    member._join_queue,
                    member._ensure_core_lock_manager,
                    member._poll_queue,
                )
                for x in self._collectors(method)
            }
            assert len(used) == 1
            (member_collector,) = {
                x for method in (member._check_patience, member._poll_queue) for x in self._collectors(method)
            }
            assert member_collector is not collector
            assert isinstance(member_collector, NoopMetricsCollector)
            assert member_collector.test_name == collector.test_name
            member_collectors.append(member_collector)
        assert member_collectors[0] is not member_collectors[1]
        for method in (a._check_patience, a._join_queue, a._ensure_core_lock_manager, a._poll_queue, a._release_cores):
            assert all(x is collector for x in self._collectors(method))
        # Release failures are recorded on the caller's collector for every member.
        for member in (b, c):
            assert all(x is collector for x in self._collectors(member._release_cores))

    def test_records_member_max_lock_signal_counts_once_per_allocation(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_ASSEMBLED, _allocated([2, 3])])
        c = _alloc_member("c", events, wait=[_ASSEMBLED], commit=[_allocated([4, 5])])
        a._lock_signal_counts.return_value = (1, 0)
        b._lock_signal_counts.return_value = (3, 0)
        c._lock_signal_counts.side_effect = lambda: events.append(("counts", "c")) or (0, 2)
        collector = _cm_collector()
        with self._group(a, b, c).get_core_allocation(collector, collective_ranks=3, lnc_config=2):
            pass
        recorded = [
            call.args
            for call in collector.record_metric.call_args_list
            if call.args[0] in (MetricName.GROUP_MEMBER_MAX_BUMP_COUNT, MetricName.GROUP_MEMBER_MAX_REENQUEUE_COUNT)
        ]
        assert recorded == [
            (MetricName.GROUP_MEMBER_MAX_BUMP_COUNT, 3, "Count"),
            (MetricName.GROUP_MEMBER_MAX_REENQUEUE_COUNT, 2, "Count"),
        ]
        # Read while every member still holds its cores, before any end-of-attempt release.
        counts_at = events.index(("counts", "c"))
        final_releases = [i for i, e in enumerate(events) if e[0] == "release"][-3:]
        assert all(counts_at < i for i in final_releases)

    def test_failed_allocation_records_no_member_max_counts(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_non_retryable_lock_error()])
        collector = _cm_collector()
        with pytest.raises(LockAcquisitionError):
            with self._group(a, b).get_core_allocation(collector, collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        names = [c.args[0] for c in collector.record_metric.call_args_list]
        assert MetricName.GROUP_MEMBER_MAX_BUMP_COUNT not in names
        assert MetricName.GROUP_MEMBER_MAX_REENQUEUE_COUNT not in names

    def test_prepare_host_times_the_group_preparation_once(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        a.prepare_host.side_effect = _recording_prepare("a", events)
        b.prepare_host.side_effect = _recording_prepare("b", events)
        collector = _cm_collector()
        with self._group(a, b).prepare_host("/local/dir", collector):
            pass
        timers = [c.args[0] for c in collector.timer.call_args_list]
        assert timers.count(MetricName.GROUP_PREPARE_TIME) == 1

    def test_new_caller_collector_gets_new_member_collectors(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        group = self._group(a, b)
        first, second = _cm_collector(), _cm_collector()
        second.test_name = "other-test"
        group.soft_join_queue(first, collective_ranks=2, lnc_config=2)
        group.soft_join_queue(second, collective_ranks=2, lnc_config=2)
        first_b, second_b = self._collectors(b._check_patience)
        assert first_b is not second_b
        assert first_b is not first and second_b is not second
        assert self._collectors(a._check_patience) == [first, second]
        assert second_b.test_name == "other-test"

    def test_prepare_host_passes_caller_collector_only_to_primary(self) -> None:
        events: list = []
        a = _fake_member("a", events)
        b = _fake_member("b", events)
        a.prepare_host.side_effect = _recording_prepare("a", events)
        b.prepare_host.side_effect = _recording_prepare("b", events)
        collector = _cm_collector()
        group = self._group(a, b)
        with group.prepare_host("/local/dir", collector):
            pass
        group.soft_join_queue(collector, collective_ranks=2, lnc_config=2)
        assert a.prepare_host.call_args.args[1] is collector
        b_collector = b.prepare_host.call_args.args[1]
        assert b_collector is not collector
        assert isinstance(b_collector, NoopMetricsCollector)
        assert b._check_patience.call_args.args[0] is b_collector

    def test_a_run_that_failed_on_the_group_releases_every_members_cores_as_an_unclean_exit(self, group_clock) -> None:
        """The holder clears clean_exit on the group allocation when its run failed; every member's release reports it,
        so each host drops the cores' staged lnc history and the next holder resets them."""
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_allocated([2, 3])])
        collector = _cm_collector()
        with self._group(a, b).get_core_allocation(collector, collective_ranks=2, lnc_config=2) as allocation:
            allocation.clean_exit = False
        assert a._release_cores.call_args_list == [call(collector, [0, 1], clean_exit=False)]
        assert b._release_cores.call_args_list == [call(collector, [2, 3], clean_exit=False)]

    def test_missed_commit_records_one_rollback_and_keeps_the_attempt(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[_ASSEMBLED, _ASSEMBLED, _allocated([2, 3])])
        collector = _cm_collector()
        with self._group(a, b).get_core_allocation(collector, collective_ranks=2, lnc_config=2):
            pass
        rollbacks = [
            c.args[1:]
            for c in collector.record_metric.call_args_list
            if c.args[0] == MetricName.GROUP_COMMIT_ROLLBACK_COUNT
        ]
        assert rollbacks == [(1.0, "Count")] * 2
        # Each rollback releases a's cores and keeps its manager; only the release after the body ends the attempt.
        assert a._release.call_args_list == [call([0, 1])] * 2
        assert a._release_cores.call_args_list == [call(collector, [0, 1], clean_exit=True)]
        assert b._release_cores.call_args_list == [call(collector, [2, 3], clean_exit=True)]

    def test_retryable_error_after_partial_commit_records_one_rollback(self, group_clock) -> None:
        events = group_clock
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[LockAcquisitionError("ssh blip"), _allocated([2, 3])])
        collector = _cm_collector()
        with self._group(a, b).get_core_allocation(collector, collective_ranks=2, lnc_config=2):
            pass
        rollbacks = [
            c for c in collector.record_metric.call_args_list if c.args[0] == MetricName.GROUP_COMMIT_ROLLBACK_COUNT
        ]
        assert len(rollbacks) == 1
        assert a._release.call_args_list == [call([0, 1])]
        assert a._release_cores.call_args_list == [call(collector, [0, 1], clean_exit=True)]

    def test_abandon_after_partial_commit_ends_the_attempt(self, group_clock) -> None:
        events = group_clock
        error = LockAcquisitionError("corrupt lock state")
        error.retryable = False
        a = _alloc_member("a", events, wait=[_ASSEMBLED], commit=[_allocated([0, 1])])
        b = _alloc_member("b", events, wait=[_ASSEMBLED], commit=[error])
        with pytest.raises(LockAcquisitionError):
            with self._group(a, b).get_core_allocation(_cm_collector(), collective_ranks=2, lnc_config=2):
                raise pytest.fail.Exception("body must not run")
        # Released as the attempt ends, not as a rollback, which would keep its manager.
        a._release_cores.assert_called_once()
        a._release.assert_not_called()

    def test_wait_phase_polls_members_concurrently(self, group_clock) -> None:
        events = group_clock
        members = [
            _alloc_member(alias, events, wait=[_ASSEMBLED], commit=[_allocated([2 * i, 2 * i + 1])])
            for i, alias in enumerate(("a", "b", "c"))
        ]
        barrier = threading.Barrier(len(members), timeout=5)
        for member in members:
            scripted = member._poll_queue.side_effect

            def _poll(*args, _scripted=scripted, **kwargs):
                if not kwargs["ready"]:
                    # Sequential polls would block here and break the barrier.
                    barrier.wait()
                return _scripted(*args, **kwargs)

            member._poll_queue.side_effect = _poll
        with self._group(*members).get_core_allocation(_cm_collector(), collective_ranks=3, lnc_config=2) as allocation:
            assert [m.host_id for m in allocation.member_allocations] == ["a", "b", "c"]
        assert [e[1] for e in _polls(events, ready=True)] == ["a", "b", "c"]


from typing import cast  # noqa: E402


def _neuron_ls_stdout(num_devices: int = 8, ultraserver: dict | None = None) -> str:
    """neuron-ls JSON for ``num_devices`` 4-core lnc2 devices (8 physical cores each). With
    ``ultraserver`` it is the instance-level format carrying that deployment, else the legacy
    flat device list."""
    base = {k: v for k, v in json.loads(SAMPLE_NEURON_LS_OUTPUT)[0].items() if k != "instance_type"}
    devices = [{**base, "neuron_device": i, "nc_count": 4, "neuroncore_ids": [0, 1, 2, 3]} for i in range(num_devices)]
    if ultraserver is None:
        return json.dumps([{**device, "instance_type": "trn2.48xlarge"} for device in devices])
    return json.dumps(
        {"instance_info": {"instance_type": "trn2.48xlarge", "ultraserver_info": ultraserver}, "devices": devices}
    )


def _neuron_ls_host(tmp_path, alias: str, stdout: str | None = None, error: Exception | None = None) -> SshHost:
    """A real SshHost whose only remote call, the neuron-ls RPC, is faked."""
    host = _make_ssh_host(tmp_path, ssh_alias=alias)
    host._total_physical_cores = None  # computed from the faked neuron-ls report
    rpc = (
        MagicMock(side_effect=error)
        if error is not None
        else MagicMock(return_value=MagicMock(failed=False, stdout=stdout))
    )
    host.__run_with_retry__ = rpc
    return host


def _rpc(host: SshHost) -> MagicMock:
    """The faked neuron-ls RPC installed by ``_neuron_ls_host``."""
    return cast(MagicMock, host.__run_with_retry__)


def _store_rows(manager: HostManager) -> list[HostRecord]:
    state = manager.state_store.read()
    assert state is not None
    return state.hosts


def _deployment(rank: int, size: int = 4, deployment_id: str = "dep-1") -> dict:
    return {"ultraserver_id": deployment_id, "ultraserver_size": size, "ultraserver_instance_index": rank}


class TestSshHostNeuronLsReport:
    """One cached neuron-ls report serves devices, core count and probed identity alike."""

    def test_structured_report_is_fetched_once_and_carries_the_deployment(self, tmp_path):
        host = _neuron_ls_host(tmp_path, "h1", _neuron_ls_stdout(ultraserver=_deployment(rank=2)))
        assert len(host.get_neuron_device_info()) == 8
        identity = host.probe_identity(Platforms.TRN2)
        assert identity == ResolvedHost(
            ssh_host="h1",
            host_type=Platforms.TRN2,
            num_physical_cores=64,
            logical_host_id="dep-1",
            logical_host_rank=2,
            logical_host_size=4,
        )
        assert host.get_total_physical_cores() == 64
        assert len(host.get_neuron_device_info()) == 8
        _rpc(host).assert_called_once()

    def test_legacy_flat_report_probes_as_single_node(self, tmp_path):
        host = _neuron_ls_host(tmp_path, "h1", SAMPLE_NEURON_LS_OUTPUT)
        assert [d.neuron_device for d in host.get_neuron_device_info()] == [0]
        assert host.probe_identity(Platforms.TRN2) == ResolvedHost("h1", Platforms.TRN2, num_physical_cores=4)
        _rpc(host).assert_called_once()

    @pytest.mark.parametrize("ultraserver", [None, _deployment(rank=0)])
    def test_instance_type_is_reported_in_either_format(self, tmp_path, ultraserver):
        host = _neuron_ls_host(tmp_path, "h1", _neuron_ls_stdout(ultraserver=ultraserver))
        assert host.get_instance_type() == "trn2.48xlarge"

    def test_device_list_is_a_copy_of_the_cache(self, tmp_path):
        host = _neuron_ls_host(tmp_path, "h1", SAMPLE_NEURON_LS_OUTPUT)
        host.get_neuron_device_info().clear()
        assert len(host.get_neuron_device_info()) == 1

    def test_failed_rpc_is_not_cached(self, tmp_path):
        host = _neuron_ls_host(tmp_path, "h1")
        host.__run_with_retry__ = MagicMock(
            side_effect=[MagicMock(failed=True, stdout=""), MagicMock(failed=False, stdout=SAMPLE_NEURON_LS_OUTPUT)]
        )
        with pytest.raises(RemoteExecutionException):
            host.get_neuron_device_info()
        assert host.probe_identity(Platforms.TRN2).num_physical_cores == 4
        assert _rpc(host).call_count == 2

    def test_group_has_no_single_identity(self, tmp_path):
        group = SshHostGroup((_neuron_ls_host(tmp_path, "a"), _neuron_ls_host(tmp_path, "b")))
        with pytest.raises(NotImplementedError):
            group.probe_identity(Platforms.TRN2)


class TestPlainTargetProbe:
    """HostManager.probe_and_record_capacity on plain SSH targets persists what neuron-ls reports."""

    @staticmethod
    def _manager(tmp_path, rows: list[HostRecord], hosts: list[SshHost]) -> HostManager:
        store = HostStateStore(str(tmp_path / "state"))
        store._update(lambda s: HostState(hosts=list(rows)))
        manager = HostManager(
            state_store=store,
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )
        # Pre-built fake-SSH hosts so _get_host never opens a connection.
        manager.target_hosts.update({host.get_host_id(): host for host in hosts})
        return manager

    @staticmethod
    def _rows(*aliases: str) -> list[HostRecord]:
        return [HostRecord(resolved=ResolvedHost(alias, Platforms.TRN2)) for alias in aliases]

    def test_four_member_deployment_is_claimed_as_one_group(self, tmp_path):
        # Aliases listed out of rank order: membership and order come from neuron-ls, not names.
        ranks = {"node-c": 2, "node-a": 0, "node-d": 3, "node-b": 1}
        hosts = [
            _neuron_ls_host(tmp_path, alias, _neuron_ls_stdout(ultraserver=_deployment(rank)))
            for alias, rank in ranks.items()
        ]
        # The host source recorded each collective address; the probe does not report one and keeps it.
        rows = [
            HostRecord(resolved=ResolvedHost(alias, Platforms.TRN2, collective_address=f"10.0.0.{rank}"))
            for alias, rank in ranks.items()
        ]
        manager = self._manager(tmp_path, rows, hosts)

        manager.probe_and_record_capacity(list(ranks))

        # 128 ranks at LNC2 take every physical core of the four 64-core hosts.
        unit = manager._claim_unit(Platforms.TRN2, 256, lnc_config=2)
        assert isinstance(unit, HostGroup)
        assert unit.member_ids == ("node-a", "node-b", "node-c", "node-d")
        target = manager._get_target(unit)
        assert isinstance(target, SshHostGroup)
        assert [member.get_host_id() for member in target.hosts] == ["node-a", "node-b", "node-c", "node-d"]
        assert all(member is manager.target_hosts[member.get_host_id()] for member in target.hosts)
        for host in hosts:
            _rpc(host).assert_called_once()

    def test_failed_probe_keeps_known_state_and_others_are_recorded(self, tmp_path):
        known = HostRecord(
            resolved=ResolvedHost("bad", Platforms.TRN2, 64, "dep-1", 1, 2), work_queue_depth=3, available=True
        )
        rows = [known, *self._rows("good")]
        hosts = [
            _neuron_ls_host(tmp_path, "bad", error=OSError("unreachable")),
            _neuron_ls_host(tmp_path, "good", _neuron_ls_stdout(ultraserver=_deployment(0, size=2))),
        ]
        manager = self._manager(tmp_path, rows, hosts)

        manager.probe_and_record_capacity(["bad", "good"])

        by_alias = {rec.resolved.ssh_host: rec for rec in _store_rows(manager)}
        assert by_alias["bad"] == known
        assert by_alias["good"].resolved == ResolvedHost("good", Platforms.TRN2, 64, "dep-1", 0, 2)

    def test_legacy_report_keeps_a_known_deployment(self, tmp_path):
        known = HostRecord(resolved=ResolvedHost("h1", Platforms.TRN2, 32, "dep-1", 0, 2), work_queue_depth=5)
        manager = self._manager(tmp_path, [known], [_neuron_ls_host(tmp_path, "h1", _neuron_ls_stdout())])

        manager.probe_and_record_capacity(["h1"])

        rec = _store_rows(manager)[0]
        assert rec.resolved == ResolvedHost("h1", Platforms.TRN2, 64, "dep-1", 0, 2)
        assert (rec.available, rec.work_queue_depth) == (True, 5)

    def test_single_node_hosts_stay_single(self, tmp_path):
        hosts = [_neuron_ls_host(tmp_path, alias, _neuron_ls_stdout()) for alias in ("h1", "h2")]
        manager = self._manager(tmp_path, self._rows("h1", "h2"), hosts)

        manager.probe_and_record_capacity(["h1", "h2"])

        assert [rec.resolved for rec in _store_rows(manager)] == [
            ResolvedHost("h1", Platforms.TRN2, 64),
            ResolvedHost("h2", Platforms.TRN2, 64),
        ]

    def test_host_whose_neuron_ls_prints_leading_warnings_gets_its_real_core_count(self, tmp_path):
        # A newer neuron-ls can print warning lines, with CRLF ends, ahead of its JSON. Read strictly,
        # the probe fails and the host keeps its unknown (0-core) row: ineligible, with only a log line.
        stdout = (
            "WARNING: sonic/ast only supports (go1.17~1.26 and amd64 CPU) or (go1.20~1.26 and arm64 CPU), "
            "but your environment is ...\r\n"
            + _neuron_ls_stdout(ultraserver=_deployment(1, size=2)).replace("}, ", "},\r\n")
            + "\r\n"
        )
        manager = self._manager(tmp_path, self._rows("h1"), [_neuron_ls_host(tmp_path, "h1", stdout)])

        manager.probe_and_record_capacity(["h1"])

        assert _store_rows(manager)[0].resolved == ResolvedHost("h1", Platforms.TRN2, 64, "dep-1", 1, 2)

    def test_alias_without_a_row_is_neither_probed_nor_added(self, tmp_path):
        host = _neuron_ls_host(tmp_path, "h1", _neuron_ls_stdout())
        manager = self._manager(tmp_path, self._rows("h1"), [host])

        manager.probe_and_record_capacity(["h1", "ghost"])

        assert "ghost" not in manager.target_hosts
        assert [rec.resolved.ssh_host for rec in _store_rows(manager)] == ["h1"]


def _with_facts(rows: list[HostRecord], *aliases: str, **changes: object) -> list[HostRecord]:
    """``rows`` with the recorded facts of hosts ``aliases`` (every host when none is named) changed."""
    return [
        replace(rec, resolved=replace(rec.resolved, **changes))
        if not aliases or rec.resolved.ssh_host in aliases
        else rec
        for rec in rows
    ]


class TestClaimedPlacementBinding:
    """A group target is bound to the deployment facts the host state recorded when it was claimed. A refresh of
    the state after the claim reaches only later claims, and a member connection's own neuron-ls report never
    stands in for the recorded facts."""

    # 128 ranks at LNC2 take every physical core of four 64-core hosts.
    RANKS = 128
    LNC = 2
    CORES = 256
    ALIASES = ("node-a", "node-b", "node-c", "node-d")

    @classmethod
    def _rows(cls, address_of: Callable[[int], str] = lambda rank: f"10.0.0.{rank}") -> list[HostRecord]:
        """Rows of the complete four-host deployment dep-1 of 64-core hosts, listed out of rank order. Host
        ``ALIASES[k]`` holds rank k at collective address ``address_of(k)``."""
        rows = [
            HostRecord(
                resolved=ResolvedHost(
                    ssh_host=alias,
                    host_type=Platforms.TRN2,
                    num_physical_cores=64,
                    logical_host_id="dep-1",
                    logical_host_rank=rank,
                    logical_host_size=4,
                    collective_address=address_of(rank),
                )
            )
            for rank, alias in enumerate(cls.ALIASES)
        ]
        return [rows[2], rows[0], rows[3], rows[1]]

    @staticmethod
    def _placement(*members: tuple[str, str], deployment_id: str = "dep-1") -> ClaimedDeployment:
        """The placement of 64-core ``(alias, collective address)`` hosts holding ranks 0, 1, ... in order."""
        return ClaimedDeployment(
            deployment_id,
            tuple(ClaimedMember(alias, rank, 64, address) for rank, (alias, address) in enumerate(members)),
        )

    @staticmethod
    def _group(rows: list[HostRecord]) -> HostGroup:
        """The group ``rows`` form, ordered by rank like a claimed one."""
        return HostGroup(members=tuple(sorted(rows, key=lambda rec: rec.resolved.logical_host_rank or 0)))

    def _claim_target(self, manager: HostManager) -> SshHostGroup:
        """Claim the whole deployment and return the group target bound to that claim."""
        target = manager._get_target(manager._claim_unit(Platforms.TRN2, self.CORES, lnc_config=self.LNC))
        assert isinstance(target, SshHostGroup)
        return target

    @pytest.mark.parametrize(
        "address_of",
        [
            pytest.param(lambda rank: f"10.0.0.{rank}", id="ipv4"),
            # Kept as recorded, without the brackets an endpoint needs around an IPv6 literal.
            pytest.param(lambda rank: f"fd00::{rank + 1}", id="ipv6"),
        ],
    )
    def test_group_target_is_bound_to_the_facts_recorded_for_its_claim(self, tmp_path, address_of):
        # Binding asks the hosts nothing: every neuron-ls probe of theirs would fail.
        hosts = [_neuron_ls_host(tmp_path, alias, error=OSError("unreachable")) for alias in self.ALIASES]
        manager = TestPlainTargetProbe._manager(tmp_path, self._rows(address_of), hosts)

        unit = manager._claim_unit(Platforms.TRN2, self.CORES, lnc_config=self.LNC)
        target = manager._get_target(unit)

        assert isinstance(target, SshHostGroup)
        assert target.placement == self._placement(*((alias, address_of(k)) for k, alias in enumerate(self.ALIASES)))
        assert target.require_placement().root == ClaimedMember("node-a", 0, 64, address_of(0))
        # The target runs on exactly the hosts the claim reserved, which are the ones released.
        assert target.require_placement().member_ids == unit.member_ids
        assert tuple(member.get_host_id() for member in target.hosts) == unit.member_ids

    def test_a_cached_neuron_ls_report_does_not_override_the_claimed_placement(self, tmp_path):
        # Probing records deployment dep-1 in alias order, and each connection caches the report it was probed with.
        hosts = [
            _neuron_ls_host(tmp_path, alias, _neuron_ls_stdout(ultraserver=_deployment(rank)))
            for rank, alias in enumerate(self.ALIASES)
        ]
        rows = [
            HostRecord(resolved=ResolvedHost(alias, Platforms.TRN2, collective_address=f"10.0.0.{rank}"))
            for rank, alias in enumerate(self.ALIASES)
        ]
        manager = TestPlainTargetProbe._manager(tmp_path, rows, hosts)
        manager.probe_and_record_capacity(list(self.ALIASES))
        # The hosts are then recorded as deployment dep-2 in the reverse rank order, which the cached reports predate.
        manager.state_store.record_probed_hosts(
            [ResolvedHost(alias, Platforms.TRN2, 64, "dep-2", 3 - rank, 4) for rank, alias in enumerate(self.ALIASES)]
        )

        target = self._claim_target(manager)

        assert target.placement == self._placement(
            ("node-d", "10.0.0.3"),
            ("node-c", "10.0.0.2"),
            ("node-b", "10.0.0.1"),
            ("node-a", "10.0.0.0"),
            deployment_id="dep-2",
        )
        assert [member.get_host_id() for member in target.hosts] == ["node-d", "node-c", "node-b", "node-a"]
        # The reused connections still report the deployment they were first probed with.
        assert [member.probe_identity(Platforms.TRN2).logical_host_rank for member in target.hosts] == [3, 2, 1, 0]

    def test_a_refresh_during_an_attempt_reaches_only_the_next_claim(self, tmp_path):
        hosts = [_make_ssh_host(tmp_path, ssh_alias=alias) for alias in self.ALIASES]
        manager = TestPlainTargetProbe._manager(tmp_path, self._rows(), hosts)
        claimed = self._placement(*((alias, f"10.0.0.{k}") for k, alias in enumerate(self.ALIASES)))
        # A refresh records node-b and node-d at each other's ranks while an attempt holds the deployment.
        refresh = [
            ResolvedHost("node-b", Platforms.TRN2, 64, "dep-1", 3, 4),
            ResolvedHost("node-d", Platforms.TRN2, 64, "dep-1", 1, 4),
        ]

        attempts = manager.get_host_assignment_with_retry(Platforms.TRN2, NoopMetricsCollector(), self.RANKS, self.LNC)
        with closing(attempts):
            for attempt in attempts:
                with attempt as target:
                    assert isinstance(target, SshHostGroup)
                    assert target.placement == claimed
                    manager.state_store.record_probed_hosts(refresh)
                    assert target.placement == claimed

        # The attempt released exactly the hosts it claimed.
        assert {rec.resolved.ssh_host: rec.work_queue_depth for rec in _store_rows(manager)} == dict.fromkeys(
            self.ALIASES, 0
        )
        later = self._claim_target(manager).require_placement()
        assert later == self._placement(
            ("node-a", "10.0.0.0"), ("node-d", "10.0.0.3"), ("node-c", "10.0.0.2"), ("node-b", "10.0.0.1")
        )
        assert later.fingerprint != claimed.fingerprint

    @pytest.mark.parametrize(
        ("change", "is_recorded_fact"),
        [
            pytest.param(lambda rows: _with_facts(rows, "node-c", collective_address="10.0.9.9"), True, id="address"),
            pytest.param(lambda rows: _with_facts(rows, "node-b", num_physical_cores=128), True, id="physical_cores"),
            pytest.param(
                lambda rows: _with_facts(
                    _with_facts(rows, "node-b", logical_host_rank=3), "node-d", logical_host_rank=1
                ),
                True,
                id="ranks",
            ),
            pytest.param(lambda rows: _with_facts(rows, "node-d", ssh_host="node-e"), True, id="member"),
            pytest.param(lambda rows: _with_facts(rows, logical_host_id="dep-2"), True, id="deployment_id"),
            pytest.param(lambda rows: [replace(rec, work_queue_depth=256) for rec in rows], False, id="queue_depth"),
            pytest.param(lambda rows: [replace(rec, available=False) for rec in rows], False, id="availability"),
        ],
    )
    def test_fingerprint_changes_exactly_when_a_recorded_fact_changes(self, change, is_recorded_fact):
        recorded = self._group(self._rows()).claimed_deployment().fingerprint
        changed = self._group(change(self._rows())).claimed_deployment().fingerprint
        assert (changed != recorded) is is_recorded_fact

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            pytest.param(
                lambda rows: _with_facts(rows, "node-c", collective_address=None),
                "node-c of deployment dep-1 records no rank or no collective address",
                id="unaddressed_host",
            ),
            pytest.param(
                lambda rows: _with_facts(rows, "node-c", collective_address="10.0.0.3; reboot"),
                "node-c records collective address '10.0.0.3; reboot', which is not an IP address or host name",
                id="address_that_names_no_peer",
            ),
            pytest.param(
                lambda rows: _with_facts(rows, "node-c", logical_host_rank=None),
                "node-c of deployment dep-1 records no rank or no collective address",
                id="unranked_host",
            ),
            pytest.param(
                lambda rows: [rec for rec in rows if rec.resolved.ssh_host != "node-b"],
                "dep-1 records 4 hosts, but the group has 3",
                id="missing_host",
            ),
            pytest.param(
                lambda rows: _with_facts(rows, "node-d", logical_host_size=8),
                "dep-1 records differing host counts, but the group has 4",
                id="differing_sizes",
            ),
            pytest.param(
                lambda rows: _with_facts(rows, "node-d", logical_host_id="dep-2"),
                "do not record one multi-node deployment",
                id="two_deployments",
            ),
            pytest.param(
                lambda rows: _with_facts(rows, "node-b", logical_host_rank=2),
                r"by rank from 0, got ranks \[0, 2, 2, 3\]",
                id="repeated_rank",
            ),
        ],
    )
    def test_only_a_wholly_recorded_deployment_has_a_placement(self, change, reason):
        with pytest.raises(ValueError, match=reason):
            self._group(change(self._rows())).claimed_deployment()

    def test_a_group_is_bound_only_to_a_placement_of_its_members_in_rank_order(self, tmp_path):
        placement = self._group(self._rows()).claimed_deployment()
        swapped = tuple(_make_ssh_host(tmp_path, ssh_alias=alias) for alias in ("node-b", "node-a", "node-c", "node-d"))
        with pytest.raises(ValueError, match="not the hosts of deployment dep-1 in rank order"):
            SshHostGroup(swapped, placement=placement)

    def test_a_group_built_without_a_claim_has_no_placement(self, tmp_path):
        group = SshHostGroup(tuple(_make_ssh_host(tmp_path, ssh_alias=alias) for alias in self.ALIASES))
        assert group.placement is None
        with pytest.raises(RuntimeError, match="without a claimed placement"):
            group.require_placement()


def _rejected(reason: str) -> Callable[[SshHostGroup], None]:
    """An attempt that finds its claimed deployment unable to run the request, as the orchestrator's architecture check
    does: it raises for the deployment as it was claimed."""

    def attempt(target: SshHostGroup) -> None:
        raise DeploymentIncompatibleError(target.get_host_id(), target.require_placement().fingerprint, reason)

    return attempt


def _busy(target: SshHostGroup) -> None:
    """An attempt whose deployment's core queue is too long to wait in."""
    raise QueuePatienceRotation("queue ETA exceeds patience")


def _completes(target: SshHostGroup) -> None:
    """An attempt that runs to completion."""


class TestDeploymentRejectedForTheRequest:
    """A multi-node deployment that the caller finds unable to run the request once claimed raises
    ``DeploymentIncompatibleError``. The retry loop then rules it out for that request alone, and only while the host
    state records it with the facts it was claimed with: its hosts stay available, resetting the busy set does not bring
    it back, and once every deployment is ruled out the request fails at once with each deployment's reason."""

    RANKS = TestSizeBasedHostRouting.GROUP_RANKS
    LNC = TestSizeBasedHostRouting.GROUP_LNC
    # The retry loop's back-off after a patience rotation; ruling a deployment out does not wait at all.
    BACKOFF_SECONDS = 5.0
    A_REASON = "host a2 reports 32 NeuronCores"
    B_REASON = "host b1 reports 32 NeuronCores"

    def setup_method(self) -> None:
        self.clock = _RecordingClock(start=_REALISTIC_EPOCH)
        self.targets: list[SshHostGroup] = []

    @staticmethod
    def _rows(name: str, *, depth: int = 0) -> list[HostRecord]:
        """The complete four-host deployment ``name`` of 128-core hosts aliased ``{name.lower()}{rank}``."""
        return TestSizeBasedHostRouting._deployment_rows(name, depth=depth)

    @staticmethod
    def _manager(tmp_path, rows: list[HostRecord], *, hosts_recoverable: bool = False) -> HostManager:
        """A manager over a host state of ``rows``, whose hosts are real SshHosts that are never contacted."""
        hosts = [_make_ssh_host(tmp_path, ssh_alias=rec.resolved.ssh_host) for rec in rows]
        manager = TestPlainTargetProbe._manager(tmp_path, rows, hosts)
        manager.hosts_recoverable = hosts_recoverable
        return manager

    def _run(
        self,
        manager: HostManager,
        script: list[Callable[[SshHostGroup], None]],
        collector: IMetricsCollector | None = None,
        on_sleep: Callable[[], None] | None = None,
    ) -> list[str]:
        """Run the retry loop on the fake clock for a request that takes a whole deployment, attempt k running
        ``script[k]`` on its target, and return the attempted targets' ids. ``on_sleep`` runs after every sleep. An
        attempt beyond the script fails the test, so a loop that keeps claiming a deployment cannot spin forever."""

        def sleep(seconds: float) -> None:
            self.clock.sleep(seconds)
            if on_sleep is not None:
                on_sleep()

        attempts = manager.get_host_assignment_with_retry(
            Platforms.TRN2,
            collector or NoopMetricsCollector(),
            self.RANKS,
            self.LNC,
            backoff_seconds=self.BACKOFF_SECONDS,
        )
        with (
            patch.object(host_management.time, "time", self.clock.time),
            patch.object(host_management.time, "sleep", sleep),
            closing(attempts),
        ):
            for attempt in attempts:
                with attempt as target:
                    assert isinstance(target, SshHostGroup)
                    self.targets.append(target)
                    if len(self.targets) > len(script):
                        raise AssertionError(f"unexpected attempt {len(self.targets)} on {target.get_host_id()}")
                    script[len(self.targets) - 1](target)
        return self._attempted()

    def _attempted(self) -> list[str]:
        return [target.get_host_id() for target in self.targets]

    @staticmethod
    def _bookkeeping(manager: HostManager) -> dict[str, tuple[bool, int]]:
        """Each host's availability and work-queue depth in the host state."""
        return {rec.resolved.ssh_host: (rec.available, rec.work_queue_depth) for rec in _store_rows(manager)}

    @staticmethod
    def _as_seeded(rows: list[HostRecord]) -> dict[str, tuple[bool, int]]:
        """The bookkeeping of ``rows`` with every host available and no claim left reserved."""
        return {rec.resolved.ssh_host: (True, rec.work_queue_depth) for rec in rows}

    def test_a_rejected_deployment_is_not_claimed_again_after_the_busy_set_resets(self, tmp_path):
        # B is the only deployment left to try, so each of its patience rotations resets the busy set, which would
        # otherwise make the less loaded A the next pick again. With no other unit untried, B also joins its queue
        # without a patience check.
        manager = self._manager(tmp_path, [*self._rows("A"), *self._rows("B", depth=1)])

        assert self._run(manager, [_rejected(self.A_REASON), _busy, _busy, _completes]) == ["a0", "b0", "b0", "b0"]

        assert [target._rotate_on_patience for target in self.targets] == [True, False, False, False]
        assert self.clock.sleeps == [self.BACKOFF_SECONDS] * 2

    def test_a_rejected_deployment_is_claimed_again_once_its_recorded_facts_change(self, tmp_path):
        manager = self._manager(tmp_path, self._rows("A"))

        def refreshed_then_rejected(target: SshHostGroup) -> None:
            # A refresh records a new collective address for a2 while the attempt still holds the deployment as claimed.
            manager.state_store.record_probed_hosts([ResolvedHost("a2", Platforms.TRN2, collective_address="10.0.9.9")])
            _rejected(self.A_REASON)(target)

        assert self._run(manager, [refreshed_then_rejected, _completes]) == ["a0", "a0"]

        claimed, reclaimed = (target.require_placement() for target in self.targets)
        assert reclaimed.fingerprint != claimed.fingerprint
        assert reclaimed.members[2].collective_address == "10.0.9.9"

    @pytest.mark.parametrize("hosts_recoverable", [False, True], ids=["fixed_pool", "recoverable_pool"])
    def test_the_request_fails_at_once_when_every_deployment_is_rejected(self, tmp_path, hosts_recoverable):
        rows = [*self._rows("A"), *self._rows("B", depth=1)]
        manager = self._manager(tmp_path, rows, hosts_recoverable=hosts_recoverable)
        collector = _RecordingCollector()

        with pytest.raises(IncompatibleDeploymentsError) as exc:
            self._run(manager, [_rejected(self.A_REASON), _rejected(self.B_REASON)], collector)

        assert self._attempted() == ["a0", "b0"]
        # A terminal inference failure that names each deployment's reason, reached without waiting.
        assert isinstance(exc.value, InferenceException)
        assert exc.value.reasons == {"A": self.A_REASON, "B": self.B_REASON}
        assert f"deployment A: {self.A_REASON}; deployment B: {self.B_REASON}" in str(exc.value)
        assert self.clock.sleeps == []
        assert collector.metrics == [(MetricName.DEPLOYMENT_INCOMPATIBLE_COUNT, 1, "Count")] * 2
        assert self._bookkeeping(manager) == self._as_seeded(rows)

    @staticmethod
    def _b_leaves_then(manager: HostManager, attempt: Callable[[SshHostGroup], None]) -> Callable[[SshHostGroup], None]:
        """``attempt``, after a host of deployment B becomes unavailable."""

        def run(target: SshHostGroup) -> None:
            manager.state_store.mark_unavailable("b2")
            attempt(target)

        return run

    def test_a_suitable_deployment_that_is_unavailable_is_named_with_the_rejected_one(self, tmp_path):
        # An unavailable deployment might still serve the request, so without recoverable hosts the claim fails as for
        # any unclaimable pool rather than as an incompatible one, explaining both deployments.
        manager = self._manager(tmp_path, [*self._rows("A"), *self._rows("B", depth=1)])

        with pytest.raises(FleetEmptyError) as exc:
            self._run(manager, [self._b_leaves_then(manager, _rejected(self.A_REASON))])

        assert not isinstance(exc.value, IncompatibleDeploymentsError)
        assert f"1 unavailable, 1 ruled out by this request after being claimed ({self.A_REASON})" in str(exc.value)

    def test_the_recoverable_wait_claims_the_unavailable_deployment_once_it_returns(self, tmp_path):
        manager = self._manager(tmp_path, [*self._rows("A"), *self._rows("B", depth=1)], hosts_recoverable=True)

        def b_returns() -> None:
            manager.state_store._update(
                lambda state: replace(state, hosts=[replace(rec, available=True) for rec in state.hosts])
            )

        script = [self._b_leaves_then(manager, _rejected(self.A_REASON)), _completes]
        assert self._run(manager, script, on_sleep=b_returns) == ["a0", "b0"]

        assert self.clock.sleeps == [manager._RECOVERABLE_CLAIM_POLL_SECONDS]

    def test_a_rejection_of_a_single_host_ends_the_request(self, tmp_path):
        # Only a multi-node deployment can be ruled out by its recorded facts; retrying a single host would pick it again.
        manager = self._manager(tmp_path, [HostRecord(resolved=ResolvedHost("h0", Platforms.TRN2, 64))])
        attempted = []

        with pytest.raises(DeploymentIncompatibleError, match="reports 32 NeuronCores"):
            with closing(
                manager.get_host_assignment_with_retry(Platforms.TRN2, NoopMetricsCollector(), 32, 2)
            ) as attempts:
                for attempt in attempts:
                    with attempt as target:
                        attempted.append(target.get_host_id())
                        if len(attempted) > 1:
                            raise AssertionError("the single host was claimed again")
                        raise DeploymentIncompatibleError("h0", "", "host h0 reports 32 NeuronCores")

        assert attempted == ["h0"]
        assert self._bookkeeping(manager) == {"h0": (True, 0)}


# =============================================================================
# SshHost / SshHostGroup preparation: what is uploaded into the working directory, and removing that directory when
# its preparation fails. Each host's SSH connection is a local shell, so the working directory is a real directory.
# =============================================================================

from test.unit.test_host_io import _LocalShellChannel, _LocalShellTransport, _tree  # noqa: E402
from test.utils.host_communication import SshChannel  # noqa: E402
from test.utils.host_io import UploadEntry  # noqa: E402

_VENV_ERROR = "Error: Command '['/usr/bin/python3', '-m', 'ensurepip']' returned non-zero exit status 1."
# What a test's artifact directory holds, less the compiler artifacts an upload of the whole directory leaves out.
_UPLOADED = {"file.neff": b"neff", "inp-a-000.bin": b"a" * 600, "inp-b-000.bin": b"b" * 700}
# What setting up the working directory adds to it.
_VENV = {".venv/bin/activate": b""}


class _PreparationShell(_LocalShellConnection):
    """A host's SSH connection whose remote shell is a local shell, so the working directory a preparation creates is
    a real directory.

    Creating the virtual environment lays down only its activation script, or with ``venv_error`` fails printing it.
    With ``removal_error``, removing a directory fails printing it; with ``removal_raises``, the connection raises that
    error instead of running the removal, as one lost, or whose wait expires, during the removal does. Records what the
    working directory held when its virtual environment was requested, and every directory removal with what the
    directory held then.
    """

    def __init__(
        self,
        *,
        venv_error: str | None = None,
        removal_error: str | None = None,
        removal_raises: BaseException | None = None,
    ) -> None:
        super().__init__()
        self._venv_error = venv_error
        self._removal_error = removal_error
        self._removal_raises = removal_raises
        self.held_at_setup: dict[str, bytes] | None = None
        self.removals: list[tuple[str, dict[str, bytes]]] = []

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if (venv := re.fullmatch(r"python3 -m venv (\S+)/\.venv", command)) is not None:
            working_dir = venv.group(1)
            self.held_at_setup = _tree(Path(working_dir))
            command = (
                f"echo {shlex.quote(self._venv_error)} >&2; exit 1"
                if self._venv_error is not None
                else f"mkdir -p {working_dir}/.venv/bin && : > {working_dir}/.venv/bin/activate"
            )
        elif (removal := re.fullmatch(r"rm -rf (\S+)", command)) is not None:
            self.removals.append((removal.group(1), _tree(Path(removal.group(1)))))
            if self._removal_raises is not None:
                raise self._removal_raises
            if self._removal_error is not None:
                command = f"echo {shlex.quote(self._removal_error)} >&2; exit 1"
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


class _FailingTransfer(_LocalShellTransport):
    """A transport whose uploads fail after the remote extraction has written the archive, as when the connection
    drops before the extraction reports that it finished."""

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:  # noqa: ARG002
        return _LocalShellChannel(f"{command}; exit 2")


def _preparing_host(
    tmp_path: Path,
    shell: _PreparationShell,
    *,
    alias: str = "fakehost",
    transport: type[_LocalShellTransport] = _LocalShellTransport,
) -> SshHost:
    """An SshHost reached over ``shell`` that creates its working directories under ``tmp_path/<alias>``."""
    host = _make_ssh_host(tmp_path, ssh_alias=alias)
    host.remote_base_path = str(tmp_path / alias)
    host._comm = transport(shell, alias)
    return host


def _artifact_dir(tmp_path: Path) -> Path:
    """A test's artifact directory: ``_UPLOADED`` and the compiler artifacts an upload of the whole directory leaves
    out."""
    artifact_dir = tmp_path / "local" / "out-test_case"
    _write_files(artifact_dir, {**_UPLOADED, "artifacts/bir.json": b"{}"})
    return artifact_dir


class TestSshHostPreparation:
    """``SshHost.prepare_host`` uploads the artifact directory, or a selection of files, into a new working directory,
    and removes that directory again when the upload, the setup after it or the body fails, that failure staying the
    one raised; a removal that fails after the body completed is logged and counted, never raised."""

    def test_uploads_only_the_selected_files_to_their_destinations(self, tmp_path) -> None:
        artifact_dir = _artifact_dir(tmp_path)
        replayed = tmp_path / "local" / "out-test_earlier" / "inp-c-000.bin"
        _write_files(replayed.parent, {replayed.name: b"replayed"})
        selection = UploadSelection(
            (
                UploadEntry(str(artifact_dir / "file.neff"), "file.neff"),
                UploadEntry(str(artifact_dir / "inp-b-000.bin"), "inputs/inp-b-rank1.bin"),
                UploadEntry(str(replayed), "inp-c-000.bin"),
            )
        )
        host = _preparing_host(tmp_path, _PreparationShell())

        with host.prepare_host(str(artifact_dir), NoopMetricsCollector(), upload_selection=selection) as working_dir:
            held = _tree(Path(working_dir))

        assert held == {
            "file.neff": b"neff",
            "inputs/inp-b-rank1.bin": b"b" * 700,
            "inp-c-000.bin": b"replayed",
            **_VENV,
        }
        assert not Path(working_dir).exists()

    def test_uploads_the_whole_artifact_directory_less_excluded_paths_without_a_selection(self, tmp_path) -> None:
        host = _preparing_host(tmp_path, _PreparationShell())

        with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector()) as working_dir:
            held = _tree(Path(working_dir))

        assert held == {**_UPLOADED, **_VENV}

    def test_a_setup_failure_after_the_upload_removes_the_working_directory(self, tmp_path) -> None:
        shell = _PreparationShell(venv_error=_VENV_ERROR)
        host = _preparing_host(tmp_path, shell)

        with pytest.raises(RemoteExecutionException, match="Unable to initialize python virtual env"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector()):
                raise pytest.fail.Exception("the body must not run when the setup fails")

        # The upload had created and filled the working directory before the setup failed.
        assert shell.held_at_setup == _UPLOADED
        assert [held for _, held in shell.removals] == [_UPLOADED]
        assert os.listdir(host.remote_base_path) == []

    def test_a_setup_failure_keeps_the_working_directory_with_skip_remote_cleanup(self, tmp_path) -> None:
        shell = _PreparationShell(venv_error=_VENV_ERROR)
        host = _preparing_host(tmp_path, shell)

        with pytest.raises(RemoteExecutionException, match="Unable to initialize python virtual env"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), skip_remote_cleanup=True):
                raise pytest.fail.Exception("the body must not run when the setup fails")

        assert shell.removals == []
        [working_dir] = os.listdir(host.remote_base_path)
        assert _tree(Path(host.remote_base_path) / working_dir) == _UPLOADED

    def test_a_failed_upload_removes_what_it_wrote_of_the_working_directory(self, tmp_path) -> None:
        shell = _PreparationShell()
        host = _preparing_host(tmp_path, shell, transport=_FailingTransfer)

        with pytest.raises(RemoteFileTransferException, match="exit code 2"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector()):
                raise pytest.fail.Exception("the body must not run when the upload fails")

        assert shell.held_at_setup is None
        assert [held for _, held in shell.removals] == [_UPLOADED]
        assert os.listdir(host.remote_base_path) == []

    def test_a_failure_to_remove_the_working_directory_is_noted_on_the_setup_error(self, tmp_path, caplog) -> None:
        removal_error = "rm: cannot remove: Device or resource busy"
        host = _preparing_host(tmp_path, _PreparationShell(venv_error=_VENV_ERROR, removal_error=removal_error))

        with caplog.at_level("WARNING"):
            with pytest.raises(RemoteExecutionException, match="Unable to initialize python virtual env") as excinfo:
                with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector()):
                    raise pytest.fail.Exception("the body must not run when the setup fails")

        notes = getattr(excinfo.value, "__notes__", [])
        assert len(notes) == 1 and "Unable to cleanup remote folder" in notes[0] and removal_error in notes[0]
        assert removal_error in caplog.text

    def test_a_failure_to_remove_the_working_directory_after_the_body_failed_is_noted_on_that_failure(
        self, tmp_path, caplog
    ) -> None:
        """The body's failure is the one raised, not the failure to remove the working directory after it, as on a host
        that can no longer be reached: that one is logged and noted on the body's failure."""
        removal_error = "rm: cannot remove: Device or resource busy"
        shell = _PreparationShell(removal_error=removal_error)
        host = _preparing_host(tmp_path, shell)
        attempt_failure = RuntimeError("the attempt failed")

        with caplog.at_level("WARNING"):
            with pytest.raises(RuntimeError) as excinfo:
                with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector()):
                    raise attempt_failure

        assert excinfo.value is attempt_failure
        assert [held for _, held in shell.removals] == [{**_UPLOADED, **_VENV}]
        notes = getattr(attempt_failure, "__notes__", [])
        assert len(notes) == 1 and "Unable to cleanup remote folder" in notes[0] and removal_error in notes[0]
        assert removal_error in caplog.text

    @pytest.mark.parametrize(
        ("removal_fails", "error_type"),
        [
            pytest.param(
                {"removal_error": "rm: cannot remove: Device or resource busy"},
                "RemoteExecutionException",
                id="exits_nonzero",
            ),
            # paramiko raises a lost connection's EOFError with no message, so the error is named by its type.
            pytest.param({"removal_raises": EOFError()}, "EOFError", id="connection_lost_without_a_message"),
        ],
    )
    def test_a_failure_to_remove_the_working_directory_after_the_body_completed_is_logged_and_counted_not_raised(
        self, tmp_path, caplog, removal_fails: dict[str, Any], error_type: str
    ) -> None:
        """The body completed, so a removal after it that exits nonzero or loses its connection does not replace the
        body's result: the preparation exits normally, the failure is logged, naming the error, and counted once, and
        the working directory is left on the host as it was."""
        shell = _PreparationShell(**removal_fails)
        host = _preparing_host(tmp_path, shell)
        collector = _RecordingCollector()

        with caplog.at_level("WARNING"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector) as working_dir:
                pass

        assert [held for _, held in shell.removals] == [{**_UPLOADED, **_VENV}]
        assert _tree(Path(working_dir)) == {**_UPLOADED, **_VENV}
        (warning,) = [
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith(f"[fakehost] Removing {working_dir} after the attempt completed failed")
        ]
        assert f"the directory is left on the host: {error_type}(" in warning
        assert [metric for metric in collector.metrics if metric[0] == MetricName.REMOTE_CLEANUP_FAILED_COUNT] == [
            (MetricName.REMOTE_CLEANUP_FAILED_COUNT, 1, "Count")
        ]

    def test_an_interrupt_while_the_working_directory_is_removed_after_the_body_completed_propagates(
        self, tmp_path, caplog
    ) -> None:
        """An interrupt is not a failed removal: Ctrl-C while the working directory is removed after the body completed
        propagates unchanged, the directory is left on the host as it was, and nothing is logged or counted as a removal
        that failed."""
        interrupt = KeyboardInterrupt()
        shell = _PreparationShell(removal_raises=interrupt)
        host = _preparing_host(tmp_path, shell)
        collector = _RecordingCollector()

        with caplog.at_level("WARNING"):
            with pytest.raises(KeyboardInterrupt) as excinfo:
                with host.prepare_host(str(_artifact_dir(tmp_path)), collector):
                    pass

        assert excinfo.value is interrupt
        assert [held for _, held in shell.removals] == [{**_UPLOADED, **_VENV}]
        [working_dir] = os.listdir(host.remote_base_path)
        assert _tree(Path(host.remote_base_path) / working_dir) == {**_UPLOADED, **_VENV}
        assert "after the attempt completed failed" not in caplog.text
        assert [metric for metric in collector.metrics if metric[0] == MetricName.REMOTE_CLEANUP_FAILED_COUNT] == []

    def test_the_working_directory_is_kept_after_the_body_completed_with_skip_remote_cleanup(self, tmp_path) -> None:
        shell = _PreparationShell()
        host = _preparing_host(tmp_path, shell)
        collector = _RecordingCollector()

        with host.prepare_host(str(_artifact_dir(tmp_path)), collector, skip_remote_cleanup=True) as working_dir:
            pass

        assert shell.removals == []
        assert _tree(Path(working_dir)) == {**_UPLOADED, **_VENV}
        assert [metric for metric in collector.metrics if metric[0] == MetricName.REMOTE_CLEANUP_FAILED_COUNT] == []


class TestSshHostGroupPreparation:
    """``SshHostGroup.prepare_host`` hands each member, in rank order, its own upload selection, and attributes an error
    raised while a member exits to that member."""

    def test_each_member_receives_its_own_selection_or_the_whole_directory(self, tmp_path) -> None:
        artifact_dir = _artifact_dir(tmp_path)
        a, b = (_preparing_host(tmp_path, _PreparationShell(), alias=alias) for alias in ("a", "b"))
        member_a = UploadSelection(
            (
                UploadEntry(str(artifact_dir / "file.neff"), "file.neff"),
                UploadEntry(str(artifact_dir / "inp-a-000.bin"), "inp-a-000.bin"),
            )
        )

        group = SshHostGroup((a, b))
        with group.prepare_host(str(artifact_dir), NoopMetricsCollector(), upload_selections=(member_a, None)) as paths:
            held = [(Path(path).parent, _tree(Path(path))) for path in paths]

        assert held == [
            (Path(a.remote_base_path), {"file.neff": b"neff", "inp-a-000.bin": b"a" * 600, **_VENV}),
            (Path(b.remote_base_path), {**_UPLOADED, **_VENV}),
        ]
        assert os.listdir(a.remote_base_path) == [] and os.listdir(b.remote_base_path) == []

    def test_rejects_selections_that_are_not_one_per_member(self, tmp_path) -> None:
        a, b = (_preparing_host(tmp_path, _PreparationShell(), alias=alias) for alias in ("a", "b"))

        with pytest.raises(ValueError, match="2 members but got 1 upload selections"):
            with SshHostGroup((a, b)).prepare_host(
                str(_artifact_dir(tmp_path)), NoopMetricsCollector(), upload_selections=(None,)
            ):
                raise pytest.fail.Exception("the body must not run with mismatched selections")

        assert not os.path.exists(a.remote_base_path) and not os.path.exists(b.remote_base_path)

    def test_a_member_setup_failure_leaves_no_working_directory_on_any_member(self, tmp_path) -> None:
        a = _preparing_host(tmp_path, _PreparationShell(), alias="a")
        b = _preparing_host(tmp_path, _PreparationShell(venv_error=_VENV_ERROR), alias="b")

        with pytest.raises(RemoteExecutionException, match="Unable to initialize python virtual env") as excinfo:
            with SshHostGroup((a, b)).prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector()):
                raise pytest.fail.Exception("the body must not run when a member fails to prepare")

        assert excinfo.value.failed_host_id == "b"
        assert os.listdir(a.remote_base_path) == [] and os.listdir(b.remote_base_path) == []

    def test_a_failure_to_remove_any_members_working_directory_is_counted_on_the_callers_collector(
        self, tmp_path
    ) -> None:
        """Once the body completed, member c's removal of its working directory fails: the group's preparation exits
        normally, and the failure is counted once on the caller's collector, although c records its other metrics on a
        collector of its own that discards them."""
        shells = {alias: _PreparationShell() for alias in ("a", "b")}
        shells["c"] = _PreparationShell(removal_error="rm: cannot remove: Device or resource busy")
        group = SshHostGroup(tuple(_preparing_host(tmp_path, shell, alias=alias) for alias, shell in shells.items()))
        collector = _RecordingCollector()

        with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
            pass

        assert [len(shell.removals) for shell in shells.values()] == [1, 1, 1]
        assert _recorded(collector, MetricName.REMOTE_CLEANUP_FAILED_COUNT) == [1]

    def test_an_error_raised_while_a_member_exits_is_attributed_to_that_member(self, tmp_path) -> None:
        """Member ``b`` is interrupted while it removes its working directory once the body completed. The interrupt
        propagates, attributed to ``b``, whose directory is left as it was; ``a``, which exits after ``b``, still
        removes its own."""
        b_shell = _PreparationShell(removal_raises=KeyboardInterrupt())
        a = _preparing_host(tmp_path, _PreparationShell(), alias="a")
        b = _preparing_host(tmp_path, b_shell, alias="b")

        with pytest.raises(KeyboardInterrupt) as excinfo:
            with SshHostGroup((a, b)).prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector()):
                pass

        assert getattr(excinfo.value, "failed_host_id", None) == "b"
        assert os.listdir(a.remote_base_path) == []
        [(b_working_dir, held)] = b_shell.removals
        assert held == {**_UPLOADED, **_VENV}
        assert _tree(Path(b_working_dir)) == {**_UPLOADED, **_VENV}

    def test_an_error_a_members_exit_passes_on_keeps_the_attribution_it_had(self) -> None:
        """A member's exit may hand on the error it was given by raising it again, as a class-based exit often does,
        rather than by returning false: that error is not the exit's own, so it is not attributed to the member, and an
        untagged error, as the body's own or the group's, stays untagged."""

        class _ExitRaisingWhatItWasHanded(contextlib.AbstractContextManager[str]):
            def __enter__(self) -> str:
                return "/remote/attempt"

            def __exit__(self, exc_type, exc, tb) -> bool:
                if exc is not None:
                    raise exc
                return False

        body_error = TimeoutException("the group's wait expired")
        exit_member = host_management._exit_attributed_to("b", _ExitRaisingWhatItWasHanded())

        with pytest.raises(TimeoutException) as excinfo:
            exit_member(type(body_error), body_error, None)

        assert excinfo.value is body_error
        assert getattr(body_error, "failed_host_id", None) is None


# =============================================================================
# Keeping a soft-joined queue slot while the attempt's artifacts upload.
#
# Each host is reached over a local shell (see _preparing_host), and its remote executor is the real one, on a
# connection whose channels serve the real lock helper from a local lock directory, so the helper's queue shows what
# the refreshes did. Every upload first runs a step the test supplies.
# =============================================================================

import ast  # noqa: E402
import fcntl  # noqa: E402
import gc  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import Future, ThreadPoolExecutor  # noqa: E402
from typing import Literal  # noqa: E402

from test.utils.host_management import UPLOAD_HEARTBEAT_PERIOD  # noqa: E402
from test.utils.remote_executor import RemoteExecutor  # noqa: E402

# How often the hosts of these tests refresh a soft-joined slot, so that a test sees many refreshes in little time.
_TEST_HEARTBEAT_PERIOD_SECONDS = 0.01

# What happens to a lock helper call: answered with a helper error; lost with the connection before it is delivered;
# or delivered and never answered.
_Fault = Literal["error", "lost", "stalled"]


def _shipped_call(code: str) -> tuple[Callable[..., Any], dict[str, Any]]:
    """The function and the keyword arguments of the call that ``RemoteExecutor.call_function`` ships as ``code``: the
    function's source, run here, and the literal of its arguments."""
    source, call = code.rsplit("\nresult = ", 1)
    match = re.fullmatch(r"(\w+)\(\*\*(.*)\)\n", call, re.DOTALL)
    assert match is not None, f"not a shipped call: {call!r}"
    namespace: dict[str, Any] = {}
    exec(source, namespace)
    return namespace[match.group(1)], ast.literal_eval(match.group(2))


class _LockHelperChannel(SshChannel):
    """The remote executor's channel to a host whose lock helper is the real one, deployed in ``lock_dir``.

    Requests are answered as the executor's server answers them. The code a lock helper call or the helper's deploy
    (the verb ``"initialize"``) sends runs here, with the host's lock directory replaced by ``lock_dir``; one that
    raises is answered with the error, as the server answers it. A rendezvous check runs against ``net`` (see
    ``_FakeNet``), which records it, and takes its time to answer on the patched clock, a check whose answer would come
    after the channel's timeout raising ``TimeoutError`` once it is over; an error a check raises is answered as the
    server answers one. Before a lock helper call is delivered, ``before_call`` is given its verb and may name a fault
    for it: ``"error"`` answers it with a helper error; ``"lost"`` loses the connection before the call is delivered,
    so the channel stays closed from then on; ``"stalled"`` delivers the call but never answers it, so that, as on a
    paramiko channel, a receive then waits for the channel's timeout and raises ``TimeoutError``. ``answered`` records
    the verb and the sending thread of each call the helper answered with a result, in order, and ``errored`` the verb
    of each call answered with an error, a fault's included. The read of the host's infra_version.json runs here too,
    against ``lock_dir``, and is neither recorded nor faulted.
    """

    def __init__(self, lock_dir: Path, before_call: Callable[[str], _Fault | None], net: _FakeNet) -> None:
        self._lock_dir = lock_dir
        self._before_call = before_call
        self._net = net
        self._responses = b""
        self._lost = False
        self._stalled = False
        self._timeout: float | None = None
        self._answer_seconds = 0.0
        self.answered: list[tuple[str, threading.Thread]] = []
        self.errored: list[str] = []

    def settimeout(self, seconds: float | None) -> None:
        self._timeout = seconds

    def send(self, data: bytes | memoryview) -> int:
        # A request with a deadline is sent through ``send``, one without through ``sendall``; this channel takes either
        # whole, and a subclass that observes requests overrides ``sendall`` only.
        self.sendall(bytes(data))
        return len(data)

    def sendall(self, data: bytes) -> None:
        if self._lost:
            raise OSError("Socket is closed")
        request = json.loads(data)
        if request["method"] != "exec_python":
            self._respond({"id": request["id"], "result": "ok"})
            return
        code = request["params"]["code"]
        if "\nresult = _remote_read_version_file(" in code:
            namespace: dict[str, Any] = {}
            exec(code.replace(REMOTE_LOCK_DIR, str(self._lock_dir)), namespace)
            self._respond({"id": request["id"], "result": namespace["result"]})
            return
        if "\nresult = _remote_initialize(" in code:
            verb = "initialize"
        else:
            command = re.search(r"'command': '(\w+)'", code)
            assert command is not None, "every remote call these hosts make is a lock helper call or its deploy"
            verb = command.group(1)
        check = None
        if "\nresult = _remote_helper_call(" in code:
            function, kwargs = _shipped_call(code.replace(REMOTE_LOCK_DIR, str(self._lock_dir)))
            check = function, self._net.deliver(kwargs, self._timeout)
        fault = self._before_call(verb)
        if fault == "lost":
            self._lost = True
            raise OSError("Socket is closed")
        if fault == "error":
            self.errored.append(verb)
            self._respond({"id": request["id"], "error": "TimeoutError: flock timed out after 30s"})
            return
        if fault == "stalled":
            self._stalled = True
            return
        if check is not None:
            function, kwargs = check
            self._answer_seconds = self._net.answer_seconds(verb)
            try:
                result = function(**kwargs)
            except Exception:
                self.errored.append(verb)
                self._respond({"id": request["id"], "error": traceback.format_exc()})
                return
            self.answered.append((verb, threading.current_thread()))
            self._respond({"id": request["id"], "result": result})
            return
        namespace: dict[str, Any] = {}
        try:
            exec(code.replace(REMOTE_LOCK_DIR, str(self._lock_dir)), namespace)
        except Exception:
            self.errored.append(verb)
            self._respond({"id": request["id"], "error": traceback.format_exc()})
            return
        self.answered.append((verb, threading.current_thread()))
        self._respond({"id": request["id"], "result": namespace["result"]})

    def _respond(self, response: dict[str, Any]) -> None:
        self._responses += (json.dumps(response) + "\n").encode()

    def recv(self, n: int) -> bytes:
        if self._lost:
            return b""
        if self._stalled:
            # A call sent without a timeout would wait forever; end it so that the test fails instead of hanging.
            threading.Event().wait(10.0 if self._timeout is None else self._timeout)
            raise TimeoutError("timed out")
        if self._answer_seconds:
            seconds, self._answer_seconds = self._answer_seconds, 0.0
            if self._timeout is not None and seconds > self._timeout:
                time.sleep(self._timeout)
                raise TimeoutError("timed out")
            time.sleep(seconds)
        chunk, self._responses = self._responses[:n], self._responses[n:]
        return chunk

    def shutdown_write(self) -> None:
        pass

    def recv_exit_status(self) -> int:
        return 0

    def close(self) -> None:
        pass


class _LockHelperConnection:
    """The connection a host's remote executor opens its channels on, each a ``_LockHelperChannel`` on ``lock_dir``,
    where it deploys the real lock helper and writes the host's infra_version.json, ``_FAKE_HOST_VERSION_FILE``, and on
    the host's network ``net`` (by default one on which every port is free and every connection opens). Records the
    thread that made each open."""

    def __init__(
        self, lock_dir: Path, before_call: Callable[[str], _Fault | None], net: _FakeNet | None = None
    ) -> None:
        lock_dir.mkdir()
        shutil.copyfile(str(remote_lock_scripts.__file__), lock_dir / "lock_helpers.py")
        (lock_dir / "infra_version.json").write_text(json.dumps(_FAKE_HOST_VERSION_FILE))
        self.locks_json = str(lock_dir / "locks.json")
        self.lock_dir = lock_dir
        self._before_call = before_call
        self.net = _FakeNet() if net is None else net
        self._channels: list[_LockHelperChannel] = []
        self.opened_by: list[threading.Thread] = []

    def is_active(self) -> bool:
        return True

    def open(self) -> None:
        self.opened_by.append(threading.current_thread())

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:  # noqa: ARG002
        self.opened_by.append(threading.current_thread())
        self._channels.append(_LockHelperChannel(self.lock_dir, self._before_call, self.net))
        return self._channels[-1]

    def answered(self) -> list[tuple[str, threading.Thread]]:
        """The verb and sending thread of every lock helper call answered, over every channel, in order."""
        return [call for channel in self._channels for call in channel.answered]

    def errored(self) -> list[str]:
        """The verb of every lock helper call answered with an error, over every channel, in order."""
        return [verb for channel in self._channels for verb in channel.errored]

    def polls(self) -> list[threading.Thread]:
        """The sending thread of every poll answered, in order."""
        return [thread for verb, thread in self.answered() if verb == "poll"]

    def queue(self) -> list[dict]:
        """The lock helper's queue; read while no call is in flight."""
        with open(self.locks_json) as f:
            return json.load(f).get("queue", [])

    def locked_queue(self) -> list[dict]:
        """The lock helper's queue, read under the lock the helper takes for each call, so no call writes it meanwhile."""
        with open(self.lock_dir / "atomic_lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return self.queue()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


class _HookedUpload(HostDirectory):
    """``inner``, whose upload first runs ``before_upload`` and, once it has succeeded, ``after_upload``."""

    def __init__(
        self, inner: HostDirectory, before_upload: Callable[[], None], after_upload: Callable[[], None]
    ) -> None:
        super().__init__(inner.target_path, NoopMetricsCollector())
        self._inner = inner
        self._before_upload = before_upload
        self._after_upload = after_upload

    def upload(
        self,
        local_path: str,
        force_local_cleanup: bool = False,
        excluded_paths: list[str] | None = None,
        *,
        selection: UploadSelection | None = None,
    ) -> None:
        self._before_upload()
        self._inner.upload(local_path, force_local_cleanup, excluded_paths, selection=selection)
        self._after_upload()

    def download(
        self, destination_dir_path: str, list_of_files: list[str] | None = None, force_clean_destination: bool = False
    ) -> str:
        return self._inner.download(destination_dir_path, list_of_files, force_clean_destination)

    def cleanup(self) -> None:
        self._inner.cleanup()


class _HookedUploadTransport(_LocalShellTransport):
    """The transport of ``_preparing_host``, whose every upload first runs ``before_upload`` and, once it has
    succeeded, ``after_upload``."""

    def __init__(
        self,
        connection: _LocalShellConnection,
        alias: str,
        before_upload: Callable[[], None],
        after_upload: Callable[[], None],
    ) -> None:
        super().__init__(connection, alias)
        self._before_upload = before_upload
        self._after_upload = after_upload

    def directory(self, path: str, collector: IMetricsCollector) -> HostDirectory:
        return _HookedUpload(super().directory(path, collector), self._before_upload, self._after_upload)


class _SetupObservingShell(_PreparationShell):
    """A ``_PreparationShell`` that runs ``on_setup`` when the working directory's virtual environment is requested."""

    def __init__(self, on_setup: Callable[[], None]) -> None:
        super().__init__()
        self._on_setup = on_setup

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if re.fullmatch(r"python3 -m venv \S+/\.venv", command) is not None:
            self._on_setup()
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


class _RemovalObservingShell(_SetupObservingShell):
    """A ``_SetupObservingShell`` that also runs ``on_removal`` when the removal of a directory is requested."""

    def __init__(self, on_removal: Callable[[], None], on_setup: Callable[[], None] = lambda: None) -> None:
        super().__init__(on_setup)
        self._on_removal = on_removal

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if re.fullmatch(r"rm -rf \S+", command) is not None:
            self._on_removal()
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


def _heartbeat_host(
    tmp_path: Path,
    *,
    alias: str = "fakehost",
    shell: _PreparationShell | None = None,
    before_upload: Callable[[], None] = lambda: None,
    after_upload: Callable[[], None] = lambda: None,
    before_call: Callable[[str], _Fault | None] = lambda verb: None,  # noqa: ARG005
    connection: _LockHelperConnection | None = None,
) -> tuple[SshHost, _LockHelperConnection]:
    """An SshHost reached over ``shell`` (see ``_preparing_host``) whose uploads first run ``before_upload`` and, once
    they have succeeded, ``after_upload``, and whose remote executor reaches the real lock helper over ``connection``, by
    default a ``_LockHelperConnection`` with ``before_call``. It refreshes a soft-joined slot every
    ``_TEST_HEARTBEAT_PERIOD_SECONDS``."""
    shell = shell if shell is not None else _PreparationShell()
    host = _preparing_host(tmp_path, shell, alias=alias)
    host._comm = _HookedUploadTransport(shell, alias, before_upload, after_upload)
    if connection is None:
        connection = _LockHelperConnection(tmp_path / f"{alias}-locks", before_call)
    host._remote_executor = RemoteExecutor(cast(HostCommunication, connection))
    host.upload_heartbeat_period_seconds = _TEST_HEARTBEAT_PERIOD_SECONDS
    return host, connection


class _PollAnswersObserved(_LockHelperChannel):
    """A ``_LockHelperChannel`` that, before it hands out the answer to each poll, runs ``before_answer`` on the thread
    that sent the poll, with whether the poll was a held one; a ``before_answer`` that waits keeps the answer in flight
    meanwhile, as a slow connection does."""

    def __init__(
        self,
        lock_dir: Path,
        before_call: Callable[[str], _Fault | None],
        net: _FakeNet,
        before_answer: Callable[[bool], None],
    ) -> None:
        super().__init__(lock_dir, before_call, net)
        self._before_answer = before_answer
        self._poll_held: bool | None = None

    def sendall(self, data: bytes) -> None:
        code = json.loads(data).get("params", {}).get("code", "")
        if "'command': 'poll'" in code:
            self._poll_held = "'hold': True" in code
        super().sendall(data)

    def recv(self, n: int) -> bytes:
        if self._poll_held is not None:
            held, self._poll_held = self._poll_held, None
            self._before_answer(held)
        return super().recv(n)


class _PollAnswersObservedConnection(_LockHelperConnection):
    """A ``_LockHelperConnection`` whose every channel is a ``_PollAnswersObserved`` with ``before_answer``."""

    def __init__(self, lock_dir: Path, before_answer: Callable[[bool], None]) -> None:
        super().__init__(lock_dir, lambda verb: None)  # noqa: ARG005
        self._before_answer = before_answer

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:  # noqa: ARG002
        self.opened_by.append(threading.current_thread())
        self._channels.append(_PollAnswersObserved(self.lock_dir, self._before_call, self.net, self._before_answer))
        return self._channels[-1]


def _faults(*faults: _Fault) -> tuple[list[_Fault], Callable[[str], _Fault | None]]:
    """A list of faults, initially ``faults``, and a ``before_call`` that gives each of the next polls the next one."""
    pending = list(faults)
    return pending, lambda verb: pending.pop(0) if verb == "poll" and pending else None


def _wait_until(condition: Callable[[], bool], what: str, timeout: float = 10.0) -> None:
    """Return once ``condition`` holds; fail the test if it does not within ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise pytest.fail.Exception(f"timed out waiting for {what}")
        # A real wait even where a test drives time.sleep with a fake clock.
        threading.Event().wait(0.005)


def _recorded(collector: _RecordingCollector, name: str) -> list[float]:
    """Every value ``collector`` recorded under ``name``, as a metric or a timer."""
    return [value for metric, value, _ in collector.metrics if metric == name] + [
        duration for timer, duration in collector.timers if timer == name
    ]


def _slot_records(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    """The level and message of every record about refreshing the soft-joined queue slot, in order."""
    return [(r.levelname, r.getMessage()) for r in caplog.records if "soft-joined queue slot" in r.getMessage()]


def _poll_counts(connections: dict[str, _LockHelperConnection]) -> dict[str, int]:
    """How many polls the lock helper of each host in ``connections`` has answered, by alias."""
    return {alias: len(connection.polls()) for alias, connection in connections.items()}


# Seeds the random draws of the groups of these tests, so that a test knows the hold cap its group's attempt samples.
_GROUP_SEED = 7


def _seeded_group(*members: SshHost) -> tuple[SshHostGroup, int]:
    """A group of ``members``, whose patience is ``DEFAULT_PATIENCE_SECONDS``, and the hold cap its first attempt
    samples."""
    policy = host_management.sample_group_attempt_policy(DEFAULT_PATIENCE_SECONDS, random.Random(_GROUP_SEED))
    return SshHostGroup(members, rng=random.Random(_GROUP_SEED)), policy.hold_cap_seconds


def _holds_its_slot(connection: _LockHelperConnection) -> bool:
    """Whether an entry in the queue of ``connection``'s host is held."""
    return any(entry.get("hold", False) for entry in connection.locked_queue())


def _pool_failing_its_second_submit(
    *, queued: bool, before_failing: Callable[[], None], once_queued: Callable[[], None] = lambda: None
) -> type[ThreadPoolExecutor]:
    """A ``ThreadPoolExecutor`` whose second ``submit``, once ``before_failing`` has returned, raises as when no thread
    can be started for it. With ``queued`` the work is queued first, as CPython's pool queues it before it starts a
    thread, and the submit raises only once ``once_queued`` has returned, as when a worker had already picked the work
    up."""

    class _Pool(ThreadPoolExecutor):
        submits = 0

        def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
            self.submits += 1
            if self.submits != 2:
                return super().submit(fn, *args, **kwargs)
            before_failing()
            if queued:
                super().submit(fn, *args, **kwargs)
                once_queued()
            raise RuntimeError("can't start new thread")

    return _Pool


class _CallerClock(_FakeClock):
    """A fake clock that only the thread that made it moves on by sleeping, and that ``advance`` moves on from any
    thread. Another thread's sleep, as a wait for a child process or for the lock helper's file lock on a member's
    preparing thread, is a short real one that moves nothing, so the time a test reads passes only as the test, or the
    allocation it runs, sleeps."""

    def __init__(self, start: float) -> None:
        super().__init__(start)
        self._owner = threading.get_ident()

    def sleep(self, dt: float) -> None:
        if threading.get_ident() == self._owner:
            super().sleep(dt)
        else:
            _REAL_SLEEP(min(max(dt, 0.0), 0.01))

    def advance(self, dt: float) -> None:
        super().sleep(dt)


@pytest.mark.timeout(60)
class TestSshHostUploadHeartbeat:
    """While an attempt's artifacts upload, the host refreshes the queue slot the attempt soft-joined, so the lock
    helper does not drop it as stale."""

    _write_locks = TestSshHostPollLoopIntegration._write_locks
    _read_events = TestSshHostPollLoopIntegration._read_events

    def test_keeps_the_slot_through_an_upload_longer_than_the_stale_threshold(self, tmp_path) -> None:
        """The attempt soft-joins at t0 behind locks that end at t0+90, and its upload lasts 80 s, longer than
        STALE_THRESHOLD, with the slot refreshed every UPLOAD_HEARTBEAT_PERIOD. The lock helper never drops the entry:
        the acquisition finds it still queued and commits it when the locks end. Its queue wait counts from the
        acquisition's first poll, and the 80 s the slot was held are reported on their own."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        periods = [UPLOAD_HEARTBEAT_PERIOD] * 4
        uploading = threading.Event()

        def a_period_before_each_of_four_upload_polls(verb: str) -> None:
            if verb == "poll" and uploading.is_set() and periods:
                clock.sleep(periods.pop(0))

        def upload_for_four_periods() -> None:
            uploading.set()
            _wait_until(lambda: not periods, "four refreshes during the upload")
            uploading.clear()

        host, connection = _heartbeat_host(
            tmp_path, before_upload=upload_for_four_periods, before_call=a_period_before_each_of_four_upload_polls
        )
        self._write_locks(connection.locks_json, locked_until=int(_REALISTIC_EPOCH) + 90)
        collector = _RecordingCollector()

        with (
            patch("time.time", clock.time),
            patch("time.sleep", clock.sleep),
            patch("random.uniform", return_value=0.0),
            patch.object(host, "get_instance_type", return_value="trn1"),
        ):
            host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector):
                refreshes = len(connection.polls()) - 1
                with host.get_core_allocation(collector, collective_ranks=1, lnc_config=2, timeout_seconds=300):
                    committed_at = clock.time()

        events = [event["event"] for event in self._read_events(connection.locks_json)]
        assert 4 * UPLOAD_HEARTBEAT_PERIOD > STALE_THRESHOLD
        assert committed_at == _REALISTIC_EPOCH + 90
        assert "PRUNE" not in events and events.count("ENQUEUE") == 1
        assert _recorded(collector, MetricName.CORE_LOCK_REENQUEUE_COUNT) == [0]
        assert _recorded(collector, MetricName.CORE_LOCK_SOFT_JOIN_HOLD_TIME) == [80.0]
        assert refreshes >= 5
        assert _recorded(collector, MetricName.CORE_LOCK_SOFT_JOIN_HEARTBEAT_COUNT) == [refreshes]
        assert _recorded(collector, MetricName.CORE_LOCK_QUEUE_WAIT_TIME) == [10.0]

    def test_refreshes_the_slot_until_the_upload_returns_and_not_after(self, tmp_path) -> None:
        """The slot is refreshed by the preparing thread before the upload's first step, then repeatedly while it runs
        by a thread of its own, which has stopped when the preparation goes on: the setup after the upload and the
        body see no refresh."""
        caller = threading.current_thread()
        seen: dict[str, Any] = {}

        def upload_after_three_more_refreshes() -> None:
            seen["polls_at_start"] = connection.polls()
            seen["new_threads"] = set(threading.enumerate()) - seen["threads_before"]
            _wait_until(lambda: len(connection.polls()) >= len(seen["polls_at_start"]) + 3, "three refreshes")

        shell = _SetupObservingShell(on_setup=lambda: seen.update(polls_at_setup=len(connection.polls())))
        host, connection = _heartbeat_host(tmp_path, shell=shell, before_upload=upload_after_three_more_refreshes)
        collector = _RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
        soft_join_polls = len(connection.polls())
        seen["threads_before"] = set(threading.enumerate())

        with host.prepare_host(str(_artifact_dir(tmp_path)), collector):
            polls_in_body = len(connection.polls())
            threading.Event().wait(20 * _TEST_HEARTBEAT_PERIOD_SECONDS)
            polls_later_in_body = len(connection.polls())

        polls = connection.polls()
        (heartbeat,) = set(polls[soft_join_polls:]) - {caller}
        assert soft_join_polls == 1
        # The first refresh, made before the upload started, was the preparing thread's own.
        assert len(seen["polls_at_start"]) > soft_join_polls and seen["polls_at_start"][soft_join_polls] is caller
        assert len(polls) >= len(seen["polls_at_start"]) + 3
        assert heartbeat in seen["new_threads"]
        assert seen["polls_at_setup"] == polls_in_body == polls_later_in_body == len(polls)
        assert not heartbeat.is_alive()

    def test_a_refresh_that_outlasts_the_period_is_followed_by_the_next_at_once(self, tmp_path) -> None:
        """Each refresh starts a period after the previous one started, so one that takes longer than the period is
        followed by the next as soon as it returns rather than a period later, and no refreshes are made up for after
        it. Here the first two refreshes each take two periods by the clock the refreshes are scheduled by: the next
        one follows each at once, and the one after the third waits for its period."""
        period = 30.0
        clock = _FakeClock()
        polls = 0

        def the_first_two_refreshes_take_two_periods(verb: str) -> None:
            nonlocal polls
            if verb == "poll":
                polls += 1
                # The first poll is the soft-join; the next two are the first two refreshes.
                if polls in (2, 3):
                    clock.sleep(2 * period)

        def upload_once_three_refreshes_were_made() -> None:
            _wait_until(lambda: len(connection.polls()) == 4, "three refreshes")
            threading.Event().wait(0.2)

        host, connection = _heartbeat_host(
            tmp_path,
            before_upload=upload_once_three_refreshes_were_made,
            before_call=the_first_two_refreshes_take_two_periods,
        )
        host.upload_heartbeat_period_seconds = period
        host.upload_heartbeat_clock = clock.time
        collector = _RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)

        with host.prepare_host(str(_artifact_dir(tmp_path)), collector):
            polls_after_the_upload = len(connection.polls())

        assert polls_after_the_upload == 4

    @pytest.mark.parametrize("soft_joined", [False, True], ids=["never_soft_joined", "soft_joined_by_another_attempt"])
    def test_refreshes_nothing_without_a_slot_this_attempt_soft_joined(self, tmp_path, soft_joined) -> None:
        seen: dict[str, Any] = {}

        def note_new_threads() -> None:
            seen["new_threads"] = set(threading.enumerate()) - seen["threads_before"]

        host, connection = _heartbeat_host(tmp_path, before_upload=note_new_threads)
        if soft_joined:
            host.soft_join_queue(_RecordingCollector("another-attempt"), collective_ranks=1, lnc_config=2)
        calls_before = connection.answered()
        seen["threads_before"] = set(threading.enumerate())

        with host.prepare_host(str(_artifact_dir(tmp_path)), _RecordingCollector()):
            pass

        assert seen["new_threads"] == set()
        assert connection.answered() == calls_before
        assert len(calls_before) == (2 if soft_joined else 0)

    def test_a_failed_refresh_is_logged_and_affects_neither_the_upload_nor_the_acquisition(
        self, tmp_path, caplog
    ) -> None:
        faults, before_call = _faults()

        def upload_after_a_later_refresh() -> None:
            _wait_until(lambda: len(connection.polls()) >= 2, "a refresh after the failed one")

        host, connection = _heartbeat_host(
            tmp_path, before_upload=upload_after_a_later_refresh, before_call=before_call
        )
        collector = _RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
        faults.append("error")

        with caplog.at_level("WARNING"), patch.object(host, "get_instance_type", return_value="trn1"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector) as working_dir:
                held = _tree(Path(working_dir))
                with host.get_core_allocation(collector, collective_ranks=1, lnc_config=2) as allocation:
                    cores = allocation.logical_core_ids

        refresh_failures = [
            r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "slot" in r.getMessage()
        ]
        assert len(refresh_failures) == 1 and "flock timed out" in refresh_failures[0]
        assert held == {**_UPLOADED, **_VENV}
        assert len(cores) == 1

    def test_refreshes_are_skipped_once_the_lock_helper_channel_is_lost(self, tmp_path, caplog) -> None:
        """The refresh that loses the lock helper's channel is logged, and the refreshes after it are skipped rather
        than open the channel again, the first skip with a warning, so the upload opens no connection or channel. The
        acquisition then reopens the channel and commits."""
        caller = threading.current_thread()
        faults, before_call = _faults()

        def skipped_refreshes() -> list[tuple[str, str]]:
            return [(level, message) for level, message in _slot_records(caplog) if "Socket is closed" not in message]

        def upload_after_three_skipped_refreshes() -> None:
            _wait_until(lambda: len(skipped_refreshes()) >= 3, "three skipped refreshes")

        host, connection = _heartbeat_host(
            tmp_path, before_upload=upload_after_three_skipped_refreshes, before_call=before_call
        )
        collector = _RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
        faults.append("lost")

        with caplog.at_level(logging.DEBUG), patch.object(host, "get_instance_type", return_value="trn1"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector):
                opened_by_then = list(connection.opened_by)
                polls_by_then = len(connection.polls())
                with host.get_core_allocation(collector, collective_ranks=1, lnc_config=2) as allocation:
                    cores = allocation.logical_core_ids

        (failed, *skips) = _slot_records(caplog)
        assert failed[0] == "WARNING" and "Socket is closed" in failed[1]
        assert skips[0][0] == "WARNING" and "suspended until the next lock call reopens the channel" in skips[0][1]
        assert len(skips) >= 3 and {level for level, _ in skips[1:]} == {"DEBUG"}
        # Only the executor's start, before the soft-join, opened a channel; no refresh reached the helper.
        assert opened_by_then == [caller]
        assert polls_by_then == 1
        assert connection.opened_by == [caller, caller]
        assert len(cores) == 1

    @pytest.mark.parametrize("unanswered_poll", [2, 3], ids=["the_first_refresh", "a_later_refresh"])
    def test_a_refresh_left_unanswered_ends_at_its_deadline_and_the_upload_error_is_raised(
        self, tmp_path, monkeypatch, caplog, unanswered_poll
    ) -> None:
        """A refresh whose lock helper call is never answered fails once the call's deadline has passed, whether it is
        the refresh made before the upload or one made while it runs, and is not sent again. It holds up neither the
        upload nor the end of the preparation, which the upload's failure ends with that failure's own error."""
        monkeypatch.setattr(core_lock_client, "LOCK_RPC_TIMEOUT_SECONDS", 0.2)
        caller = threading.current_thread()
        polls = 0
        stalled = threading.Event()

        def leave_one_poll_unanswered(verb: str) -> _Fault | None:
            nonlocal polls
            if verb != "poll":
                return None
            polls += 1
            if polls != unanswered_poll:
                return None
            stalled.set()
            return "stalled"

        def fail_once_a_refresh_is_unanswered() -> None:
            assert stalled.wait(timeout=10)
            raise RemoteFileTransferException("Remote command failed with exit code 2", Exception("exit code 2"))

        host, connection = _heartbeat_host(
            tmp_path, before_upload=fail_once_a_refresh_is_unanswered, before_call=leave_one_poll_unanswered
        )
        collector = _RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
        threads_before = set(threading.enumerate())

        started = time.monotonic()
        with caplog.at_level("WARNING"), pytest.raises(RemoteFileTransferException, match="exit code 2"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector):
                raise pytest.fail.Exception("the body must not run when the upload fails")
        took = time.monotonic() - started

        failures = [message for _, message in _slot_records(caplog) if "failed" in message]
        assert len(failures) == 1 and "within its 0.2s deadline" in failures[0]
        assert took < 5
        assert set(threading.enumerate()) - threads_before == set()
        # The unanswered poll was the last one sent, and the upload opened no channel to send another.
        assert polls == unanswered_poll
        assert connection.opened_by == [caller]

    def test_an_upload_that_fails_stops_the_refreshes_and_is_the_error_raised(self, tmp_path) -> None:
        """The attempt, then abandoned, reports once how long its slot was held and how often it was refreshed, and
        none of that time as waiting for cores."""
        caller = threading.current_thread()

        def fail_after_two_refreshes() -> None:
            _wait_until(lambda: len(connection.polls()) >= 3, "two refreshes")
            raise RemoteFileTransferException("Remote command failed with exit code 2", Exception("exit code 2"))

        shell = _PreparationShell()
        host, connection = _heartbeat_host(tmp_path, shell=shell, before_upload=fail_after_two_refreshes)
        collector = _RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)

        with pytest.raises(RemoteFileTransferException, match="exit code 2"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector):
                raise pytest.fail.Exception("the body must not run when the upload fails")
        polls_when_raised = len(connection.polls())
        threading.Event().wait(20 * _TEST_HEARTBEAT_PERIOD_SECONDS)
        polls_later = len(connection.polls())
        host.abandon_queue()

        (heartbeat,) = set(connection.polls()[1:]) - {caller}
        assert not heartbeat.is_alive()
        assert polls_later == polls_when_raised
        # The working directory the failed upload may have written is still removed.
        assert len(shell.removals) == 1
        assert len(_recorded(collector, MetricName.CORE_LOCK_SOFT_JOIN_HOLD_TIME)) == 1
        assert _recorded(collector, MetricName.CORE_LOCK_SOFT_JOIN_HEARTBEAT_COUNT) == [polls_when_raised - 1]
        assert _recorded(collector, MetricName.CORE_LOCK_NO_CORES_COUNT) == [0]
        assert _recorded(collector, MetricName.CORE_LOCK_QUEUE_WAIT_TIME) == []
        assert _recorded(collector, MetricName.CORE_LOCK_QUEUE_POSITION_AT_ENQUEUE) == []
        assert _recorded(collector, MetricName.CORE_LOCK_ETA_AT_ENQUEUE) == []
        assert _recorded(collector, MetricName.CORE_LOCK_ETA_OVERRUN_TIME) == []
        assert connection.queue() == []

    def test_each_group_member_refreshes_its_own_slot_while_it_uploads_and_holds_it_once_its_upload_has_ended(
        self, tmp_path
    ) -> None:
        """Every member of a group refreshes the slot it soft-joined unchanged, by a thread of its own, while its own
        upload runs: the slot is not held, so none of the host's cores are set aside for it. Once the upload has ended,
        the member's preparing thread holds the slot with the attempt's hold cap and refreshes it at once, so the lock
        helper sets the member's cores aside; the request is otherwise the one the member joined with."""
        connections: dict[str, _LockHelperConnection] = {}
        while_uploading: dict[str, list[dict]] = {}

        def upload_after_two_refreshes(alias: str) -> Callable[[], None]:
            def upload() -> None:
                _wait_until(lambda: len(connections[alias].polls()) >= 3, f"two refreshes on {alias}")
                while_uploading[alias] = connections[alias].locked_queue()

            return upload

        members = []
        for alias in ("a", "b"):
            member, connections[alias] = _heartbeat_host(
                tmp_path, alias=alias, before_upload=upload_after_two_refreshes(alias)
            )
            members.append(member)
        group, hold_cap = _seeded_group(*members)
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        joined = {alias: connection.queue() for alias, connection in connections.items()}

        with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
            pass

        heartbeats = {}
        for alias, connection in connections.items():
            # After the soft-join, the member's preparing thread refreshed the slot once before the upload and once,
            # held, after it; every other refresh was made by a thread of the member's own.
            polls = connection.polls()
            preparing = polls[1]
            assert polls.count(preparing) == 2
            (heartbeats[alias],) = set(polls[2:]) - {preparing}
        assert heartbeats["a"] is not heartbeats["b"]
        assert not any(thread.is_alive() for thread in heartbeats.values())
        request = ("entry_id", "ready", "hold", "hold_cap", "hold_window")
        for alias, connection in connections.items():
            (joined_entry,) = joined[alias]
            (uploading,) = while_uploading[alias]
            (held,) = connection.queue()
            assert {key: uploading.get(key) for key in request} == {key: joined_entry.get(key) for key in request}
            assert (uploading.get("hold", False), uploading.get("reserved_region", [])) == (False, [])
            assert {key: held.get(key) for key in request} == {
                **{key: joined_entry.get(key) for key in request},
                "hold": True,
                "hold_cap": hold_cap,
            }
            assert len(held["reserved_region"]) == 4

    @pytest.mark.parametrize(
        ("failing_poll", "fault", "locked", "logged"),
        [
            pytest.param(
                None,
                None,
                False,
                (logging.INFO, "[a] Upload ended; holding the queue slot, its cores set aside for the group"),
                id="held_refresh_answered",
            ),
            pytest.param(
                None,
                None,
                True,
                (
                    logging.INFO,
                    "[a] Upload ended; holding the queue slot at queue position 0, with no region of free cores "
                    "assembled for it yet",
                ),
                id="held_refresh_answered_behind_a_lock",
            ),
            pytest.param(
                3,
                "error",
                False,
                (
                    logging.WARNING,
                    "[a] Upload ended, but the queue slot is not held yet: its held refresh failed; the next refresh "
                    "that is answered, or the group's first allocation poll, holds it",
                ),
                id="held_refresh_failed",
            ),
            pytest.param(
                2,
                "lost",
                False,
                (
                    logging.WARNING,
                    "[a] Upload ended, but the queue slot is not held yet: no channel to the lock helper is open; the "
                    "next refresh that is answered, or the group's first allocation poll, holds it",
                ),
                id="no_channel_open",
            ),
        ],
    )
    def test_a_group_member_logs_whether_its_slot_was_held_once_the_held_refresh_ended(
        self, tmp_path, caplog, failing_poll: int | None, fault: _Fault | None, locked: bool, logged: tuple[int, str]
    ) -> None:
        """Once its upload has ended, a member holds its slot and refreshes it at once; what it logs says what the lock
        helper did: the slot is held only once that refresh was answered, and its cores are set aside only when the
        answer shows a region of free cores assembled for it, which another caller's lock on them keeps from being. A
        refresh that failed, or that found no channel open because the refresh before the upload lost it, held nothing,
        which a warning says. The members refresh no more meanwhile."""
        connections: dict[str, _LockHelperConnection] = {}
        polls_of_a = 0

        def fail_one_poll_of_a(verb: str) -> _Fault | None:
            nonlocal polls_of_a
            if verb != "poll":
                return None
            polls_of_a += 1
            # The soft-join, the refresh before the upload, then the held refresh once the upload has ended.
            return fault if polls_of_a == failing_poll else None

        a, connections["a"] = _heartbeat_host(tmp_path, alias="a", before_call=fail_one_poll_of_a)
        b, connections["b"] = _heartbeat_host(tmp_path, alias="b")
        if locked:
            # Another caller's lock on every core of a's host, which ends within a's patience.
            self._write_locks(connections["a"].locks_json, locked_until=int(time.time()) + 100)
        for member in (a, b):
            member.upload_heartbeat_period_seconds = 3600.0
        group, _ = _seeded_group(a, b)
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)

        with caplog.at_level("INFO"):
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                pass

        assert [
            (record.levelno, record.getMessage())
            for record in caplog.records
            if record.getMessage().startswith("[a] Upload ended")
        ] == [logged]
        (entry_of_a,) = connections["a"].queue()
        assert entry_of_a.get("hold", False) is (fault is None)

    def test_a_held_refresh_is_answered_after_a_heartbeat_refresh_under_way_when_the_upload_ends(
        self, tmp_path, caplog
    ) -> None:
        """Member a's upload ends while a refresh its heartbeat thread sent is still in flight, and a's slot is held
        before that refresh is answered. The refresh was sent as it was read, unheld, and its answer, arriving once the
        slot is to be held, does not count the slot as held: that takes the held refresh the preparing thread sends
        once the hold is requested, from whose answer on the slot counts as held, through the heartbeat's refreshes
        after it, which are held ones. So the lock helper's entry reads as held, with its cores set aside, and a logs
        once that it holds the slot with its cores set aside. The unheld answer is let go as soon as the hold is
        requested, before the held refresh is sent, so that it comes first is this test's hand-off; that one call at a
        time is in flight on the executor is pinned by
        ``test_remote_executor.py::test_a_call_waits_until_another_threads_call_has_read_its_response``. The heartbeat
        sends no refresh between its refresh in flight and the preparing thread's, which its clock, read between
        refreshes, keeps it from; and member b's upload ends only once the heartbeat has had a held refresh answered
        after the hold, so that there is one to account for."""
        # The thread that prepares a, which the group's preparation gives each member; it runs a's upload hooks.
        preparing: list[threading.Thread] = []
        uploading = threading.Event()
        heartbeat_refresh_in_flight = threading.Event()
        slot_hold_requested = threading.Event()
        held_refresh_answered = threading.Event()
        managers: dict[str, CoreLockManager] = {}
        # Of each poll answered once the upload began: whether it was held, whether the preparing thread sent it, and
        # whether the slot counted as held when the answer arrived.
        answers: list[tuple[bool, bool, bool]] = []

        def before_upload() -> None:
            preparing.append(threading.current_thread())
            uploading.set()

        def before_answer(held: bool) -> None:
            if not uploading.is_set():
                return
            on_preparing_thread = threading.current_thread() in preparing
            if not on_preparing_thread and not heartbeat_refresh_in_flight.is_set():
                # The answer stays in flight until the upload has ended and the slot is to be held.
                heartbeat_refresh_in_flight.set()
                if not slot_hold_requested.wait(10.0):
                    raise pytest.fail.Exception("the slot's hold was not requested within 10s of a refresh in flight")
            answers.append((held, on_preparing_thread, managers["a"].slot_held))
            if held and on_preparing_thread:
                held_refresh_answered.set()

        def heartbeat_clock() -> float:
            # Read by the heartbeat thread between its refreshes: once its refresh in flight is answered, it sends no
            # other before the preparing thread's held refresh is.
            if threading.current_thread() not in preparing and heartbeat_refresh_in_flight.is_set():
                if not held_refresh_answered.wait(10.0):
                    raise pytest.fail.Exception("the preparing thread's held refresh was not answered within 10s")
            return time.monotonic()

        a, connection_of_a = _heartbeat_host(
            tmp_path,
            alias="a",
            connection=_PollAnswersObservedConnection(tmp_path / "a-locks", before_answer),
            before_upload=before_upload,
            after_upload=lambda: _wait_until(heartbeat_refresh_in_flight.is_set, "a heartbeat refresh under way"),
        )
        a.upload_heartbeat_clock = heartbeat_clock
        b, _ = _heartbeat_host(
            tmp_path,
            alias="b",
            before_upload=lambda: _wait_until(lambda: len(answers) >= 3, "a held heartbeat refresh after the hold"),
        )
        b.upload_heartbeat_period_seconds = 3600.0
        group, _ = _seeded_group(a, b)
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        manager = a._core_lock_manager
        assert manager is not None
        managers["a"] = manager
        real_hold_slot = manager.hold_slot

        def hold_slot(hold_cap_seconds: int) -> bool:
            held = real_hold_slot(hold_cap_seconds)
            slot_hold_requested.set()
            return held

        with caplog.at_level("INFO"), patch.object(manager, "hold_slot", side_effect=hold_slot):
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                pass

        # The heartbeat's unheld refresh first, the preparing thread's held one next, and held heartbeat refreshes after,
        # at least the one b's upload waited for.
        assert answers[:2] == [(False, False, False), (True, True, False)]
        assert answers[2:] and all(answer == (True, False, True) for answer in answers[2:])
        assert manager.slot_held
        (entry_of_a,) = connection_of_a.queue()
        assert (entry_of_a["hold"], len(entry_of_a["reserved_region"])) == (True, 4)
        assert [
            (record.levelno, record.getMessage())
            for record in caplog.records
            if record.getMessage().startswith("[a] Upload ended")
        ] == [(logging.INFO, "[a] Upload ended; holding the queue slot, its cores set aside for the group")]

    def test_a_group_member_keeps_refreshing_its_slot_until_every_member_has_uploaded(self, tmp_path) -> None:
        """A group acquires its cores only once every member is prepared, so a member whose upload ends first keeps
        refreshing its slot, held, so its cores are set aside, until the last member's upload has ended. Here member
        a's upload ends at once and member b's only once a has refreshed three more times. Once the group is prepared,
        neither slot is refreshed, and no thread the preparation started is still running."""
        connections: dict[str, _LockHelperConnection] = {}
        polls_when_a_uploaded: list[int] = []
        a_while_b_uploads: list[dict] = []

        def upload_b_once_a_refreshed_three_more_times() -> None:
            _wait_until(lambda: bool(polls_when_a_uploaded), "the upload of a")
            _wait_until(
                lambda: len(connections["a"].polls()) >= polls_when_a_uploaded[0] + 3,
                "three refreshes of a after its upload",
            )
            a_while_b_uploads.extend(connections["a"].locked_queue())

        a, connections["a"] = _heartbeat_host(
            tmp_path, alias="a", after_upload=lambda: polls_when_a_uploaded.append(len(connections["a"].polls()))
        )
        b, connections["b"] = _heartbeat_host(
            tmp_path, alias="b", before_upload=upload_b_once_a_refreshed_three_more_times
        )
        group = SshHostGroup((a, b))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        threads_before = set(threading.enumerate())

        with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
            polls_in_body = _poll_counts(connections)
            threading.Event().wait(20 * _TEST_HEARTBEAT_PERIOD_SECONDS)
            polls_later_in_body = _poll_counts(connections)

        # After the soft-join, a was refreshed by its preparing thread before and after its upload, and otherwise by a
        # thread of its own.
        polls_of_a = connections["a"].polls()
        (heartbeat_of_a,) = set(polls_of_a[2:]) - {polls_of_a[1]}
        (entry_of_a,) = a_while_b_uploads
        assert (entry_of_a["hold"], len(entry_of_a["reserved_region"])) == (True, 4)
        assert len(polls_of_a) >= polls_when_a_uploaded[0] + 3
        assert polls_in_body == polls_later_in_body == _poll_counts(connections)
        assert not heartbeat_of_a.is_alive()
        assert set(threading.enumerate()) - threads_before == set()

    @pytest.mark.parametrize(("prepared", "a_dropped"), [("by_the_group", False), ("member_by_member", True)])
    def test_the_slot_of_a_member_whose_upload_ends_first_outlasts_the_longer_upload_of_another(
        self, tmp_path, prepared, a_dropped
    ) -> None:
        """Member a's upload ends at once and member b's lasts four refresh periods by the clock the lock helpers read,
        longer than STALE_THRESHOLD. Prepared by the group, a refreshes its slot until b's upload has ended, so the
        group's acquisition finds a's entry where it joined. Prepared member by member, as each would be on its own,
        a's refreshes end with its own upload: the acquisition's first poll finds a's entry stale, and the lock helper
        drops it and appends it again at the tail."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        connections: dict[str, _LockHelperConnection] = {}
        # The members whose slots are refreshed while b uploads.
        refreshing = ("a", "b") if prepared == "by_the_group" else ("b",)

        def upload_b_for_four_periods() -> None:
            for _ in range(4):
                clock.sleep(UPLOAD_HEARTBEAT_PERIOD)
                polled = {alias: len(connections[alias].polls()) for alias in refreshing}
                # A refresh under way when the clock moved may have read the earlier time; the one after it cannot.
                _wait_until(
                    lambda polled=polled: all(len(connections[alias].polls()) >= polled[alias] + 2 for alias in polled),
                    "two refreshes after the clock moved",
                )

        a, connections["a"] = _heartbeat_host(tmp_path, alias="a")
        b, connections["b"] = _heartbeat_host(tmp_path, alias="b", before_upload=upload_b_for_four_periods)
        group = SshHostGroup((a, b))
        collector = _RecordingCollector()
        artifact_dir = str(_artifact_dir(tmp_path))

        with (
            patch("time.time", clock.time),
            patch("time.sleep", clock.sleep),
            patch("random.uniform", return_value=0.0),
            patch.object(a, "get_instance_type", return_value="trn1"),
        ):
            group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
            with contextlib.ExitStack() as preparation:
                if prepared == "by_the_group":
                    preparation.enter_context(group.prepare_host(artifact_dir, collector))
                else:
                    for member, member_collector in zip(group.hosts, group._member_collectors(collector), strict=True):
                        preparation.enter_context(member.prepare_host(artifact_dir, member_collector))
                prepared_at = clock.time()
                with group.get_core_allocation(collector, collective_ranks=4, lnc_config=2, timeout_seconds=300):
                    pass

        events = {
            alias: [event["event"] for event in self._read_events(connection.locks_json)]
            for alias, connection in connections.items()
        }
        assert prepared_at - _REALISTIC_EPOCH == 4 * UPLOAD_HEARTBEAT_PERIOD > STALE_THRESHOLD
        assert (events["a"].count("PRUNE"), events["a"].count("ENQUEUE")) == ((1, 2) if a_dropped else (0, 1))
        assert (events["b"].count("PRUNE"), events["b"].count("ENQUEUE")) == (0, 1)
        assert (events["a"].count("COMMIT"), events["b"].count("COMMIT")) == (1, 1)
        assert _recorded(collector, MetricName.GROUP_MEMBER_MAX_REENQUEUE_COUNT) == [int(a_dropped)]

    def test_the_longest_any_member_held_its_slot_is_recorded_for_the_group(self, tmp_path) -> None:
        """Member d's upload ends at once and the other three members' 30 s later by the clock the lock helpers read, so
        d's slot is held for 30 s before the group's acquisition begins and the others' for none. The caller's
        collector records d's 30 s as the longest any member held its slot, beside the primary's own 0 s."""
        clock = _CallerClock(start=_REALISTIC_EPOCH)
        connections: dict[str, _LockHelperConnection] = {}

        def d_holds_its_slot() -> bool:
            # From when d's manager has taken the answer to its held refresh, as the time held is counted from it.
            manager = d._core_lock_manager
            return manager is not None and manager.slot_held

        def upload_30_s_after_d_holds_its_slot(alias: str) -> Callable[[], None]:
            def upload() -> None:
                _wait_until(d_holds_its_slot, "d to hold its slot")
                if alias == "a":
                    clock.advance(30)
                _wait_until(lambda: clock.time() >= _REALISTIC_EPOCH + 30, "a to move the clock on")

            return upload

        members = []
        for alias in ("a", "b", "c"):
            member, connections[alias] = _heartbeat_host(
                tmp_path, alias=alias, before_upload=upload_30_s_after_d_holds_its_slot(alias)
            )
            members.append(member)
        d, connections["d"] = _heartbeat_host(tmp_path, alias="d")
        group = SshHostGroup((*members, d))
        collector = _RecordingCollector()

        with (
            patch("time.time", clock.time),
            patch("time.sleep", clock.sleep),
            patch("random.uniform", return_value=0.0),
            patch.object(members[0], "get_instance_type", return_value="trn1"),
        ):
            group.soft_join_queue(collector, collective_ranks=16, lnc_config=2)
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                with group.get_core_allocation(collector, collective_ranks=16, lnc_config=2, timeout_seconds=300):
                    pass

        assert _recorded(collector, MetricName.GROUP_MEMBER_MAX_CORES_HELD_TIME) == [30.0]
        assert _recorded(collector, MetricName.CORE_LOCK_SOFT_JOIN_CORES_HELD_TIME) == [0.0]

    @pytest.mark.parametrize(
        ("lease_seconds", "retry_not_before"),
        [
            pytest.param(None, None, id="without_a_lease"),
            pytest.param(1000, 1000 - 40, id="behind_a_long_lease"),
            # At the withdrawal, 130 s in, 43 s of the lease are left: less the 40 s upload, within the backoff.
            pytest.param(173, None, id="behind_a_lease_nearly_over"),
        ],
    )
    def test_a_group_withdrawing_while_a_member_waits_behind_a_lease_names_when_a_retry_could_first_commit(
        self, tmp_path, caplog, lease_seconds: int | None, retry_not_before: int | None
    ) -> None:
        """Members a, b and c each ask for every core of their hosts, and their uploads take 40 s by the clock the lock
        helpers read. c is queued behind a predecessor that never commits, so the group, assembled on a, is stalled from
        its first cycle and withdraws once its 90 s stall budget has run out; it backs off for one poll period, nothing
        reaching a host meanwhile, and rotates. While the group uploads, another caller commits every core of b's host
        for 1000 s, which b's unheld entry lets it do, so b then waits at its queue head behind that lease: the rotation
        names, as the earliest a retry on these hosts is worth claiming them, the end of the lease less the 40 s the
        next attempt's upload takes, as a retry any sooner would upload again only to wait behind the same lease. The
        retry loop decides whether to wait for it (see the retry loop's own tests). Without the lease, or with so little
        of it left that its end less the upload falls within the backoff, the rotation names no such time and the
        withdrawal says nothing about a lease."""
        clock = _CallerClock(start=_REALISTIC_EPOCH)
        t0 = int(_REALISTIC_EPOCH)
        connections: dict[str, _LockHelperConnection] = {}

        def upload_b() -> None:
            if lease_seconds is not None:
                executor = RemoteExecutor(cast(HostCommunication, connections["b"]))
                lessee = CoreLockManager("b", 8, NoopMetricsCollector(), executor=executor, host_locking_version=3)
                polled = [lessee.acquire(4, 2, timeout_seconds=lease_seconds).status for _ in range(2)]
                assert polled == [AllocationStatus.QUEUED, AllocationStatus.ALLOCATED]
            clock.advance(40)

        def upload_for_as_long_as_b() -> None:
            _wait_until(lambda: clock.time() >= t0 + 40, "b's upload")

        a, connections["a"] = _heartbeat_host(tmp_path, alias="a", before_upload=upload_for_as_long_as_b)
        b, connections["b"] = _heartbeat_host(tmp_path, alias="b", before_upload=upload_b)
        c, connections["c"] = _heartbeat_host(tmp_path, alias="c", before_upload=upload_for_as_long_as_b)
        # Ready for every core of c's host, never polled again and never dropped.
        predecessor = {
            "entry_id": "predecessor",
            "request_cores": 8,
            "enqueued_ts": t0 - 10,
            "last_seen_ts": t0 + 100_000,
        }
        Path(connections["c"].locks_json).write_text(
            json.dumps(
                {"version": 3, "physical_neuron_cores_lock_timeout": {}, "queue": [{**predecessor, "ready": True}]}
            )
        )
        # The stall budget drawn is 90 s and the backoff one poll period.
        group = SshHostGroup((a, b, c), rng=_FractionRng(0.0))
        collector = _RecordingCollector()

        with (
            caplog.at_level("INFO"),
            patch("time.time", clock.time),
            patch("time.sleep", clock.sleep),
            patch("random.uniform", return_value=0.0),
            patch.object(a, "get_instance_type", return_value="trn1"),
        ):
            group.soft_join_queue(collector, collective_ranks=12, lnc_config=2)
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                allocation_started = clock.time()
                with pytest.raises(QueuePatienceRotation) as raised:
                    with group.get_core_allocation(collector, collective_ranks=12, lnc_config=2, timeout_seconds=3000):
                        raise pytest.fail.Exception("the body must not run once the group withdrew")
                rotated_at = clock.time()

        events = {alias: self._read_events(connection.locks_json) for alias, connection in connections.items()}
        dequeued = {
            alias: [e["ts"] for e in member_events if e["event"] == "DEQUEUE"]
            for alias, member_events in events.items()
        }
        withdrawn_at = dequeued["a"][0]
        assert allocation_started == t0 + 40
        assert dequeued == {alias: [withdrawn_at] for alias in connections}
        assert withdrawn_at - allocation_started == 90
        assert rotated_at - withdrawn_at == POLL_PERIOD
        assert raised.value.retry_not_before == (None if retry_not_before is None else t0 + retry_not_before)
        # Nothing reached any host while the group backed off.
        assert all(max(e["ts"] for e in member_events) == withdrawn_at for member_events in events.values())
        (withdrew,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[a] Group stalled waiting")]
        if retry_not_before is None:
            assert withdrew.endswith(f"retrying in {POLL_PERIOD:.1f}s")
        else:
            lease_left = t0 + cast(int, lease_seconds) - withdrawn_at
            assert withdrew.endswith(
                f"retrying in {POLL_PERIOD:.1f}s; a member waits behind a lease with ~{lease_left}s left and the next "
                f"attempt's upload takes ~40s, so unless another deployment is untried, backing off "
                f"~{lease_left - 40}s before re-joining this deployment"
            )

    def test_a_group_member_whose_upload_fails_aborts_the_barrier_so_no_member_holds_its_slot(
        self, tmp_path, caplog
    ) -> None:
        """A member whose upload fails stops refreshing its slot and aborts the group's upload barrier, which is logged
        at once, naming that member and its error, so a member whose upload ends after that neither holds its slot nor
        waits for the others. The group's preparation then fails with the failed member's own error, once every
        member's entry is dequeued, the other member's working directory is set up and removed, and every refresh has
        stopped."""
        connections: dict[str, _LockHelperConnection] = {}
        shells = {alias: _PreparationShell() for alias in ("a", "b")}
        upload_failure = RemoteFileTransferException("Remote command failed with exit code 2", Exception("exit code 2"))
        polls_when_a_failed: list[int] = []
        logged_when_b_uploaded: list[str] = []
        queue_of_b_when_dequeued: list[list[dict]] = []

        def note_the_queue_of_b_when_dequeued(verb: str) -> None:
            if verb == "dequeue":
                queue_of_b_when_dequeued.append(connections["b"].queue())

        def fail_the_upload_of_a() -> None:
            polls_when_a_failed.append(len(connections["a"].polls()))
            raise upload_failure

        def upload_b_once_a_has_failed() -> None:
            # a removes its working directory once it has aborted the barrier and stopped its refreshes.
            _wait_until(lambda: bool(shells["a"].removals), "a to fail and remove its working directory")
            logged_when_b_uploaded.extend(record.getMessage() for record in caplog.records)

        a, connections["a"] = _heartbeat_host(
            tmp_path, alias="a", shell=shells["a"], before_upload=fail_the_upload_of_a
        )
        b, connections["b"] = _heartbeat_host(
            tmp_path,
            alias="b",
            shell=shells["b"],
            before_upload=upload_b_once_a_has_failed,
            before_call=note_the_queue_of_b_when_dequeued,
        )
        group = SshHostGroup((a, b))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        threads_before = set(threading.enumerate())

        with pytest.raises(RemoteFileTransferException) as excinfo, caplog.at_level("INFO"):
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                raise pytest.fail.Exception("the body must not run when a member fails to prepare")
        polls_when_raised = _poll_counts(connections)
        threading.Event().wait(20 * _TEST_HEARTBEAT_PERIOD_SECONDS)

        aborted = (
            "[a] Its upload failed: RemoteFileTransferException: Remote command failed with exit code 2; aborting the "
            "group's upload barrier, so no member waits at it any longer and none whose upload ends from now on holds "
            "its queue slot"
        )
        assert excinfo.value is upload_failure
        assert getattr(upload_failure, "failed_host_id", None) == "a"
        assert [
            (record.levelname, record.getMessage())
            for record in caplog.records
            if "upload barrier" in record.getMessage()
        ] == [("WARNING", aborted)]
        # Logged before the other member's upload had even begun.
        assert aborted in logged_when_b_uploaded
        # Only a refresh already under way when a's upload failed may have been answered after it.
        assert polls_when_raised["a"] <= polls_when_a_failed[0] + 1
        # b's entry was never held: as it was dequeued, with every member's, it had nothing set aside for it.
        ((entry_of_b,),) = queue_of_b_when_dequeued
        assert (entry_of_b.get("hold", False), entry_of_b.get("reserved_region", [])) == (False, [])
        assert connections["a"].queue() == connections["b"].queue() == []
        # b's working directory was set up with everything b uploaded, and removed once a had failed.
        assert shells["b"].held_at_setup == _UPLOADED
        assert [held for _, held in shells["b"].removals] == [{**_UPLOADED, **_VENV}]
        assert _poll_counts(connections) == polls_when_raised
        assert set(threading.enumerate()) - threads_before == set()

    def test_a_member_holding_its_slot_when_the_barrier_is_aborted_leaves_the_queue_at_once(
        self, tmp_path, caplog
    ) -> None:
        """Each member asks for every core of its host. Member a's upload ends first, so a holds its slot and every core
        of its host is set aside for it; b's upload then fails, which aborts the barrier. a dequeues its entry at once,
        rather than leave its cores set aside until the lock helper drops the entry as stale: a caller probing a's host
        as soon as the group's preparation has failed is quoted no wait, and commits there on its next poll."""
        connections: dict[str, _LockHelperConnection] = {}
        aborted_at: list[float] = []

        def fail_the_upload_of_b_once_a_holds() -> None:
            _wait_until(lambda: _holds_its_slot(connections["a"]), "a to hold its slot")
            aborted_at.append(time.time())
            raise RemoteFileTransferException("Remote command failed with exit code 2", Exception("exit code 2"))

        a, connections["a"] = _heartbeat_host(tmp_path, alias="a")
        b, connections["b"] = _heartbeat_host(tmp_path, alias="b", before_upload=fail_the_upload_of_b_once_a_holds)
        group = SshHostGroup((a, b))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=8, lnc_config=2)
        (joined,) = connections["a"].queue()
        caller = CoreLockManager(
            "a",
            8,
            NoopMetricsCollector(),
            executor=RemoteExecutor(cast(HostCommunication, connections["a"])),
            host_locking_version=3,
        )

        with caplog.at_level("INFO"), pytest.raises(RemoteFileTransferException):
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                raise pytest.fail.Exception("the body must not run when a member fails to prepare")
        quoted = caller.probe(num_logical_cores=4, lnc_config=2)
        polled = [caller.acquire(num_logical_cores=4, lnc_config=2).status for _ in range(2)]
        group.abandon_queue()

        events = self._read_events(connections["a"].locks_json)
        assert quoted.worst_case_eta == 0
        assert polled == [AllocationStatus.QUEUED, AllocationStatus.ALLOCATED]
        (dequeued,) = [
            i for i, e in enumerate(events) if e["event"] == "DEQUEUE" and e["entry_id"] == joined["entry_id"]
        ]
        (committed,) = [i for i, e in enumerate(events) if e["event"] == "COMMIT"]
        assert dequeued < committed
        assert events[dequeued]["ts"] - int(aborted_at[0]) <= POLL_PERIOD
        assert events[committed]["caller"].startswith(f"{caller.entry_id}:")

    def test_a_member_that_holds_its_slot_just_as_another_member_aborts_the_barrier_leaves_the_queue_too(
        self, tmp_path
    ) -> None:
        """Member a's upload ends while the barrier still stands, and b's upload fails just after that, before a holds its
        slot: a holds it all the same, then finds the barrier aborted, and dequeues its entry, so its host's cores are
        not left set aside for an attempt that cannot go on."""
        connections: dict[str, _LockHelperConnection] = {}
        shell_of_b = _PreparationShell()
        a_about_to_hold = threading.Event()

        def fail_the_upload_of_b_once_a_is_about_to_hold() -> None:
            _wait_until(a_about_to_hold.is_set, "a to be about to hold its slot")
            raise RemoteFileTransferException("Remote command failed with exit code 2", Exception("exit code 2"))

        a, connections["a"] = _heartbeat_host(tmp_path, alias="a")
        b, connections["b"] = _heartbeat_host(
            tmp_path, alias="b", shell=shell_of_b, before_upload=fail_the_upload_of_b_once_a_is_about_to_hold
        )
        real_hold = a._hold_queue_slot

        def hold_once_b_has_aborted(manager: CoreLockManager, hold_cap_seconds: int) -> bool:
            a_about_to_hold.set()
            # b removes its working directory once its failed upload has aborted the barrier.
            _wait_until(lambda: bool(shell_of_b.removals), "b to fail and abort the barrier")
            return real_hold(manager, hold_cap_seconds)

        group = SshHostGroup((a, b))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=8, lnc_config=2)
        (joined,) = connections["a"].queue()

        with (
            patch.object(a, "_hold_queue_slot", side_effect=hold_once_b_has_aborted),
            pytest.raises(RemoteFileTransferException),
        ):
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                raise pytest.fail.Exception("the body must not run when a member fails to prepare")
        queue_of_a = connections["a"].queue()
        group.abandon_queue()

        events = self._read_events(connections["a"].locks_json)
        assert queue_of_a == []
        assert [e["event"] for e in events if e.get("entry_id") == joined["entry_id"]] == ["ENQUEUE", "DEQUEUE"]

    def test_a_member_whose_setup_fails_once_every_upload_has_ended_leaves_no_member_entry_queued(
        self, tmp_path, caplog
    ) -> None:
        """Each of members a, b and c asks for every core of its host, and every upload has ended, so the barrier was
        released and each holds its slot with its host's cores set aside for the group, when c's setup fails. The
        failure is logged at once with its error, but not as aborting a barrier no member waits at any longer. Every
        member's entry is dequeued before the group's preparation raises, and before the other members remove their
        working directories, so a caller probing any of the hosts as soon as it has raised is quoted no wait, rather
        than one until the entries go stale or the attempt is abandoned."""
        connections: dict[str, _LockHelperConnection] = {}
        queued_at_removal: dict[str, list[dict]] = {}

        def note_the_queue_of(alias: str) -> Callable[[], None]:
            return lambda: queued_at_removal.update({alias: connections[alias].locked_queue()})

        members = []
        for alias in ("a", "b"):
            shell = _RemovalObservingShell(on_removal=note_the_queue_of(alias))
            member, connections[alias] = _heartbeat_host(tmp_path, alias=alias, shell=shell)
            members.append(member)
        c, connections["c"] = _heartbeat_host(tmp_path, alias="c", shell=_PreparationShell(venv_error=_VENV_ERROR))
        group = SshHostGroup((*members, c))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=12, lnc_config=2)
        joined = {alias: connection.queue()[0]["entry_id"] for alias, connection in connections.items()}

        with caplog.at_level("INFO"), pytest.raises(RemoteExecutionException):
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                raise pytest.fail.Exception("the body must not run when a member fails to prepare")
        queues = {alias: connection.queue() for alias, connection in connections.items()}
        quoted = {
            alias: CoreLockManager(
                alias,
                8,
                NoopMetricsCollector(),
                executor=RemoteExecutor(cast(HostCommunication, connection)),
                host_locking_version=3,
            ).probe(num_logical_cores=4, lnc_config=2)
            for alias, connection in connections.items()
        }

        failed = [
            (r.levelname, r.getMessage())
            for r in caplog.records
            if r.getMessage().startswith("[c] Its preparation failed")
        ]
        assert len(failed) == 1
        ((level, message),) = failed
        assert level == "WARNING"
        assert "Unable to initialize python virtual env" in message
        assert "after every member's upload had ended" in message
        assert not any("aborting the group's upload barrier" in r.getMessage() for r in caplog.records)
        assert queued_at_removal == {"a": [], "b": []}
        assert queues == {"a": [], "b": [], "c": []}
        assert {alias: outcome.worst_case_eta for alias, outcome in quoted.items()} == {"a": 0, "b": 0, "c": 0}
        for alias, connection in connections.items():
            events = [
                e["event"] for e in self._read_events(connection.locks_json) if e.get("entry_id") == joined[alias]
            ]
            assert events == ["ENQUEUE", "DEQUEUE"], alias

    @pytest.mark.parametrize("interrupted_again", [False, True], ids=["once", "again_as_the_entered_members_are_taken"])
    def test_an_interrupt_while_the_members_set_up_once_every_upload_has_ended_leaves_no_member_entry_queued(
        self, tmp_path, interrupted_again
    ) -> None:
        """Each of members a and b asks for every core of its host, and every upload has ended, so each holds its slot
        with its host's cores set aside for the group, when the group's wait for its members is interrupted while both
        set up. Every member's entry is dequeued before the interrupt propagates, and before the members, once their
        setups have ended, remove their working directories, rather than keep its host's cores set aside until the
        entries go stale or the attempt is abandoned. A second interrupt, landing as the group takes the second of the
        members that entered, skips that dequeue no more than the first does, and a, taken before it, still removes its
        directory as the interrupt propagates, once the entries are dequeued; b, which the group never took, is exited
        only once its preparation is finalized, here before its queue is read."""
        connections: dict[str, _LockHelperConnection] = {}
        queued_at_removal: dict[str, list[dict]] = {}
        setting_up: list[str] = []
        interrupted = threading.Event()

        def note_the_queue_of(alias: str) -> Callable[[], None]:
            return lambda: queued_at_removal.update({alias: connections[alias].locked_queue()})

        def set_up_once_interrupted(alias: str) -> Callable[[], None]:
            def set_up() -> None:
                setting_up.append(alias)
                _wait_until(interrupted.is_set, "the group's wait to be interrupted")

            return set_up

        members = []
        for alias in ("a", "b"):
            shell = _RemovalObservingShell(on_removal=note_the_queue_of(alias), on_setup=set_up_once_interrupted(alias))
            member, connections[alias] = _heartbeat_host(tmp_path, alias=alias, shell=shell)
            members.append(member)
        group = SshHostGroup(tuple(members))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=8, lnc_config=2)
        joined = {alias: connection.queue()[0]["entry_id"] for alias, connection in connections.items()}
        held_when_interrupted: dict[str, list[tuple[bool, int]]] = {}

        def interrupted_once_every_member_sets_up(*args, **kwargs) -> None:  # noqa: ARG001
            _wait_until(lambda: len(setting_up) == len(members), "every member to set up")
            for alias, connection in connections.items():
                held_when_interrupted[alias] = [
                    (entry.get("hold", False), len(entry.get("reserved_region", [])))
                    for entry in connection.locked_queue()
                ]
            interrupted.set()
            raise KeyboardInterrupt

        real_exit_attributed_to = host_management._exit_attributed_to
        taken: list[str] = []

        def interrupted_as_the_second_entered_member_is_taken(host_id: str, manager: Any) -> Any:
            taken.append(host_id)
            if len(taken) == 2:
                raise KeyboardInterrupt
            return real_exit_attributed_to(host_id, manager)

        with (
            patch.object(host_management, "wait", side_effect=interrupted_once_every_member_sets_up),
            patch.object(
                host_management, "_exit_attributed_to", side_effect=interrupted_as_the_second_entered_member_is_taken
            )
            if interrupted_again
            else contextlib.nullcontext(),
            pytest.raises(KeyboardInterrupt),
        ):
            with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                raise pytest.fail.Exception("the body must not run after an interrupt")
        removed_as_the_interrupt_propagated = set(queued_at_removal)
        queues = {alias: connection.queue() for alias, connection in connections.items()}
        # Finalizes here, rather than during a later test, the preparation of a member the group did not exit.
        gc.collect()
        group.abandon_queue()

        assert held_when_interrupted == {"a": [(True, 8)], "b": [(True, 8)]}
        assert removed_as_the_interrupt_propagated == ({"a"} if interrupted_again else {"a", "b"})
        assert queued_at_removal == {"a": [], "b": []}
        assert queues == {"a": [], "b": []}
        for alias, connection in connections.items():
            events = [
                e["event"] for e in self._read_events(connection.locks_json) if e.get("entry_id") == joined[alias]
            ]
            assert events == ["ENQUEUE", "DEQUEUE"], alias

    def test_a_group_member_without_a_slot_refreshes_nothing_and_holds_up_no_other_member(self, tmp_path) -> None:
        """A member whose soft-join failed has no slot to keep and starts no refreshes, and the end of its upload still
        counts: the member that did soft-join refreshes its slot until then, and stops."""
        connections: dict[str, _LockHelperConnection] = {}
        polls_when_a_uploaded: list[int] = []
        faults_on_b, fail_the_soft_join_of_b = _faults("error")

        def upload_b_once_a_refreshed_three_more_times() -> None:
            _wait_until(lambda: bool(polls_when_a_uploaded), "the upload of a")
            _wait_until(
                lambda: len(connections["a"].polls()) >= polls_when_a_uploaded[0] + 3,
                "three refreshes of a after its upload",
            )

        a, connections["a"] = _heartbeat_host(
            tmp_path, alias="a", after_upload=lambda: polls_when_a_uploaded.append(len(connections["a"].polls()))
        )
        b, connections["b"] = _heartbeat_host(
            tmp_path,
            alias="b",
            before_upload=upload_b_once_a_refreshed_three_more_times,
            before_call=fail_the_soft_join_of_b,
        )
        group = SshHostGroup((a, b))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        threads_before = set(threading.enumerate())

        with group.prepare_host(str(_artifact_dir(tmp_path)), collector) as paths:
            held = [_tree(Path(path)) for path in paths]

        polls_of_a = connections["a"].polls()
        (heartbeat_of_a,) = set(polls_of_a[2:]) - {polls_of_a[1]}
        assert faults_on_b == []
        assert held == [{**_UPLOADED, **_VENV}] * 2
        assert connections["b"].polls() == []
        assert len(polls_of_a) >= polls_when_a_uploaded[0] + 3
        assert not heartbeat_of_a.is_alive()
        assert set(threading.enumerate()) - threads_before == set()

    def test_a_group_member_sets_no_cores_aside_while_it_uploads_so_another_caller_starts_on_its_host(
        self, tmp_path
    ) -> None:
        """Each member of a group requests every core of its host. While member a uploads, its slot is not held, as a
        single host's is not, so a caller that queues behind it on a's host commits there. Once a's upload has ended,
        its slot is held with the attempt's hold cap, so its cores are set aside: a caller that queues on a's host while
        member b still uploads is turned away."""
        connections: dict[str, _LockHelperConnection] = {}
        seen: dict[str, Any] = {}

        def caller_on_a() -> CoreLockManager:
            executor = RemoteExecutor(cast(HostCommunication, connections["a"]))
            return CoreLockManager("a", 8, NoopMetricsCollector(), executor=executor, host_locking_version=3)

        def another_caller_starts_while_a_uploads() -> None:
            early = caller_on_a()
            seen["early"] = [early.acquire(num_logical_cores=1, lnc_config=2).status for _ in range(2)]
            seen["a_while_uploading"] = connections["a"].locked_queue()

        def upload_b_once_a_holds_its_slot() -> None:
            _wait_until(lambda: _holds_its_slot(connections["a"]), "a to hold its slot")
            late = caller_on_a()
            seen["late"] = [late.acquire(num_logical_cores=1, lnc_config=2).status for _ in range(2)]
            seen["a_while_b_uploads"] = connections["a"].locked_queue()
            late.dequeue()

        a, connections["a"] = _heartbeat_host(tmp_path, alias="a", before_upload=another_caller_starts_while_a_uploads)
        b, connections["b"] = _heartbeat_host(tmp_path, alias="b", before_upload=upload_b_once_a_holds_its_slot)
        group, hold_cap = _seeded_group(a, b)
        collector = _RecordingCollector()
        # Four logical cores per member at lnc=2: all eight cores of each host.
        group.soft_join_queue(collector, collective_ranks=8, lnc_config=2)
        (joined,) = connections["a"].queue()

        with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
            pass
        group.abandon_queue()

        assert seen["early"] == [AllocationStatus.QUEUED, AllocationStatus.ALLOCATED]
        (uploading,) = seen["a_while_uploading"]
        assert uploading["entry_id"] == joined["entry_id"]
        assert (uploading.get("hold", False), uploading.get("reserved_region", [])) == (False, [])
        assert seen["late"] == [AllocationStatus.QUEUED, AllocationStatus.QUEUED]
        held = seen["a_while_b_uploads"][0]
        assert (held["entry_id"], held["hold"], held["hold_cap"]) == (joined["entry_id"], True, hold_cap)
        # A region over the early caller's locked cores: set aside now, assembled once that lock ends.
        assert held["reserved_region"] == list(range(8))
        assert connections["a"].queue() == connections["b"].queue() == []

    @pytest.mark.parametrize("queued", [True, False], ids=["queued_before_failing", "not_queued"])
    def test_a_member_that_cannot_be_started_aborts_the_barrier_and_the_entered_members_are_cleaned_up(
        self, tmp_path, queued
    ) -> None:
        """Member b cannot be started: once member a holds its slot at the upload barrier, the pool's ``submit`` for b
        fails as when no thread can be started, after queuing b's preparation, which a worker has then already started,
        or before. The failure aborts the barrier, so a goes on rather than wait for b, and the group's preparation
        raises it once every member that entered has been cleaned up, b included when its preparation ran. No thread is
        left running and, once the group abandons its entries, no refresh appends one to a queue again."""
        connections: dict[str, _LockHelperConnection] = {}
        shells = {alias: _PreparationShell() for alias in ("a", "b")}
        b_started = threading.Event()
        a, connections["a"] = _heartbeat_host(tmp_path, alias="a", shell=shells["a"])
        b, connections["b"] = _heartbeat_host(tmp_path, alias="b", shell=shells["b"], before_upload=b_started.set)
        group = SshHostGroup((a, b))
        collector = _RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        pool = _pool_failing_its_second_submit(
            queued=queued,
            before_failing=lambda: _wait_until(lambda: _holds_its_slot(connections["a"]), "a to hold"),
            once_queued=lambda: _wait_until(b_started.is_set, "a worker to start b's preparation"),
        )
        raised: list[BaseException] = []

        def prepare() -> None:
            try:
                with group.prepare_host(str(_artifact_dir(tmp_path)), collector):
                    raise pytest.fail.Exception("the body must not run when a member cannot be started")
            except BaseException as error:  # noqa: BLE001
                raised.append(error)

        threads_before = set(threading.enumerate())
        with patch.object(host_management, "ThreadPoolExecutor", pool):
            # A daemon, so that a preparation that never ends fails the test rather than hang the session's exit.
            preparing = threading.Thread(target=prepare, daemon=True)
            preparing.start()
            preparing.join(timeout=30)
        assert not preparing.is_alive(), "the group's preparation did not end"
        group.abandon_queue()
        threading.Event().wait(20 * _TEST_HEARTBEAT_PERIOD_SECONDS)

        (error,) = raised
        assert isinstance(error, RuntimeError) and str(error) == "can't start new thread"
        assert [held for _, held in shells["a"].removals] == [{**_UPLOADED, **_VENV}]
        # b's preparation ran exactly when its work was queued, and was then cleaned up like a's.
        assert (shells["b"].held_at_setup is not None) is queued
        assert [held for _, held in shells["b"].removals] == ([{**_UPLOADED, **_VENV}] if queued else [])
        assert set(threading.enumerate()) - threads_before == set()
        assert connections["a"].queue() == connections["b"].queue() == []


# =============================================================================
# Rendezvous port: the first of a few consecutive ports from a base port that every member of a multi-node group can
# bind right now. The root member binds its collective address and every other member the wildcard address. Each check
# is a call of the real lock helper over the host's real remote executor, on a channel that runs it here (see
# _LockHelperChannel) against a _FakeNet of the host's: tables of the ports held on it, the addresses it has and the
# connections it can open. No real socket is opened and no real process started.
# =============================================================================

from test.utils.core_lock.client import CheckVerb  # noqa: E402
from test.utils.exceptions import LockHelperOutdatedError, RendezvousPortExhausted  # noqa: E402
from test.utils.host_communication import ParamikoCommunication  # noqa: E402
from test.utils.host_management import (  # noqa: E402
    CHECK_RPC_MARGIN_SECONDS,
    RENDEZVOUS_PORT_ATTEMPTS,
    select_common_port,
)

# What a bind of a port another socket holds, and one of an address that is not the host's, report.
_ADDRESS_IN_USE = "OSError: [Errno 98] Address already in use"
_ADDRESS_NOT_ASSIGNABLE = "OSError: [Errno 99] Cannot assign requested address"


def _verb_faults(faults: dict[str, list[_Fault | None]]) -> Callable[[str], _Fault | None]:
    """A ``before_call`` that gives each call of a verb in ``faults`` the next fault listed for that verb, None for none,
    and every other call no fault."""
    return lambda verb: faults[verb].pop(0) if faults.get(verb) else None


def _rendezvous_host(
    tmp_path: Path,
    net: _FakeNet | None = None,
    *,
    alias: str = "fakehost",
    faults: dict[str, list[_Fault | None]] | None = None,
    connection_type: type[_LockHelperConnection] = _LockHelperConnection,
    total_physical_cores: int = 8,
) -> tuple[SshHost, _LockHelperConnection]:
    """An SshHost ``alias`` whose remote executor is the real one, reaching the real lock helper over a
    ``connection_type`` on the host's network ``net`` (by default one on which every port is free and every connection
    opens); a call meets the faults ``faults`` lists for its verb (see ``_verb_faults``). Its SSH connection is a local
    shell, which records any command sent over it."""
    host = _make_ssh_host(tmp_path, total_physical_cores=total_physical_cores, ssh_alias=alias)
    host._comm = _paramiko_comm_on(_LocalShellConnection(cwd=tmp_path), alias=alias)
    connection = connection_type(tmp_path / f"{alias}-locks", _verb_faults(faults or {}), net)
    host._remote_executor = RemoteExecutor(cast(HostCommunication, connection))
    return host, connection


def _ssh_commands(hosts: Iterable[SshHost]) -> list[list[str]]:
    """The commands each of ``hosts``, reached over a local shell (see ``_rendezvous_host``), received over SSH."""
    commands = []
    for host in hosts:
        shell = cast(_LocalShellConnection, cast(ParamikoCommunication, host._comm)._connection)
        commands.append([sent.command for sent in shell.commands])
    return commands


def _checks(net: _FakeNet) -> list[tuple[str, int]]:
    """The address and port of each port-bind check sent to the host of ``net``, in order."""
    return [(address, port) for address, port in net.sent("check_port_bindable")]


def _ports_checked(net: _FakeNet) -> list[int]:
    return [port for _, port in _checks(net)]


def _listeners(net: _FakeNet) -> list[tuple[str, int, int, int]]:
    """The address, port, connections and lifetime of each rendezvous listener the host of ``net`` was asked to start."""
    return [
        (address, port, connections, lifetime)
        for address, port, connections, lifetime in net.sent("start_rendezvous_listener")
    ]


def _connects(net: _FakeNet) -> list[tuple[str, int, float]]:
    """The address, port and connection-attempt wait of each connection check sent to the host of ``net``."""
    return [(address, port, wait) for address, port, wait in net.sent("check_rendezvous_reachable")]


def _helper_without_the_checks() -> str:
    """The real lock helper's source without its rendezvous checks: a helper of the current version deployed before
    they were added to it."""
    module = ast.parse(Path(remote_lock_scripts.__file__).read_text())
    checks = {verb.value for verb in CheckVerb}
    module.body = [node for node in module.body if not (isinstance(node, ast.FunctionDef) and node.name in checks)]
    return ast.unparse(module)


def _helper_answering(answer: object) -> str:
    """The real lock helper's source with each rendezvous check answering ``answer`` as its result, as one newer than
    this client, or a broken one, might."""
    checks = "".join(f"\n\ndef {verb.value}(*args, **kwargs):\n    return _Answer()\n" for verb in CheckVerb)
    return (
        Path(remote_lock_scripts.__file__).read_text()
        + f"\n\nclass _Answer:\n    def to_dict(self):\n        return {answer!r}\n{checks}"
    )


def _redeploy(connection: _LockHelperConnection, source: str) -> None:
    """Replace the lock helper deployed on ``connection``'s host with ``source``."""
    (connection.lock_dir / "lock_helpers.py").write_text(source)


def _helper_predating_release_by_entry_id() -> str:
    """The real lock helper's source as a helper of the version before this one's, whose release names no queue
    entry: it rejects an entry id as a keyword it does not know, before it does anything. Nor does it know that a lock
    records the entry that took it: the state it writes records no lock's owner, as a helper of that version writes
    none, keeping none that a newer helper recorded."""
    source = Path(remote_lock_scripts.__file__).read_text()
    version = f"SCRIPT_VERSION = {remote_lock_scripts.SCRIPT_VERSION}"
    assert version in source, "the helper's source states its version"
    older = source.replace(version, f"SCRIPT_VERSION = {remote_lock_scripts.SCRIPT_VERSION - 1}", 1)
    return older + (
        "\n\n_release_naming_an_entry = release\n\n\n"
        "def release(locks_file, core_ids, version, caller_id=None, expected_expiry=None):\n"
        "    return _release_naming_an_entry(locks_file, core_ids, version, caller_id, expected_expiry)\n"
        "\n\n_state_with_its_owners = LockState.to_dict\n\n\n"
        "def _state_without_owners(self):\n"
        "    state = _state_with_its_owners(self)\n"
        '    state.pop("physical_neuron_cores_lock_owner", None)\n'
        "    return state\n\n\n"
        "LockState.to_dict = _state_without_owners\n"
    )


class _SlowToReopenConnection(_LockHelperConnection):
    """A ``_LockHelperConnection`` on which every channel after the first takes ``REOPEN_SECONDS`` to open, on the
    patched clock, as over a connection that has become slow."""

    REOPEN_SECONDS = 12.0

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:
        if self._channels:
            time.sleep(self.REOPEN_SECONDS)
        return super().open_channel(command, timeout=timeout)


class TestSelectCommonPort:
    """``select_common_port`` tries consecutive ports from the base port in increasing order and returns the first one
    the check reports free, trying at most ``max_attempts`` ports and none past 65535."""

    BASE = 61234

    @staticmethod
    def _free_on_every_member(*held_by_member: set[int]) -> tuple[Callable[[int], bool], list[int]]:
        """A check that a port is free on every member, member k holding the ports ``held_by_member[k]``, and the
        list of the ports it is asked about."""
        asked: list[int] = []

        def is_free(port: int) -> bool:
            asked.append(port)
            return all(port not in held for held in held_by_member)

        return is_free, asked

    def test_picks_the_first_port_free_on_every_member(self) -> None:
        base = self.BASE
        is_free, asked = self._free_on_every_member({base}, {base + 1}, {base, base + 2}, set())

        assert select_common_port(base, is_free) == base + 3
        assert asked == [base, base + 1, base + 2, base + 3]

    def test_gives_up_after_max_attempts_ports(self) -> None:
        # The port right after the ones tried is free, but the search never reaches it.
        is_free, asked = self._free_on_every_member(set(range(self.BASE, self.BASE + 3)))

        assert select_common_port(self.BASE, is_free, max_attempts=3) is None
        assert asked == [self.BASE, self.BASE + 1, self.BASE + 2]

    def test_tries_rendezvous_port_attempts_ports_by_default(self) -> None:
        tried = range(self.BASE, self.BASE + RENDEZVOUS_PORT_ATTEMPTS)
        is_free, asked = self._free_on_every_member(set(tried))

        assert select_common_port(self.BASE, is_free) is None
        assert asked == list(tried)

    def test_never_tries_a_port_past_65535(self) -> None:
        is_free, asked = self._free_on_every_member(set(range(65533, 65536)))

        assert select_common_port(65533, is_free, max_attempts=8) is None
        assert asked == [65533, 65534, 65535]

    @pytest.mark.parametrize(
        ("base_port", "max_attempts"),
        [(0, 1), (65536, 1), (61234, 0)],
        ids=["base_below_the_port_range", "base_above_the_port_range", "no_attempts"],
    )
    def test_a_search_that_cannot_try_a_port_is_rejected(self, base_port: int, max_attempts: int) -> None:
        is_free, asked = self._free_on_every_member()

        with pytest.raises(ValueError):
            select_common_port(base_port, is_free, max_attempts=max_attempts)
        assert asked == []


class TestSshHostPortBindCheck:
    """``SshHost._can_bind_port`` asks the host's lock helper, over the attempt's remote executor and without its file
    lock, to bind the port on a throwaway socket, and reports whether the bind succeeded."""

    def test_a_port_another_socket_holds_cannot_be_bound_and_a_free_one_can(self, tmp_path) -> None:
        net = _FakeNet(held={61234})
        host, connection = _rendezvous_host(tmp_path, net)
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            bindable = [host._can_bind_port("10.0.0.1", port) for port in (61234, 61235)]

        assert bindable == [False, True]
        # The checks closed every socket they opened, so nothing is left bound.
        assert [sock.closed for sock in net.sockets] == [True, True]
        # Contract: each check is a call of the lock helper, given the control-command wait for its answer; nothing goes
        # over SSH and no lock state is touched.
        assert [(check.verb, check.timeout) for check in net.checks] == [
            ("check_port_bindable", HostCommunication.CONTROL_COMMAND_TIMEOUT)
        ] * 2
        assert _ssh_commands([host]) == [[]]
        assert not os.path.exists(connection.locks_json)

    @pytest.mark.parametrize(
        "net",
        [lambda: _FakeNet(held={61234}), lambda: _FakeNet(closing={61234})],
        ids=["listener", "connection_still_closing"],
    )
    def test_a_port_is_not_free_while_any_socket_holds_it(self, tmp_path, net: Callable[[], _FakeNet]) -> None:
        # A capture that ended just before can leave its rendezvous port held by connections still closing.
        host, _ = _rendezvous_host(tmp_path, net())

        assert host._can_bind_port("127.0.0.1", 61234) is False

    def test_an_ipv6_literal_is_bound_as_recorded(self, tmp_path) -> None:
        net = _FakeNet(held={61234})
        host, _ = _rendezvous_host(tmp_path, net)

        bindable = [host._can_bind_port("fd00::1", 61234), host._can_bind_port("fd00::1", 61235)]

        assert bindable == [False, True]
        assert net.binds == [("fd00::1", 61234), ("fd00::1", 61235)]
        assert {sock.family for sock in net.sockets} == {socket.AF_INET6}

    @pytest.mark.parametrize(
        ("net", "address", "detail"),
        [
            (lambda: _FakeNet(unassignable={"192.0.2.1"}), "192.0.2.1", "Cannot assign requested address"),
            (lambda: _FakeNet(unresolvable={"rendezvous-root.invalid"}), "rendezvous-root.invalid", "gaierror"),
            (lambda: _FakeNet(unencodable={"rendezvous-root..peer"}), "rendezvous-root..peer", "UnicodeError"),
            (lambda: _FakeNet(without_family={socket.AF_INET6}), "fd00::1", "Address family not supported"),
        ],
        ids=["not_the_hosts_address", "unresolvable_name", "name_that_cannot_be_encoded", "family_the_host_lacks"],
    )
    def test_an_address_that_is_not_the_hosts_is_reported_as_unassignable(
        self, tmp_path, caplog, net: Callable[[], _FakeNet], address: str, detail: str
    ) -> None:
        """No port can ever be bound on an address the host does not have, nor on a name the host cannot resolve or of
        a family it cannot open a socket for, which is not the same as a port taken right now: the check says so
        instead of reporting the port as not free, and logs why."""
        host, _ = _rendezvous_host(tmp_path, net())

        with caplog.at_level("WARNING"), pytest.raises(host_management._AddressNotAssignable) as raised:
            host._can_bind_port(address, 61234)

        assert (raised.value.host_id, raised.value.address) == (host.ssh_alias, address)
        assert detail in raised.value.detail
        assert detail in caplog.text

    @pytest.mark.parametrize("fault", ["error", "lost"], ids=["helper_error", "channel_lost"])
    def test_a_check_that_gets_no_answer_reports_the_port_as_not_bindable(self, tmp_path, fault: _Fault) -> None:
        net = _FakeNet()
        host, _ = _rendezvous_host(tmp_path, net, faults={"check_port_bindable": [fault]})

        assert host._can_bind_port("10.0.0.1", 61234) is False
        assert len(net.checks) == 1

    def test_a_check_left_unanswered_ends_at_its_deadline_and_reports_the_port_as_not_bindable(self, tmp_path) -> None:
        """The call is delivered and never answered: the executor gives up once the wait the check was given is over,
        rather than holding the members' cores until the control-command wait."""
        net = _FakeNet()
        host, _ = _rendezvous_host(tmp_path, net, faults={"check_port_bindable": ["stalled"]})

        started = time.monotonic()
        bindable = host._can_bind_port("10.0.0.1", 61234, deadline_monotonic=started + 2.5)
        took = time.monotonic() - started

        assert bindable is False
        (check,) = net.checks
        assert check.timeout == pytest.approx(2.5, abs=0.2)
        assert 2.0 <= took < 5.0

    def test_a_check_that_could_not_tell_whether_the_port_is_free_reports_it_as_not_bindable(
        self, tmp_path, caplog
    ) -> None:
        """The host was out of descriptors when the check opened its socket, which says nothing about the address or
        the port: the port is not used, and the address is not taken for one the host can never bind."""
        net = _FakeNet(errors={"socket": OSError(errno.EMFILE, "Too many open files")})
        host, _ = _rendezvous_host(tmp_path, net)

        with caplog.at_level("WARNING"):
            assert host._can_bind_port("10.0.0.1", 61234) is False

        assert "could not tell" in caplog.text and "Too many open files" in caplog.text
        assert net.binds == []

    def test_a_check_that_cannot_be_given_its_least_wait_is_not_sent(self, tmp_path) -> None:
        net = _FakeNet()
        host, _ = _rendezvous_host(tmp_path, net)
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            bindable = host._can_bind_port("10.0.0.1", 61234, deadline_monotonic=100.0 + 1.9)

        assert bindable is False
        assert net.checks == []

    def test_a_check_is_given_its_calls_margin_and_a_second_at_least(self) -> None:
        """Contract pin: the least wait a check is given is its lock helper call's margin, one second, and a second for
        the check itself."""
        assert CHECK_RPC_MARGIN_SECONDS == 1.0
        assert host_management._MIN_CHECK_WAIT_SECONDS == CHECK_RPC_MARGIN_SECONDS + 1.0 == 2.0


class _SlowExecutor:
    """Hands out ``executor`` only after ``seconds`` on the patched clock, as an executor reopening its channel does."""

    def __init__(self, executor: RemoteExecutor, seconds: float) -> None:
        self._executor = executor
        self._seconds = seconds

    def __call__(self) -> RemoteExecutor:
        time.sleep(self._seconds)
        return self._executor


class TestSshHostRendezvousReachability:
    """Before a multi-node launch the root listens on its rendezvous endpoint for a short while and every other member
    connects to it there. ``SshHost._start_rendezvous_listener`` has the lock helper bind and listen and hand the
    listener to a detached process of the deployed helper, and returns once it listens. ``SshHost._rendezvous_reachable``
    reports whether a connection to the endpoint opened, and None when its check could not tell."""

    def test_the_listener_listens_before_the_call_returns_and_is_served_by_the_deployed_helper(self, tmp_path) -> None:
        net = _FakeNet()
        host, connection = _rendezvous_host(tmp_path, net)

        not_listening = host._start_rendezvous_listener("10.0.0.1", 61234, 3, 10, time.monotonic() + 10)

        assert not_listening is None
        (listener,) = net.sockets
        assert (listener.bound, listener.backlog, listener.closed) == (("10.0.0.1", 61234), 3, True)
        (spawned,) = net.spawned
        # The detached process runs the deployed helper file the call itself loaded, on the socket it inherits.
        assert spawned.argv[1:] == [
            str(connection.lock_dir / "lock_helpers.py"),
            "rendezvous-listen",
            str(listener.fd),
            "3",
            "10",
        ]
        assert spawned.options["pass_fds"] == (listener.fd,) and spawned.options["start_new_session"] is True
        assert spawned.passed_open
        assert _ssh_commands([host]) == [[]]

    def test_a_connection_the_root_accepts_is_reported_as_made(self, tmp_path) -> None:
        net = _FakeNet()
        host, _ = _rendezvous_host(tmp_path, net)
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            reached = host._rendezvous_reachable("10.0.0.1", 61234, 110.0)

        assert reached == (True, "")
        # With time to spare, the attempt waits its full time for the root to answer, inside the call's own wait.
        assert net.connects == [("10.0.0.1", 61234, RENDEZVOUS_CONNECT_TIMEOUT_SECONDS)]
        assert [check.timeout for check in net.checks] == [10.0]

    @pytest.mark.parametrize("answer", [_refused, _timed_out], ids=["refused", "no_answer_in_the_attempts_full_wait"])
    def test_a_connection_that_could_not_be_opened_in_the_attempts_full_wait_is_reported_as_not_made(
        self, tmp_path, answer: Callable[[], BaseException]
    ) -> None:
        net = _FakeNet(cannot_connect=answer())
        host, _ = _rendezvous_host(tmp_path, net)
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            connected, detail = host._rendezvous_reachable("10.0.0.1", 61234, 110.0)

        assert connected is False
        assert detail == f"{type(answer()).__name__}: {answer()}"

    def test_an_attempt_that_ran_out_of_a_wait_shortened_by_the_time_left_cannot_tell(self, tmp_path) -> None:
        """Four seconds are left until the root stops listening: the call is given them, and its attempt to connect
        three, the call's margin less. That the attempt got no answer in three seconds says nothing about whether the
        root is reachable in the four an attempt is given."""
        net = _FakeNet(cannot_connect=_timed_out())
        host, _ = _rendezvous_host(tmp_path, net)
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            connected, detail = host._rendezvous_reachable("10.0.0.1", 61234, 104.0)

        assert connected is None
        assert "too little time" in detail and "TimeoutError: timed out" in detail
        assert net.connects == [("10.0.0.1", 61234, 4.0 - CHECK_RPC_MARGIN_SECONDS)]
        assert [check.timeout for check in net.checks] == [4.0]

    def test_a_refusal_under_a_shortened_wait_is_reported_as_not_made(self, tmp_path) -> None:
        net = _FakeNet(cannot_connect=_refused())
        host, _ = _rendezvous_host(tmp_path, net)
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            connected, detail = host._rendezvous_reachable("10.0.0.1", 61234, 104.0)

        assert connected is False
        assert "Connection refused" in detail

    def test_a_shortened_wait_that_ran_out_on_any_address_of_the_root_cannot_tell(self, tmp_path) -> None:
        """The root's name resolves to an IPv6 address, where an attempt gets no answer, and an IPv4 one, where it is
        refused. Four seconds are left until the root stops listening, so the check's attempts share the three that the
        call's margin leaves, all of which the IPv6 attempt waits out. That says nothing about whether the root is
        reachable in the four an attempt is given, so the check cannot tell, whatever the IPv4 address would have
        answered."""
        clock = _FakeClock(start=100.0)
        net = _FakeNet(
            resolves={"rendezvous-root.peer": ["fd00::1", "10.0.0.1"]},
            answers={"fd00::1": _timed_out(), "10.0.0.1": _refused()},
            sleep=clock.sleep,
        )
        host, _ = _rendezvous_host(tmp_path, net)

        with patch("time.monotonic", clock.time):
            connected, detail = host._rendezvous_reachable("rendezvous-root.peer", 61234, 104.0)

        assert connected is None
        assert "too little time" in detail
        assert net.connects == [("fd00::1", 61234, 4.0 - CHECK_RPC_MARGIN_SECONDS)]

    @pytest.mark.parametrize(
        ("net", "address", "detail"),
        [
            (lambda: _FakeNet(unresolvable={"rendezvous-root.invalid"}), "rendezvous-root.invalid", "gaierror"),
            (lambda: _FakeNet(unencodable={"rendezvous-root..peer"}), "rendezvous-root..peer", "UnicodeError"),
        ],
        ids=["unresolvable_name", "name_that_cannot_be_encoded"],
    )
    def test_a_root_name_the_member_cannot_resolve_is_reported_as_not_reached(
        self, tmp_path, net: Callable[[], _FakeNet], address: str, detail: str
    ) -> None:
        host, _ = _rendezvous_host(tmp_path, net())

        connected, reason = host._rendezvous_reachable(address, 61234, time.monotonic() + 10)

        assert connected is False
        assert detail in reason

    @pytest.mark.parametrize(
        ("net", "address", "detail"),
        [
            (lambda: _FakeNet(unassignable={"192.0.2.1"}), "192.0.2.1", "Cannot assign requested address"),
            (lambda: _FakeNet(unencodable={"rendezvous-root..peer"}), "rendezvous-root..peer", "UnicodeError"),
            (lambda: _FakeNet(without_family={socket.AF_INET6}), "fd00::1", "Address family not supported"),
        ],
        ids=["not_the_hosts_address", "name_that_cannot_be_encoded", "family_the_host_lacks"],
    )
    def test_a_listener_on_an_address_that_is_not_the_hosts_reports_it_as_unassignable(
        self, tmp_path, net: Callable[[], _FakeNet], address: str, detail: str
    ) -> None:
        fake_net = net()
        host, _ = _rendezvous_host(tmp_path, fake_net)

        with pytest.raises(host_management._AddressNotAssignable) as raised:
            host._start_rendezvous_listener(address, 61234, 3, 10, time.monotonic() + 10)

        assert (raised.value.host_id, raised.value.address) == (host.ssh_alias, address)
        assert detail in raised.value.detail
        assert fake_net.spawned == []

    def test_a_listener_whose_port_was_taken_since_it_was_checked_reports_why_it_does_not_listen(
        self, tmp_path
    ) -> None:
        net = _FakeNet(held={61234})
        host, _ = _rendezvous_host(tmp_path, net)

        not_listening = host._start_rendezvous_listener("10.0.0.1", 61234, 3, 10, time.monotonic() + 10)

        assert not_listening == _ADDRESS_IN_USE
        assert net.spawned == []

    def test_checks_that_get_no_answer_cannot_tell(self, tmp_path) -> None:
        """Neither call is answered, which says nothing about the network between the hosts. Each waits no longer than
        the time left before ``until_monotonic``."""
        net = _FakeNet()
        faults: dict[str, list[_Fault | None]] = {
            "start_rendezvous_listener": ["lost"],
            "check_rendezvous_reachable": ["error"],
        }
        host, _ = _rendezvous_host(tmp_path, net, faults=faults)
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time):
            not_listening = host._start_rendezvous_listener("10.0.0.1", 61234, 3, 10, 107.5)
            connected, detail = host._rendezvous_reachable("10.0.0.1", 61234, 107.5)

        assert not_listening is not None and "Socket is closed" in not_listening
        assert connected is None and "the check got no answer" in detail
        assert [check.timeout for check in net.checks] == [7.5, 7.5]
        assert net.spawned == []

    def test_a_connection_check_left_unanswered_ends_at_its_deadline_and_cannot_tell(self, tmp_path) -> None:
        net = _FakeNet()
        host, _ = _rendezvous_host(tmp_path, net, faults={"check_rendezvous_reachable": ["stalled"]})

        started = time.monotonic()
        connected, detail = host._rendezvous_reachable("10.0.0.1", 61234, started + 2.5)
        took = time.monotonic() - started

        assert connected is None
        assert "deadline" in detail
        assert 2.0 <= took < 5.0

    def test_a_check_whose_channel_reopens_only_after_the_time_left_is_not_sent(self, tmp_path) -> None:
        """A check lost its channel with the connection. The next check's executor opens a new channel first, which
        takes longer than was left until the root stops listening: the deadline counts from when the call was made, so
        the check is not sent once it has passed, and cannot tell."""
        net = _FakeNet(cannot_connect=_refused())
        host, _ = _rendezvous_host(
            tmp_path,
            net,
            faults={"check_rendezvous_reachable": ["lost"]},
            connection_type=_SlowToReopenConnection,
        )
        clock = _FakeClock(start=100.0)

        with patch("time.monotonic", clock.time), patch("time.sleep", clock.sleep):
            lost = host._rendezvous_reachable("10.0.0.1", 61234, 110.0)
            reopened = host._rendezvous_reachable("10.0.0.1", 61234, 110.0)

        assert lost[0] is None and "Socket is closed" in lost[1]
        assert reopened[0] is None and "the check got no answer" in reopened[1]
        # Only the check whose channel was lost reached the host; the next one was never sent.
        assert [check.verb for check in net.checks] == ["check_rendezvous_reachable"]
        assert net.connects == []
        assert clock.time() == 100.0 + _SlowToReopenConnection.REOPEN_SECONDS


# Each check a host makes before a multi-node launch, run with ``until`` (a ``time.monotonic()`` value) as its deadline.
_HOST_CHECKS: dict[str, Callable[[SshHost, float], Any]] = {
    "check_port_bindable": lambda host, until: host._can_bind_port("10.0.0.1", 61234, deadline_monotonic=until),
    "start_rendezvous_listener": lambda host, until: host._start_rendezvous_listener("10.0.0.1", 61234, 3, 10, until),
    "check_rendezvous_reachable": lambda host, until: host._rendezvous_reachable("10.0.0.1", 61234, until),
}


def _could_not_tell(verb: str, result: Any) -> bool:
    """Whether ``result``, what the host check of ``verb`` (see ``_HOST_CHECKS``) returned, is what that check returns
    when it cannot tell: a port that is not used, a reason the listener does not listen, no verdict on the connection."""
    if verb == "check_port_bindable":
        return result is False
    if verb == "start_rendezvous_listener":
        return isinstance(result, str)
    return isinstance(result, tuple) and result[0] is None


class TestSshHostRendezvousCheckCalls:
    """Each rendezvous check a host makes is a call of its deployed lock helper over the attempt's remote executor. A
    helper that predates the checks fails the check for good; an answer this client cannot read, an error on the host
    that need not recur and a call that no longer fits before the check's deadline each leave the check unable to tell,
    which is never taken for a fact about the host's addresses."""

    @pytest.mark.parametrize("verb", list(_HOST_CHECKS))
    def test_a_host_whose_deployed_helper_predates_the_checks_must_have_it_redeployed(self, tmp_path, verb) -> None:
        """The deployed helper is of this client's version but has no rendezvous checks, so none can pass on the host
        until it is redeployed: the check says so, rather than reporting a port that is not free or a check that could
        not tell, which the retry loop would try again until the request ran out of time."""
        host, connection = _rendezvous_host(tmp_path)
        _redeploy(connection, _helper_without_the_checks())

        with pytest.raises(LockHelperOutdatedError) as raised:
            _HOST_CHECKS[verb](host, time.monotonic() + 10)

        assert (raised.value.host_id, raised.value.verb) == (host.ssh_alias, verb)
        assert f"on {host.ssh_alias} lacks the rendezvous checks" in str(raised.value)
        assert "must be redeployed" in str(raised.value)
        assert not isinstance(raised.value, (QueuePatienceRotation, *host_management._LOCK_RPC_FAILURES))

    @pytest.mark.parametrize("verb", list(_HOST_CHECKS))
    def test_an_answer_this_client_cannot_read_cannot_tell(self, tmp_path, caplog, verb) -> None:
        """The deployed helper answers with an outcome this client does not know, as a newer one might: the check got
        no answer it can use."""
        host, connection = _rendezvous_host(tmp_path)
        _redeploy(connection, _helper_answering({"outcome": "FILTERED", "detail": ""}))

        with caplog.at_level("WARNING"):
            result = _HOST_CHECKS[verb](host, time.monotonic() + 10)

        assert _could_not_tell(verb, result)
        assert "cannot be read" in caplog.text + str(result)

    @pytest.mark.parametrize("verb", list(_HOST_CHECKS))
    def test_a_check_that_met_an_error_that_need_not_recur_cannot_tell(self, tmp_path, verb) -> None:
        """The host's resolver could not answer for the time being, which says nothing about the address: the check
        cannot tell, rather than finding an address the host can never use."""
        net = _FakeNet(
            errors={"getaddrinfo": socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")}
        )
        host, _ = _rendezvous_host(tmp_path, net)

        result = _HOST_CHECKS[verb](host, time.monotonic() + 10)

        assert _could_not_tell(verb, result)
        assert (net.binds, net.spawned, net.connects) == ([], [], [])

    @pytest.mark.parametrize("verb", list(_HOST_CHECKS))
    def test_a_check_is_not_sent_once_obtaining_the_executor_took_the_time_left(self, tmp_path, verb) -> None:
        """Five seconds are left before the check's deadline, and handing out the executor takes six, as building it
        again does: the check's wait is sized only once the executor is at hand, so it is not sent."""
        net = _FakeNet()
        host, _ = _rendezvous_host(tmp_path, net)
        assert host._remote_executor is not None
        clock = _FakeClock(start=100.0)

        with (
            patch("time.monotonic", clock.time),
            patch("time.sleep", clock.sleep),
            patch.object(host, "_get_remote_executor", _SlowExecutor(host._remote_executor, 6.0)),
        ):
            result = _HOST_CHECKS[verb](host, 105.0)

        assert _could_not_tell(verb, result)
        assert net.checks == []


def _a_lock_expiring_a_second_later(state: dict, _entry_id: str) -> None:
    """Make the lock of the lowest locked core in the lock state ``state`` expire a second after the others."""
    expiries = state["physical_neuron_cores_lock_timeout"]
    expiries[min(expiries, key=int)] += 1


def _half_the_locks_naming(state: dict, entry_id: str) -> None:
    """Record ``entry_id`` as the owner of the locks of the lower half of the locked cores in the lock state
    ``state``, and no owner for the others."""
    cores = sorted(state["physical_neuron_cores_lock_timeout"], key=int)
    state["physical_neuron_cores_lock_owner"] = dict.fromkeys(cores[: len(cores) // 2], entry_id)


class TestSshHostReleaseOverAnOlderDeployedHelper:
    """A release the deployed lock helper rejected for an argument it does not know, as one older than this client's
    rejects the queue entry a release names, did nothing on the host: it is sent again once this client's helper has
    been deployed in its place, through the deploy that replaces only an older helper."""

    def test_a_release_an_older_helper_rejected_is_sent_again_once_this_clients_helper_replaced_it(
        self, tmp_path
    ) -> None:
        """The cores are committed under this client's helper, which is then replaced by one of the version before,
        as an older client's deploy that writes its own copy whatever is there replaces it. That helper rejects the
        release; this client's helper is deployed again and the release sent once more unlocks the cores, so none is
        left to its lease and no failed release is counted."""
        host, connection = _rendezvous_host(tmp_path)
        collector = _RecordingCollector()

        with (
            _on_fake_time(_FakeClock(start=_REALISTIC_EPOCH)),
            patch.object(host, "get_instance_type", return_value="trn2"),
        ):
            with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2):
                locked = _core_locks(connection.locks_json)
                _redeploy(connection, _helper_predating_release_by_entry_id())

        assert len(locked) == 4
        assert _core_locks(connection.locks_json) == {}
        assert (connection.lock_dir / "lock_helpers.py").read_text() == core_lock_client.get_lock_helpers_content()
        assert [verb for verb, _ in connection.answered()][-2:] == ["initialize", "release"]
        assert connection.errored() == ["release"]
        assert _release_failures(collector) == []

    def test_a_release_an_older_helper_rejected_is_sent_again_by_its_expiry_alone_when_the_redeploy_failed(
        self, tmp_path, caplog
    ) -> None:
        """The older helper rejects the release, and the deploy that would replace it fails. The rejected release did
        nothing, so the one sent again is the first to take effect: it names the commit's expiry alone, which the older
        helper accepts, and unlocks the cores; no failed release is counted."""
        faults: dict[str, list[_Fault | None]] = {"initialize": ["error"]}
        host, connection = _rendezvous_host(tmp_path, faults=faults)
        collector = _RecordingCollector()

        with (
            caplog.at_level("WARNING"),
            _on_fake_time(_FakeClock(start=_REALISTIC_EPOCH)),
            patch.object(host, "get_instance_type", return_value="trn2"),
        ):
            with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2):
                locked = _core_locks(connection.locks_json)
                _redeploy(connection, _helper_predating_release_by_entry_id())

        assert len(locked) == 4
        assert _core_locks(connection.locks_json) == {}
        assert faults == {"initialize": []}
        assert "[fakehost] Redeploying the lock helper before retrying the release failed" in caplog.text
        assert connection.errored() == ["release", "initialize"]
        assert [verb for verb, _ in connection.answered()][-1] == "release"
        assert _release_failures(collector) == []

    def test_cores_an_older_helper_deployed_between_two_allocations_locked_are_unlocked_by_their_expiry(
        self, tmp_path
    ) -> None:
        """The first allocation commits and releases under this client's helper. An older helper then replaces it, and
        this client, whose host's locking version is known by then, commits its next allocation through that helper,
        which records no owner for the lock. It rejects the release naming the entry; once this client's helper is
        deployed again, the release sent once more names the commit's expiry alone, so it unlocks the cores although
        their lock records no owner, and no failed release is counted."""
        host, connection = _rendezvous_host(tmp_path)
        collector = _RecordingCollector()

        with (
            _on_fake_time(_FakeClock(start=_REALISTIC_EPOCH)),
            patch.object(host, "get_instance_type", return_value="trn2"),
        ):
            with host.get_core_allocation(_RecordingCollector(), collective_ranks=2, lnc_config=2):
                pass
            _redeploy(connection, _helper_predating_release_by_entry_id())
            with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2):
                locked = _core_locks(connection.locks_json)
                state_while_locked = json.loads(Path(connection.locks_json).read_text())

        assert len(locked) == 4
        assert "physical_neuron_cores_lock_owner" not in state_while_locked
        assert _core_locks(connection.locks_json) == {}
        assert (connection.lock_dir / "lock_helpers.py").read_text() == core_lock_client.get_lock_helpers_content()
        assert connection.errored() == ["release"]
        assert _release_failures(collector) == []

    @pytest.mark.parametrize(
        ("release_faults", "rewrite", "answered", "still_locked", "outcome"),
        [
            pytest.param((), None, 2, 0, "released them by their lock's expiry alone", id="unlocked_by_their_expiry"),
            pytest.param(
                (None, "error"),
                None,
                1,
                4,
                "releasing them by their lock's expiry alone failed, so they may stay locked until their lease expires",
                id="the_release_by_their_expiry_fails",
            ),
            pytest.param(
                (),
                _a_lock_expiring_a_second_later,
                2,
                1,
                "releasing them by their lock's expiry alone left cores",
                id="the_release_by_their_expiry_leaves_one_locked",
            ),
            pytest.param(
                ("error",),
                _half_the_locks_naming,
                2,
                0,
                "released them by their lock's expiry alone",
                id="sent_again_after_a_failure_it_unlocks_only_what_the_locks_name",
            ),
        ],
    )
    def test_cores_a_release_left_locked_under_a_lock_without_an_owner_are_sent_a_release_by_their_expiry_and_counted(
        self, tmp_path, caplog, release_faults, rewrite, answered, still_locked, outcome
    ) -> None:
        """While the cores are locked, an older helper deployed in place of this client's, through which another caller
        polls, saves the lock state without the owner of any lock, and this client's helper is then deployed again. The
        release names the attempt's entry, which no lock records now, so the helper unlocks nothing. The cores still
        carry the commit's lock expiry, which no other caller's lock can have while the lease is live, so one release
        naming that expiry alone is sent for them, rather than leaving them all locked until the lease expires, as they
        once were. That release unlocks them; or it fails, leaving them locked; or one core's lock now carries a later
        expiry, which it cannot name, so it leaves that core locked. Or the first release fails before reaching the
        helper, while the locks of half the cores still record the entry: the one sent again after a reconnect unlocks
        those, and the one naming the expiry alone the others. Either way the release that could not name their lock is
        warned about once, saying what the release by the expiry alone did, and counted once as a failed release, which
        is what shows an older helper rewriting the lock state."""
        host, connection = _rendezvous_host(tmp_path, faults={"release": list(release_faults)})
        collector = _RecordingCollector()
        other = CoreLockManager(
            "fakehost",
            8,
            NoopMetricsCollector(),
            executor=RemoteExecutor(cast(HostCommunication, connection)),
            host_locking_version=3,
        )

        with (
            caplog.at_level("WARNING"),
            _on_fake_time(_FakeClock(start=_REALISTIC_EPOCH)),
            patch.object(host, "get_instance_type", return_value="trn2"),
        ):
            with host.get_core_allocation(collector, collective_ranks=2, lnc_config=2):
                locked = _core_locks(connection.locks_json)
                _redeploy(connection, _helper_predating_release_by_entry_id())
                assert other.acquire(num_logical_cores=4, lnc_config=2).status is AllocationStatus.QUEUED
                _redeploy(connection, core_lock_client.get_lock_helpers_content())
                joined = host._core_lock_manager
                assert joined is not None
                state = json.loads(Path(connection.locks_json).read_text())
                if rewrite is not None:
                    rewrite(state, joined.entry_id)
                    Path(connection.locks_json).write_text(json.dumps(state))
                owners = state.get("physical_neuron_cores_lock_owner", {})
                unnamed = sorted(int(core) for core in locked if owners.get(core) != joined.entry_id)

        assert len(locked) == 4
        assert len(_core_locks(connection.locks_json)) == still_locked
        assert [verb for verb, _ in connection.answered()].count("release") == answered
        assert connection.errored() == ["release"] * release_faults.count("error")
        assert _release_failures(collector) == [1]
        by_their_expiry = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "WARNING" and r.getMessage().startswith("[fakehost] The release did not unlock cores")
        ]
        assert len(by_their_expiry) == 1, by_their_expiry
        assert by_their_expiry[0].startswith(f"[fakehost] The release did not unlock cores {unnamed} ")
        assert outcome in by_their_expiry[0]


class TestSshHostGroupRendezvousPort:
    """A multi-node group's rendezvous port is the first port from the base on that every member can bind right now.
    The root binds its collective address, where every member reaches it; every other member binds the wildcard
    address, since each opens a local listener on the same port number. Running out of ports is contention, retried
    like a busy queue."""

    BASE = 61234
    ALIASES = ("node-a", "node-b", "node-c", "node-d")

    def _members(
        self,
        tmp_path,
        nets: Sequence[_FakeNet],
        faults: Sequence[dict[str, list[_Fault | None]]] | None = None,
    ) -> tuple[SshHost, ...]:
        """The hosts ``ALIASES`` in rank order, host k on the network ``nets[k]``, its calls meeting ``faults[k]``."""
        per_member = faults if faults is not None else [{} for _ in self.ALIASES]
        return tuple(
            _rendezvous_host(tmp_path, net, alias=alias, faults=member_faults)[0]
            for alias, net, member_faults in zip(self.ALIASES, nets, per_member, strict=True)
        )

    def _group(
        self,
        tmp_path,
        nets: Sequence[_FakeNet],
        address_of: Callable[[int], str] = lambda rank: f"10.0.0.{rank + 1}",
        faults: Sequence[dict[str, list[_Fault | None]]] | None = None,
    ) -> SshHostGroup:
        """The group of ``_members``, bound to the claim of their deployment, in which rank k's collective address is
        ``address_of(k)``."""
        placement = ClaimedDeployment(
            "dep-1",
            tuple(ClaimedMember(alias, rank, 64, address_of(rank)) for rank, alias in enumerate(self.ALIASES)),
        )
        return SshHostGroup(self._members(tmp_path, nets, faults), placement=placement)

    @pytest.mark.parametrize(
        ("address_of", "wildcard"),
        [
            pytest.param(lambda rank: f"10.0.0.{rank + 1}", "0.0.0.0", id="ipv4"),
            pytest.param(lambda rank: f"fd00::{rank + 1}", "::", id="ipv6"),
            pytest.param(lambda rank: f"node-{rank}.peer", "0.0.0.0", id="host_name"),
        ],
    )
    def test_the_root_binds_its_collective_address_and_the_others_the_wildcard(
        self, tmp_path, address_of: Callable[[int], str], wildcard: str
    ) -> None:
        nets = [_FakeNet() for _ in self.ALIASES]
        group = self._group(tmp_path, nets, address_of)
        clock = _FakeClock(start=0.0)

        with patch("time.monotonic", clock.time):
            assert group._select_rendezvous_port(self.BASE) == self.BASE

        # The root's address goes as recorded, without the brackets an endpoint puts around an IPv6 literal.
        assert [_checks(net) for net in nets] == [
            [(address_of(0), self.BASE)],
            [(wildcard, self.BASE)],
            [(wildcard, self.BASE)],
            [(wildcard, self.BASE)],
        ]
        # Contract: each check is a lock helper call, waiting at most the control-command budget for its answer.
        assert {check.timeout for net in nets for check in net.checks} == {HostCommunication.CONTROL_COMMAND_TIMEOUT}

    def test_a_port_held_on_any_member_is_skipped(self, tmp_path) -> None:
        base = self.BASE
        # node-c holds the base port and the root the next one.
        nets = [_FakeNet(held={base + 1}), _FakeNet(), _FakeNet(held={base}), _FakeNet()]
        group = self._group(tmp_path, nets)

        assert group._select_rendezvous_port(base) == base + 2

        # A port is checked in rank order until a member cannot bind it; the chosen one is checked on every member.
        assert [_ports_checked(net) for net in nets] == [
            [base, base + 1, base + 2],
            [base, base + 2],
            [base, base + 2],
            [base + 2],
        ]

    def test_a_check_that_gets_no_answer_counts_as_a_taken_port(self, tmp_path) -> None:
        base = self.BASE
        nets = [_FakeNet() for _ in self.ALIASES]
        faults: list[dict[str, list[_Fault | None]]] = [{}, {"check_port_bindable": ["lost"]}, {}, {}]
        group = self._group(tmp_path, nets, faults=faults)

        assert group._select_rendezvous_port(base) == base + 1
        assert [_ports_checked(net) for net in nets] == [
            [base, base + 1],
            [base, base + 1],
            [base + 1],
            [base + 1],
        ]

    @pytest.mark.parametrize(
        ("blocking_rank", "blocking_net", "blocking_faults"),
        [
            pytest.param(3, lambda ports: _FakeNet(held=ports), {}, id="every_port_held"),
            pytest.param(
                1,
                lambda ports: _FakeNet(),
                {"check_port_bindable": ["error"] * RENDEZVOUS_PORT_ATTEMPTS},
                id="never_answers",
            ),
        ],
    )
    def test_running_out_of_ports_is_contention_and_sends_nothing_but_checks(
        self,
        tmp_path,
        blocking_rank: int,
        blocking_net: Callable[[range], _FakeNet],
        blocking_faults: dict[str, list[_Fault | None]],
    ) -> None:
        tried = range(self.BASE, self.BASE + RENDEZVOUS_PORT_ATTEMPTS)
        nets = [_FakeNet() for _ in self.ALIASES]
        nets[blocking_rank] = blocking_net(tried)
        faults: list[dict[str, list[_Fault | None]]] = [{} for _ in self.ALIASES]
        faults[blocking_rank] = {verb: list(listed) for verb, listed in blocking_faults.items()}
        group = self._group(tmp_path, nets, faults=faults)

        with pytest.raises(RendezvousPortExhausted) as excinfo:
            group._select_rendezvous_port(self.BASE)

        # A busy-queue rotation for the retry loop: neither a host failure nor the end of the request.
        assert isinstance(excinfo.value, QueuePatienceRotation)
        assert not isinstance(excinfo.value, InferenceException)
        assert (excinfo.value.host_id, excinfo.value.ports) == ("node-a", tried)
        # Every port tried was checked up to the member that blocked it, and nothing else was sent: no capture.
        checked = [_ports_checked(net) for net in nets]
        assert checked == [list(tried)] * (blocking_rank + 1) + [[]] * (len(self.ALIASES) - blocking_rank - 1)
        assert {check.verb for net in nets for check in net.checks} == {"check_port_bindable"}
        assert _ssh_commands(group.hosts) == [[]] * len(self.ALIASES)

    def test_no_check_waits_past_the_search_deadline(self, tmp_path) -> None:
        """Each check waits for its answer no longer than the control-command wait, nor past the deadline. Every check
        here takes 6 s and node-d holds every port, so the checks go on until the deadline: the last one is given the
        two seconds left, gets no answer by then, and the search ends there, at the deadline."""
        tried = range(self.BASE, self.BASE + RENDEZVOUS_PORT_ATTEMPTS)
        nets = [_FakeNet(check_seconds=6.0) for _ in range(3)]
        nets.append(_FakeNet(held=tried, check_seconds=6.0))
        group = self._group(tmp_path, nets)
        clock = _FakeClock(start=0.0)

        with patch("time.monotonic", clock.time), patch("time.sleep", clock.sleep):
            with pytest.raises(RendezvousPortExhausted):
                group._select_rendezvous_port(self.BASE, deadline_monotonic=50.0)

        sent = sorted((check for net in nets for check in net.checks), key=lambda check: check.sent_at)
        control = HostCommunication.CONTROL_COMMAND_TIMEOUT
        assert [(check.sent_at, check.timeout) for check in sent] == [
            (t, min(control, 50.0 - t)) for t in range(0, 49, 6)
        ]
        assert clock.time() == 50.0

    def test_a_check_that_cannot_be_given_its_least_wait_is_not_sent_and_the_search_ends(self, tmp_path) -> None:
        """No check is sent with less than its least wait, two seconds, left before the deadline. Every check here takes
        15.8 s, so node-d's check of the base port would come with 1.6 s left: it is not sent, and the search ends as
        one that ran out of ports although no member holds any."""
        nets = [_FakeNet(check_seconds=15.8) for _ in self.ALIASES]
        group = self._group(tmp_path, nets)
        clock = _FakeClock(start=0.0)

        with patch("time.monotonic", clock.time), patch("time.sleep", clock.sleep):
            with pytest.raises(RendezvousPortExhausted):
                group._select_rendezvous_port(self.BASE, deadline_monotonic=49.0)

        assert [_ports_checked(net) for net in nets] == [[self.BASE]] * 3 + [[]]
        assert [check.timeout for net in nets for check in net.checks] == pytest.approx(
            [min(HostCommunication.CONTROL_COMMAND_TIMEOUT, 49.0 - 15.8 * k) for k in range(3)]
        )
        assert clock.time() == pytest.approx(3 * 15.8)

    def test_a_group_built_without_a_claim_checks_no_port(self, tmp_path) -> None:
        nets = [_FakeNet() for _ in self.ALIASES]
        group = SshHostGroup(self._members(tmp_path, nets))

        with pytest.raises(RuntimeError, match="without a claimed placement"):
            group._select_rendezvous_port(self.BASE)
        assert [net.checks for net in nets] == [[]] * len(self.ALIASES)

    def test_running_out_of_ports_is_retried_like_a_busy_queue(self, tmp_path) -> None:
        """The retry loop backs off and claims the deployment again; every host stays available with nothing left
        reserved, and only the rotation is counted."""
        rows = TestDeploymentRejectedForTheRequest._rows("A")
        manager = TestDeploymentRejectedForTheRequest._manager(tmp_path, rows)
        nets = _rendezvous_nets(tmp_path, manager, rows)
        # a3 holds every port tried until the retry loop backs off.
        nets["a3"].held = set(range(self.BASE, self.BASE + RENDEZVOUS_PORT_ATTEMPTS))
        clock = _RecordingClock(start=_REALISTIC_EPOCH)

        def back_off(seconds: float) -> None:
            clock.sleep(seconds)
            nets["a3"].held.clear()

        collector = _RecordingCollector()
        claimed: list[str] = []
        ports: list[int] = []
        attempts = manager.get_host_assignment_with_retry(
            Platforms.TRN2,
            collector,
            TestDeploymentRejectedForTheRequest.RANKS,
            TestDeploymentRejectedForTheRequest.LNC,
            backoff_seconds=5.0,
        )
        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", back_off),
            closing(attempts),
        ):
            for attempt in attempts:
                with attempt as target:
                    assert isinstance(target, SshHostGroup)
                    claimed.append(target.get_host_id())
                    if len(claimed) > 2:
                        raise AssertionError("the deployment was claimed again after a port was found")
                    ports.append(target._select_rendezvous_port(self.BASE))

        assert (claimed, ports) == (["a0", "a0"], [self.BASE])
        assert clock.sleeps == [5.0]
        bookkeeping = TestDeploymentRejectedForTheRequest._bookkeeping(manager)
        assert bookkeeping == TestDeploymentRejectedForTheRequest._as_seeded(rows)
        assert collector.metrics == [
            (MetricName.CORE_LOCK_HOST_ROTATION_COUNT, 1.0, "Count"),
            (MetricName.RENDEZVOUS_PORT_EXHAUSTED_ROTATION_COUNT, 1.0, "Count"),
        ]


# =============================================================================
# Multi-node launch plans: each member of a claimed deployment runs its slice of one collective world rooted at the
# rank-0 member, on a rendezvous port every member can bind, under one capture deadline that fits the lease that ends
# first. Each member is a real SshHost whose rendezvous checks reach the real lock helper over its real remote executor
# and answer from the tables of a _FakeNet of its own; the plans are otherwise computed from the claim and the
# allocation alone.
# =============================================================================

from test.utils.common_dataclasses import NeuronLsReport  # noqa: E402
from test.utils.core_lock.manager import earliest_lease  # noqa: E402
from test.utils.host_management import (  # noqa: E402
    RENDEZVOUS_CONNECT_TIMEOUT_SECONDS,
    RENDEZVOUS_LISTEN_SECONDS,
    TOPOLOGY_MODE_BY_MEMBER_COUNT,
    RendezvousCheckInconclusive,
    minimum_group_hold_budget,
)
from test.utils.host_state import SUPPORTED_GROUP_MEMBER_COUNTS  # noqa: E402

_GROUP_ALIASES = ("node-a", "node-b", "node-c", "node-d")
# 256 ranks at LNC2 take every core of four 128-core hosts: 64 logical cores, and so 64 ranks, on each.
_MEMBER_RANKS = 64
# Monotonic reading and host-clock second at which the members' cores were committed.
_COMMITTED_AT = 1_000.0
_COMMITTED_EPOCH = 1_700_000_000
# The rendezvous port derived from logical core 0, where every whole-host allocation starts.
_GROUP_BASE_PORT = 61234
# Least time left on a lease that still fits a capture: the shortest capture, its kill grace and its cleanup margin.
_SHORTEST_HOLD = MIN_CAPTURE_SECONDS + KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS


def _committed_lease(*, lasts: float = 60.0, expiry_skew: int = 0) -> LeaseBudget:
    """A 60 s lease committed at ``_COMMITTED_AT``, treated as ending ``lasts`` seconds later on the controller and
    expiring on its host's clock ``expiry_skew`` seconds after the 60 s from ``_COMMITTED_EPOCH``."""
    return LeaseBudget(
        hold_seconds=60,
        remote_expiry_epoch=_COMMITTED_EPOCH + 60 + expiry_skew,
        local_deadline_monotonic=_COMMITTED_AT + lasts,
    )


def _launch_request(
    target_directory: Path,
    *,
    members: int = 4,
    member_ranks: int = _MEMBER_RANKS,
    env_vars: dict[str, str] | None = None,
    skip_core_reset: bool = False,
) -> InferenceExecutionRequest:
    """A request whose member k runs ``member_ranks`` global ranks from ``k * member_ranks`` on, profiled on member 0."""
    specs = tuple(
        MemberExecutionSpec(
            member_index=k,
            global_rank_offset=k * member_ranks,
            workers=member_ranks,
            profiled=k == 0,
            kernel_input_args=f"--multi-input member{k}_inputs.txt",
            post_lock_command=None,
            files_to_copy=lambda stdout: [],
            required_capture_artifacts=CaptureArtifactSet(frozenset()),
        )
        for k in range(members)
    )
    return InferenceExecutionRequest(
        collective_ranks=members * member_ranks,
        lnc_config=2,
        hold_budget=_HOLD_BUDGET,
        skip_core_reset=skip_core_reset,
        env_vars=env_vars or {},
        members=specs,
        target_directory=str(target_directory),
    )


def _group_allocation(
    aliases: Sequence[str],
    *,
    cores_of: Callable[[int], list[int]] = lambda k: list(range(_MEMBER_RANKS)),
    lease_of: Callable[[int], LeaseBudget | None] = lambda k: _committed_lease(),
    resets: Iterable[int] = (),
) -> GroupCoreAllocation:
    """The allocation of the hosts ``aliases`` in rank order, as a group allocation reports it: member k locked logical
    cores ``cores_of(k)`` under lease ``lease_of(k)``, and the members in ``resets`` must reset their cores."""
    reset = set(resets)
    members = tuple(
        CoreAllocation(
            host_id=alias,
            logical_core_ids=cores_of(k),
            lnc_config=2,
            should_reset_cores=k in reset,
            lease=lease_of(k),
        )
        for k, alias in enumerate(aliases)
    )
    return GroupCoreAllocation(
        host_id=aliases[0],
        logical_core_ids=members[0].logical_core_ids,
        lnc_config=2,
        should_reset_cores=bool(reset),
        lease=earliest_lease(members),
        member_allocations=members,
    )


def _working_dir(alias: str) -> str:
    """The remote working directory the preparation of ``alias`` created for the attempt."""
    return f"/tmp/neuronx-cc/tests/attempt_{alias}"


def _launch_group(
    tmp_path,
    nets: Sequence[_FakeNet] | None = None,
    *,
    address_of: Callable[[int], str] = lambda k: f"10.0.0.{k + 1}",
    aliases: Sequence[str] = _GROUP_ALIASES,
    faults: Sequence[dict[str, list[_Fault | None]]] | None = None,
) -> SshHostGroup:
    """The prepared group of real 128-core SshHosts ``aliases``, bound to the claim of their deployment, in which rank
    k's collective address is ``address_of(k)``. Host k's checks run on the network ``nets[k]``, by default one on which
    every port is free and every connection opens, and its calls meet ``faults[k]`` (see ``_rendezvous_host``)."""
    host_nets = [_FakeNet() for _ in aliases] if nets is None else nets
    host_faults = [{} for _ in aliases] if faults is None else faults
    members = []
    for alias, net, member_faults in zip(aliases, host_nets, host_faults, strict=True):
        host, _ = _rendezvous_host(tmp_path, net, alias=alias, faults=member_faults, total_physical_cores=128)
        host.remote_full_path = _working_dir(alias)
        members.append(host)
    placement = ClaimedDeployment(
        "dep-1", tuple(ClaimedMember(alias, k, 128, address_of(k)) for k, alias in enumerate(aliases))
    )
    return SshHostGroup(tuple(members), placement=placement)


def _plan_launch(
    group: SshHostGroup,
    request: InferenceExecutionRequest,
    allocation: CoreAllocation,
    *,
    at: float = _COMMITTED_AT + 1.0,
) -> tuple[MemberLaunchPlan, ...]:
    """Plan ``request`` on ``allocation`` at monotonic time ``at``, on a clock that only the port checks advance."""
    clock = _FakeClock(start=at)
    with patch("time.monotonic", clock.time), patch("time.sleep", clock.sleep):
        return group._member_launch_plans(request, allocation, at)


def _sent(hosts: Sequence[SshHost], nets: Sequence[_FakeNet]) -> list[list[str]]:
    """Everything each of ``hosts`` was sent, in order: the commands over its SSH connection (see ``_ssh_commands``),
    then the verb of each check over its lock helper channel, on its network ``nets[k]``."""
    return [
        commands + [check.verb for check in net.checks]
        for commands, net in zip(_ssh_commands(hosts), nets, strict=True)
    ]


def _rendezvous_nets(
    tmp_path,
    manager: HostManager,
    rows: Sequence[HostRecord],
    faults: dict[str, dict[str, list[_Fault | None]]] | None = None,
) -> dict[str, _FakeNet]:
    """Give each host of ``rows`` that ``manager`` targets a remote executor of its own on a ``_FakeNet`` of its own,
    its calls meeting ``faults[alias]`` (see ``_rendezvous_host``), and an SSH connection that records what it is sent,
    as prepared in its working directory; return the nets by alias."""
    nets: dict[str, _FakeNet] = {}
    for rec in rows:
        alias = rec.resolved.ssh_host
        host = manager.target_hosts[alias]
        assert isinstance(host, SshHost)
        nets[alias] = _FakeNet()
        host._comm = _paramiko_comm_on(_LocalShellConnection(cwd=tmp_path), alias=alias)
        connection = _LockHelperConnection(
            tmp_path / f"{alias}-locks", _verb_faults((faults or {}).get(alias, {})), nets[alias]
        )
        host._remote_executor = RemoteExecutor(cast(HostCommunication, connection))
        host.remote_full_path = _working_dir(alias)
    return nets


def _target_hosts(manager: HostManager, rows: Sequence[HostRecord]) -> list[SshHost]:
    """The hosts of ``rows`` that ``manager`` targets, in the order of ``rows``."""
    return [cast(SshHost, manager.target_hosts[rec.resolved.ssh_host]) for rec in rows]


def _plan_each_claim(
    tmp_path,
    manager: HostManager,
    collector: IMetricsCollector,
    clock: _RecordingClock,
    claimed: list[str],
    planned: list[tuple[MemberLaunchPlan, ...]],
    *,
    on_sleep: Callable[[], None] = lambda: None,
) -> None:
    """Run the retry loop for a request that takes a whole deployment, planning a launch on fresh 60 s leases in each
    attempt; each claimed unit's id is added to ``claimed`` and each plan made to ``planned``. A sleep advances
    ``clock`` and then runs ``on_sleep``. A third claim fails the test, so a loop that keeps claiming cannot spin
    forever."""

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        on_sleep()

    attempts = manager.get_host_assignment_with_retry(
        Platforms.TRN2,
        collector,
        TestDeploymentRejectedForTheRequest.RANKS,
        TestDeploymentRejectedForTheRequest.LNC,
        backoff_seconds=5.0,
    )
    with (
        patch.object(host_management.time, "time", clock.time),
        patch.object(host_management.time, "sleep", sleep),
        closing(attempts),
    ):
        for attempt in attempts:
            with attempt as target:
                assert isinstance(target, SshHostGroup)
                claimed.append(target.get_host_id())
                if len(claimed) > 2:
                    raise AssertionError(f"unexpected claim {len(claimed)} of {target.get_host_id()}")
                now = time.monotonic()
                leases = [LeaseBudget(60, _COMMITTED_EPOCH + 60, now + 60)] * 4
                allocation = _group_allocation(target.require_placement().member_ids, lease_of=leases.__getitem__)
                planned.append(target._member_launch_plans(_launch_request(tmp_path), allocation, now))


class TestSshHostGroupLaunchPlans:
    """``SshHostGroup._member_launch_plans`` plans one capture per member of the claimed deployment: member k runs its
    request member's ranks on the cores its own allocation locked, every member reaches the root at one endpoint on a
    port all of them can bind, and they share one capture deadline that fits, after the port checks, in the lease that
    ends first. A plan that cannot be made launches nothing and leaves every member's cores to be released at once."""

    ALIASES = _GROUP_ALIASES

    def test_each_member_runs_its_slice_of_the_world_on_the_cores_it_locked(self, tmp_path) -> None:
        group = _launch_group(tmp_path)
        allocation = _group_allocation(self.ALIASES)
        # Variables the placement does not set pass through to every member's capture.
        request = _launch_request(tmp_path, env_vars={"NEURON_RT_UCODE_LIB_PATH": "./libucode.so"})

        plans = _plan_launch(group, request, allocation)

        assert [
            (
                plan.member_index,
                plan.host_id,
                plan.global_rank_range,
                plan.logical_core_ids,
                plan.lnc_config,
                plan.lease,
            )
            for plan in plans
        ] == [
            (k, alias, range(64 * k, 64 * k + 64), tuple(range(64)), 2, member.lease)
            for k, (alias, member) in enumerate(zip(self.ALIASES, allocation.member_allocations, strict=True))
        ]
        # Each member runs in the working directory its own preparation created, and all of them in one attempt.
        assert [plan.remote_working_dir for plan in plans] == [_working_dir(alias) for alias in self.ALIASES]
        (attempt_id,) = {plan.attempt_id for plan in plans}
        assert attempt_id

    @pytest.mark.parametrize(
        ("address_of", "endpoint"),
        [
            pytest.param(lambda k: f"10.0.0.{k + 1}", f"10.0.0.1:{_GROUP_BASE_PORT}", id="ipv4"),
            pytest.param(lambda k: f"fd00::{k + 1}", f"[fd00::1]:{_GROUP_BASE_PORT}", id="ipv6"),
            pytest.param(lambda k: f"node-{k}.peer", f"node-0.peer:{_GROUP_BASE_PORT}", id="host_name"),
        ],
    )
    def test_every_member_reaches_the_root_at_one_endpoint_in_one_topology(
        self, tmp_path, address_of: Callable[[int], str], endpoint: str
    ) -> None:
        """The root endpoint is the rank-0 member's collective address, an IPv6 literal in brackets, and the members
        share the topology mode of a four-host group."""
        group = _launch_group(tmp_path, address_of=address_of)

        plans = _plan_launch(group, _launch_request(tmp_path), _group_allocation(self.ALIASES))

        assert {(plan.root_address, plan.root_endpoint, plan.topology_mode) for plan in plans} == {
            (address_of(0), endpoint, "1")
        }

    def test_the_rendezvous_port_is_the_first_one_every_member_can_bind(self, tmp_path) -> None:
        nets = [_FakeNet(), _FakeNet(), _FakeNet(held={_GROUP_BASE_PORT}), _FakeNet()]
        group = _launch_group(tmp_path, nets)

        plans = _plan_launch(group, _launch_request(tmp_path), _group_allocation(self.ALIASES))

        assert {plan.root_endpoint for plan in plans} == {f"10.0.0.1:{_GROUP_BASE_PORT + 1}"}
        assert _ports_checked(nets[2]) == [_GROUP_BASE_PORT, _GROUP_BASE_PORT + 1]

    def test_members_share_one_capture_deadline_that_fits_the_lease_ending_first(self, tmp_path) -> None:
        # Member 2's lease ends 7 s before the others, and each host's clock puts its lock's expiry elsewhere.
        leases = [_committed_lease(lasts=53.0 if k == 2 else 60.0, expiry_skew=3 * k) for k in range(4)]
        group = _launch_group(tmp_path)

        plans = _plan_launch(
            group, _launch_request(tmp_path), _group_allocation(self.ALIASES, lease_of=leases.__getitem__)
        )

        # 52 s are left on member 2's lease: the capture, its kill grace and its cleanup margin fill them.
        duration = 52 - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS
        assert [(plan.capture_timeout.duration_seconds, plan.capture_timeout.kill_after_seconds) for plan in plans] == [
            (duration, KILL_GRACE_SECONDS)
        ] * 4
        # Each member fixes its capture's duration, on its own host's clock as the capture starts, from its own
        # lock's expiry.
        assert [plan.capture_timeout.remote_expiry_epoch for plan in plans] == [
            _COMMITTED_EPOCH + 60 + 3 * k for k in range(4)
        ]

    def test_time_spent_checking_ports_comes_out_of_the_capture_deadline(self, tmp_path) -> None:
        # Each check takes 4 s and the root holds the base port: two checks on the root, then one on every other member.
        nets = [_FakeNet(held={_GROUP_BASE_PORT}, check_seconds=4.0)]
        nets += [_FakeNet(check_seconds=4.0) for _ in range(3)]
        group = _launch_group(tmp_path, nets)

        plans = _plan_launch(group, _launch_request(tmp_path), _group_allocation(self.ALIASES), at=_COMMITTED_AT + 1)

        # 59 s were left when planning started, and the 20 s of checks leave 39 s for the capture and its margins.
        assert {plan.capture_timeout.duration_seconds for plan in plans} == {
            39 - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS
        }
        assert {plan.root_endpoint for plan in plans} == {f"10.0.0.1:{_GROUP_BASE_PORT + 1}"}

    def test_port_checks_stop_once_too_little_lease_is_left_for_the_reachability_check_and_a_capture(
        self, tmp_path
    ) -> None:
        """A search that cannot finish in the lease is contention: it stops checking once the check that every member
        reaches the root and a capture could no longer both fit, rather than holding every member's cores through all
        of its ports."""
        tried = range(_GROUP_BASE_PORT, _GROUP_BASE_PORT + RENDEZVOUS_PORT_ATTEMPTS)
        # Member 3 holds every port tried and each check takes 6 s, so each port costs 24 s.
        nets = [_FakeNet(check_seconds=6.0) for _ in range(3)]
        nets.append(_FakeNet(held=tried, check_seconds=6.0))
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(RendezvousPortExhausted):
            _plan_launch(group, _launch_request(tmp_path), allocation, at=_COMMITTED_AT + 1)

        checks_end = max(check.sent_at + (check.timeout or 0.0) for net in nets for check in net.checks)
        assert checks_end <= _COMMITTED_AT + 60 - _SHORTEST_HOLD - RENDEZVOUS_LISTEN_SECONDS
        # One port was checked on every member and the next on all but node-d before the time ran out.
        assert [_ports_checked(net) for net in nets] == [list(tried[:2])] * 3 + [list(tried[:1])]
        assert _ssh_commands(group.hosts) == [[]] * 4
        assert [_listeners(net) + _connects(net) for net in nets] == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_no_port_free_on_every_member_is_contention_that_launches_nothing(self, tmp_path) -> None:
        tried = range(_GROUP_BASE_PORT, _GROUP_BASE_PORT + RENDEZVOUS_PORT_ATTEMPTS)
        nets = [_FakeNet(), _FakeNet(), _FakeNet(), _FakeNet(held=tried)]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(RendezvousPortExhausted) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        # A busy-queue rotation for the retry loop, not the end of the request; only port checks were sent.
        assert isinstance(raised.value, QueuePatienceRotation)
        assert not isinstance(raised.value, InferenceException)
        assert {verb for sent in _sent(group.hosts, nets) for verb in sent} == {"check_port_bindable"}
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_a_root_that_cannot_bind_its_collective_address_rules_the_deployment_out(self, tmp_path) -> None:
        """An address that is not the root's own can never be bound, so the deployment as claimed cannot host the
        rendezvous: it is incompatible with the request, not busy, and no other port or member is checked."""
        nets = [_FakeNet(unassignable={"10.0.0.1"}), _FakeNet(), _FakeNet(), _FakeNet()]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(DeploymentIncompatibleError) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        error = raised.value
        assert (error.unit_id, error.fingerprint) == ("node-a", group.require_placement().fingerprint)
        assert "node-a" in error.reason and "10.0.0.1" in error.reason
        assert "Cannot assign requested address" in error.reason
        assert _sent(group.hosts, nets) == [["check_port_bindable"], [], [], []]
        assert _checks(nets[0]) == [("10.0.0.1", _GROUP_BASE_PORT)]
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_a_root_whose_resolver_fails_for_the_time_being_is_contention_not_an_incompatible_deployment(
        self, tmp_path
    ) -> None:
        """The root's resolver cannot answer for the time being, so none of its port checks can tell whether the port
        is free. That says nothing about the deployment: no port is found free, which the retry loop tries again like a
        busy queue, and the deployment is not ruled out."""
        unavailable = socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
        nets = [_FakeNet(errors={"getaddrinfo": unavailable}), _FakeNet(), _FakeNet(), _FakeNet()]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(RendezvousPortExhausted) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        assert not isinstance(raised.value, InferenceException)
        assert _ports_checked(nets[0]) == list(range(_GROUP_BASE_PORT, _GROUP_BASE_PORT + RENDEZVOUS_PORT_ATTEMPTS))
        assert [net.checks for net in nets[1:]] == [[]] * 3
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    @pytest.mark.parametrize(
        ("address_of", "endpoint"),
        [
            pytest.param(lambda k: f"10.0.0.{k + 1}", f"10.0.0.1:{_GROUP_BASE_PORT + 1}", id="ipv4"),
            pytest.param(lambda k: f"fd00::{k + 1}", f"[fd00::1]:{_GROUP_BASE_PORT + 1}", id="ipv6"),
            pytest.param(lambda k: f"node-{k}.peer", f"node-0.peer:{_GROUP_BASE_PORT + 1}", id="host_name"),
        ],
    )
    def test_every_other_member_connects_to_the_roots_listener_on_the_chosen_port(
        self, tmp_path, address_of: Callable[[int], str], endpoint: str
    ) -> None:
        """Once every member's port checks are done, the root listens on its collective address, as recorded, at the
        chosen port, for one connection from each other member, and each of them connects to it there. An IPv6 literal
        takes brackets only in the endpoint the plans name."""
        nets = [_FakeNet(held={_GROUP_BASE_PORT}), _FakeNet(), _FakeNet(), _FakeNet()]
        group = _launch_group(tmp_path, nets, address_of=address_of)

        plans = _plan_launch(group, _launch_request(tmp_path), _group_allocation(self.ALIASES))

        root, port = address_of(0), _GROUP_BASE_PORT + 1
        assert [_listeners(net) for net in nets] == [[(root, port, 3, RENDEZVOUS_LISTEN_SECONDS)], [], [], []]
        assert [_connects(net) for net in nets] == [
            [],
            *[[(root, port, RENDEZVOUS_CONNECT_TIMEOUT_SECONDS)]] * 3,
        ]
        # On every host the reachability check comes after the port checks, and the root's listener is served by a
        # detached process of its deployed helper.
        assert [net.checks[-1].verb for net in nets] == [
            "start_rendezvous_listener",
            *["check_rendezvous_reachable"] * 3,
        ]
        assert [spawned.argv[2:3] for spawned in nets[0].spawned] == [["rendezvous-listen"]]
        assert {plan.root_endpoint for plan in plans} == {endpoint}

    def test_the_members_connect_once_the_root_listens_and_the_check_comes_out_of_the_capture_deadline(
        self, tmp_path
    ) -> None:
        # Starting the root's listener takes 2 s.
        nets = [_FakeNet(listen_seconds=2.0), _FakeNet(), _FakeNet(), _FakeNet()]
        group = _launch_group(tmp_path, nets)

        plans = _plan_launch(group, _launch_request(tmp_path), _group_allocation(self.ALIASES), at=_COMMITTED_AT + 1)

        (listener,) = [check for check in nets[0].checks if check.verb == "start_rendezvous_listener"]
        connects = [check for net in nets[1:] for check in net.checks if check.verb == "check_rendezvous_reachable"]
        assert len(connects) == 3
        assert min(check.sent_at for check in connects) >= listener.sent_at + 2.0
        # Each connection check's call waits no longer than the listener listens, and its attempt to connect its own
        # full wait, which the call's wait leaves room for.
        assert {check.timeout for check in connects} == {RENDEZVOUS_LISTEN_SECONDS - 2.0}
        assert {check.args[2] for check in connects} == {RENDEZVOUS_CONNECT_TIMEOUT_SECONDS}
        # 59 s were left when planning started, and the check used 2 s of them.
        assert {plan.capture_timeout.duration_seconds for plan in plans} == {
            57 - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS
        }

    def test_a_member_that_cannot_connect_to_the_roots_endpoint_rules_the_deployment_out(self, tmp_path) -> None:
        """node-c cannot open a connection to the root's endpoint while the root listens on it, so the deployment as
        claimed cannot hold the rendezvous: it is incompatible with the request, not busy. The error names node-c and
        the endpoint, nothing but the checks was sent, and every member's cores are released at once."""
        nets = [_FakeNet() for _ in self.ALIASES]
        nets[2].cannot_connect = _timed_out()
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(DeploymentIncompatibleError) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        error = raised.value
        assert (error.unit_id, error.fingerprint) == ("node-a", group.require_placement().fingerprint)
        assert f"node-c cannot connect to the rendezvous endpoint 10.0.0.1:{_GROUP_BASE_PORT}" in error.reason
        assert "TimeoutError: timed out" in error.reason
        assert "node-b" not in error.reason and "node-d" not in error.reason
        # node-c was tried once more before the deployment was ruled out; no other member was.
        assert [len(_connects(net)) for net in nets] == [0, 1, 2, 1]
        assert _ssh_commands(group.hosts) == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    @pytest.mark.parametrize(
        "first_answer",
        [_timed_out, _refused],
        ids=["timed_out", "refused"],
    )
    def test_a_member_that_could_not_connect_once_is_tried_again_before_the_deployment_is_ruled_out(
        self, tmp_path, first_answer: Callable[[], BaseException]
    ) -> None:
        """node-c's first attempt to connect to the root fails, as one whose connection request was lost does. It is
        tried once more while the root still listens, connects, and the launch goes ahead; no other member is tried
        again, and nothing but the checks was sent."""
        nets = [_FakeNet() for _ in self.ALIASES]
        nets[2].connect_answers = [first_answer(), None]
        group = _launch_group(tmp_path, nets)

        plans = _plan_launch(group, _launch_request(tmp_path), _group_allocation(self.ALIASES))

        assert {plan.root_endpoint for plan in plans} == {f"10.0.0.1:{_GROUP_BASE_PORT}"}
        assert [len(_connects(net)) for net in nets] == [0, 1, 2, 1]
        assert _ssh_commands(group.hosts) == [[]] * 4

    def test_a_member_whose_second_attempt_gets_no_answer_leaves_the_check_inconclusive(self, tmp_path) -> None:
        """node-c could not connect once, and its second attempt got no answer, which says nothing about the network:
        the deployment is not ruled out, and the check is contention for the retry loop."""
        nets = [_FakeNet() for _ in self.ALIASES]
        nets[2].connect_answers = [_timed_out()]
        faults: list[dict[str, list[_Fault | None]]] = [{}, {}, {"check_rendezvous_reachable": [None, "lost"]}, {}]
        group = _launch_group(tmp_path, nets, faults=faults)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(RendezvousCheckInconclusive) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        assert "node-c" in raised.value.detail and "Socket is closed" in raised.value.detail
        assert [len(_connects(net)) for net in nets] == [0, 1, 2, 1]
        assert _ssh_commands(group.hosts) == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_a_member_whose_attempt_ran_out_of_a_wait_the_time_left_shortened_leaves_the_check_inconclusive(
        self, tmp_path
    ) -> None:
        """Starting the root's listener took 6 of the 10 s it listens, so node-c's connection check is given the 4 s
        left and its attempt to connect 3 s, the call's margin less, in which it gets no answer. That says nothing about
        whether node-c reaches the root in the 4 s an attempt is given: the deployment is not ruled out, and the check
        is contention for the retry loop."""
        nets = [_FakeNet(listen_seconds=6.0), _FakeNet(), _FakeNet(cannot_connect=_timed_out()), _FakeNet()]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(RendezvousCheckInconclusive) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        assert "node-c" in raised.value.detail and "too little time" in raised.value.detail
        assert _connects(nets[2]) == [
            ("10.0.0.1", _GROUP_BASE_PORT, RENDEZVOUS_LISTEN_SECONDS - 6.0 - CHECK_RPC_MARGIN_SECONDS)
        ]
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    @pytest.mark.parametrize(
        ("rank", "net", "member_faults"),
        [
            pytest.param(2, _FakeNet, {"check_rendezvous_reachable": ["lost"]}, id="member"),
            pytest.param(0, _FakeNet, {"start_rendezvous_listener": ["error"]}, id="root_listener"),
            pytest.param(0, lambda: _FakeNet(taken_later={_GROUP_BASE_PORT}), {}, id="port_taken_since_it_was_checked"),
        ],
    )
    def test_a_reachability_check_that_cannot_tell_is_contention_that_launches_nothing(
        self,
        tmp_path,
        rank: int,
        net: Callable[[], _FakeNet],
        member_faults: dict[str, list[_Fault | None]],
    ) -> None:
        """A check that gets no answer, or a listener that cannot start because something took the port since it was
        checked, says nothing about the deployment: it is contention for the retry loop, like a taken port, and every
        member's cores are released at once."""
        nets = [_FakeNet() for _ in self.ALIASES]
        nets[rank] = net()
        faults: list[dict[str, list[_Fault | None]]] = [{} for _ in self.ALIASES]
        faults[rank] = {verb: list(listed) for verb, listed in member_faults.items()}
        group = _launch_group(tmp_path, nets, faults=faults)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(RendezvousCheckInconclusive) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        assert isinstance(raised.value, RendezvousPortExhausted)
        assert isinstance(raised.value, QueuePatienceRotation)
        assert not isinstance(raised.value, InferenceException)
        assert raised.value.host_id == "node-a"
        assert _ssh_commands(group.hosts) == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_too_little_lease_left_for_the_reachability_check_refuses_the_launch_before_any_check(
        self, tmp_path
    ) -> None:
        # 15 s are left on member 1's lease: enough for the shortest capture with its margins, not for the check too.
        nets = [_FakeNet() for _ in self.ALIASES]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(
            self.ALIASES, lease_of=lambda k: _committed_lease(lasts=16.0 if k == 1 else 60.0)
        )

        with pytest.raises(ExecutionFailed) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation, at=_COMMITTED_AT + 1)

        outcome = raised.value.outcome
        assert (outcome.phase, outcome.basis, outcome.member_outcomes) == (
            ExecutionPhase.PRE_LAUNCH,
            CompletionBasis.FAILED,
            (),
        )
        assert "check that every member reaches the rendezvous" in (outcome.primary_cause or "")
        assert _sent(group.hosts, nets) == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_too_little_lease_left_for_even_one_port_check_refuses_the_launch_before_any_check(self, tmp_path) -> None:
        """Half a second more is left on member 1's lease than the reachability check and the shortest capture need,
        too little for any rendezvous port check to be given its least wait before them. No port could be checked, in
        this attempt or another with the same hold budget, so the launch is refused as one its lease cannot fit, not
        handed back as contention for a port."""
        nets = [_FakeNet() for _ in self.ALIASES]
        group = _launch_group(tmp_path, nets)
        left = RENDEZVOUS_LISTEN_SECONDS + _SHORTEST_HOLD + 0.5
        allocation = _group_allocation(
            self.ALIASES, lease_of=lambda k: _committed_lease(lasts=1.0 + left if k == 1 else 60.0)
        )

        with pytest.raises(ExecutionFailed) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation, at=_COMMITTED_AT + 1)

        outcome = raised.value.outcome
        assert (outcome.phase, outcome.basis, outcome.member_outcomes) == (
            ExecutionPhase.PRE_LAUNCH,
            CompletionBasis.FAILED,
            (),
        )
        assert f"{left:.1f}s left" in (outcome.primary_cause or "")
        assert "rendezvous port check" in (outcome.primary_cause or "")
        assert _sent(group.hosts, nets) == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_too_little_lease_left_refuses_the_launch_before_any_port_is_checked(self, tmp_path) -> None:
        # Only member 3's lease is short: 9 s are left on it, too little for the shortest capture and its margins.
        nets = [_FakeNet() for _ in self.ALIASES]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(
            self.ALIASES, lease_of=lambda k: _committed_lease(lasts=10.0 if k == 3 else 60.0)
        )

        with pytest.raises(ExecutionFailed) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation, at=_COMMITTED_AT + 1)

        outcome = raised.value.outcome
        assert (outcome.phase, outcome.basis, outcome.affected_members, outcome.member_outcomes) == (
            ExecutionPhase.PRE_LAUNCH,
            CompletionBasis.FAILED,
            (0, 1, 2, 3),
            (),
        )
        assert _sent(group.hosts, nets) == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_a_member_allocation_without_a_lease_refuses_the_launch(self, tmp_path) -> None:
        nets = [_FakeNet() for _ in self.ALIASES]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES, lease_of=lambda k: None if k == 1 else _committed_lease())

        with pytest.raises(ExecutionFailed) as raised:
            _plan_launch(group, _launch_request(tmp_path), allocation)

        assert raised.value.outcome.phase is ExecutionPhase.PRE_LAUNCH
        assert "node-b" in (raised.value.outcome.primary_cause or "")
        assert _sent(group.hosts, nets) == [[]] * 4

    def test_a_request_that_sets_a_variable_the_placement_sets_is_refused(self, tmp_path) -> None:
        """The placement sets these for each member; a request's own value would replace it on every member, so the
        request is refused rather than run with a silently overridden placement, naming each of them."""
        reserved = {
            "NEURON_RT_VISIBLE_CORES": "0-63",
            "NEURON_LOGICAL_NC_CONFIG": "1",
            "NEURON_RT_RESET_CORES": "0",
            "NEURON_RT_ROOT_COMM_ID": "localhost:61234",
            "NEURON_GLOBAL_TOPOID": "0",
            "NEURON_GLOBAL_TOPOID0_HOST": "10.0.0.1",
            # The single-node mode that tests pin for a single host.
            "NEURON_RT_ULTRASERVER_MODE": "4",
        }
        nets = [_FakeNet() for _ in self.ALIASES]
        group = _launch_group(tmp_path, nets)
        allocation = _group_allocation(self.ALIASES)

        with pytest.raises(ExecutionFailed) as raised:
            _plan_launch(group, _launch_request(tmp_path, env_vars={**reserved, "MY_FLAG": "1"}), allocation)

        outcome = raised.value.outcome
        assert outcome.phase is ExecutionPhase.PRE_LAUNCH
        # Every variable the placement sets is named, once and whole (one name begins another), and MY_FLAG is not.
        named = re.findall(r"\b[A-Z][A-Z0-9_]*\b", outcome.primary_cause or "")
        assert sorted(named) == sorted(reserved)
        assert _sent(group.hosts, nets) == [[]] * 4
        assert [member.release_disposition for member in allocation.member_allocations] == [
            ReleaseDisposition.RELEASE_NOW
        ] * 4

    def test_a_group_of_an_unsupported_size_is_refused(self, tmp_path) -> None:
        aliases = self.ALIASES[:2]
        nets = [_FakeNet() for _ in aliases]
        group = _launch_group(tmp_path, nets, aliases=aliases)

        with pytest.raises(ExecutionFailed) as raised:
            _plan_launch(group, _launch_request(tmp_path, members=2), _group_allocation(aliases))

        assert raised.value.outcome.phase is ExecutionPhase.PRE_LAUNCH
        assert "2" in (raised.value.outcome.primary_cause or "")
        assert _sent(group.hosts, nets) == [[]] * 2

    def test_every_group_size_the_placement_accepts_has_a_topology_mode(self) -> None:
        assert set(TOPOLOGY_MODE_BY_MEMBER_COUNT) == SUPPORTED_GROUP_MEMBER_COUNTS

    def test_the_plans_follow_the_claim_not_a_member_connections_neuron_ls_report(self, tmp_path) -> None:
        nets = [_FakeNet() for _ in self.ALIASES]
        group = _launch_group(tmp_path, nets)
        # Each connection cached a report of another deployment, in which the hosts hold the ranks in reverse.
        for k, member in enumerate(group.hosts):
            member._cached_neuron_ls_report = NeuronLsReport(
                devices=[], logical_host_id="dep-9", logical_host_rank=3 - k, logical_host_size=4
            )

        plans = _plan_launch(group, _launch_request(tmp_path), _group_allocation(self.ALIASES))

        assert [(plan.host_id, plan.global_rank_range.start) for plan in plans] == [
            (alias, 64 * k) for k, alias in enumerate(self.ALIASES)
        ]
        assert {plan.root_endpoint for plan in plans} == {f"10.0.0.1:{_GROUP_BASE_PORT}"}
        # Nothing but the checks of the rendezvous reached the hosts: no member was probed for its deployment.
        assert _ssh_commands(group.hosts) == [[]] * 4

    def test_a_deployment_whose_root_cannot_bind_its_address_is_not_claimed_again(self, tmp_path) -> None:
        """The retry loop rules the deployment out for the request and claims the next one at once, leaving every host
        available."""
        rows = [
            *TestDeploymentRejectedForTheRequest._rows("A"),
            *TestDeploymentRejectedForTheRequest._rows("B", depth=1),
        ]
        manager = TestDeploymentRejectedForTheRequest._manager(tmp_path, rows)
        nets = _rendezvous_nets(tmp_path, manager, rows)
        # A's root records an address that is not its own.
        nets["a0"].unassignable = {"a0.peer"}
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        collector = _RecordingCollector()
        claimed: list[str] = []
        planned: list[tuple[MemberLaunchPlan, ...]] = []

        attempts = manager.get_host_assignment_with_retry(
            Platforms.TRN2,
            collector,
            TestDeploymentRejectedForTheRequest.RANKS,
            TestDeploymentRejectedForTheRequest.LNC,
            backoff_seconds=5.0,
        )
        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", clock.sleep),
            closing(attempts),
        ):
            for attempt in attempts:
                with attempt as target:
                    assert isinstance(target, SshHostGroup)
                    claimed.append(target.get_host_id())
                    if len(claimed) > 2:
                        raise AssertionError("a deployment was claimed again")
                    now = time.monotonic()
                    leases = [LeaseBudget(60, _COMMITTED_EPOCH + 60, now + 60)] * 4
                    allocation = _group_allocation(target.require_placement().member_ids, lease_of=leases.__getitem__)
                    planned.append(target._member_launch_plans(_launch_request(tmp_path), allocation, now))

        assert claimed == ["a0", "b0"]
        (b_plans,) = planned
        assert {plan.root_endpoint for plan in b_plans} == {f"b0.peer:{_GROUP_BASE_PORT}"}
        # A was ruled out at its root's first check, with no back-off and no host marked unavailable.
        assert _checks(nets["a0"]) == [("a0.peer", _GROUP_BASE_PORT)]
        assert [nets[alias].checks for alias in ("a1", "a2", "a3")] == [[]] * 3
        assert _ssh_commands(_target_hosts(manager, rows)[:4]) == [[]] * 4
        assert clock.sleeps == []
        assert TestDeploymentRejectedForTheRequest._bookkeeping(manager) == (
            TestDeploymentRejectedForTheRequest._as_seeded(rows)
        )
        assert collector.metrics == [(MetricName.DEPLOYMENT_INCOMPATIBLE_COUNT, 1, "Count")]

    @pytest.mark.parametrize("another_deployment", [True, False], ids=["another_deployment", "no_other_deployment"])
    def test_a_deployment_one_of_whose_members_cannot_reach_its_root_is_not_claimed_again(
        self, tmp_path, another_deployment: bool
    ) -> None:
        """a2 cannot connect to A's rendezvous endpoint. The retry loop rules A out for the request, launching nothing
        there and leaving every host available, and claims B at once; with no other deployment the request fails at
        once, with A's reason."""
        rows = TestDeploymentRejectedForTheRequest._rows("A")
        if another_deployment:
            rows += TestDeploymentRejectedForTheRequest._rows("B", depth=1)
        manager = TestDeploymentRejectedForTheRequest._manager(tmp_path, rows)
        nets = _rendezvous_nets(tmp_path, manager, rows)
        nets["a2"].cannot_connect = _timed_out()
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        collector = _RecordingCollector()
        claimed: list[str] = []
        planned: list[tuple[MemberLaunchPlan, ...]] = []

        if another_deployment:
            _plan_each_claim(tmp_path, manager, collector, clock, claimed, planned)
            (b_plans,) = planned
            assert {plan.root_endpoint for plan in b_plans} == {f"b0.peer:{_GROUP_BASE_PORT}"}
        else:
            with pytest.raises(IncompatibleDeploymentsError) as failure:
                _plan_each_claim(tmp_path, manager, collector, clock, claimed, planned)
            assert (
                f"a2 cannot connect to the rendezvous endpoint a0.peer:{_GROUP_BASE_PORT}"
                in (failure.value.reasons["A"])
            )

        assert claimed == (["a0", "b0"] if another_deployment else ["a0"])
        assert _ssh_commands(_target_hosts(manager, rows)) == [[]] * len(rows)
        assert clock.sleeps == []
        assert TestDeploymentRejectedForTheRequest._bookkeeping(manager) == (
            TestDeploymentRejectedForTheRequest._as_seeded(rows)
        )
        assert collector.metrics == [(MetricName.DEPLOYMENT_INCOMPATIBLE_COUNT, 1, "Count")]

    def test_a_reachability_check_that_cannot_tell_is_retried_like_a_busy_queue(self, tmp_path) -> None:
        """a2's connection check gets no answer, which says nothing about the deployment: the retry loop backs off and
        claims it again, every host staying available, and only the rotation is counted."""
        rows = TestDeploymentRejectedForTheRequest._rows("A")
        manager = TestDeploymentRejectedForTheRequest._manager(tmp_path, rows)
        # Only a2's first connection check, in the first attempt, gets no answer.
        nets = _rendezvous_nets(tmp_path, manager, rows, faults={"a2": {"check_rendezvous_reachable": ["lost"]}})
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        collector = _RecordingCollector()
        claimed: list[str] = []
        planned: list[tuple[MemberLaunchPlan, ...]] = []

        _plan_each_claim(tmp_path, manager, collector, clock, claimed, planned)

        assert claimed == ["a0", "a0"]
        (plans,) = planned
        assert {plan.root_endpoint for plan in plans} == {f"a0.peer:{_GROUP_BASE_PORT}"}
        # a2 was asked to connect in each attempt.
        assert len(_connects(nets["a2"])) == 2
        assert clock.sleeps == [5.0]
        assert TestDeploymentRejectedForTheRequest._bookkeeping(manager) == (
            TestDeploymentRejectedForTheRequest._as_seeded(rows)
        )
        assert collector.metrics == [
            (MetricName.CORE_LOCK_HOST_ROTATION_COUNT, 1.0, "Count"),
            (MetricName.RENDEZVOUS_CHECK_INCONCLUSIVE_ROTATION_COUNT, 1.0, "Count"),
        ]

    def test_a_member_whose_deployed_helper_predates_the_checks_fails_the_request_with_nothing_retried(
        self, tmp_path
    ) -> None:
        """a2's deployed lock helper is of this client's version but has no rendezvous checks. Its first check ends the
        request with that, naming a2: no other attempt could get past the checks until the helper is redeployed, so the
        retry loop neither backs off nor claims a deployment again, and every host stays available."""
        rows = TestDeploymentRejectedForTheRequest._rows("A")
        manager = TestDeploymentRejectedForTheRequest._manager(tmp_path, rows)
        nets = _rendezvous_nets(tmp_path, manager, rows)
        (tmp_path / "a2-locks" / "lock_helpers.py").write_text(_helper_without_the_checks())
        clock = _RecordingClock(start=_REALISTIC_EPOCH)
        collector = _RecordingCollector()
        claimed: list[str] = []
        planned: list[tuple[MemberLaunchPlan, ...]] = []

        with pytest.raises(LockHelperOutdatedError) as raised:
            _plan_each_claim(tmp_path, manager, collector, clock, claimed, planned)

        assert raised.value.host_id == "a2"
        assert "must be redeployed" in str(raised.value)
        assert (claimed, planned) == (["a0"], [])
        # a0 and a1 found the base port free before a2 was asked about it, and nothing else was sent anywhere.
        assert [_ports_checked(nets[alias]) for alias in ("a0", "a1", "a2", "a3")] == [
            [_GROUP_BASE_PORT],
            [_GROUP_BASE_PORT],
            [_GROUP_BASE_PORT],
            [],
        ]
        assert _ssh_commands(_target_hosts(manager, rows)) == [[]] * len(rows)
        assert clock.sleeps == []
        assert TestDeploymentRejectedForTheRequest._bookkeeping(manager) == (
            TestDeploymentRejectedForTheRequest._as_seeded(rows)
        )
        assert collector.metrics == []


class TestSshHostGroupMemberEnvironment:
    """A member of a multi-node group runs with the runtime settings of a single-host capture taken from its own plan
    (its cores, its core reset and the shared root endpoint), plus its index in the topology, the root's host and the
    topology mode every member shares. No bootstrap network interface is chosen for it."""

    @pytest.mark.parametrize(
        ("address_of", "endpoint"),
        [
            pytest.param(lambda k: f"10.0.0.{k + 1}", "10.0.0.1:61240", id="ipv4"),
            pytest.param(lambda k: f"fd00::{k + 1}", "[fd00::1]:61240", id="ipv6"),
        ],
    )
    def test_each_member_gets_its_own_cores_and_its_place_in_the_topology(
        self, tmp_path, address_of: Callable[[int], str], endpoint: str
    ) -> None:
        group = _launch_group(tmp_path, address_of=address_of)
        # Each member locked two cores of its own; the root's first is core 6, from which the rendezvous port derives.
        # The request skips the core reset, but member 2's allocation requires one.
        allocation = _group_allocation(_GROUP_ALIASES, cores_of=lambda k: [6 - 2 * k, 7 - 2 * k], resets=[2])
        plans = _plan_launch(group, _launch_request(tmp_path, member_ranks=2, skip_core_reset=True), allocation)
        environ = {name: value for name, value in os.environ.items() if not name.startswith("NEURON_TAG_")}

        with (
            patch.dict(host_management.os.environ, environ, clear=True),
            patch.object(host_management, "ENV_PASSTHROUGH", set()),
        ):
            envs = [
                member._build_member_env(plan, member._get_debug_output_dir(str(tmp_path)))
                for member, plan in zip(group.hosts, plans, strict=True)
            ]

        assert envs[1] == {
            "NEURON_RT_ENABLE_OCP": "1",
            "NEURON_RT_ENABLE_OCP_SATURATION": "1",
            "NEURON_RT_VISIBLE_CORES": "4,5",
            "NEURON_LOGICAL_NC_CONFIG": "2",
            "NEURON_RT_ROOT_COMM_ID": endpoint,
            "NEURON_RT_DEBUG_OUTPUT_DIR": "$(pwd)/debug_output",
            "NEURON_RT_RESET_CORES": "0",
            "NEURON_GLOBAL_TOPOID": "1",
            # The root's host as recorded: an IPv6 literal takes the brackets only in the endpoint.
            "NEURON_GLOBAL_TOPOID0_HOST": address_of(0),
            "NEURON_RT_ULTRASERVER_MODE": "1",
            "NEURON_TAG_REQUEST_ID": envs[1]["NEURON_TAG_REQUEST_ID"],
        }
        assert [
            (env["NEURON_GLOBAL_TOPOID"], env["NEURON_RT_VISIBLE_CORES"], env["NEURON_RT_RESET_CORES"]) for env in envs
        ] == [("0", "6,7", "0"), ("1", "4,5", "0"), ("2", "2,3", "1"), ("3", "0,1", "0")]
        assert {
            (env["NEURON_RT_ROOT_COMM_ID"], env["NEURON_GLOBAL_TOPOID0_HOST"], env["NEURON_RT_ULTRASERVER_MODE"])
            for env in envs
        } == {(endpoint, address_of(0), "1")}
        assert [name for env in envs for name in env if name.endswith("_SOCKET_IFNAME")] == []
        # Like each member's, the group's debug output stays in the working directory its capture runs in.
        assert group._get_debug_output_dir(str(tmp_path)) == "$(pwd)/debug_output"


class TestSshHostGroupLaunchPlansOverRealLocks:
    """Launch plans of a group whose members committed their cores through the real lock helper, each against its own
    locks.json, on one fake clock."""

    _paths = TestSshHostPollLoopIntegration._paths
    _write_locks = TestSshHostPollLoopIntegration._write_locks
    _read_events = TestSshHostPollLoopIntegration._read_events
    _member_setup = TestSshHostGroupIntegration._member_setup
    _wired = TestSshHostGroupIntegration._wired
    _locked = TestSshHostGroupIntegration._locked
    _live_locks = TestSshHostGroupIntegration._live_locks

    # Four logical cores at LNC2 take every core of an 8-core host.
    MEMBER_RANKS = 4

    def _group(self, tmp_path, clock: _FakeClock, *, stagger_commits: bool = False):
        """The group of four real 8-core SshHosts, each with its own lock helper, bound to the claim of their deployment.
        With ``stagger_commits`` every lock call takes a second, so the members commit at different times. Returns the
        group, each member's (host, executor), their locks.json paths and the networks their rendezvous checks run on;
        each member's SSH connection records what it is sent."""
        members, paths = [], []
        for alias in _GROUP_ALIASES:
            host, executor, locks_json = self._member_setup(
                tmp_path,
                alias,
                total_physical_cores=8,
                on_call=(lambda _n, _path: clock.sleep(1.0)) if stagger_commits else None,
            )
            self._write_locks(locks_json)
            host._comm = _paramiko_comm_on(_LocalShellConnection(cwd=tmp_path), alias=alias)
            host.remote_full_path = _working_dir(alias)
            members.append((host, executor))
            paths.append(locks_json)
        placement = ClaimedDeployment(
            "dep-1", tuple(ClaimedMember(alias, k, 8, f"10.0.0.{k + 1}") for k, alias in enumerate(_GROUP_ALIASES))
        )
        nets = [executor.net for _, executor in members]
        return SshHostGroup(tuple(host for host, _ in members), placement=placement), members, paths, nets

    def test_each_members_capture_ends_by_its_own_locks_expiry(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        group, members, paths, _nets = self._group(tmp_path, clock, stagger_commits=True)
        request = _launch_request(tmp_path, member_ranks=self.MEMBER_RANKS)

        with self._wired(clock, members), patch("time.monotonic", clock.time):
            with group.get_core_allocation(
                _RecordingCollector(), collective_ranks=4 * self.MEMBER_RANKS, lnc_config=2, timeout_seconds=300
            ) as allocation:
                assert isinstance(allocation, GroupCoreAllocation)
                left = allocation.earliest_remaining_seconds(clock.time())
                plans = group._member_launch_plans(request, allocation, clock.time())
                expiries = [set(self._locked(path).values()) for path in paths]

        # The members committed one after another, so each lock expires at its own second.
        assert [len(expiry) for expiry in expiries] == [1] * 4
        lock_expiry = [expiry.pop() for expiry in expiries]
        assert len(set(lock_expiry)) == 4
        (duration,) = {plan.capture_timeout.duration_seconds for plan in plans}
        reserved = KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS
        # The longest whole-second capture that fits in the lease that ends first.
        assert duration + reserved <= left < duration + 1 + reserved
        assert [plan.capture_timeout.remote_expiry_epoch for plan in plans] == lock_expiry

    @pytest.mark.parametrize(("seconds_short", "fits"), [(0, True), (1, False)], ids=["group_minimum", "a_second_less"])
    def test_a_budget_of_the_group_minimum_gives_every_member_its_port_check_once_the_members_committed_in_turn(
        self, tmp_path, seconds_short: int, fits: bool
    ) -> None:
        """Each lock call of the real lock helper takes a second, so the members commit their cores a second apart, the
        lease that ends first starting with the first commit, and each port check takes the least wait it is given, two
        seconds. A hold budget of the group minimum still gives every member's port check its least wait, after which
        the shortest capture fits once the reachability check is done; with a second less, the last member's check
        cannot be given its least wait, so no port is found free on every member and the attempt is handed back as
        contention."""
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        group, members, _paths, nets = self._group(tmp_path, clock, stagger_commits=True)
        for net in nets:
            net.check_seconds = host_management._MIN_CHECK_WAIT_SECONDS
        request = _launch_request(tmp_path, member_ranks=self.MEMBER_RANKS)
        budget = minimum_group_hold_budget(len(_GROUP_ALIASES)).seconds - seconds_short
        plans: tuple[MemberLaunchPlan, ...] = ()
        exhausted: RendezvousPortExhausted | None = None

        with self._wired(clock, members), patch("time.monotonic", clock.time):
            with group.get_core_allocation(
                _RecordingCollector(),
                collective_ranks=4 * self.MEMBER_RANKS,
                lnc_config=2,
                timeout_seconds=300,
                hold_budget_seconds=budget,
            ) as allocation:
                try:
                    plans = group._member_launch_plans(request, allocation, clock.time())
                except RendezvousPortExhausted as e:
                    exhausted = e

        if fits:
            assert exhausted is None
            assert [_ports_checked(net) for net in nets] == [[_GROUP_BASE_PORT]] * 4
            assert min(plan.capture_timeout.duration_seconds for plan in plans) >= MIN_CAPTURE_SECONDS
        else:
            assert exhausted is not None and not isinstance(exhausted, RendezvousCheckInconclusive)
            assert _ports_checked(nets[3]) == []

    def test_the_group_minimum_is_the_single_host_minimum_plus_the_rendezvous_checks_and_the_later_commits(
        self,
    ) -> None:
        """Contract pin: four hosts need the 12 s a capture fits in on one host, the 10 s reachability check, two seconds
        for each member's rendezvous port check (its call's one-second margin and a second for the check) and a second
        for each member that commits after the first."""
        minimum = minimum_group_hold_budget(4)
        assert minimum.seconds == 12 + 10 + 4 * 2 + 3 == 33
        assert "2s for the rendezvous port check of each of the 4 members" in minimum.composition

    def test_too_little_lease_left_releases_every_members_cores_at_once(self, tmp_path) -> None:
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        group, members, paths, nets = self._group(tmp_path, clock)
        collector = _RecordingCollector()
        renders = _RenderedCaptures()
        request = _launch_request(tmp_path, member_ranks=self.MEMBER_RANKS)

        with self._wired(clock, members), patch("time.monotonic", clock.time):
            with pytest.raises(ExecutionFailed) as raised:
                with group.get_core_allocation(
                    collector, collective_ranks=4 * self.MEMBER_RANKS, lnc_config=2, timeout_seconds=300
                ) as allocation:
                    clock.sleep(60 - _SHORTEST_HOLD + 2)
                    group._run_capture_phase(request, renders, allocation, collector)

        assert raised.value.outcome.phase is ExecutionPhase.PRE_LAUNCH
        # Nothing was rendered or sent to a member, and every member's cores were released, not left to expire.
        assert renders.plans == []
        assert _sent(group.hosts, nets) == [[]] * 4
        for path in paths:
            assert self._live_locks(path, clock.time()) == {}
            assert [event["event"] for event in self._read_events(path)].count("RELEASE") == 1
        assert [metric for metric in collector.metrics if metric[0] == MetricName.UNCONFIRMED_STOP_COUNT] == []


# =============================================================================
# Multi-node inference: every member of a claimed deployment submits its capture before any result is awaited, each
# over its own connection under its own controller wait. The members' outcomes are decided together: a lost result is
# resolved from the declared capture artifacts on the member that lost it, a reported failure or a missing artifact
# anywhere fails the whole request, and only a member whose result was lost and not recovered keeps its cores locked
# until their lease expires. Post-lock processing runs on the profiled member, and the members' downloads are merged
# into one artifact directory. Each member is a real SshHost over its real transport and lock path, with the real lock
# helper on a locks.json of its own; only its SSH connection (a scripted capture, any other command in a local shell),
# its lock helper's RPC channel (whose rendezvous checks run on a network where every port is free and every connection
# opens) and its file transfer are replaced.
# =============================================================================

import functools  # noqa: E402
from collections.abc import Mapping  # noqa: E402

from test.utils.artifact_merge import MEMBER_STAGING_DIR, ArtifactCoverageError  # noqa: E402
from test.utils.host_communication import _nonempty_files_command  # noqa: E402
from test.utils.host_management import PLACEMENT_RESERVED_ENV  # noqa: E402
from test.utils.profiler_utils import MemberLayout  # noqa: E402

# Four logical cores at LNC2 take every core of an 8-core host, so each of the four members runs four ranks.
_GROUP_MEMBER_RANKS = 4
_GROUP_WORLD = len(_GROUP_ALIASES) * _GROUP_MEMBER_RANKS
# Real seconds a member's call waits at a barrier for every other member's to arrive: far longer than calls that are
# all in flight at once take to get there.
_GROUP_BARRIER_SECONDS = 30.0
# What the members' downloads merge into once the capture completed: every rank's output, and the profiled member's
# log, trace and post-lock summary, at the top; each member's own log in its staging directory.
_GROUP_MERGED = (
    {f"output_worker_{rank}/out" for rank in range(_GROUP_WORLD)}
    | {"log-infer.txt", "profile_rank_0.ntff", "show_session_0.json"}
    | {f"{MEMBER_STAGING_DIR}/{k}/log-infer.txt" for k in range(len(_GROUP_ALIASES))}
)


def _member_ranks(k: int) -> range:
    """Global ranks member ``k`` runs."""
    return range(k * _GROUP_MEMBER_RANKS, (k + 1) * _GROUP_MEMBER_RANKS)


def _member_artifacts(k: int) -> CaptureArtifactSet:
    """What member ``k``'s capture is declared to write: its ranks' outputs and, on the profiled member 0, the trace of
    global rank 0."""
    return declared_capture_artifacts(["out"], _member_ranks(k), 1, False, ["profile_rank_0.ntff"] if k == 0 else [])


def _member_reports(k: int) -> str:
    """The outputs member ``k``'s capture reports saving, as the explorer prints them."""
    return "".join(f'saved output "out" as "output_worker_{rank}/out"\r\n' for rank in _member_ranks(k))


def _member_files(k: int, stdout: str) -> list[str]:
    """The files a group run collects from member ``k``: the outputs its capture reported saving, its log and debug
    output, and on the profiled member 0 its trace and the summary post-lock processing derives from it."""
    profile = ["profile_rank_0.ntff", "show_session_0.json"] if k == 0 else []
    return [*extract_and_filter_output_files(stdout, False), *profile, "log-infer.txt", "debug_output"]


def _group_inference_request(target_directory: Path) -> InferenceExecutionRequest:
    """A request whose member ``k`` runs ranks 4k..4k+3, of which member 0 alone records a profile. Every member is given
    the post-lock processing, so the hosts it runs on show whose processing runs."""
    members = tuple(
        MemberExecutionSpec(
            member_index=k,
            global_rank_offset=_member_ranks(k).start,
            workers=_GROUP_MEMBER_RANKS,
            profiled=k == 0,
            kernel_input_args=f"--multi-input member{k}_inputs.txt",
            post_lock_command=_POST_LOCK_COMMAND,
            files_to_copy=functools.partial(_member_files, k),
            required_capture_artifacts=_member_artifacts(k),
        )
        for k in range(len(_GROUP_ALIASES))
    )
    return InferenceExecutionRequest(
        collective_ranks=_GROUP_WORLD,
        lnc_config=2,
        hold_budget=_HOLD_BUDGET,
        skip_core_reset=False,
        env_vars={},
        members=members,
        target_directory=str(target_directory),
    )


class _GroupRenders:
    """``render_member`` in place of the kernel backend's for a group: each member's capture rendered by
    ``ProfilerCommands`` for its place in the world, under its plan's deadline, and logged as the kernel backend logs
    it. Keeps every plan it was given, and runs ``on_render`` with each one as it renders it."""

    def __init__(self) -> None:
        self.plans: list[MemberLaunchPlan] = []
        self.on_render: Callable[[MemberLaunchPlan], None] = lambda plan: None

    def __call__(self, plan: MemberLaunchPlan) -> str:
        self.plans.append(plan)
        self.on_render(plan)
        ranks = plan.global_rank_range
        commands = ProfilerCommands(
            num_runs=1,
            profile_all_runs=False,
            profiler_binary_path="neuron-explorer",
            kernel_input_args=f"--multi-input member{plan.member_index}_inputs.txt",
            metrics_enabled=False,
            collective_ranks=_GROUP_WORLD,
            capture_timeout=plan.capture_timeout,
            member_layout=MemberLayout(_GROUP_WORLD, len(ranks), ranks.start, plan.member_index == 0),
        )
        return logged_capture(commands.get_hardware_command())


class _GroupMemberHost(_InferenceHost):
    """The scripted host of one member of a multi-node inference attempt.

    It plays its capture as ``_InferenceHost`` does and stamps ``capture_end`` on the timeline once the capture's call
    ends, however it ends. ``on_presence_check`` runs as each capture-artifact presence check arrives. The rendezvous
    checks do not come this way: they are lock helper calls (see ``_LockHelperOverConnection``).
    """

    def __init__(self, working_dir: Path, timeline: _Timeline, **options) -> None:
        super().__init__(working_dir, timeline, **options)
        self.on_presence_check: Callable[[], None] = lambda: None

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        if _is_presence_check(command):
            self.on_presence_check()
        if _CAPTURE_INVOCATION not in command:
            return super().run(command, hide=hide, warn=warn, timeout=timeout)
        try:
            return super().run(command, hide=hide, warn=warn, timeout=timeout)
        finally:
            self._timeline.stamp("capture_end")


def _presence_checks(connection: _LocalShellConnection) -> list[str]:
    """The capture-artifact presence checks ``connection`` received, in order."""
    return [sent.command for sent in connection.commands if _is_presence_check(sent.command)]


class _SharedClock(_FakeClock):
    """A _FakeClock that several threads sleep on: every sleep advances it, and none is lost to another's."""

    def __init__(self, start: float) -> None:
        super().__init__(start)
        self._lock = threading.Lock()

    def sleep(self, dt: float) -> None:
        with self._lock:
            self.t += dt


class _InterruptedClock(_SharedClock):
    """A _SharedClock on which the controller is interrupted at ``at``: the first sleep of the controller's thread, the
    one that made the clock, that would carry the clock to ``at`` or beyond ends at ``at`` and raises ``interrupt``, as
    a signal's handler raises Ctrl-C's ``KeyboardInterrupt`` or a test timeout's failure in the thread the controller
    runs on. Other threads' sleeps are never cut short."""

    def __init__(self, start: float, *, at: float, interrupt: BaseException) -> None:
        super().__init__(start)
        self._controller = threading.current_thread()
        self._at = at
        self._interrupt: BaseException | None = interrupt

    def sleep(self, dt: float) -> None:
        interrupt: BaseException | None = None
        if threading.current_thread() is self._controller:
            with self._lock:
                if self._interrupt is not None and self.t < self._at <= self.t + dt:
                    self.t, interrupt, self._interrupt = self._at, self._interrupt, None
        if interrupt is not None:
            raise interrupt
        super().sleep(dt)


class _ThreadNotingCollector(_RecordingCollector):
    """A _RecordingCollector that also notes the thread that recorded each timer."""

    def __init__(self) -> None:
        super().__init__()
        self.timer_threads: list[tuple[str, int]] = []

    def record_timer(self, name, duration_seconds) -> None:  # noqa: D102
        super().record_timer(name, duration_seconds)
        self.timer_threads.append((name, threading.get_ident()))


@dataclass(frozen=True)
class _GroupInferenceRun:
    """What one execute_inference call on a four-member group did, with each member's stand-ins."""

    artifact_dir: str | None  # what it returned; None when it raised
    error: ExecutionFailed | None
    rigs: tuple[_InferenceRig, ...]
    renders: _GroupRenders
    timeline: _Timeline
    collector: _ThreadNotingCollector
    locks_at_capture: tuple[dict[str, int], ...]  # each member's core locks while its capture ran
    target_directory: Path
    raised: BaseException | None = None  # what it raised instead of an ExecutionFailed, if anything

    @property
    def infer_dir(self) -> Path:
        """The local artifact directory."""
        return self.target_directory / INF_ARTIFACT_DIR_NAME

    @property
    def collected(self) -> set[str]:
        """Files in the local artifact directory."""
        return _files_under(self.infer_dir)


class TestSshHostGroupExecuteInference:
    """``SshHostGroup.execute_inference`` runs one request across the four members of a claimed deployment. Every member
    submits its capture before any result is awaited, and none is submitted twice. A lost result is resolved from the
    declared capture artifacts, checked on the member that lost it; a reported failure or a missing artifact anywhere
    fails the whole request. Each member's cores are released, or, while its capture may still run, left locked until
    their lease expires, before anything else; post-lock processing runs on the profiled member unless its host is
    draining, and the members' downloads are staged apart and merged once the capture completed."""

    _read_events = TestSshHostPollLoopIntegration._read_events

    def _run(
        self,
        tmp_path,
        scripts: Mapping[int, Mapping[str, Any]] | None = None,
        *,
        drained: Iterable[int] = (),
        presence_checks_meet: bool = False,
        unsent: Iterable[int] = (),
        cannot_connect: Iterable[int] = (),
        clock: _SharedClock | None = None,
        interrupt: BaseException | None = None,
    ) -> _GroupInferenceRun:
        """Run the four-member request through ``execute_inference`` on ``clock``, one fake clock that every thread
        shares, by default one starting at ``_REALISTIC_EPOCH``.

        Member k's stand-ins are built by ``_inference_rig`` with ``scripts[k]``; by default its capture takes no time,
        writes its log and every artifact declared for it, and reports its outputs. Each capture waits at a barrier
        until every member's that is sent has arrived. The members in ``drained`` start draining while their capture
        runs. The connection of each member in ``unsent`` drops once its capture is rendered, after the port checks,
        and cannot be opened again, so its capture is never sent. Each member in ``cannot_connect`` cannot open a
        connection to the root's rendezvous endpoint. With ``presence_checks_meet``, each member's first presence
        check waits at a barrier until every member's has arrived too. What the request raises is kept if it is an
        ``Exception`` or ``interrupt``, the interrupt the test injects; any other interrupt ends the test.
        """
        timeline = _Timeline()
        rigs: list[_InferenceRig] = []
        for k, alias in enumerate(_GROUP_ALIASES):
            script: dict[str, Any] = {
                "writes": _member_artifacts(k).required | {"log-infer.txt"},
                "reports": _member_reports(k),
                "takes_seconds": 0.0,
                **(scripts or {}).get(k, {}),
            }
            rigs.append(
                _inference_rig(tmp_path / alias, timeline, alias=alias, connection_type=_GroupMemberHost, **script)
            )
        never_sent = set(unsent)
        launch_gate = threading.Barrier(max(1, len(rigs) - len(never_sent)), timeout=_GROUP_BARRIER_SECONDS)
        presence_gate = threading.Barrier(len(rigs), timeout=_GROUP_BARRIER_SECONDS)
        locks_at_capture: tuple[dict[str, int], ...] = tuple({} for _ in rigs)
        draining = set(drained)

        def capture_arrives(k: int) -> None:
            locks_at_capture[k].update(rigs[k].core_locks())
            if k in draining:
                # An operator drains the host over its own connection while the capture runs.
                core_lock_client.drain(rigs[k].helper.helper, 600, 3)
            launch_gate.wait()

        def presence_check_arrives(first: list[bool]) -> None:
            if first:
                first.clear()
                presence_gate.wait()

        for k, rig in enumerate(rigs):
            connection = rig.connection
            assert isinstance(connection, _GroupMemberHost)
            connection.on_capture = functools.partial(capture_arrives, k)
            if presence_checks_meet:
                connection.on_presence_check = functools.partial(presence_check_arrives, [True])
            if k in set(cannot_connect):
                rigs[k].helper.helper.net.cannot_connect = _timed_out()
        placement = ClaimedDeployment(
            "dep-1", tuple(ClaimedMember(alias, k, 8, f"10.0.0.{k + 1}") for k, alias in enumerate(_GROUP_ALIASES))
        )
        group = SshHostGroup(tuple(rig.host for rig in rigs), placement=placement)
        target_directory = tmp_path / "local"
        target_directory.mkdir()
        renders = _GroupRenders()

        def drop_unsent_connection(plan: MemberLaunchPlan) -> None:
            if plan.member_index in never_sent:
                connection = rigs[plan.member_index].connection
                connection.is_connected = False
                connection._unreachable = True

        renders.on_render = drop_unsent_connection
        collector = _ThreadNotingCollector()
        artifact_dir: str | None = None
        error: ExecutionFailed | None = None
        raised: BaseException | None = None
        clock = clock if clock is not None else _SharedClock(_REALISTIC_EPOCH)
        with _on_fake_time(clock), contextlib.ExitStack() as stack:
            for rig in rigs:
                stack.enter_context(rig.wired())
            try:
                artifact_dir = group.execute_inference(_group_inference_request(target_directory), renders, collector)
            except ExecutionFailed as e:
                error = e
            except BaseException as e:  # the interrupt the test injects included
                if not isinstance(e, Exception) and e is not interrupt:
                    raise
                raised = e
        return _GroupInferenceRun(
            artifact_dir, error, tuple(rigs), renders, timeline, collector, locks_at_capture, target_directory, raised
        )

    def _releases(self, rig: _InferenceRig) -> int:
        """Releases the member's lock helper logged."""
        return [event["event"] for event in self._read_events(rig.locks_json)].count("RELEASE")

    def _released(self, run: _GroupInferenceRun) -> list[bool]:
        """Whether each member's cores were released: its lock helper logged one release and holds none of them."""
        return [self._releases(rig) == 1 and rig.core_locks() == {} for rig in run.rigs]

    def _left_to_expire(self, run: _GroupInferenceRun, k: int) -> bool:
        """Whether member ``k``'s cores were left locked until their lease expires: still locked as while its capture
        ran, with no release logged."""
        rig = run.rigs[k]
        return self._releases(rig) == 0 and rig.core_locks() == run.locks_at_capture[k] != {}

    def test_every_member_submits_its_capture_before_any_result_is_awaited(self, tmp_path) -> None:
        """Contract: no capture's result is awaited before every member's capture was submitted. Each capture waits at
        a barrier until all four have arrived, so a launch that awaited one member's result before submitting the next
        would break it. Each member submits its own capture once, for its place in the world, under the controller
        wait of its own plan."""
        run = self._run(tmp_path)

        assert run.error is None
        arrived, ended = run.timeline.ticks("capture"), run.timeline.ticks("capture_end")
        assert (len(arrived), len(ended)) == (4, 4)
        assert max(arrived) < min(ended)
        assert [plan.host_id for plan in run.renders.plans] == list(_GROUP_ALIASES)
        for k, (rig, plan) in enumerate(zip(run.rigs, run.renders.plans, strict=True)):
            (capture,) = rig.connection.captures
            assert capture.timeout == plan.capture_timeout.controller_wait_seconds
            assert f"--collectives-worker-start-id={_member_ranks(k).start}" in capture.command
            assert f'export NEURON_GLOBAL_TOPOID="{k}"' in capture.command

    def test_every_other_member_reaches_the_roots_endpoint_before_any_capture_is_sent(self, tmp_path) -> None:
        """Once the port is chosen, the root starts its listener on the endpoint the captures name and every other
        member connects to it there, all of it before the first capture is sent; the launch then proceeds."""
        run = self._run(tmp_path)

        assert run.error is None
        listened, connected, captured = (
            run.timeline.ticks(event)
            for event in ("start_rendezvous_listener", "check_rendezvous_reachable", "capture")
        )
        assert (len(listened), len(connected), len(captured)) == (1, 3, 4)
        assert listened[0] < min(connected)
        assert max(connected) < min(captured)
        ((root_address, root_endpoint),) = {(plan.root_address, plan.root_endpoint) for plan in run.renders.plans}
        port = int(root_endpoint.rsplit(":", 1)[1])
        assert [_listeners(rig.helper.helper.net) for rig in run.rigs] == [
            [(root_address, port, 3, RENDEZVOUS_LISTEN_SECONDS)],
            [],
            [],
            [],
        ]
        assert [_connects(rig.helper.helper.net) for rig in run.rigs] == [
            [],
            *[[(root_address, port, RENDEZVOUS_CONNECT_TIMEOUT_SECONDS)]] * 3,
        ]

    def test_a_member_that_cannot_reach_the_root_rules_the_deployment_out_with_nothing_launched(self, tmp_path) -> None:
        """node-c cannot connect to the root's rendezvous endpoint, so no capture is rendered or sent anywhere: the
        attempt raises the deployment's incompatibility, naming node-c and the endpoint, every member's cores are
        released, and nothing is checked, processed or downloaded."""
        run = self._run(tmp_path, cannot_connect=[2])

        assert (run.error, run.artifact_dir) == (None, None)
        assert isinstance(run.raised, DeploymentIncompatibleError)
        assert "node-c cannot connect to the rendezvous endpoint 10.0.0.1:" in run.raised.reason
        assert run.renders.plans == []
        assert [rig.connection.captures for rig in run.rigs] == [[]] * 4
        assert self._released(run) == [True] * 4
        assert [_presence_checks(rig.connection) for rig in run.rigs] == [[]] * 4
        assert [rig.connection.post_locks for rig in run.rigs] == [[]] * 4
        assert [rig.transfer.requests for rig in run.rigs] == [[]] * 4

    def test_each_member_exports_the_placement_variables_of_its_own_launch_plan(self, tmp_path) -> None:
        """Contract: the variables the placement sets reach each member's capture in their double-quoted exports, with
        exactly the values of the member's launch plan. The plan accepts only a root address that is an IP address or
        a host name and a root endpoint of that address and a port, so no exported value can end its quotes or expand
        inside them."""
        run = self._run(tmp_path)

        assert run.error is None
        for rig, plan in zip(run.rigs, run.renders.plans, strict=True):
            (capture,) = rig.connection.captures
            exported = dict(re.findall(r'export (\w+)="([^"]*)"', capture.command))
            placed = {name: exported[name] for name in PLACEMENT_RESERVED_ENV}
            assert placed == {
                "NEURON_RT_VISIBLE_CORES": ",".join(map(str, plan.logical_core_ids)),
                "NEURON_LOGICAL_NC_CONFIG": str(plan.lnc_config),
                "NEURON_RT_RESET_CORES": "1" if plan.reset_cores else "0",
                "NEURON_RT_ROOT_COMM_ID": plan.root_endpoint,
                "NEURON_GLOBAL_TOPOID": str(plan.member_index),
                "NEURON_GLOBAL_TOPOID0_HOST": plan.root_address,
                "NEURON_RT_ULTRASERVER_MODE": plan.topology_mode,
            }
            assert [value for value in placed.values() if set(value) & set('"$`\\')] == []

    def test_completed_capture_releases_every_member_before_processing_and_merges_their_downloads(
        self, tmp_path
    ) -> None:
        """Contract: every member's cores are released before any post-lock processing or download starts. Each
        member's download is staged apart, then merged: every rank's output at the top of the artifact directory with
        the profiled member's log, trace and post-lock summary, and each member's own log kept in its staging
        directory. Only the primary member records its download on the caller's collector."""
        run = self._run(tmp_path)

        assert run.error is None
        assert run.artifact_dir == str(run.infer_dir)
        assert run.collected == _GROUP_MERGED
        primary_log = run.infer_dir / MEMBER_STAGING_DIR / "0" / "log-infer.txt"
        assert (run.infer_dir / "log-infer.txt").read_bytes() == primary_log.read_bytes()
        released = run.timeline.ticks("release")
        assert len(released) == 4
        assert max(released) < min(run.timeline.ticks("post_lock") + run.timeline.ticks("download"))
        assert [rig.transfer.locks_at_start for rig in run.rigs] == [[{}]] * 4
        assert self._released(run) == [True] * 4
        assert _phase_counts(run.collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}
        coverage = [
            value for name, value, _unit in run.collector.metrics if name == MetricName.OUTPUT_COVERAGE_RANK_COUNT
        ]
        assert coverage == [_GROUP_WORLD]
        assert [name for name, _duration in run.collector.timers].count(MetricName.FILE_TRANSFER_DOWNLOAD_TIME) == 1

    def test_one_lost_result_with_its_artifacts_present_completes_and_releases_every_member(self, tmp_path) -> None:
        """Member 2's result is lost while the others report success. Its declared artifacts are checked on its own host
        alone and all found, so the capture completes without its exit status and every member's cores are released.
        With no reported output to select from, member 2's declared artifacts are collected."""
        run = self._run(tmp_path, {2: {"ends": SSHException("Socket is closed")}})

        assert run.error is None
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4
        member_2 = run.rigs[2]
        own_check = _nonempty_files_command(str(member_2.host.remote_full_path), sorted(_member_artifacts(2).required))
        assert [set(_presence_checks(rig.connection)) for rig in run.rigs] == [set(), set(), {own_check}, set()]
        assert self._released(run) == [True] * 4
        assert _phase_counts(run.collector) == {_RECOVERED: [1], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}
        (requested,) = member_2.transfer.requests
        assert set(requested or ()) == set(_member_files(2, "")) | _member_artifacts(2).required
        assert run.collected == _GROUP_MERGED

    def test_every_result_lost_with_every_artifact_present_completes_without_a_successful_member(
        self, tmp_path
    ) -> None:
        """No member has to succeed: every result is lost, and every member's declared artifacts are found on its own
        host, so the capture completes and every member's cores are released. The members are checked at once: each
        first check waits at a barrier until all four have arrived."""
        run = self._run(
            tmp_path, {k: {"ends": SSHException("Socket is closed")} for k in range(4)}, presence_checks_meet=True
        )

        assert run.error is None
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4
        assert [set(_presence_checks(rig.connection)) for rig in run.rigs] == [
            {_nonempty_files_command(str(rig.host.remote_full_path), sorted(_member_artifacts(k).required))}
            for k, rig in enumerate(run.rigs)
        ]
        assert self._released(run) == [True] * 4
        assert _phase_counts(run.collector) == {_RECOVERED: [1], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}
        assert run.collected == _GROUP_MERGED

    @pytest.mark.parametrize("lost", [(2,), (0, 1, 2, 3)], ids=["one_lost_beside_successes", "every_result_lost"])
    def test_lost_results_are_judged_once_no_lost_capture_can_still_be_running(
        self, tmp_path, lost: tuple[int, ...]
    ) -> None:
        """The members in ``lost`` lose their connection at once, while their captures keep running until their remote
        deadline stops them and write their declared artifacts only then; the other members report success. No member's
        artifacts are looked for until the latest of those deadlines, kill grace included, has passed and the results
        would have arrived, and the check waits no longer: each member whose result was lost then gets one answer, on
        its own host, that finds every artifact, and the capture completes without any capture being sent again and with
        every member's cores released."""
        run = self._run(
            tmp_path, {k: {"ends": SSHException("Socket is closed"), "outlives_its_result": True} for k in lost}
        )

        assert run.error is None
        launched = min(capture.sent_at for rig in run.rigs for capture in rig.connection.captures)
        settled = max(_result_settled_at(launched, plan) for plan in run.renders.plans)
        checks = [
            sent.sent_at for rig in run.rigs for sent in rig.connection.commands if _is_presence_check(sent.command)
        ]
        assert min(checks) == settled
        assert [len(rig.connection.answered_checks) for rig in run.rigs] == [int(k in lost) for k in range(4)]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4
        assert self._released(run) == [True] * 4
        assert _phase_counts(run.collector) == {_RECOVERED: [1], _FAILED_MEMBERS: [0], _UNCONFIRMED: []}
        assert run.collected == _GROUP_MERGED

    def test_an_interrupt_while_a_lost_result_settles_leaves_every_member_locked_until_its_lease_expires(
        self, tmp_path
    ) -> None:
        """Member 2 loses its result while its capture keeps running until its remote deadline stops it, and every other
        member reports success. Ctrl-C reaches the controller while it waits for that deadline to judge the lost result.
        Nothing was decided, so every member's cores, those of the members that reported success included, stay locked
        until their lease expires, each counted as an unconfirmed stop. The interrupt is raised unchanged, with nothing
        checked, processed or downloaded, and no capture sent again."""
        interrupt = KeyboardInterrupt()
        interrupted_at = _REALISTIC_EPOCH + 40
        clock = _InterruptedClock(_REALISTIC_EPOCH, at=interrupted_at, interrupt=interrupt)
        run = self._run(
            tmp_path,
            {2: {"ends": SSHException("Socket is closed"), "outlives_its_result": True}},
            clock=clock,
            interrupt=interrupt,
        )

        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4
        sent = [capture.sent_at for rig in run.rigs for capture in rig.connection.captures]
        (lost,) = run.rigs[2].connection.captures
        # Interrupted once every capture was sent, and before member 2's can have stopped.
        assert max(sent) < interrupted_at < _result_settled_at(lost.sent_at, run.renders.plans[2])
        assert run.raised is interrupt
        assert (run.error, run.artifact_dir) == (None, None)
        assert [_presence_checks(rig.connection) for rig in run.rigs] == [[]] * 4
        assert [self._left_to_expire(run, k) for k in range(4)] == [True] * 4
        assert _phase_counts(run.collector) == {_RECOVERED: [], _FAILED_MEMBERS: [], _UNCONFIRMED: [1] * 4}
        assert [rig.connection.post_locks for rig in run.rigs] == [[]] * 4
        assert [rig.transfer.requests for rig in run.rigs] == [[]] * 4

    def test_lost_results_beside_a_capture_that_was_never_sent_are_neither_waited_for_nor_checked(
        self, tmp_path
    ) -> None:
        """Members 0 to 2 lose their results while member 3's capture is never sent, so it has no remote deadline. A
        capture that did not run rules out recovery from artifacts: the capture phase ends as the captures' calls do,
        with the lease's time still left, neither waiting for the lost captures' remote deadline nor looking for any
        member's artifacts."""
        run = self._run(tmp_path, {k: {"ends": SSHException("Socket is closed")} for k in range(3)}, unsent=[3])

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
        assert [member.remote_deadline_monotonic is None for member in outcome.member_outcomes] == [False] * 3 + [True]
        assert [_presence_checks(rig.connection) for rig in run.rigs] == [[]] * 4
        (headroom,) = [
            seconds for name, seconds in run.collector.timers if name == MetricName.CAPTURE_LEASE_HEADROOM_TIME
        ]
        timeout = run.renders.plans[0].capture_timeout
        assert headroom >= timeout.duration_seconds + timeout.kill_after_seconds + CLEANUP_MARGIN_SECONDS

    def test_a_missing_artifact_fails_the_whole_request_and_withholds_only_that_members_release(self, tmp_path) -> None:
        """Members 1 and 2 lose their results. Member 2's declared artifacts are all found, but one of member 1's is
        missing, which fails the whole request although every other member completed. Member 1's capture may still be
        running, so its cores stay locked until their lease expires; every other member's are released. Nothing is
        processed after the lock, and the downloads stay staged, unmerged, for diagnosis."""
        missing = "output_worker_5/out"
        run = self._run(
            tmp_path,
            {
                1: {
                    "ends": SSHException("Socket is closed"),
                    "writes": (_member_artifacts(1).required - {missing}) | {"log-infer.txt"},
                },
                2: {"ends": SSHException("Socket is closed")},
            },
        )

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.RECOVERY, CompletionBasis.FAILED)
        assert (outcome.recovered_members, outcome.unconfirmed_members) == ((2,), (1,))
        assert missing in (outcome.primary_cause or "")
        assert self._released(run) == [True, False, True, True]
        assert self._left_to_expire(run, 1)
        assert _phase_counts(run.collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: [1]}
        assert [rig.connection.post_locks for rig in run.rigs] == [[]] * 4
        assert sorted(os.listdir(run.infer_dir)) == [MEMBER_STAGING_DIR]
        assert sorted(os.listdir(run.infer_dir / MEMBER_STAGING_DIR)) == ["0", "1", "2", "3"]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4

    def test_a_member_whose_capture_failed_releases_its_cores_as_an_unclean_exit(self, tmp_path) -> None:
        """Member 3's capture exits 1 while the others succeed: member 3's cores are released as an unclean exit, so
        its host's lock helper drops their lnc history and the next holder resets them, while every member that
        succeeded is released clean and its cores' history is recorded."""
        run = self._run(tmp_path, {3: {"ends": 1}})

        assert run.error is not None
        assert self._released(run) == [True] * 4
        recorded = []
        for rig in run.rigs:
            with open(rig.locks_json) as f:
                recorded.append(bool(json.load(f).get("last_lnc_config_per_core")))
        assert recorded == [True, True, True, False]

    def test_a_reported_failure_fails_the_request_without_checking_presence(self, tmp_path) -> None:
        """Member 3 exits 1 although it wrote every declared artifact, while member 2 lost its result. A reported
        failure is never masked by the files left behind: no member's presence is checked, and the request fails on
        member 3's exit status. Member 3's capture stopped, so its cores are released with those of every member that
        reported; member 2's capture may still be running, so its cores stay locked until their lease expires."""
        run = self._run(tmp_path, {2: {"ends": SSHException("Socket is closed")}, 3: {"ends": 1}})

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
        assert "member 3 (node-d) capture exited with status 1" in (outcome.primary_cause or "")
        assert [_presence_checks(rig.connection) for rig in run.rigs] == [[]] * 4
        assert self._released(run) == [True, True, False, True]
        assert self._left_to_expire(run, 2)
        assert _phase_counts(run.collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [2], _UNCONFIRMED: [1]}
        # Every member's download is staged for diagnosis, none merged: the capture did not complete.
        assert getattr(run.error, "__notes__", []) == []
        assert sorted(os.listdir(run.infer_dir)) == [MEMBER_STAGING_DIR]
        assert sorted(os.listdir(run.infer_dir / MEMBER_STAGING_DIR)) == ["0", "1", "2", "3"]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4

    def test_a_member_that_cannot_be_reached_again_keeps_its_cores_and_its_failed_download_is_noted(
        self, tmp_path
    ) -> None:
        """Member 0 loses its result and cannot be reached again, so its presence is unknown: the request fails without
        a missing artifact and member 0's cores stay locked until their lease expires, while the members that
        reported are released. Member 0's download fails too; the others' are still staged, and the failure that
        names member 0 is noted on the capture's."""
        run = self._run(tmp_path, {0: {"ends": SSHException("Socket is closed"), "unreachable_after": True}})

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis, outcome.unconfirmed_members) == (
            ExecutionPhase.RECOVERY,
            CompletionBasis.UNKNOWN,
            (0,),
        )
        assert self._released(run) == [False, True, True, True]
        assert self._left_to_expire(run, 0)
        assert _phase_counts(run.collector) == {_RECOVERED: [0], _FAILED_MEMBERS: [1], _UNCONFIRMED: [1]}
        (note,) = run.error.__notes__
        assert "member 0 (node-a)" in note
        assert [len(rig.transfer.requests) for rig in run.rigs] == [COLLECTION_ATTEMPTS, 1, 1, 1]
        assert sorted(os.listdir(run.infer_dir / MEMBER_STAGING_DIR)) == ["1", "2", "3"]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4

    def test_a_member_whose_capture_could_not_be_sent_while_the_others_ran_fails_the_request(self, tmp_path) -> None:
        """Member 3's connection drops after the port checks, so its capture is never sent, while the other members'
        captures ran, waiting for it until their remote deadline. Something ran, so the request fails rather than being
        tried again, on member 3 although lower-ranked members failed too. A capture that was never sent is not
        running, so member 3's cores are released with every other member's."""
        run = self._run(tmp_path, {k: {"ends": 124} for k in range(3)}, unsent=[3])

        assert run.raised is None
        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
        assert (outcome.primary_cause or "").startswith("member 3 (node-d) capture was not submitted")
        assert [member.kind for member in outcome.member_outcomes] == [MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT] * 3 + [
            MemberOutcomeKind.NOT_SUBMITTED
        ]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1, 1, 1, 0]
        assert self._released(run) == [True] * 4
        assert [_presence_checks(rig.connection) for rig in run.rigs] == [[]] * 4

    def test_a_member_that_refused_to_start_while_the_others_ran_fails_the_request(self, tmp_path) -> None:
        """Member 0 refused to start while the others ran, waiting for it until their remote deadline. Something ran,
        so the request fails rather than being tried again, on member 0's refusal; every capture stopped, so every
        member's cores are released."""
        scripts = {0: {"ends": CAPTURE_START_REFUSED_EXIT_CODE}, **{k: {"ends": 124} for k in range(1, 4)}}
        run = self._run(tmp_path, scripts)

        assert run.raised is None
        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.CAPTURE, CompletionBasis.FAILED)
        assert (outcome.primary_cause or "").startswith("member 0 (node-a) capture refused to start")
        assert self._released(run) == [True] * 4
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4

    def test_every_member_refusing_to_start_releases_every_member_and_hands_the_request_back(self, tmp_path) -> None:
        """No member's capture ran: every one refused to start. Nothing is checked, processed or downloaded, every
        member's cores are released, and the request is handed back to be tried again with no host attributed."""
        run = self._run(tmp_path, {k: {"ends": CAPTURE_START_REFUSED_EXIT_CODE} for k in range(4)})

        assert (run.error, run.artifact_dir) == (None, None)
        assert isinstance(run.raised, CaptureStartRefused)
        assert getattr(run.raised, "failed_host_id", None) is None
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4
        assert self._released(run) == [True] * 4
        assert [_presence_checks(rig.connection) for rig in run.rigs] == [[]] * 4
        assert [rig.connection.post_locks for rig in run.rigs] == [[]] * 4
        assert [rig.transfer.requests for rig in run.rigs] == [[]] * 4

    def test_no_member_running_while_one_could_not_be_sent_raises_that_members_connection_failure(
        self, tmp_path
    ) -> None:
        """Member 1's capture is never sent and every other member's refused to start, so nothing ran anywhere. Every
        member's cores are released and member 1's connection failure is raised, attributed to member 1's host so the
        retry loop treats that host as failing, with the other members' refusals noted on it."""
        run = self._run(tmp_path, {k: {"ends": CAPTURE_START_REFUSED_EXIT_CODE} for k in (0, 2, 3)}, unsent=[1])

        assert (run.error, run.artifact_dir) == (None, None)
        assert isinstance(run.raised, CommandNotSubmittedException)
        assert getattr(run.raised, "failed_host_id", None) == "node-b"
        notes = getattr(run.raised, "__notes__", [])
        assert [k for k in range(4) if any(f"member {k} (" in note for note in notes)] == [0, 2, 3]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1, 0, 1, 1]
        assert self._released(run) == [True] * 4
        assert [rig.transfer.requests for rig in run.rigs] == [[]] * 4

    @pytest.mark.parametrize(
        ("drained", "processed"),
        [((), [0]), ((0,), []), ((1,), [0])],
        ids=["no_member_draining", "profiled_member_draining", "other_member_draining"],
    )
    def test_post_lock_processing_runs_on_the_profiled_member_unless_its_host_is_draining(
        self, tmp_path, caplog, drained: tuple[int, ...], processed: list[int]
    ) -> None:
        """Every member is given the processing, but only member 0 records a profile, so at most member 0 runs it, on its
        own host. That host draining, and only that one, skips the processing without failing the request; the summary
        it derives is then not collected."""
        with caplog.at_level("ERROR"):
            run = self._run(tmp_path, drained=drained)

        assert run.error is None
        assert run.artifact_dir == str(run.infer_dir)
        assert [k for k, rig in enumerate(run.rigs) if rig.connection.post_locks] == processed
        assert run.collected == (_GROUP_MERGED if processed else _GROUP_MERGED - {"show_session_0.json"})
        assert ("Skipping post-lock commands: host is draining" in caplog.text) == (not processed)

    def test_a_failed_download_is_attempted_again_on_its_member_alone(self, tmp_path) -> None:
        """Member 2's first two downloads fail. Each is attempted again on member 2 after it reconnects; every other
        member downloads once without reconnecting, and the capture is not run again."""
        resets = [OSError("Connection reset by peer"), OSError("Connection reset by peer")]
        run = self._run(tmp_path, {2: {"transfer_failures": resets}})

        assert run.error is None
        assert run.collected == _GROUP_MERGED
        assert [len(rig.transfer.requests) for rig in run.rigs] == [1, 1, 3, 1]
        assert [len(rig.connection.opened_at) for rig in run.rigs] == [0, 0, 2, 0]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4

    def test_downloads_that_keep_failing_fail_the_request_naming_each_of_their_members(self, tmp_path) -> None:
        """The downloads of members 1 and 3 fail on every attempt, which fails the completed request in phase
        ARTIFACT_COLLECTION with both members named. The other members' downloads are still staged, nothing is merged,
        and the capture is not run again."""
        resets = {
            k: [OSError(f"Connection reset by peer ({k}, {attempt})") for attempt in range(COLLECTION_ATTEMPTS)]
            for k in (1, 3)
        }
        run = self._run(tmp_path, {k: {"transfer_failures": failures} for k, failures in resets.items()})

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.ARTIFACT_COLLECTION, CompletionBasis.REPORTED_SUCCESS)
        assert "member 1 (node-b)" in (outcome.primary_cause or "")
        assert "member 3 (node-d)" in (outcome.primary_cause or "")
        cause = run.error.__cause__
        assert cause is not None
        assert cause.__cause__ is resets[1][COLLECTION_ATTEMPTS - 1]
        assert [len(rig.transfer.requests) for rig in run.rigs] == [1, COLLECTION_ATTEMPTS, 1, COLLECTION_ATTEMPTS]
        assert sorted(os.listdir(run.infer_dir)) == [MEMBER_STAGING_DIR]
        assert sorted(os.listdir(run.infer_dir / MEMBER_STAGING_DIR)) == ["0", "2"]
        assert self._released(run) == [True] * 4
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4

    def test_an_output_a_member_did_not_write_fails_the_merge_without_running_the_capture_again(self, tmp_path) -> None:
        """Member 3 reports success but never wrote rank 14's output. The merge finds that output missing and moves
        nothing, which fails the completed request in phase ARTIFACT_COLLECTION; the capture is not run again."""
        missing = "output_worker_14/out"
        run = self._run(tmp_path, {3: {"writes": (_member_artifacts(3).required - {missing}) | {"log-infer.txt"}}})

        assert run.error is not None
        outcome = run.error.outcome
        assert (outcome.phase, outcome.basis) == (ExecutionPhase.ARTIFACT_COLLECTION, CompletionBasis.REPORTED_SUCCESS)
        cause = run.error.__cause__
        assert isinstance(cause, ArtifactCoverageError)
        assert cause.missing == ((14, "out"),)
        coverage = [
            value for name, value, _unit in run.collector.metrics if name == MetricName.OUTPUT_COVERAGE_RANK_COUNT
        ]
        assert coverage == [_GROUP_WORLD - 1]
        assert sorted(os.listdir(run.infer_dir)) == [MEMBER_STAGING_DIR]
        assert [len(rig.connection.captures) for rig in run.rigs] == [1] * 4

    def test_launch_and_capture_times_are_recorded_once_from_the_calling_thread(self, tmp_path) -> None:
        """The launch time runs from the first submission until the last member's capture call began, the capture time
        until the last call ended; here only member 2's capture takes time, 12 s. Both are recorded once, on the
        caller's collector, from the calling thread."""
        run = self._run(tmp_path, {2: {"takes_seconds": 12.0}})

        assert run.error is None
        group_timers = (MetricName.GROUP_LAUNCH_TIME, MetricName.GROUP_CAPTURE_TIME)
        recorded = {
            name: [duration for timer, duration in run.collector.timers if timer == name] for name in group_timers
        }
        assert recorded == {MetricName.GROUP_LAUNCH_TIME: [0.0], MetricName.GROUP_CAPTURE_TIME: [12.0]}
        assert {thread for name, thread in run.collector.timer_threads if name in group_timers} == {
            threading.get_ident()
        }

    @pytest.mark.parametrize(
        "launched",
        [slice(1, None), slice(None, None, -1)],
        ids=["a_member_without_a_plan", "plans_out_of_rank_order"],
    )
    def test_plans_that_are_not_one_per_member_in_rank_order_launch_nothing(self, tmp_path, launched: slice) -> None:
        group = _launch_group(tmp_path)
        request = _launch_request(tmp_path)
        plans = _plan_launch(group, request, _group_allocation(_GROUP_ALIASES))
        commands = [_RenderedCaptures()(plan) for plan in plans]

        with pytest.raises(ValueError, match="one plan"):
            group._launch_members(plans[launched], commands[launched], request, _RecordingCollector())

        assert [
            [command for command in commands if _CAPTURE_INVOCATION in command]
            for commands in _ssh_commands(group.hosts)
        ] == [[]] * 4


class _SteppedClock:
    """Stands in for the ``time`` module of ``host_management``.

    Time moves only when a test moves it or the code sleeps. ``sleeps`` keeps the length of every sleep.
    """

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _OversleepingClock(_SteppedClock):
    """A ``_SteppedClock`` whose sleep ends at ``wake_at`` however long it was asked to last, as on a machine that is
    too busy to wake the sleeper in time."""

    def __init__(self) -> None:
        super().__init__()
        self.wake_at = self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now = self.wake_at


def _host_key(base64: str) -> MagicMock:
    """Stands in for the host key of a ``BadHostKeyException``, which only prints it."""
    key = MagicMock()
    key.get_base64.return_value = base64
    return key


def _unreachable_ssh_host(
    tmp_path, channel, *, connections: Callable[[], None] | list[Exception | None]
) -> tuple[SshHost, MagicMock]:
    """An SshHost whose connection is down and whose channel is ``channel``, once a connection can be made.

    ``connections`` says how the successive attempts to connect end: a list of errors to raise, ``None`` for an attempt
    that works, or a function called for each attempt that raises or returns. Also returns the host's connection, a mock
    whose ``open`` is called for each attempt.
    """
    host = _make_ssh_host(tmp_path, ssh_alias="node-7")
    comm = MagicMock()
    comm.is_active.return_value = False
    comm.open.side_effect = connections if callable(connections) else list(connections)
    comm.open_channel.return_value = channel
    host._comm = comm
    return host, comm


class TestFilePresenceCheck:
    """``check_files`` compares the files a host holds with the expected paths and sizes."""

    @staticmethod
    def _store(tmp_path):
        """Create a store directory; return the files a host must hold there and the report that check must give.

        ``w.bin`` is right, ``v.bin`` is four bytes short and ``gone.bin`` is absent; the manifest has no expected size.
        """
        root = tmp_path / "store"
        (root / "rank000").mkdir(parents=True)
        (root / "manifest.json").write_text("{}")
        (root / "rank000" / "w.bin").write_bytes(b"w" * 16)
        (root / "rank000" / "v.bin").write_bytes(b"v" * 12)
        expected = [
            ExpectedFile(str(root / "manifest.json"), None),
            ExpectedFile(str(root / "rank000" / "w.bin"), 16),
            ExpectedFile(str(root / "rank000" / "v.bin"), 16),
            ExpectedFile(str(root / "rank000" / "gone.bin"), 4),
        ]
        report = FilePresenceReport(
            missing=(str(root / "rank000" / "gone.bin"),),
            wrong_size=((str(root / "rank000" / "v.bin"), 16, 12),),
        )
        return expected, report

    @staticmethod
    def _local_host(tmp_path) -> LocalHost:
        return LocalHost("/opt/aws/neuron/bin", "local", str(tmp_path / "core_allocation"))

    def test_local_host_checks_local_paths(self, tmp_path):
        expected, report = self._store(tmp_path)

        assert self._local_host(tmp_path).check_files(expected) == report

    def test_ssh_host_ships_the_list_over_the_executor(self, tmp_path):
        expected, report = self._store(tmp_path)
        channel = LocalExecChannel()
        host = _make_ssh_host(tmp_path)
        host._comm = MagicMock()
        host._comm.is_active.return_value = True
        host._comm.open_channel.return_value = channel

        result = host.check_files(expected)

        assert result == report, "the same findings as the local host reports for the same files"
        shipped = [request for request in channel.requests if request["method"] == "exec_python"]
        assert len(shipped) == 1, "one command for the whole list"

    def test_ssh_host_checks_a_store_of_128_ranks_and_40_outputs_in_one_request(self, tmp_path):
        root = tmp_path / "store"
        expected = [ExpectedFile(str(root / "manifest.json"), None)]
        expected += [
            ExpectedFile(str(root / f"rank{rank:03d}" / f"output{output:02d}.bin"), 64)
            for rank in range(128)
            for output in range(40)
        ]
        assert len(expected) == 5121
        # Three files exist: the manifest, the first file of the first rank, and the last file of the last rank, short.
        for rank in ("rank000", "rank127"):
            (root / rank).mkdir(parents=True)
        (root / "manifest.json").write_text("{}")
        (root / "rank000" / "output00.bin").write_bytes(bytes(64))
        (root / "rank127" / "output39.bin").write_bytes(bytes(10))
        channel = LocalExecChannel()
        host = _make_ssh_host(tmp_path)
        host._comm = MagicMock()
        host._comm.is_active.return_value = True
        host._comm.open_channel.return_value = channel

        report = host.check_files(expected)

        shipped = [request for request in channel.requests if request["method"] == "exec_python"]
        assert len(shipped) == 1, "one request for the whole list"
        assert report == FilePresenceReport(
            missing=tuple(file.path for file in expected[2:-1]),
            wrong_size=((expected[-1].path, 64, 10),),
        ), "every other file is missing, and the findings keep the order of the list"

    @pytest.mark.parametrize("unreadable", ["stat_expected_files", "_server_main"])
    def test_a_check_that_cannot_be_prepared_on_the_controller_is_not_a_connection_failure(
        self, tmp_path, monkeypatch, unreadable
    ):
        """The source of the function the check sends, or of the executor's server, cannot be read on this machine.
        That is no failure of the host and another attempt fails the same way, so the check ends at once with an error
        that the retry loop does not take for a host that failed to connect (an OSError)."""
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        real_inspect = remote_executor.inspect
        readable = False
        failed_reads: list[str] = []

        def getsource(func):
            if func.__name__ == unreadable and not readable:
                failed_reads.append(func.__name__)
                raise OSError("could not get source code")
            return real_inspect.getsource(func)

        # Only getsource is replaced: the executor uses the rest of inspect to find the function's file.
        monkeypatch.setattr(
            remote_executor, "inspect", SimpleNamespace(**{**vars(real_inspect), "getsource": getsource})
        )
        host = _make_ssh_host(tmp_path, ssh_alias="node-7")
        host._comm = MagicMock()
        host._comm.is_active.return_value = True
        host._comm.open_channel.return_value = LocalExecChannel()

        with pytest.raises(RemoteSourceUnavailableError, match=rf"source of [\w.]*\b{unreadable} ") as caught:
            host.check_files([ExpectedFile("/r/a", 1)])

        assert not isinstance(caught.value, OSError), "the retry loop marks the host unavailable after an OSError"
        assert isinstance(caught.value.__cause__, OSError), "the failure to read is kept as the cause"
        assert failed_reads == [unreadable], "the source was read once, not once for each attempt"
        assert clock.sleeps == [], "no pause: nothing was attempted again"
        readable = True
        assert host.check_files([ExpectedFile("/r/a", 1)]) == FilePresenceReport(missing=("/r/a",)), "host still works"

    def test_ssh_host_executor_failure_is_a_connection_error(self, tmp_path):
        host = _make_ssh_host(tmp_path, ssh_alias="node-7")
        host._comm = MagicMock()
        host._comm.is_active.return_value = True
        host._comm.open_channel.side_effect = SshChannelOpenError("no route to host")

        with pytest.raises(ConnectionError, match=r"\[node-7\].*no route to host") as caught:
            host.check_files([ExpectedFile("/r/a", 1)])

        assert isinstance(caught.value, OSError), "the retry loop treats an OSError as a connection failure"
        assert isinstance(caught.value.__cause__, RemoteExecutorError)

    def test_ssh_host_that_never_answers_is_a_connection_error_naming_it(self, tmp_path):
        channel = LocalExecChannel(stalls=True)
        host = _make_ssh_host(tmp_path, ssh_alias="node-7")
        host._comm = MagicMock()
        host._comm.is_active.return_value = True
        host._comm.open_channel.return_value = channel

        with pytest.raises(ConnectionError, match=r"\[node-7\].*within"):
            host.check_files([ExpectedFile("/r/a", 1)])

        armed = channel.timeouts[0]
        assert armed is not None and 0 < armed <= FILE_CHECK_TIMEOUT_SECONDS, "the check is bounded by its deadline"
        assert host._comm.open_channel.call_count == 1, "a check that timed out is not attempted again"

    def test_ssh_host_whose_server_never_answers_its_startup_ping_is_a_connection_error_naming_it(self, tmp_path):
        channel = LocalExecChannel(silent=True)
        host = _make_ssh_host(tmp_path, ssh_alias="node-7")
        host._comm = MagicMock()
        host._comm.is_active.return_value = True
        host._comm.open_channel.return_value = channel

        with pytest.raises(ConnectionError, match=r"\[node-7\].*within"):
            host.check_files([ExpectedFile("/r/a", 1)])

        armed = channel.timeouts[0]
        assert armed is not None and 0 < armed <= FILE_CHECK_TIMEOUT_SECONDS, "the start is bounded by the deadline"

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(SSHException("Error reading SSH protocol banner"), id="ssh-exception"),
            pytest.param(ConnectionResetError("Connection reset by peer"), id="os-error"),
            pytest.param(EOFError(), id="connection-closed-during-the-handshake"),
            # paramiko raises this when the connection times out or drops during the login, not only when the host
            # rejects the credentials
            pytest.param(AuthenticationException("Authentication timeout."), id="authentication-timeout"),
        ],
    )
    def test_ssh_host_whose_connection_fails_on_first_contact_connects_again_after_a_pause(
        self, tmp_path, monkeypatch, error
    ):
        expected, report = self._store(tmp_path)
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        host, comm = _unreachable_ssh_host(tmp_path, LocalExecChannel(), connections=[error, None])

        result = host.check_files(expected)

        assert result == report, "the check ran once the host could be reached"
        assert comm.open.call_count == 2
        assert len(clock.sleeps) == 1 and 1 <= clock.sleeps[0] <= 2, f"one pause between the attempts: {clock.sleeps}"

    def test_ssh_host_that_cannot_be_reached_is_given_up_after_a_bounded_number_of_attempts_naming_it(
        self, tmp_path, monkeypatch
    ):
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        refused = SSHException("Error reading SSH protocol banner")

        def refuse() -> None:
            raise refused

        host, comm = _unreachable_ssh_host(tmp_path, LocalExecChannel(), connections=refuse)

        with pytest.raises(ConnectionError, match=r"\[node-7\].*Error reading SSH protocol banner") as caught:
            host.check_files([ExpectedFile("/r/a", 1)])

        attempts = host_management.FILE_CHECK_CONNECT_ATTEMPTS
        assert caught.value.__cause__ is refused
        assert comm.open.call_count == attempts
        assert len(clock.sleeps) == attempts - 1
        for number, pause in enumerate(clock.sleeps):
            assert 2**number <= pause <= 2**number + 1, f"each pause doubles the one before: {clock.sleeps}"

    def test_ssh_host_stops_trying_to_connect_when_a_pause_would_run_past_the_time_of_the_check(
        self, tmp_path, monkeypatch
    ):
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        started = clock.now
        attempted_at: list[float] = []

        def slow_failure() -> None:
            attempted_at.append(clock.now - started)
            clock.now += 30  # a connection that takes 30 s to fail
            raise SSHException("Timed out during the handshake")

        host, _ = _unreachable_ssh_host(tmp_path, LocalExecChannel(), connections=slow_failure)

        with pytest.raises(ConnectionError, match=r"\[node-7\]"):
            host.check_files([ExpectedFile("/r/a", 1)])

        assert len(attempted_at) < host_management.FILE_CHECK_CONNECT_ATTEMPTS, "the time ran out before the attempts"
        assert all(start < FILE_CHECK_TIMEOUT_SECONDS for start in attempted_at), f"attempts began at {attempted_at}"

    def test_ssh_host_that_connects_late_has_only_the_time_that_is_left_for_the_request(self, tmp_path, monkeypatch):
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        channel = LocalExecChannel()
        attempts: list[int] = []

        def slow_failure_then_success() -> None:
            attempts.append(1)
            if len(attempts) == 1:
                clock.now += 50  # a connection that takes 50 s to fail
                raise SSHException("Timed out during the handshake")

        host, _ = _unreachable_ssh_host(tmp_path, channel, connections=slow_failure_then_success)

        host.check_files([ExpectedFile("/r/a", 1)])

        armed = channel.timeouts[0]
        assert armed is not None and 0 < armed <= FILE_CHECK_TIMEOUT_SECONDS - 50 - 1, f"the request is armed {armed}"

    def test_ssh_host_whose_pause_ends_with_under_a_second_left_does_not_start_another_attempt(
        self, tmp_path, monkeypatch
    ):
        clock = _OversleepingClock()
        clock.wake_at = clock.now + FILE_CHECK_TIMEOUT_SECONDS - 0.5  # the pause ends with half a second left
        monkeypatch.setattr(host_management, "time", clock)
        refused = SSHException("Error reading SSH protocol banner")
        host, comm = _unreachable_ssh_host(tmp_path, LocalExecChannel(), connections=[refused, None])

        with pytest.raises(ConnectionError, match=r"\[node-7\] .* ran out of time \(120 s\) after 1 attempt") as caught:
            host.check_files([ExpectedFile("/r/a", 1)])

        assert comm.open.call_count == 1, "no connect began with the half second that was left"
        assert caught.value.__cause__ is refused

    def test_ssh_host_whose_request_runs_out_of_time_on_a_later_attempt_names_the_limit_not_the_time_left(
        self, tmp_path, monkeypatch
    ):
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        attempts: list[int] = []

        def slow_failure_then_success() -> None:
            attempts.append(1)
            if len(attempts) == 1:
                clock.now += 50  # a connection that takes 50 s to fail
                raise SSHException("Timed out during the handshake")

        host, _ = _unreachable_ssh_host(tmp_path, LocalExecChannel(stalls=True), connections=slow_failure_then_success)

        with pytest.raises(ConnectionError, match=r"\[node-7\] .* did not finish within 120 s"):
            host.check_files([ExpectedFile("/r/a", 1)])

    def test_ssh_host_whose_key_changed_is_given_up_at_once_naming_it(self, tmp_path, monkeypatch):
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        changed = BadHostKeyException("node-7", _host_key("AAAA"), _host_key("BBBB"))
        host, comm = _unreachable_ssh_host(tmp_path, LocalExecChannel(), connections=[changed, None])

        with pytest.raises(ConnectionError, match=r"\[node-7\] .* could not connect after 1 attempt") as caught:
            host.check_files([ExpectedFile("/r/a", 1)])

        assert caught.value.__cause__ is changed
        assert comm.open.call_count == 1, "another attempt is refused the same way, so none is made"
        assert clock.sleeps == []

    def test_ssh_host_whose_pause_would_leave_less_than_a_second_does_not_sleep_it(self, tmp_path, monkeypatch):
        clock = _SteppedClock()
        monkeypatch.setattr(host_management, "time", clock)
        longest_jitter = MagicMock(uniform=lambda low, high: high)  # so the first pause is the longest, 2 s
        monkeypatch.setattr(host_management, "random", longest_jitter)
        failure = SSHException("Timed out during the handshake")

        def slow_failure() -> None:
            clock.now += FILE_CHECK_TIMEOUT_SECONDS - 2.5  # a connection that fails with 2.5 s left
            raise failure

        host, comm = _unreachable_ssh_host(tmp_path, LocalExecChannel(), connections=slow_failure)

        with pytest.raises(ConnectionError, match=r"\[node-7\] .* could not connect after 1 attempt") as caught:
            host.check_files([ExpectedFile("/r/a", 1)])

        assert clock.sleeps == [], "no attempt could start in the half second that the 2 s pause would leave"
        assert comm.open.call_count == 1
        assert caught.value.__cause__ is failure

    @pytest.mark.timeout(30)
    def test_local_host_whose_file_system_stops_responding_is_a_connection_error_naming_it(self, tmp_path, monkeypatch):
        wedged = str(tmp_path / "mount" / "w.bin")
        release = threading.Event()
        real_stat = os.stat

        def stat(path, *args, **kwargs):
            if path == wedged:  # a file system that has stopped responding blocks the call for good
                release.wait(timeout=10)
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(os, "stat", stat)
        monkeypatch.setattr(host_management, "FILE_CHECK_TIMEOUT_SECONDS", 0.2)
        started = time.monotonic()
        try:
            with pytest.raises(ConnectionError, match=r"\[local\].*within 0\.2 s"):
                self._local_host(tmp_path).check_files([ExpectedFile(wedged, None)])
            assert time.monotonic() - started < 5, "the check ended at its deadline, not when the call returned"
        finally:
            release.set()

    def test_local_host_raises_an_error_of_the_check_in_the_caller(self, tmp_path):
        with pytest.raises(ValueError, match="null"):
            self._local_host(tmp_path).check_files([ExpectedFile("/r/a\0b", None)])

    def test_a_host_that_cannot_check_files_names_its_class(self):
        host = _PatienceRotatingHost("plain")

        with pytest.raises(NotImplementedError, match="_PatienceRotatingHost cannot check files"):
            host.check_files([ExpectedFile("/r/a", 1)])


class _ScriptedAttempts:
    """Drives the retry loop of a ``HostManager`` with one scripted outcome per attempt.

    An outcome is the exception its attempt raises, ``None`` for an attempt that succeeds, or a function of the claimed
    target (a single host, or a ``SshHostGroup`` for a multi-node deployment) that returns one of those or raises.
    Attempts beyond the script have the outcome ``then``, by default success. ``claimed`` lists the id of the unit each
    attempt was claimed for, in order, and stays readable when the loop raises.
    """

    def __init__(
        self,
        *outcomes: Exception | Callable[[Host], Exception | None] | None,
        then: Exception | Callable[[Host], Exception | None] | None = None,
    ) -> None:
        self._outcomes = outcomes
        self._then = then
        self.claimed: list[str] = []

    def run(
        self,
        manager: HostManager,
        *,
        collector: IMetricsCollector | None = None,
        collective_ranks: int = 1,
        lnc_config: int = 1,
        backoff_seconds: float = 0,
        connection_failure_cap: int = 3,
        deadline_seconds: float = DEFAULT_ACQUISITION_DEADLINE_SECONDS,
    ) -> None:
        with closing(
            manager.get_host_assignment_with_retry(
                platform_target=Platforms.TRN2,
                collector=_RecordingCollector() if collector is None else collector,
                collective_ranks=collective_ranks,
                lnc_config=lnc_config,
                backoff_seconds=backoff_seconds,
                connection_failure_cap=connection_failure_cap,
                deadline_seconds=deadline_seconds,
            )
        ) as attempts:
            for attempt in attempts:
                with attempt as host:
                    self.claimed.append(host.get_host_id())
                    position = len(self.claimed) - 1
                    outcome = self._outcomes[position] if position < len(self._outcomes) else self._then
                    if outcome is None or isinstance(outcome, Exception):
                        error = outcome
                    else:
                        error = outcome(host)
                    if error is not None:
                        raise error


class TestFetchedWeightRotation:
    """A host that lacks the test's weight store is given up for another host for the rest of one retry-loop call.

    The host is healthy, so the loop does not mark it unavailable, count it as a connection failure or back off. It is
    never claimed again in the call, not even as the fallback when every other host is busy. When no eligible unit is
    left, the call fails with an error that names the files each host lacks.
    """

    LABEL = make_record().label
    # A request that takes every host of a complete deployment of four 128-core hosts.
    GROUP_RANKS = TestSizeBasedHostRouting.GROUP_RANKS
    GROUP_LNC = TestSizeBasedHostRouting.GROUP_LNC

    @pytest.fixture
    def fleet(self, tmp_path, monkeypatch):
        """Return a builder of a ``HostManager`` over the given rows, with autospecced SSH hosts as connections."""

        def fake_get_host(manager, alias):
            host = manager.target_hosts.get(alias)
            if host is None:
                host = create_autospec(SshHost, instance=True)
                host.get_host_id.return_value = alias
                manager.target_hosts[alias] = host
            return host

        monkeypatch.setattr(HostManager, "_get_host", fake_get_host)

        def build(*rows: HostRecord) -> HostManager:
            OwnerHostStateStore(tmp_path)._update(lambda state: HostState(hosts=list(rows)))
            return HostManager(
                state_store=HostStateStore(tmp_path),
                neuron_installation_path="/opt/aws/neuron/bin",
                ssh_config_path="~/.ssh/config",
                testrun_uid="test-run",
                needs_local_host=False,
            )

        return build

    @staticmethod
    def _host(alias: str, depth: int = 0) -> HostRecord:
        """Return the row of a 64-core host with ``depth`` cores queued; a claim takes the shallowest queue first."""
        return HostRecord(resolved=ResolvedHost(alias, Platforms.TRN2, num_physical_cores=64), work_queue_depth=depth)

    @staticmethod
    def _deployment(name: str, *, depth: int = 0) -> list[HostRecord]:
        """Return the rows of the complete four-host deployment ``name``, aliased ``{name.lower()}{rank}``, with
        ``depth`` cores queued on each; a claim takes the deployment with the shallowest queue first."""
        return TestSizeBasedHostRouting._deployment_rows(name, depth=depth)

    @classmethod
    def _lacking(cls, host_id: str, report: FilePresenceReport | None = None) -> FetchedWeightMissing:
        """Return the signal that ``host_id`` lacks the store's files; by default only its manifest is missing."""
        if report is None:
            report = FilePresenceReport(missing=("/data/weights/alpha/manifest.json",))
        return FetchedWeightMissing(cls.LABEL, {host_id: report})

    @staticmethod
    def _busy() -> QueuePatienceRotation:
        return QueuePatienceRotation("queue ETA exceeds patience")

    @staticmethod
    def _rejecting(reason: str) -> Callable[[Host], None]:
        """An attempt on a multi-node deployment that finds it unable to run the request (see ``_rejected``)."""

        def attempt(target: Host) -> None:
            assert isinstance(target, SshHostGroup)
            _rejected(reason)(target)

        return attempt

    @staticmethod
    def _depths(manager: HostManager) -> dict[str, int]:
        state = manager.state_store.read()
        assert state is not None
        return {rec.resolved.ssh_host: rec.work_queue_depth for rec in state.hosts}

    def test_the_signal_is_not_a_connection_error(self):
        # Handlers of connection failures must never take a healthy host that lacks the files for a broken one.
        assert not issubclass(FetchedWeightMissing, (OSError, TimeoutError, TimeoutException))

    def test_missing_store_rotates_without_backoff_or_unavailable_mark(self, fleet):
        manager = fleet(self._host("h1"), self._host("h2", depth=1))
        collector = _RecordingCollector()
        attempts = _ScriptedAttempts(self._lacking("h1"))
        backoff = 3600

        with patch("test.utils.host_management.time.sleep") as sleep:
            attempts.run(manager, collector=collector, backoff_seconds=backoff)

        assert attempts.claimed == ["h1", "h2"]
        assert (backoff,) not in [slept.args for slept in sleep.call_args_list]
        assert manager.get_failed_host_count() == 0
        # The one datapoint of the signal: no core-lock rotation and no failed-host count came with it.
        assert collector.metrics == [(MetricName.FETCHED_WEIGHT_HOST_ROTATION_COUNT, 1.0, "Count")]
        assert self._depths(manager) == {"h1": 0, "h2": 1}

    def test_missing_store_unit_is_never_reclaimed_while_others_are_busy(self, fleet):
        """h2 and h3 stay busy after h1 lacks the store: they keep taking turns, and h1 is never claimed again."""
        manager = fleet(self._host("h1"), self._host("h2", depth=1), self._host("h3", depth=2))
        attempts = _ScriptedAttempts(self._lacking("h1"), self._busy(), self._busy(), self._busy())

        attempts.run(manager)

        assert attempts.claimed == ["h1", "h2", "h3", "h2", "h3"]

    def test_every_eligible_unit_lacking_the_store_raises_the_final_error(self, fleet):
        manager = fleet(self._host("h1"), self._host("h2", depth=1), self._host("h3", depth=2))
        twelve = FilePresenceReport(missing=tuple(f"/data/weights/alpha/rank000/w{i:02d}.bin" for i in range(12)))
        mixed = FilePresenceReport(
            missing=("/data/weights/alpha/manifest.json",),
            wrong_size=(("/data/weights/alpha/rank000/w00.bin", 100, 90),),
        )
        # h1 fails to connect, so it is no longer eligible; both other hosts lack the store.
        attempts = _ScriptedAttempts(
            OSError("connection reset"), self._lacking("h2", twelve), self._lacking("h3", mixed)
        )

        with pytest.raises(FetchedWeightUnavailableError) as raised:
            attempts.run(manager)

        assert isinstance(raised.value, InferenceException)
        message = str(raised.value)
        lines = message.splitlines()
        assert self.LABEL in lines[0]
        assert f"  - h2: {twelve.describe(10)}" in lines
        assert f"  - h3: {mixed.describe(10)}" in lines
        assert "and 2 more" in message and "w10.bin" not in message
        assert "  - h1: OSError: connection reset" in lines
        assert attempts.claimed == ["h1", "h2", "h3"], "each unit is tried once, then the call gives up"
        assert self._depths(manager) == {"h1": 0, "h2": 1, "h3": 2}

    def test_the_only_eligible_host_lacking_the_store_fails_after_one_check(self, fleet):
        manager = fleet(self._host("h1"))
        report = FilePresenceReport(missing=("/data/weights/alpha/manifest.json",))
        attempts = _ScriptedAttempts(self._lacking("h1", report))

        with pytest.raises(FetchedWeightUnavailableError) as raised:
            attempts.run(manager)

        lines = str(raised.value).splitlines()
        assert self.LABEL in lines[0]
        assert f"  - h1: {report.describe()}" in lines
        assert attempts.claimed == ["h1"], "the host is checked once and is not claimed again"
        assert manager.get_failed_host_count() == 0, "the host is healthy"
        assert self._depths(manager) == {"h1": 0}

    def test_the_connection_cap_error_names_the_hosts_given_up_for_the_store(self, fleet):
        """h1 lacks the store, then three hosts in a row fail to connect, which reaches the cap. As the deadline error
        does, the cap error names the store and the host given up for lacking it, apart from the hosts that failed."""
        manager = fleet(*(self._host(f"h{number}", depth=number - 1) for number in range(1, 5)))
        report = FilePresenceReport(
            missing=("/data/weights/alpha/manifest.json",),
            wrong_size=(("/data/weights/alpha/rank000/w.bin", 100, 90),),
        )
        attempts = _ScriptedAttempts(self._lacking("h1", report), then=OSError("connection reset"))

        with pytest.raises(InferenceException) as raised:
            attempts.run(manager, connection_failure_cap=3)

        lines = str(raised.value).splitlines()
        assert lines[0].startswith("Connection error after 3 attempts")
        assert attempts.claimed == ["h1", "h2", "h3", "h4"]
        named = [index for index, line in enumerate(lines) if self.LABEL in line]
        assert len(named) == 1, f"the store is named {len(named)} times in:\n{raised.value}"
        (store_line,) = named
        assert [line for line in lines[:store_line] if line.startswith("  - ")] == [
            f"  - {host}: OSError: connection reset" for host in ("h2", "h3", "h4")
        ], "the hosts that failed to connect keep their list"
        assert lines[store_line + 1 :] == [f"  - h1: {report.describe()}"], "the store has its own list"

    def test_deadline_error_names_the_hosts_given_up_for_the_store(self, fleet):
        """The only host that holds the store stays busy until the acquisition deadline, so the call ends with the
        deadline error, not the final one. The deadline error says which hosts were given up for lacking the store."""
        manager = fleet(self._host("h1"), self._host("h2", depth=1))
        report = FilePresenceReport(
            missing=("/data/weights/alpha/manifest.json",),
            wrong_size=(("/data/weights/alpha/rank000/w.bin", 100, 90),),
        )
        attempts = _ScriptedAttempts(self._lacking("h1", report), then=lambda _host: self._busy())
        now = [1_700_000_000.0]

        def sleep(seconds: float) -> None:
            now[0] += seconds

        with (
            patch("test.utils.host_management.time.time", lambda: now[0]),
            patch("test.utils.host_management.time.sleep", sleep),
        ):
            with pytest.raises(InferenceException) as raised:
                attempts.run(manager, backoff_seconds=5, deadline_seconds=100)

        message = str(raised.value)
        assert message.startswith("Core allocation deadline (100s) exceeded")
        assert self.LABEL in message
        listed = [line for line in message.splitlines() if line.startswith("  - ")]
        assert listed == [f"  - h1: {report.describe(10)}"], "only the host that lacks the store is listed"

    def test_missing_store_does_not_count_toward_the_connection_cap(self, fleet):
        manager = fleet(self._host("h1"), self._host("h2", depth=1), self._host("h3", depth=2))
        attempts = _ScriptedAttempts(self._lacking("h1"), self._lacking("h2"))

        attempts.run(manager, connection_failure_cap=1)

        assert attempts.claimed == ["h1", "h2", "h3"]

    def test_missing_store_excludes_the_whole_multinode_group(self, fleet):
        """Only the second member of deployment A lacks the store, yet A is ruled out as a whole while B is busy. Once B
        lacks the store too, the call fails and names the lacking members."""
        rows = [*self._deployment("A"), *self._deployment("B", depth=1)]
        manager = fleet(*rows)
        attempts = _ScriptedAttempts(self._lacking("a1"), self._busy(), self._busy(), self._lacking("b1"))

        with pytest.raises(FetchedWeightUnavailableError) as raised:
            attempts.run(manager, collective_ranks=self.GROUP_RANKS, lnc_config=self.GROUP_LNC)

        assert attempts.claimed == ["a0", "b0", "b0", "b0"]
        assert "  - a1: " in str(raised.value) and "  - b1: " in str(raised.value)
        assert self._depths(manager) == {rec.resolved.ssh_host: rec.work_queue_depth for rec in rows}
        assert manager.get_failed_host_count() == 0, "the hosts are healthy"

    def test_excluded_group_is_not_an_untried_alternative_for_patience(self, fleet):
        """With deployment A ruled out, B is the last untried one: it joins its queue rather than rotating on
        patience."""
        manager = fleet(*self._deployment("A"), *self._deployment("B", depth=1))
        real_get_target = manager._get_target
        rotate_flags: list[tuple[str, bool]] = []

        def get_target(unit, *, rotate_on_patience=True):
            rotate_flags.append((unit.host_id, rotate_on_patience))
            return real_get_target(unit, rotate_on_patience=rotate_on_patience)

        with patch.object(manager, "_get_target", side_effect=get_target):
            _ScriptedAttempts(self._lacking("a1")).run(
                manager, collective_ranks=self.GROUP_RANKS, lnc_config=self.GROUP_LNC
            )

        assert rotate_flags == [("a0", True), ("b0", False)]

    def test_excluded_group_is_not_waited_for_when_the_last_untried_one_withdraws_behind_a_lease(self, fleet):
        """Deployment A lacks the store. B, the only unit left to try, withdraws naming 500 s on as the earliest a retry
        on it could commit. A is never tried again, so no other eligible unit is untried: the loop releases its claim,
        backs off until then, holding none, and records how long, instead of rotating at once as it does while another
        unit is untried."""
        rows = [*self._deployment("A"), *self._deployment("B", depth=1)]
        manager = fleet(*rows)
        seeded = self._depths(manager)
        clock = _FakeClock(start=_REALISTIC_EPOCH)
        collector = _RecordingCollector()
        # How long each sleep was, and the claims the host store held as it began.
        sleeps: list[tuple[float, dict[str, int]]] = []

        def sleep(seconds: float) -> None:
            sleeps.append((seconds, self._depths(manager)))
            clock.sleep(seconds)

        def b_withdraws(_host: Host) -> QueuePatienceRotation:
            return QueuePatienceRotation("B withdrew", retry_not_before=clock.time() + 500)

        attempts = _ScriptedAttempts(self._lacking("a1"), b_withdraws)

        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", sleep),
        ):
            attempts.run(manager, collector=collector, collective_ranks=self.GROUP_RANKS, lnc_config=self.GROUP_LNC)

        assert attempts.claimed == ["a0", "b0", "b0"]
        assert sleeps == [(500, seeded)]
        assert _recorded(collector, MetricName.GROUP_LEASE_BACKOFF_TIME) == [500]
        assert _recorded(collector, MetricName.FETCHED_WEIGHT_HOST_ROTATION_COUNT) == [1.0]

    @pytest.mark.parametrize("hosts_recoverable", [False, True], ids=["fixed_pool", "recoverable_pool"])
    def test_a_rejected_deployment_is_not_an_eligible_unit_left_to_try(self, fleet, hosts_recoverable):
        """Deployment A is rejected as unable to run the request, and B, the only other, lacks the store. Neither can be
        claimed again, so the call fails at once with the store's error, without waiting for a unit to become claimable
        and without the claim's own error, which would know nothing of the store."""
        rows = [*self._deployment("A"), *self._deployment("B", depth=1)]
        manager = fleet(*rows)
        manager.hosts_recoverable = hosts_recoverable
        attempts = _ScriptedAttempts(self._rejecting("host a2 reports 32 NeuronCores"), self._lacking("b1"))
        clock = _FakeClock(start=_REALISTIC_EPOCH)

        with (
            patch.object(host_management.time, "time", clock.time),
            patch.object(host_management.time, "sleep", clock.sleep),
            pytest.raises(FetchedWeightUnavailableError) as raised,
        ):
            attempts.run(manager, collective_ranks=self.GROUP_RANKS, lnc_config=self.GROUP_LNC)

        lines = str(raised.value).splitlines()
        assert self.LABEL in lines[0]
        assert [line for line in lines if line.startswith("  - ")] == [
            f"  - b1: {FilePresenceReport(missing=('/data/weights/alpha/manifest.json',)).describe()}"
        ]
        assert attempts.claimed == ["a0", "b0"]
        assert clock.t == _REALISTIC_EPOCH, "nothing was waited for"
        assert manager.get_failed_host_count() == 0, "no host failed"
        assert self._depths(manager) == {rec.resolved.ssh_host: rec.work_queue_depth for rec in rows}

    def test_exclusion_does_not_outlive_the_call(self, fleet):
        manager = fleet(self._host("h1"), self._host("h2", depth=1))
        first = _ScriptedAttempts(self._lacking("h1"))
        second = _ScriptedAttempts()

        first.run(manager)
        second.run(manager)

        assert first.claimed == ["h1", "h2"]
        assert second.claimed == ["h1"], "h1 may have received the store since"

    def test_empty_eligible_set_falls_through_to_the_existing_claim_error(self, fleet, tmp_path):
        """No eligible unit at all (the platform is under capacity) does not mean every eligible unit was tried."""
        manager = fleet(self._host("h1"), self._host("h2", depth=1))

        def lose_capacity(host: Host) -> FetchedWeightMissing:
            resolved = [rec.resolved for rec in manager.state_store.read().hosts]
            OwnerHostStateStore(tmp_path).apply_resolved(resolved, under_capacity={Platforms.TRN2})
            return self._lacking(host.get_host_id())

        attempts = _ScriptedAttempts(lose_capacity)

        with pytest.raises(FleetEmptyError, match="No available hosts for platform trn2"):
            attempts.run(manager)

        assert attempts.claimed == ["h1"]

    def test_recoverable_wait_keeps_ruled_out_hosts_out(self, fleet, tmp_path):
        """A claim that waits for hosts to join the pool never takes a ruled-out host, however idle it is."""
        manager = fleet(self._host("h1"))
        manager.hosts_recoverable = True

        def h2_joins(_seconds: float) -> None:
            OwnerHostStateStore(tmp_path)._update(
                lambda state: replace(state, hosts=[*state.hosts, self._host("h2", depth=5)])
            )

        with patch.object(host_management.time, "sleep", side_effect=h2_joins) as sleep:
            unit = manager._claim_unit(Platforms.TRN2, 1, never_claim={"h1"})

        assert unit.host_id == "h2"
        assert sleep.call_count == 1

    @staticmethod
    def _unavailable_host(alias: str, num_physical_cores: int = 64) -> HostRecord:
        """The row of an unavailable host, as after a connection failure, whose files have not been checked."""
        return HostRecord(resolved=ResolvedHost(alias, Platforms.TRN2, num_physical_cores), available=False)

    def test_a_recoverable_pool_waits_for_an_unavailable_host_that_may_hold_the_store(self, fleet, tmp_path):
        """h1 is unavailable, as after a connection failure of this call or of another worker, when h2 is found lacking
        the store. A recoverable pool makes h1 claimable again once it is re-resolved, and h1 may hold the store, so the
        call waits for it and claims it rather than failing as if no host held the store."""
        manager = fleet(self._unavailable_host("h1"), self._host("h2", depth=1))
        manager.hosts_recoverable = True
        attempts = _ScriptedAttempts(self._lacking("h2"))

        def h1_is_re_resolved(_seconds: float) -> None:
            OwnerHostStateStore(tmp_path)._update(
                lambda state: replace(state, hosts=[replace(rec, available=True) for rec in state.hosts])
            )

        with patch.object(host_management.time, "sleep", side_effect=h1_is_re_resolved) as sleep:
            attempts.run(manager)

        assert attempts.claimed == ["h2", "h1"]
        assert sleep.call_args_list == [call(manager._RECOVERABLE_CLAIM_POLL_SECONDS)]
        assert self._depths(manager) == {"h1": 0, "h2": 1}

    def test_a_fixed_pool_does_not_wait_for_an_unavailable_host(self, fleet):
        """Nothing makes an unavailable host of a fixed pool claimable again, so once every available unit lacks the
        store, the call fails at once."""
        manager = fleet(self._unavailable_host("h1"), self._host("h2", depth=1))
        attempts = _ScriptedAttempts(self._lacking("h2"))

        with (
            # A wait would sleep: failing it at once keeps a regression from waiting out the recoverable deadline.
            patch.object(host_management.time, "sleep", side_effect=AssertionError("the call waited")) as sleep,
            pytest.raises(FetchedWeightUnavailableError, match="missing or incomplete on every eligible host"),
        ):
            attempts.run(manager)

        assert attempts.claimed == ["h2"]
        assert sleep.call_count == 0

    def test_a_recoverable_pool_does_not_wait_for_a_host_that_can_never_serve_the_request(self, fleet):
        """An unavailable host too small for the request cannot serve it once it is available again, so once the only
        host large enough lacks the store, a recoverable pool fails at once as well."""
        manager = fleet(self._host("h1"), self._unavailable_host("h2", num_physical_cores=32))
        manager.hosts_recoverable = True
        attempts = _ScriptedAttempts(self._lacking("h1"))

        with (
            # A wait would sleep: failing it at once keeps a regression from waiting out the recoverable deadline.
            patch.object(host_management.time, "sleep", side_effect=AssertionError("the call waited")) as sleep,
            pytest.raises(FetchedWeightUnavailableError, match="missing or incomplete on every eligible host"),
        ):
            # 64 ranks at LNC 1 need 64 physical cores, more than h2 has.
            attempts.run(manager, collective_ranks=64)

        assert attempts.claimed == ["h1"]
        assert sleep.call_count == 0
