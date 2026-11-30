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
"""A request's hold budget from resolution to the committed core lock, against the real lock helper.

Two callers contend for one remote host, as two test processes do. Each resolves the hold budget
its test declares, then soft-joins the host's queue and allocates with that budget. The helper
records each queued entry's budget, quotes a caller queued behind it from that budget, and locks
each caller's cores for its own budget. A budget above the maximum a test may declare is rejected
before the host is contacted.
"""

import contextlib
import glob
import json
import os
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import test.unit.test_host_management as thm
from test.utils import host_management
from test.utils.core_lock.manager import LOCK_EXPIRY_RESOLUTION_SECONDS
from test.utils.exceptions import QueuePatienceRotation
from test.utils.hold_budget import MAX_HOLD_BUDGET_SECONDS, HoldBudgetError, resolve_hold_budget
from test.utils.host_management import DEFAULT_PATIENCE_SECONDS, SshHost
from test.utils.metrics_collector import IMetricsCollector, MetricName
from test.utils.scripts import remote_lock_scripts

_HOST_ALIAS = "shared-host"
_HOST_CORES = 8
_ALL_CORES = [str(core) for core in range(_HOST_CORES)]
# Every request takes the whole host: 4 logical cores at lnc=2 are its 8 physical cores.
_RANKS = 4
_LNC = 2
_ACQUIRE_TIMEOUT_SECONDS = 300
_T0 = int(thm._REALISTIC_EPOCH)
# An earlier job holds every core until 10 s into each scenario.
_EARLIER_LOCK_EXPIRY = _T0 + 10


class _SharedHost:
    """One remote host's lock state, run by the real lock helper, and the callers contending for it."""

    def __init__(self, tmp_path, locked_until: int | None = None) -> None:
        self._tmp_path = tmp_path
        remote = tmp_path / "remote"
        remote.mkdir()
        self._lock_file = str(remote / "atomic_lock")
        self._locks_json = str(remote / "locks.json")
        locks = {} if locked_until is None else dict.fromkeys(_ALL_CORES, locked_until)
        with open(self._locks_json, "w") as f:
            json.dump({"version": 3, "physical_neuron_cores_lock_timeout": locks}, f)
        self._callers: list[tuple[SshHost, thm._HelperExecutor]] = []

    def caller(
        self, name: str, patience_seconds: int = DEFAULT_PATIENCE_SECONDS
    ) -> tuple[SshHost, thm._RecordingCollector]:
        """A new caller's connection to this host, and the collector its lock calls are logged under as ``name``."""
        root = self._tmp_path / name
        root.mkdir()
        host = thm._make_ssh_host(
            root, total_physical_cores=_HOST_CORES, patience_seconds=patience_seconds, ssh_alias=_HOST_ALIAS
        )
        executor = thm._HelperExecutor(str(remote_lock_scripts.__file__), self._lock_file, self._locks_json)
        self._callers.append((host, executor))
        return host, thm._RecordingCollector(test_name=name)

    @property
    def helper_calls(self) -> int:
        """Lock helper calls made by every caller so far."""
        return sum(executor.calls for _host, executor in self._callers)

    def state(self) -> dict:
        with open(self._locks_json) as f:
            return json.load(f)

    def queue(self) -> list[dict]:
        return self.state().get("queue", [])

    def locks(self) -> dict[str, int]:
        return self.state()["physical_neuron_cores_lock_timeout"]

    def events(self) -> list[dict]:
        """The helper's event log, oldest first."""
        events = []
        for name in sorted(glob.glob(os.path.join(os.path.dirname(self._locks_json), "events-*.log"))):
            with open(name) as f:
                events.extend(json.loads(line) for line in f if line.strip())
        return events

    @contextlib.contextmanager
    def wired(self, clock: thm._FakeClock) -> Iterator[None]:
        """Route every caller's lock calls to this host's helper; callers and helper share ``clock``."""
        with contextlib.ExitStack() as stack:
            for host, executor in self._callers:
                stack.enter_context(patch.object(host, "_get_remote_executor", return_value=executor))
                stack.enter_context(patch.object(host, "get_instance_type", return_value="trn2"))
            stack.enter_context(patch("time.time", clock.time))
            stack.enter_context(patch("time.monotonic", clock.time))
            stack.enter_context(patch("time.sleep", clock.sleep))
            # Without poll jitter every poll lands on a whole second.
            stack.enter_context(
                patch.object(host_management, "random", SimpleNamespace(uniform=lambda _low, _high: 0.0))
            )
            yield


class _InterleavingClock(thm._FakeClock):
    """A fake clock that runs ``on_first_sleep`` once, at the first sleep, before time advances.

    A caller sleeps only while it waits in the queue, so the action runs while the first caller waits.
    """

    def __init__(self, start: float, on_first_sleep: Callable[[], None]) -> None:
        super().__init__(start)
        self._on_first_sleep: Callable[[], None] | None = on_first_sleep

    def sleep(self, dt: float) -> None:
        action, self._on_first_sleep = self._on_first_sleep, None
        if action is not None:
            action()
        super().sleep(dt)


def _join(caller: SshHost, collector: IMetricsCollector, requested_seconds: int | None) -> int:
    """Resolve a request's hold budget, then soft-join the caller's host with it; return the budget.

    Resolution needs nothing from the host, so a rejected budget never reaches the host's queue.
    """
    budget = resolve_hold_budget(requested_seconds).effective_seconds
    caller.soft_join_queue(collector, _RANKS, _LNC, hold_budget_seconds=budget)
    return budget


def _owner(event: dict) -> str:
    """Name of the caller an event belongs to; the helper logs a caller as ``<entry id>:<collector test name>``."""
    return event["caller"].rsplit(":", 1)[1]


def _queue_view(queue: list[dict], events: list[dict]) -> list[tuple[str, bool, int | None]]:
    """``(owner, ready, hold window)`` of each queued entry, front first."""
    owners = {event["entry_id"]: _owner(event) for event in events if event["event"] == "ENQUEUE"}
    return [(owners[entry["entry_id"]], entry.get("ready", False), entry.get("hold_window")) for entry in queue]


def _metric(collector: thm._RecordingCollector, name: str) -> list:
    return [value for metric, value, _unit in collector.metrics if metric == name]


def _timer(collector: thm._RecordingCollector, name: str) -> list:
    return [duration for timer, duration in collector.timers if timer == name]


def test_successor_waits_out_the_predecessor_budget_and_each_lock_lasts_its_own(tmp_path) -> None:
    """A, whose test declares 120 s, twice the default, with nothing set in the environment, is
    allocating at the head of the queue behind an earlier lock on every core that ends at t0+10, when
    B, with 30 s, soft-joins at t0. B is quoted 130 s: the earlier lock's 10 s plus A's 120 s lease;
    charging A with B's own 30 s would quote 40 s. A commits at t0+10 for 120 s and, its capture
    outcome unconfirmed, leaves its cores locked until that lease expires, the worst case B's quote
    allows for. B commits exactly then, as quoted, for its own 30 s."""
    shared = _SharedHost(tmp_path, locked_until=_EARLIER_LOCK_EXPIRY)
    host_a, collector_a = shared.caller("a")
    host_b, collector_b = shared.caller("b")
    budgets_b: list[int] = []
    quotes_b: list[int | None] = []
    queue_before_b: list[dict] = []
    queue_after_b: list[dict] = []

    def b_joins_while_a_waits() -> None:
        queue_before_b.extend(shared.queue())
        budgets_b.append(_join(host_b, collector_b, requested_seconds=30))
        queue_after_b.extend(shared.queue())
        # A refresh of B's slot, as B's upload makes, is quoted what the soft-join was.
        manager_b = host_b._core_lock_manager
        assert manager_b is not None
        refreshed = manager_b.refresh_slot()
        assert refreshed is not None
        quotes_b.append(refreshed.worst_case_eta)

    clock = _InterleavingClock(_T0, on_first_sleep=b_joins_while_a_waits)
    with shared.wired(clock):
        budget_a = _join(host_a, collector_a, requested_seconds=120)
        with host_a.get_core_allocation(
            collector_a, _RANKS, _LNC, timeout_seconds=_ACQUIRE_TIMEOUT_SECONDS, hold_budget_seconds=budget_a
        ) as allocation_a:
            locks_held_by_a = shared.locks()
            lease_a, a_committed_at = allocation_a.lease, clock.time()
            allocation_a.withhold_release()
        (budget_b,) = budgets_b
        with host_b.get_core_allocation(
            collector_b, _RANKS, _LNC, timeout_seconds=_ACQUIRE_TIMEOUT_SECONDS, hold_budget_seconds=budget_b
        ) as allocation_b:
            locks_held_by_b = shared.locks()
            lease_b = allocation_b.lease

    events = shared.events()
    commit_ts = {_owner(event): event["ts"] for event in events if event["event"] == "COMMIT"}

    # B's soft-joined slot is quoted the earlier lock's 10 s plus A's 120 s. Each acquisition is quoted, when it first
    # queues, what is left before it can commit: A the earlier lock's 10 s, and B, which starts once A has committed,
    # A's 120 s lease.
    assert quotes_b == [130]
    assert _metric(collector_a, MetricName.CORE_LOCK_ETA_AT_ENQUEUE) == [10]
    assert _metric(collector_b, MetricName.CORE_LOCK_ETA_AT_ENQUEUE) == [120]
    # Each queued entry records its own budget as the window it will lock its cores for.
    assert _queue_view(queue_before_b, events) == [("a", True, 120)]
    assert _queue_view(queue_after_b, events) == [("a", True, 120), ("b", False, 30)]

    # A commits once the earlier lock ends and locks every core for its 120 s budget.
    assert commit_ts["a"] == a_committed_at == _EARLIER_LOCK_EXPIRY
    assert locks_held_by_a == dict.fromkeys(_ALL_CORES, commit_ts["a"] + 120)
    assert lease_a is not None
    assert (lease_a.hold_seconds, lease_a.remote_expiry_epoch) == (120, commit_ts["a"] + 120)
    # Caller and host share one clock here: at the commit A's lease has its whole budget left, less
    # the helper's whole-second expiry stamping, and never more.
    assert 120 - LOCK_EXPIRY_RESOLUTION_SECONDS <= lease_a.remaining_seconds(a_committed_at) <= 120

    # B gets the cores when A's lease expires, 130 s after it joined, as quoted, and locks them for 30 s.
    assert commit_ts["b"] == commit_ts["a"] + 120 == _T0 + 130
    assert _timer(collector_b, MetricName.CORE_LOCK_ETA_OVERRUN_TIME) == [0.0]
    assert locks_held_by_b == dict.fromkeys(_ALL_CORES, commit_ts["b"] + 30)
    assert lease_b is not None
    assert (lease_b.hold_seconds, lease_b.remote_expiry_epoch) == (30, commit_ts["b"] + 30)

    # A left its lease to expire; B released its cores, so the host is idle again.
    lifecycle = [(_owner(event), event["event"]) for event in events if event["event"] in ("COMMIT", "RELEASE")]
    assert lifecycle == [("a", "COMMIT"), ("b", "COMMIT"), ("b", "RELEASE")]
    assert shared.queue() == []
    assert shared.locks() == {}


def test_successor_rotates_when_the_predecessor_budget_exceeds_its_patience(tmp_path) -> None:
    """B's 100 s patience covers the earlier lock plus its own 30 s window (40 s) but not A's 120 s
    lease (130 s), so B's soft-join rotates away without joining the host's queue."""
    shared = _SharedHost(tmp_path, locked_until=_EARLIER_LOCK_EXPIRY)
    host_a, collector_a = shared.caller("a")
    host_b, collector_b = shared.caller("b", patience_seconds=100)
    b_outcomes: list[str] = []
    queue_after_b: list[dict] = []

    def b_tries_to_join_while_a_waits() -> None:
        try:
            _join(host_b, collector_b, requested_seconds=30)
        except QueuePatienceRotation as rotation:
            b_outcomes.append(str(rotation))
        else:
            b_outcomes.append("joined")
        queue_after_b.extend(shared.queue())

    clock = _InterleavingClock(_T0, on_first_sleep=b_tries_to_join_while_a_waits)
    with shared.wired(clock):
        budget_a = _join(host_a, collector_a, requested_seconds=120)
        with host_a.get_core_allocation(
            collector_a, _RANKS, _LNC, timeout_seconds=_ACQUIRE_TIMEOUT_SECONDS, hold_budget_seconds=budget_a
        ):
            pass

    events = shared.events()
    assert len(b_outcomes) == 1
    assert "Queue ETA 130s exceeds patience 100s" in b_outcomes[0]
    assert _queue_view(queue_after_b, events) == [("a", True, 120)]
    assert [_owner(event) for event in events if event["event"] == "ENQUEUE"] == ["a"]


def test_budget_above_the_maximum_is_rejected_before_the_host_is_contacted(tmp_path) -> None:
    """A request a second above the maximum a test may declare fails naming both values, and the
    host's lock helper is never called: no probe, no queue entry, no event."""
    shared = _SharedHost(tmp_path)
    caller, collector = shared.caller("c")
    state_before = shared.state()

    with shared.wired(thm._FakeClock(start=_T0)):
        with pytest.raises(HoldBudgetError, match=r"3601s exceeds the maximum 3600s"):
            _join(caller, collector, requested_seconds=MAX_HOLD_BUDGET_SECONDS + 1)

    assert shared.helper_calls == 0
    assert shared.state() == state_before
    assert shared.events() == []
