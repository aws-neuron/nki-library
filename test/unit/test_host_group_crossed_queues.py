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
"""Two multi-node groups whose held entries cross on two hosts, against the real lock helper.

Host A queues [G1, G2] and host B queues [G2, G1]; each request needs a whole host, so each
group holds one host and waits for the other. A group whose member heads its queue with its
cores set aside for another entry behind it is crossed the same way at the queue head.
"""

import contextlib
import glob
import heapq
import json
import math
import os
import random
import threading
import time as real_time
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import test.unit.test_host_management as thm
from test.utils import host_management
from test.utils.common_dataclasses import Platforms
from test.utils.core_lock.client import POLL_PERIOD
from test.utils.exceptions import InferenceException, QueuePatienceRotation
from test.utils.host_management import GroupAttemptPolicy, HostManager, SshHostGroup
from test.utils.host_state import HostState, OwnerHostStateStore
from test.utils.metrics_collector import MetricName
from test.utils.scripts import remote_lock_scripts

# The retry-loop test seeds the host store as the controller would.
pytestmark = pytest.mark.usefixtures("controller_environment")

_REAL_SLEEP = real_time.sleep
_ALIASES = ("host-a", "host-b")
# The retry loop claims only a complete deployment of a size multi-node execution supports.
_DEPLOYMENT_ALIASES = ("host-a", "host-b", "host-c", "host-d")
# 8 ranks at lnc=2 over two members: 4 logical (8 physical) cores per member, a whole 8-core host.
_RANKS = 8
_LNC = 2
_RUN_SECONDS = 30
# Above the 240s probe ETA behind one held peer (its 180s+ hold plus one lock lifetime), so the
# second group can join behind the first; it is also each held entry's hold cap.
_PATIENCE = 300


def _read_events(locks_json: str) -> list:
    """Read the helper's event log(s) beside ``locks_json``."""
    events = []
    for name in sorted(glob.glob(os.path.join(os.path.dirname(locks_json), "events-*.log"))):
        with open(name) as f:
            events.extend(json.loads(line) for line in f if line.strip())
    return events


def _read_queue(locks_json: str) -> list:
    with open(locks_json) as f:
        return json.load(f).get("queue", [])


class _LockstepClock:
    """Fake clock that runs one participant thread at a time, in wake-time order.

    A participant's ``sleep`` yields to the participant with the earliest wake time and
    advances ``time`` to it, so concurrent groups interleave deterministically. Other
    threads (member poll workers) see the shared fake time; their sleeps are short real
    sleeps that do not advance it.
    """

    def __init__(self, start: float) -> None:
        self.t = float(start)
        self._cond = threading.Condition()
        self._heap: list[tuple[float, int, int]] = []
        self._seq = 0
        self._running: int | None = None
        self._tokens: dict[int, int] = {}

    def time(self) -> float:
        return self.t

    def _push(self, wake: float, token: int) -> None:
        heapq.heappush(self._heap, (wake, self._seq, token))
        self._seq += 1

    def _dispatch(self) -> None:
        self._running = None
        if self._heap:
            wake, _seq, token = heapq.heappop(self._heap)
            self.t = max(self.t, wake)
            self._running = token
        self._cond.notify_all()

    def _await_turn(self, token: int) -> None:
        deadline = real_time.monotonic() + 120
        while self._running != token:
            if not self._cond.wait(timeout=1) and real_time.monotonic() > deadline:
                raise RuntimeError("lockstep clock stalled")

    def sleep(self, seconds: float) -> None:
        token = self._tokens.get(threading.get_ident())
        if token is None:
            _REAL_SLEEP(min(max(seconds, 0.0), 0.01))
            return
        with self._cond:
            self._push(self.t + max(seconds, 0.0), token)
            self._dispatch()
            self._await_turn(token)

    def run(self, workers: list) -> list:
        """Run each worker in its own participant thread; return each worker's result or exception."""
        results: list = [None] * len(workers)

        def body(index: int, worker) -> None:
            with self._cond:
                self._tokens[threading.get_ident()] = index
                self._await_turn(index)
            try:
                results[index] = worker()
            except BaseException as e:  # noqa: BLE001
                results[index] = e
            finally:
                with self._cond:
                    del self._tokens[threading.get_ident()]
                    self._dispatch()

        with self._cond:
            for index in range(len(workers)):
                self._push(self.t, index)
        threads = [threading.Thread(target=body, args=(i, w), daemon=True) for i, w in enumerate(workers)]
        for thread in threads:
            thread.start()
        with self._cond:
            self._dispatch()
        for thread in threads:
            thread.join(timeout=300)
            assert not thread.is_alive(), "lockstep worker did not finish"
        return results


class _Hosts:
    """Shared lock files for host A and B, and per-group SshHost connections to them."""

    def __init__(self, tmp_path) -> None:
        self._tmp_path = tmp_path
        self.paths: dict[str, tuple[str, str, str]] = {}
        for alias in _ALIASES:
            root = tmp_path / alias
            root.mkdir()
            self.paths[alias] = (str(remote_lock_scripts.__file__), str(root / "atomic_lock"), str(root / "locks.json"))
            with open(self.paths[alias][2], "w") as f:
                json.dump({"version": 3, "physical_neuron_cores_lock_timeout": {}}, f)
        self.wiring: list[tuple] = []

    def members(self, group_name: str) -> tuple:
        members = []
        for alias in _ALIASES:
            root = self._tmp_path / group_name / alias
            root.mkdir(parents=True)
            host = thm._make_ssh_host(root, total_physical_cores=8, patience_seconds=_PATIENCE, ssh_alias=alias)
            self.wiring.append((host, thm._HelperExecutor(*self.paths[alias])))
            members.append(host)
        return tuple(members)

    def locks_json(self, alias: str) -> str:
        return self.paths[alias][2]

    def queue(self, alias: str) -> list:
        return _read_queue(self.locks_json(alias))

    def live_locks(self, alias: str, now: float) -> dict:
        with open(self.locks_json(alias)) as f:
            locks = json.load(f).get("physical_neuron_cores_lock_timeout", {})
        return {core: until for core, until in locks.items() if until > now}

    def events(self, alias: str) -> list:
        return _read_events(self.locks_json(alias))

    @contextlib.contextmanager
    def wired(self, clock):
        with contextlib.ExitStack() as stack:
            for host, executor in self.wiring:
                stack.enter_context(patch.object(host, "_get_remote_executor", return_value=executor))
                stack.enter_context(patch.object(host, "get_instance_type", return_value="trn1"))
            stack.enter_context(patch("time.sleep", clock.sleep))
            stack.enter_context(patch("time.time", clock.time))
            # Zero poll jitter keeps both groups on the same poll ticks.
            stack.enter_context(patch.object(host_management, "random", SimpleNamespace(uniform=lambda a, b: 0.0)))  # noqa: ARG005
            yield


def _entry_ids(group: SshHostGroup) -> list[str]:
    managers = [host._core_lock_manager for host in group.hosts]
    assert all(manager is not None for manager in managers)
    return [manager.entry_id for manager in managers if manager is not None]


def _cross_join(hosts: "_Hosts", g1: SshHostGroup, g2: SshHostGroup, c1, c2) -> tuple[list, list]:
    """Interleave two concurrent soft-joins so A queues [G1, G2] and B queues [G2, G1].

    Both groups pass their patience checks on empty queues before either joins; then G1
    joins A, G2 joins A and B, and G1 joins B.
    """
    g2_checked, g1_joined_a, g2_joined = threading.Event(), threading.Event(), threading.Event()

    def after(event, call):
        def wrapped(*args, **kwargs):
            result = call(*args, **kwargs)
            event.set()
            return result

        return wrapped

    def before(event, call):
        def wrapped(*args, **kwargs):
            assert event.wait(timeout=30)
            return call(*args, **kwargs)

        return wrapped

    g1_a, g1_b = g1.hosts
    g2_a, g2_b = g2.hosts
    g2_error: list = []

    def join_g2() -> None:
        try:
            g2.soft_join_queue(c2, collective_ranks=_RANKS, lnc_config=_LNC)
        except BaseException as e:  # noqa: BLE001
            g2_error.append(e)
        finally:
            g2_joined.set()

    with (
        patch.object(g2_b, "_check_patience", side_effect=after(g2_checked, g2_b._check_patience)),
        patch.object(g2_a, "_join_queue", side_effect=before(g1_joined_a, g2_a._join_queue)),
        patch.object(g1_a, "_check_patience", side_effect=before(g2_checked, g1_a._check_patience)),
        patch.object(g1_a, "_join_queue", side_effect=after(g1_joined_a, g1_a._join_queue)),
        patch.object(g1_b, "_join_queue", side_effect=before(g2_joined, g1_b._join_queue)),
    ):
        peer = threading.Thread(target=join_g2, daemon=True)
        peer.start()
        g1.soft_join_queue(c1, collective_ranks=_RANKS, lnc_config=_LNC)
        peer.join(timeout=30)
    assert g2_error == []
    g1_ids, g2_ids = _entry_ids(g1), _entry_ids(g2)
    crossed = {alias: [e["entry_id"] for e in hosts.queue(alias)] for alias in _ALIASES}
    assert crossed == {"host-a": [g1_ids[0], g2_ids[0]], "host-b": [g2_ids[1], g1_ids[1]]}
    return g1_ids, g2_ids


def _hold_crossed(hosts: "_Hosts", g1: SshHostGroup, g2: SshHostGroup) -> None:
    """Hold the soft-joined slots in the order the members' uploads end, G1's member on A and G2's on B first, so that
    each group's held entry takes the one host where the other's is not held yet: G1 holds A and G2 holds B.

    Each member holds its slot with its group's hold cap once its own upload has ended (see
    ``SshHost._upload_heartbeat``); an entry that is not held is passed over by the placement.
    """
    for group, index in ((g1, 0), (g2, 1), (g2, 0), (g1, 1)):
        manager = group.hosts[index]._core_lock_manager
        assert manager is not None and manager.hold_slot(group._attempt_policy().hold_cap_seconds)
        manager.refresh_slot()
    holders = {alias: [bool(e.get("reserved_region")) for e in hosts.queue(alias)] for alias in _ALIASES}
    assert holders == {"host-a": [True, False], "host-b": [True, False]}


def _worker(group: SshHostGroup, collector, clock, log: list, name: str, timeout_seconds: int):
    """Allocate like one retry-loop target: rejoin and retry on a patience rotation, run, release."""

    def run():
        for attempt in range(10):
            if attempt:
                group.soft_join_queue(collector, collective_ranks=_RANKS, lnc_config=_LNC)
            try:
                with group.get_core_allocation(
                    collector, collective_ranks=_RANKS, lnc_config=_LNC, timeout_seconds=timeout_seconds
                ) as allocation:
                    log.append(("start", name, clock.time(), allocation))
                    clock.sleep(_RUN_SECONDS)
                    log.append(("end", name, clock.time(), allocation))
                return clock.time()
            except QueuePatienceRotation:
                log.append(("rotation", name, clock.time(), None))
        raise AssertionError(f"{name} did not commit within 10 attempts")

    return run


class _FixedFractionRng(random.Random):
    """A ``random.Random`` whose ``uniform`` returns the same fraction of every range."""

    def __init__(self, fraction: float) -> None:
        super().__init__()
        self._fraction = fraction

    def uniform(self, a: float, b: float) -> float:
        return a + self._fraction * (b - a)


def _caller_entry(event: dict) -> str:
    return event.get("entry_id") or event["caller"].split(":", 1)[0]


def _crossed_groups(hosts: "_Hosts", rngs=(None, None)):
    g1 = SshHostGroup(hosts.members("g1"), rng=rngs[0])
    g2 = SshHostGroup(hosts.members("g2"), rng=rngs[1])
    return g1, g2, thm._cm_collector(), thm._cm_collector()


def test_crossed_held_queues_livelock_with_equal_caps_and_no_withdrawal(tmp_path) -> None:
    """Control: the pre-mitigation policy (cap = patience on both groups, never withdraw) makes no progress."""
    hosts = _Hosts(tmp_path)
    clock = _LockstepClock(start=thm._REALISTIC_EPOCH)
    log: list = []
    unmitigated = GroupAttemptPolicy(
        hold_cap_seconds=_PATIENCE, partial_wait_seconds=math.inf, retry_backoff_seconds=0.0
    )

    g1, g2, c1, c2 = _crossed_groups(hosts)
    with (
        patch.object(host_management, "sample_group_attempt_policy", return_value=unmitigated),
        hosts.wired(clock),
    ):
        _cross_join(hosts, g1, g2, c1, c2)
        _hold_crossed(hosts, g1, g2)
        results = clock.run(
            [
                _worker(g1, c1, clock, log, "g1", timeout_seconds=2000),
                _worker(g2, c2, clock, log, "g2", timeout_seconds=2000),
            ]
        )

    assert [type(r).__name__ for r in results] == ["TimeoutException", "TimeoutException"]
    assert log == []
    for alias in _ALIASES:
        events = hosts.events(alias)
        assert [e for e in events if e["event"] == "COMMIT"] == []
        # Each cap lapse bumps the held entry on this host, so the crossing swaps instead of resolving.
        assert len([e for e in events if e["event"] == "BUMP"]) >= 5
        assert hosts.queue(alias) == []


def test_crossed_held_queues_withdraw_one_group_then_both_complete(tmp_path) -> None:
    hosts = _Hosts(tmp_path)
    clock = _LockstepClock(start=thm._REALISTIC_EPOCH)
    # G1 draws the low end of every bound (cap 270s, partial wait 150s, backoff 5s), G2 the high end
    # (cap 330s, partial wait 225s, backoff 10s). Without the mitigation this crossing times out (equal
    # caps lapse in the same poll, the held entries swap hosts and cross again).
    g1, g2, c1, c2 = _crossed_groups(hosts, rngs=(_FixedFractionRng(0.0), _FixedFractionRng(1.0)))
    log: list = []
    start = clock.time()
    caps_sent: dict[str, set] = {"g1": set(), "g2": set()}

    with hosts.wired(clock), contextlib.ExitStack() as polls:
        g1_ids, g2_ids = _cross_join(hosts, g1, g2, c1, c2)
        # The groups join without a hold; each member holds its slot with its group's sampled cap.
        caps = {alias: [e.get("hold_cap") for e in hosts.queue(alias)] for alias in _ALIASES}
        assert caps == {"host-a": [None, None], "host-b": [None, None]}
        _hold_crossed(hosts, g1, g2)
        caps = {alias: [e.get("hold_cap") for e in hosts.queue(alias)] for alias in _ALIASES}
        assert caps == {"host-a": [270, 330], "host-b": [330, 270]}
        for name, group in (("g1", g1), ("g2", g2)):
            for member in group.hosts:

                def poll(*args, _real=member._poll_queue, _name=name, **kwargs):
                    if kwargs.get("hold"):
                        caps_sent[_name].add(kwargs.get("hold_cap_seconds"))
                    return _real(*args, **kwargs)

                polls.enter_context(patch.object(member, "_poll_queue", side_effect=poll))
        results = clock.run(
            [
                _worker(g1, c1, clock, log, "g1", timeout_seconds=4000),
                _worker(g2, c2, clock, log, "g2", timeout_seconds=4000),
            ]
        )

    assert [r for r in results if isinstance(r, BaseException)] == []
    # Bounded: well under the 9000s acquisition deadline (G1 withdraws after 150s; G2 runs 30s).
    assert max(results) - start < 600
    rotations = [e for e in log if e[0] == "rotation"]
    assert [(e[1], e[2] - start >= 150) for e in rotations] == [("g1", True)]
    spans = {name: [e[2] for e in log if e[1] == name and e[0] in ("start", "end")] for name in ("g1", "g2")}
    # G2 committed only once G1 withdrew (while G1 backed off holding nothing) and finished before G1
    # committed: each holds both whole hosts, and the two allocations never overlap.
    assert start + 150 <= spans["g2"][0] <= rotations[0][2]
    assert spans["g2"][0] < spans["g2"][1] <= spans["g1"][0] < spans["g1"][1]
    # Every held poll of an attempt sent that group's sampled cap.
    assert caps_sent == {"g1": {270}, "g2": {330}}

    for alias, index in (("host-a", 0), ("host-b", 1)):
        events = hosts.events(alias)
        dequeue_ts = [e["ts"] for e in events if e["event"] == "DEQUEUE" and _caller_entry(e) == g1_ids[index]]
        g2_commit_ts = [e["ts"] for e in events if e["event"] == "COMMIT" and _caller_entry(e) == g2_ids[index]]
        # G1 withdrew its original entry on BOTH hosts before G2 committed there.
        assert len(dequeue_ts) == 1 and len(g2_commit_ts) == 1
        assert dequeue_ts[0] <= g2_commit_ts[0]
        # The withdrawal came before any hold cap lapsed.
        assert [e for e in events if e["event"] == "BUMP"] == []
        commits = [_caller_entry(e) for e in events if e["event"] == "COMMIT"]
        # G1 committed with a fresh entry, not its withdrawn one.
        assert len(commits) == 2 and commits[0] == g2_ids[index] and commits[1] not in g1_ids
        assert hosts.queue(alias) == []
        assert hosts.live_locks(alias, clock.time()) == {}


def _retry_loop_hosts(tmp_path, b_state: dict) -> dict[str, tuple]:
    """The four real 128-core SshHosts of one deployment, each with its own lock helper files;
    ``b_state`` seeds host B's locks.json."""
    hosts: dict[str, tuple] = {}
    for alias in _DEPLOYMENT_ALIASES:
        root = tmp_path / alias
        root.mkdir()
        paths = (str(remote_lock_scripts.__file__), str(root / "atomic_lock"), str(root / "locks.json"))
        hosts[alias] = (thm._make_ssh_host(root, total_physical_cores=128, ssh_alias=alias), paths)
        state = b_state if alias == "host-b" else {}
        with open(paths[2], "w") as f:
            json.dump({"version": 3, "physical_neuron_cores_lock_timeout": {}, **state}, f)
    return hosts


def _retry_loop_manager(tmp_path) -> HostManager:
    """A HostManager whose host store holds the four hosts of one deployment, as the controller seeds it."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    manager = HostManager(
        state_store=thm._initialized_store(str(store_dir), []),
        neuron_installation_path="/opt/aws/neuron/bin",
        ssh_config_path="~/.ssh/config",
        testrun_uid="test-run",
        needs_local_host=False,
    )
    records = [
        thm.TestSizeBasedHostRouting._member(alias, "L", rank, size=4, address=f"{alias}.peer")
        for rank, alias in enumerate(_DEPLOYMENT_ALIASES)
    ]
    OwnerHostStateStore(str(store_dir))._update(lambda state: HostState(hosts=records))
    return manager


@contextlib.contextmanager
def _retry_loop_wiring(manager: HostManager, hosts: dict[str, tuple], clock, sleep):
    """Make ``hosts`` the connections ``manager`` hands out, route each host's lock calls to its own lock helper files,
    keep time on ``clock`` with ``sleep`` as its sleep, and have every group the retry loop builds draw 0.2 of every
    range: partial wait 99s, backoff 6s (unlike a 5s poll). Yields the ``mark_host_unavailable`` mock."""
    manager.target_hosts.update({alias: host for alias, (host, _paths) in hosts.items()})
    with contextlib.ExitStack() as stack:
        for host, paths in hosts.values():
            stack.enter_context(patch.object(host, "_get_remote_executor", return_value=thm._HelperExecutor(*paths)))
            stack.enter_context(patch.object(host, "get_instance_type", return_value="trn2"))
        stack.enter_context(patch("time.sleep", sleep))
        stack.enter_context(patch("time.time", clock.time))
        stack.enter_context(patch.object(host_management, "random", SimpleNamespace(uniform=lambda a, b: 0.0)))  # noqa: ARG005
        stack.enter_context(patch.object(host_management, "SystemRandom", lambda: _FixedFractionRng(0.2)))
        yield stack.enter_context(patch.object(manager, "mark_host_unavailable", wraps=manager.mark_host_unavailable))


def _run_retry_loop(tmp_path, hosts: dict[str, tuple]):
    """Allocate one 256-rank group over the four hosts through HostManager's retry loop.

    Returns ``(attempt start times, commit time, mark_host_unavailable mock, manager, collector,
    queue snapshots taken during each withdrawal backoff)``.
    """
    clock = thm._FakeClock(start=thm._REALISTIC_EPOCH)
    manager = _retry_loop_manager(tmp_path)
    collector = thm._cm_collector()
    backoff_snapshots: list = []
    backoff = host_management.sample_group_attempt_policy(180, _FixedFractionRng(0.2)).retry_backoff_seconds

    def sleep(seconds: float) -> None:
        if seconds == backoff:
            backoff_snapshots.append({alias: _read_queue(paths[2]) for alias, (_h, paths) in hosts.items()})
        clock.sleep(seconds)

    attempts: list = []
    committed_at = None
    with _retry_loop_wiring(manager, hosts, clock, sleep) as mark:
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
                    attempts.append(clock.time())
                    target.soft_join_queue(collector, collective_ranks=256, lnc_config=2)
                    with target.get_core_allocation(collector, collective_ranks=256, lnc_config=2):
                        committed_at = clock.time()
    return attempts, committed_at, mark, manager, collector, backoff_snapshots


def _rotations(collector) -> list:
    return [c for c in collector.record_metric.call_args_list if c.args[0] == MetricName.CORE_LOCK_HOST_ROTATION_COUNT]


def test_retry_loop_waits_at_queue_head_for_active_work_without_withdrawing(tmp_path) -> None:
    """B's cores are locked by active work past the 99s partial wait; the group heads B's queue,
    so it keeps its entries, commits once B frees, and never dequeues or rotates."""
    t0 = int(thm._REALISTIC_EPOCH)
    b_free_at = t0 + 150
    hosts = _retry_loop_hosts(tmp_path, {"physical_neuron_cores_lock_timeout": {str(c): b_free_at for c in range(128)}})
    attempts, committed_at, mark, manager, collector, backoff_snapshots = _run_retry_loop(tmp_path, hosts)

    mark.assert_not_called()
    assert len(attempts) == 1 and _rotations(collector) == [] and backoff_snapshots == []
    assert committed_at is not None and b_free_at <= committed_at < t0 + 180
    for _host, paths in hosts.values():
        events = _read_events(paths[2])
        enqueued = [e["entry_id"] for e in events if e["event"] == "ENQUEUE"]
        assert len(enqueued) == 1
        assert [e for e in events if e["event"] == "DEQUEUE"] == []
        assert [_caller_entry(e) for e in events if e["event"] == "COMMIT"] == enqueued
        assert _read_queue(paths[2]) == []


def test_retry_loop_withdraws_group_stalled_behind_predecessor_rotates_without_marking_hosts(tmp_path) -> None:
    """B's queue is headed by a ready predecessor that never commits until it is pruned as stale
    (last seen at t0 + 100, pruned after t0 + 160). The group waits at position 1 with only A
    assembled, withdraws both entries after 99s, rotates, and the retry commits once B's head clears."""
    t0 = int(thm._REALISTIC_EPOCH)
    predecessor = {
        "entry_id": "predecessor",
        "request_cores": 128,
        "enqueued_ts": t0 - 10,
        "last_seen_ts": t0 + 100,
        "ready": True,
    }
    hosts = _retry_loop_hosts(tmp_path, {"queue": [predecessor]})
    attempts, committed_at, mark, manager, collector, backoff_snapshots = _run_retry_loop(tmp_path, hosts)

    mark.assert_not_called()
    state = manager.state_store.read()
    assert state is not None and all(rec.available for rec in state.hosts)
    assert len(attempts) == 2 and len(_rotations(collector)) == 1
    # During the backoff before the rotation, no host held a queue entry for the group.
    held = [{alias: [e["entry_id"] for e in queue] for alias, queue in snap.items()} for snap in backoff_snapshots]
    assert held == [{"host-a": [], "host-b": ["predecessor"], "host-c": [], "host-d": []}]
    assert committed_at is not None and t0 + 160 < committed_at < t0 + 300
    for _host, paths in hosts.values():
        events = _read_events(paths[2])
        enqueued = [e["entry_id"] for e in events if e["event"] == "ENQUEUE"]
        dequeued = [_caller_entry(e) for e in events if e["event"] == "DEQUEUE"]
        commits = [_caller_entry(e) for e in events if e["event"] == "COMMIT"]
        # One entry per attempt: the first was dequeued, the second committed.
        assert len(enqueued) == 2 and dequeued == enqueued[:1] and commits == enqueued[1:]
        assert _read_queue(paths[2]) == []


@pytest.mark.parametrize(
    ("deadline_seconds", "retried"),
    [
        pytest.param(9000, True, id="claims_again_once_the_lease_ends"),
        pytest.param(500, False, id="never_past_the_requests_deadline"),
    ],
)
def test_retry_loop_backs_off_holding_no_claim_until_the_lease_a_withdrawn_group_waited_behind_ends(
    tmp_path, caplog, deadline_seconds: int, retried: bool
) -> None:
    """C's queue is headed by a ready predecessor that never commits until it is pruned as stale (last seen at
    t0 + 100), and another caller's lock holds every core of B until t0 + 1000. The group, assembled on A and D, waits
    behind the predecessor on C and at B's queue head behind the lock, so it withdraws once its 99s stall budget has run
    out, at t0 + 100, backs off its own 6s and rotates, naming t0 + 1000 as the earliest a retry could commit; it
    prepared nothing, so no upload time comes off it. Its deployment is the only one, so no other unit can be tried at
    once: the retry loop releases the claim and backs off until then, holding no claim and no queue entry, records how
    long, and claims again, and the retry commits at once. The back-off is no part of the first attempt's allocation
    time, and never runs past the request's own deadline: with one of 500s the request ends there, failing as out of
    time."""
    t0 = int(thm._REALISTIC_EPOCH)
    hosts = _retry_loop_hosts(tmp_path, {"physical_neuron_cores_lock_timeout": {str(c): t0 + 1000 for c in range(128)}})
    predecessor = {
        "entry_id": "predecessor",
        "request_cores": 128,
        "enqueued_ts": t0 - 10,
        "last_seen_ts": t0 + 100,
        "ready": True,
    }
    _update_state(hosts["host-c"][1][2], lambda state: state.update(queue=[predecessor]))
    clock = thm._FakeClock(start=thm._REALISTIC_EPOCH)
    manager = _retry_loop_manager(tmp_path)
    collector = thm._RecordingCollector()
    # Each sleep of a minute or more: when it began, how long, the claims the host store held, and each host's queue.
    long_sleeps: list = []

    def sleep(seconds: float) -> None:
        if seconds >= 60:
            state = manager.state_store.read()
            assert state is not None
            claims = {rec.resolved.ssh_host: rec.work_queue_depth for rec in state.hosts}
            queues = {alias: [e["entry_id"] for e in _read_queue(paths[2])] for alias, (_h, paths) in hosts.items()}
            long_sleeps.append((clock.time(), seconds, claims, queues))
        clock.sleep(seconds)

    attempts: list[float] = []
    committed_at: list[float] = []
    with _retry_loop_wiring(manager, hosts, clock, sleep) as mark, caplog.at_level("INFO"):
        with contextlib.ExitStack() as ending:
            if not retried:
                ending.enter_context(
                    pytest.raises(
                        InferenceException, match=rf"Core allocation deadline \({deadline_seconds}s\) exceeded"
                    )
                )
            with closing(
                manager.get_host_assignment_with_retry(
                    platform_target=Platforms.TRN2,
                    collector=collector,
                    collective_ranks=256,
                    lnc_config=2,
                    deadline_seconds=deadline_seconds,
                    backoff_seconds=0,
                )
            ) as host_generator:
                for host_attempt in host_generator:
                    with host_attempt as target:
                        attempts.append(clock.time())
                        target.soft_join_queue(collector, collective_ranks=256, lnc_config=2)
                        with target.get_core_allocation(collector, collective_ranks=256, lnc_config=2):
                            committed_at.append(clock.time())
        ended_at = clock.time()

    mark.assert_not_called()
    backoff_ends = t0 + (1000 if retried else deadline_seconds)
    (back_off,) = long_sleeps
    assert back_off[:2] == (t0 + 106, backoff_ends - (t0 + 106))
    assert set(back_off[2].values()) == {0}
    assert back_off[3] == {"host-a": [], "host-b": [], "host-c": ["predecessor"], "host-d": []}
    assert thm._recorded(collector, MetricName.GROUP_LEASE_BACKOFF_TIME) == [backoff_ends - (t0 + 106)]
    assert thm._recorded(collector, MetricName.GROUP_STALL_WITHDRAWAL_COUNT) == [1]
    assert thm._recorded(collector, MetricName.CORE_ALLOCATION_TIME)[0] == 106
    assert attempts == ([t0, t0 + 1000] if retried else [t0])
    assert committed_at == ([t0 + 1000] if retried else [])
    assert ended_at == backoff_ends
    until = "before re-joining this deployment" if retried else "until the request's deadline"
    assert [r.getMessage() for r in caplog.records if "no other eligible unit is untried" in r.getMessage()] == [
        "Host host-a withdrew while a member waits behind a lease, and no other eligible unit is untried; backing off "
        f"~{backoff_ends - (t0 + 106)}s {until}"
    ]


def _crossing_entry(t0: int) -> dict:
    """A held entry, never dropped and whose hold does not lapse, for which the lock helper has set every core of its
    8-core host aside, as for another group's member that held its entry before the one ahead of it did."""
    return {
        "entry_id": "crossing",
        "request_cores": 8,
        "enqueued_ts": t0,
        "last_seen_ts": t0 + 100_000,
        "hold": True,
        "hold_cap": 100_000,
        "reserved_region": list(range(8)),
    }


def _update_state(locks_json: str, update) -> None:
    with open(locks_json) as f:
        state = json.load(f)
    update(state)
    with open(locks_json, "w") as f:
        json.dump(state, f)


class _CrossedAtItsHead:
    """A group of member a, on a host whose cores are free, and member b, which heads its host's queue with the
    crossing entry behind it (see ``_crossing_entry``): each asks for every core of its host, so b is never assembled
    while that entry is there, its cores set aside for it. b's every wait-phase poll is held back until a has had a poll
    answered a poll period later, so b is answered only in the cycle after the one that sent its poll, every other
    cycle, as a member whose lock helper calls take longer than the answer wait is. ``before_b`` is given the number of
    each of b's lock helper calls, counting from 1, and its host's locks.json before the call runs."""

    def __init__(self, tmp_path, before_b=None) -> None:
        self.clock = thm._FakeClock(start=thm._REALISTIC_EPOCH)
        self.t0 = int(thm._REALISTIC_EPOCH)
        self.locks: dict[str, str] = {}
        self.wiring = []
        executors = {}
        for alias in _ALIASES:
            root = tmp_path / alias
            root.mkdir()
            paths = (str(remote_lock_scripts.__file__), str(root / "atomic_lock"), str(root / "locks.json"))
            with open(paths[2], "w") as f:
                json.dump({"version": 3, "physical_neuron_cores_lock_timeout": {}}, f)
            self.locks[alias] = paths[2]
            host = thm._make_ssh_host(root, total_physical_cores=8, ssh_alias=alias)
            executors[alias] = thm._HelperExecutor(*paths, on_call=before_b if alias == "host-b" else None)
            self.wiring.append(host)
        self.held_b = thm._HeldBack(
            executors["host-b"],
            self.clock,
            lambda verb, ready: verb == "poll" and ready is False,
            fail=False,
            once=False,
        )
        self._executors = {
            "host-a": thm._ReleasesHeld(executors["host-a"], self.clock, self.held_b, after_seconds=1),
            "host-b": self.held_b,
        }
        self.group = SshHostGroup(
            tuple(self.wiring), rng=thm._FractionRng(0.0), call_wait=thm._HeldCallsDoNotAnswer({1: self.held_b})
        )
        self.collector = thm._RecordingCollector()

    @contextlib.contextmanager
    def wired(self):
        with contextlib.ExitStack() as stack:
            for host in self.wiring:
                stack.enter_context(
                    patch.object(host, "_get_remote_executor", return_value=self._executors[host.get_host_id()])
                )
                stack.enter_context(patch.object(host, "get_instance_type", return_value="trn1"))
            stack.enter_context(patch("time.sleep", self.clock.sleep))
            stack.enter_context(patch("time.time", self.clock.time))
            stack.enter_context(patch("random.uniform", return_value=0.0))
            yield

    def join_and_cross(self) -> None:
        """Soft-join the group, queue the crossing entry behind b and start holding back b's wait-phase polls."""
        self.group.soft_join_queue(self.collector, collective_ranks=_RANKS, lnc_config=_LNC)
        _update_state(self.locks["host-b"], lambda state: state["queue"].append(_crossing_entry(self.t0)))
        self.held_b.arm()


@pytest.mark.timeout(60)
def test_a_member_crossed_at_its_queue_head_that_answers_every_other_cycle_still_stalls_the_group(tmp_path) -> None:
    """b is answered only every other cycle. What its last answer showed is kept through the cycle it has not answered,
    so its second answer showing its cores set aside for the entry behind it, two cycles after the first, stalls the
    group, and the group withdraws both entries once its 90 s stall budget has run from there, rather than wait for that
    entry's hold to lapse."""
    rig = _CrossedAtItsHead(tmp_path)

    with rig.wired():
        rig.join_and_cross()
        with pytest.raises(QueuePatienceRotation):
            with rig.group.get_core_allocation(
                rig.collector, collective_ranks=_RANKS, lnc_config=_LNC, timeout_seconds=600
            ):
                raise pytest.fail.Exception("the body must not run once the group withdrew")

    held_at = rig.held_b.held_at
    # Each of b's polls was sent two cycles after the one before it, and answered in the cycle in between.
    gaps = [later - earlier for earlier, later in zip(held_at, held_at[1:], strict=False)]
    assert gaps == [2 * POLL_PERIOD] * (len(held_at) - 1)
    second_answer_at = held_at[1] + POLL_PERIOD
    for alias in _ALIASES:
        (dequeue,) = [e for e in _read_events(rig.locks[alias]) if e["event"] == "DEQUEUE"]
        assert dequeue["ts"] == second_answer_at + 90
    assert [e["entry_id"] for e in _read_queue(rig.locks["host-b"])] == ["crossing"]
    assert _read_queue(rig.locks["host-a"]) == []


@pytest.mark.timeout(60)
def test_the_answer_to_a_poll_that_appended_a_members_entry_anew_pairs_with_nothing_it_showed_before(tmp_path) -> None:
    """b, answered every other cycle, is first found with its cores set aside for the crossing entry. Its next poll
    reaches its lock helper once its entry has gone unrefreshed past STALE_THRESHOLD, as a poll held up that long does,
    and once the crossing entry has left: the helper drops the entry and appends it anew at the head of the queue, with
    none of its host's cores locked. That answer reads as the first did, but the helper flags it as appending the entry
    anew, so it is not paired with what b showed before the cycle b did not answer. The crossing entry is then queued
    behind b once more, and the stall clock starts only at the second of b's next two answers, each of which finds its
    cores set aside again: the group withdraws both entries 90 s after that answer."""

    def choreograph(calls: int, locks_json: str) -> None:
        def go_stale_once_the_crossing_entry_left(state: dict) -> None:
            state["queue"] = [entry for entry in state["queue"] if entry["entry_id"] != "crossing"]
            for entry in state["queue"]:
                entry["last_seen_ts"] = int(rig.clock.time()) - remote_lock_scripts.STALE_THRESHOLD - 1

        def cross_again(state: dict) -> None:
            for entry in state["queue"]:
                entry["reserved_region"], entry["commit_deadline_ts"] = [], None
            state["queue"].append(_crossing_entry(rig.t0))

        # After the soft-join's probe and poll, calls 3 to 6 are b's wait-phase polls, each answered in the cycle after
        # it was sent.
        steps = {4: go_stale_once_the_crossing_entry_left, 5: cross_again}
        if calls in steps:
            _update_state(locks_json, steps[calls])

    rig = _CrossedAtItsHead(tmp_path, before_b=choreograph)

    with rig.wired():
        rig.join_and_cross()
        (joined_b,) = [e["entry_id"] for e in _read_queue(rig.locks["host-b"]) if e["entry_id"] != "crossing"]
        with pytest.raises(QueuePatienceRotation):
            with rig.group.get_core_allocation(
                rig.collector, collective_ranks=_RANKS, lnc_config=_LNC, timeout_seconds=600
            ):
                raise pytest.fail.Exception("the body must not run once the group withdrew")

    held_at = rig.held_b.held_at
    own_events = [e["event"] for e in _read_events(rig.locks["host-b"]) if e.get("entry_id") == joined_b]
    assert own_events[:3] == ["ENQUEUE", "PRUNE", "ENQUEUE"]
    # The stall clock started at b's fourth answer, the second of the two after the one to the poll that appended its
    # entry anew.
    fourth_answer_at = held_at[3] + POLL_PERIOD
    for alias in _ALIASES:
        (dequeue,) = [e for e in _read_events(rig.locks[alias]) if e["event"] == "DEQUEUE"]
        assert dequeue["ts"] == fourth_answer_at + 90
    assert [e["entry_id"] for e in _read_queue(rig.locks["host-b"])] == ["crossing"]


@pytest.mark.timeout(60)
def test_a_member_whose_answers_show_its_cores_set_aside_only_on_either_side_of_progress_does_not_stall_the_group(
    tmp_path, caplog
) -> None:
    """Control: b, answered every other cycle, is first found with its cores set aside for the crossing entry; its next
    answer finds it waiting at its queue head for a lock the crossing entry committed, which is ordinary progress; the
    one after that finds its cores set aside again, once the lock has ended and the crossing entry was queued behind it
    once more; and the last finds it assembled. No two answers in a row show b's cores set aside, so the stall clock
    never starts, and the group commits both members without withdrawing."""

    def choreograph(calls: int, locks_json: str) -> None:
        def lock_for_the_crossing_entry(state: dict) -> None:
            state["queue"] = [entry for entry in state["queue"] if entry["entry_id"] != "crossing"]
            until = int(rig.clock.time()) + 15
            state["physical_neuron_cores_lock_timeout"] = {str(core): until for core in range(8)}

        def cross_again(state: dict) -> None:
            state["physical_neuron_cores_lock_timeout"] = {}
            for entry in state["queue"]:
                entry["reserved_region"], entry["commit_deadline_ts"] = [], None
            state["queue"].append(_crossing_entry(rig.t0))

        def leave(state: dict) -> None:
            state["queue"] = [entry for entry in state["queue"] if entry["entry_id"] != "crossing"]

        # After the soft-join's probe and poll, calls 3 to 6 are b's wait-phase polls, each answered in the cycle after
        # it was sent.
        steps = {4: lock_for_the_crossing_entry, 5: cross_again, 6: leave}
        if calls in steps:
            _update_state(locks_json, steps[calls])

    rig = _CrossedAtItsHead(tmp_path, before_b=choreograph)

    with rig.wired(), caplog.at_level("INFO"):
        rig.join_and_cross()
        with rig.group.get_core_allocation(
            rig.collector, collective_ranks=_RANKS, lnc_config=_LNC, timeout_seconds=600
        ):
            committed_at = rig.clock.time()

    assert len(rig.held_b.held_at) == 4
    assert committed_at == rig.held_b.held_at[-1] + POLL_PERIOD
    assert not any("Stall clock started" in record.getMessage() for record in caplog.records)
    for alias in _ALIASES:
        events = [e["event"] for e in _read_events(rig.locks[alias])]
        assert "DEQUEUE" not in events and events.count("COMMIT") == 1
