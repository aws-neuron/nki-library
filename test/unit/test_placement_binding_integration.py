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
"""A multi-node request's placement, from the host-state file to the release of its claim, through the host manager.

The controller records two four-host trn2 deployments in the host-state file: A, each of whose hosts has the address
its peers reach it at for collective traffic, and L, whose hosts have none. A request for 256 logical ranks at LNC2
takes every physical core of a whole deployment, so only A can serve it. The host manager claims A and runs each attempt
on a group of its host connections, bound to the facts the host state recorded for A when it was claimed. A refresh of
those facts during an attempt reaches only later claims, and the claim is released from exactly the hosts it reserved.
When a host of A fails the orchestrator's architecture check, A is ruled out for that request alone; as L cannot serve
it either, the request fails at once with both deployments' reasons instead of waiting for a host.

The host-state store and its controller view, the host manager's claim and retry loop, the group target and the
orchestrator's architecture check run for real. Only each host's remote side stands in: its neuron-ls query answers
with a scripted report. The clock is fake in the scenarios that sleep.
"""

from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

import test.unit.test_host_management as thm
from test.utils import host_management
from test.utils.common_dataclasses import (
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    Platforms,
    ResolvedHost,
    TraceMode,
)
from test.utils.exceptions import IncompatibleDeploymentsError, QueuePatienceRotation
from test.utils.host_management import Host, HostManager, SshHostGroup
from test.utils.host_state import ClaimedDeployment, ClaimedMember, HostStateStore, OwnerHostStateStore
from test.utils.metrics_collector import IMetricsCollector, MetricName, NoopMetricsCollector
from test.utils.test_orchestrator import FilesystemArgs, Orchestrator

# A request that kept claiming without sleeping would never reach its deadline on the fake clock; the limit fails it.
pytestmark = [pytest.mark.usefixtures("controller_environment"), pytest.mark.timeout(60)]

_PLATFORM = Platforms.TRN2
# 256 logical ranks at LNC2 take all 512 physical cores of a deployment of four 128-core hosts.
_RANKS = 256
_LNC = 2
_CORES = 512
_HOST_CORES = 128
_DEPLOYMENT_SIZE = 4
_A_HOSTS = ("a0", "a1", "a2", "a3")
_L_HOSTS = ("l0", "l1", "l2", "l3")
_EVERY_HOST = _A_HOSTS + _L_HOSTS
# Neuron-ls reports of 16 and of 8 devices of 4 NeuronCores each: a trn2 host reports 64, never 32.
_TRN2_HOST_REPORT = thm._neuron_ls_stdout(num_devices=16)
_UNEXPECTED_HOST_REPORT = thm._neuron_ls_stdout(num_devices=8)
_NEW_ADDRESS = "10.0.9.2"


def _peer_address(rank: int) -> str:
    """The collective address recorded for deployment A's host of rank ``rank``."""
    return f"10.0.1.{rank}"


def _resolved(name: str, *, addressed: bool) -> list[ResolvedHost]:
    """Deployment ``name`` as its host source resolves it, out of rank order: four 128-core trn2 hosts aliased
    ``{name.lower()}{rank}``, each with collective address ``_peer_address(rank)`` if ``addressed`` and none otherwise."""
    return [
        ResolvedHost(
            ssh_host=f"{name.lower()}{rank}",
            host_type=_PLATFORM,
            num_physical_cores=_HOST_CORES,
            logical_host_id=name,
            logical_host_rank=rank,
            logical_host_size=_DEPLOYMENT_SIZE,
            collective_address=_peer_address(rank) if addressed else None,
        )
        for rank in (2, 0, 3, 1)
    ]


# L comes first, so it would win the tie between the two equally loaded deployments if it could serve the request.
_FLEET = [*_resolved("L", addressed=False), *_resolved("A", addressed=True)]


def _recorded_a(**addresses: str) -> ClaimedDeployment:
    """Deployment A as the host state records it: its hosts in rank order with their 128 physical cores and collective
    addresses, a host's address replaced where ``addresses`` names its alias."""
    return ClaimedDeployment(
        "A",
        tuple(
            ClaimedMember(alias, rank, _HOST_CORES, addresses.get(alias, _peer_address(rank)))
            for rank, alias in enumerate(_A_HOSTS)
        ),
    )


class _Fleet:
    """The host-state file, as the controller maintains it, and a worker's host manager over it.

    The manager builds one ``SshHost`` per alias on first use and reuses it, as the real one does. Only each host's
    remote side stands in: its neuron-ls query answers with ``reports[alias]``, a trn2 host's report by default."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        state_dir = tmp_path / "host_state"
        state_dir.mkdir()
        self._controller = OwnerHostStateStore(str(state_dir))
        self.manager = HostManager(
            state_store=HostStateStore(str(state_dir)),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path=str(tmp_path / "ssh_config"),
            testrun_uid="test-run",
            needs_local_host=False,
        )
        self.reports: dict[str, str] = {}

    def resolve(self, hosts: list[ResolvedHost]) -> None:
        """Record ``hosts`` as the controller's latest resolution of the fleet."""
        self._controller.apply_resolved(hosts)

    def connect(self, alias: str) -> Host:
        """The manager's connection to ``alias``, built on first use."""
        host = self.manager.target_hosts.get(alias)
        if host is None:
            host = thm._neuron_ls_host(self.tmp_path, alias, self.reports.get(alias, _TRN2_HOST_REPORT))
            self.manager.target_hosts[alias] = host
        return host

    def recorded(self, alias: str) -> ResolvedHost:
        """The facts the host-state file records for ``alias``."""
        (resolved,) = [rec.resolved for rec in thm._store_rows(self.manager) if rec.resolved.ssh_host == alias]
        return resolved

    def reservations(self) -> dict[str, int]:
        """The physical cores the host-state file records as reserved on each host."""
        return {rec.resolved.ssh_host: rec.work_queue_depth for rec in thm._store_rows(self.manager)}

    def bookkeeping(self) -> dict[str, tuple[bool, int]]:
        """Each host's availability and reserved physical cores in the host-state file."""
        return {rec.resolved.ssh_host: (rec.available, rec.work_queue_depth) for rec in thm._store_rows(self.manager)}


@pytest.fixture
def fleet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fleet:
    """An empty fleet whose host manager connects to hosts through ``_Fleet.connect``."""
    fleet = _Fleet(tmp_path)
    monkeypatch.setattr(fleet.manager, "_get_host", fleet.connect)
    return fleet


class _Clock(thm._RecordingClock):
    """A fake clock that records every sleep. ``on_next_sleep``, once set, runs at the next sleep, before time
    advances."""

    def __init__(self) -> None:
        super().__init__(start=thm._REALISTIC_EPOCH)
        self.on_next_sleep: Callable[[], None] | None = None

    def sleep(self, dt: float) -> None:
        action, self.on_next_sleep = self.on_next_sleep, None
        if action is not None:
            action()
        super().sleep(dt)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """The fake clock, in place of the time the host manager and the host-state store read and sleep on."""
    clock = _Clock()
    monkeypatch.setattr(host_management.time, "time", clock.time)
    monkeypatch.setattr(host_management.time, "sleep", clock.sleep)
    return clock


def _run_request(fleet: _Fleet, steps: Sequence[Callable[[SshHostGroup], None]]) -> list[SshHostGroup]:
    """Run one request for 256 logical ranks at LNC2 through the host manager's retry loop, attempt k running
    ``steps[k]`` on its target, and return the attempted targets. An attempt beyond ``steps`` fails the test, so a loop
    that keeps claiming cannot spin forever."""
    targets: list[SshHostGroup] = []
    attempts = fleet.manager.get_host_assignment_with_retry(_PLATFORM, NoopMetricsCollector(), _RANKS, _LNC)
    with closing(attempts):
        for attempt in attempts:
            with attempt as target:
                assert isinstance(target, SshHostGroup)
                if len(targets) == len(steps):
                    raise AssertionError(f"unexpected attempt {len(targets) + 1} on {target.get_host_id()}")
                targets.append(target)
                steps[len(targets) - 1](target)
    return targets


def _completes(target: SshHostGroup) -> None:
    """An attempt that runs to completion."""


def _kernel_function(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which inference never calls."""


def _kernel() -> KernelArgs:
    """A kernel whose inference runs 256 logical ranks at LNC2 on trn2."""
    return KernelArgs(
        kernel_func=_kernel_function,
        compiler_input=CompilerArgs(platform_target=_PLATFORM, logical_nc_config=_LNC),
        inference_args=InferenceArgs(collective_ranks=_RANKS),
    )


def _orchestrator(fleet: _Fleet, collector: IMetricsCollector) -> Orchestrator:
    """A compile-and-infer orchestrator, past its kernel's compilation, that runs inference on ``fleet``."""
    orchestrator = object.__new__(Orchestrator)
    orchestrator.trace_mode = TraceMode.CompileAndInfer
    orchestrator.ucode_lib_path = None
    orchestrator.collector = collector
    orchestrator.fs_config = FilesystemArgs(
        base_output_directory_path=str(fleet.tmp_path),
        host_manager=fleet.manager,
        skip_remote_cleanup=False,
        artifacts_output_directory_path=str(fleet.tmp_path / "artifacts"),
    )
    return orchestrator


def _metric_values(collector: thm._RecordingCollector, name: str) -> list[float]:
    """Values recorded under ``name``, in order."""
    return [value for metric, value, _unit in collector.metrics if metric == name]


def test_the_request_claims_the_addressed_deployment_and_its_target_is_bound_to_the_claimed_facts(
    fleet: _Fleet,
) -> None:
    """L would win the tie with A, but its hosts have no collective address, so the claim takes A. The attempt's target
    is the group of the manager's connections to A's hosts in rank order, bound to the facts the host state recorded
    for A; only A's hosts carry the claim's reservation, until the attempt ends."""
    fleet.resolve(_FLEET)
    reserved_during: list[dict[str, int]] = []

    (target,) = _run_request(fleet, [lambda _target: reserved_during.append(fleet.reservations())])

    assert [member.get_host_id() for member in target.hosts] == list(_A_HOSTS)
    assert all(member is fleet.manager.target_hosts[member.get_host_id()] for member in target.hosts)
    assert target.placement == _recorded_a()
    # No connection to L's hosts was ever made.
    assert set(fleet.manager.target_hosts) == set(_A_HOSTS)
    assert reserved_during == [{**dict.fromkeys(_A_HOSTS, _CORES), **dict.fromkeys(_L_HOSTS, 0)}]
    assert fleet.reservations() == dict.fromkeys(_EVERY_HOST, 0)


def test_a_refreshed_address_reaches_the_next_claim_and_not_the_attempt_holding_the_deployment(
    fleet: _Fleet, clock: _Clock
) -> None:
    """A probe records a new collective address for a2 while an attempt holds A. The host state takes it at once; the
    attempt keeps the address A was claimed with. The attempt then rotates on patience and the request claims A again:
    the next attempt runs on the same host connections, bound to the refreshed address."""
    fleet.resolve(_FLEET)
    seen_mid_attempt: list[tuple[str | None, ClaimedDeployment | None]] = []

    def refreshed_then_busy(target: SshHostGroup) -> None:
        fleet.manager.state_store.record_probed_hosts([ResolvedHost("a2", _PLATFORM, collective_address=_NEW_ADDRESS)])
        seen_mid_attempt.append((fleet.recorded("a2").collective_address, target.placement))
        raise QueuePatienceRotation("queue ETA exceeds patience")

    first, second = _run_request(fleet, [refreshed_then_busy, _completes])

    assert seen_mid_attempt == [(_NEW_ADDRESS, _recorded_a())]
    assert first.placement == _recorded_a()
    assert second.placement == _recorded_a(a2=_NEW_ADDRESS)
    assert second.require_placement().fingerprint != first.require_placement().fingerprint
    assert all(again is before for again, before in zip(second.hosts, first.hosts, strict=True))
    assert fleet.reservations() == dict.fromkeys(_EVERY_HOST, 0)


def test_the_claim_is_released_from_exactly_the_hosts_it_reserved_once_the_deployment_is_recorded_otherwise(
    fleet: _Fleet,
) -> None:
    """A probe records a3 in another deployment while an attempt holds A, so the host state no longer records the
    deployment the attempt claimed. The attempt keeps its claimed membership, and the claim is released from the four
    hosts it reserved: re-deriving A from the host state would now leave a3's reservation behind."""
    fleet.resolve(_FLEET)
    seen_mid_attempt: list[tuple[str | None, ClaimedDeployment | None, dict[str, int]]] = []

    def recorded_otherwise(target: SshHostGroup) -> None:
        fleet.manager.state_store.record_probed_hosts(
            [
                ResolvedHost(
                    "a3",
                    _PLATFORM,
                    _HOST_CORES,
                    logical_host_id="Z",
                    logical_host_rank=0,
                    logical_host_size=_DEPLOYMENT_SIZE,
                )
            ]
        )
        seen_mid_attempt.append((fleet.recorded("a3").logical_host_id, target.placement, fleet.reservations()))

    _run_request(fleet, [recorded_otherwise])

    reserved = {**dict.fromkeys(_A_HOSTS, _CORES), **dict.fromkeys(_L_HOSTS, 0)}
    assert seen_mid_attempt == [("Z", _recorded_a(), reserved)]
    assert fleet.reservations() == dict.fromkeys(_EVERY_HOST, 0)


@pytest.mark.parametrize("a1_joins_during_the_wait", [False, True], ids=["deployment_complete", "a1_joins_late"])
def test_a_recoverable_request_fails_at_once_with_both_reasons_when_the_addressed_deployment_fails_its_arch_check(
    fleet: _Fleet, clock: _Clock, a1_joins_during_the_wait: bool
) -> None:
    """With recoverable hosts, a request that no host can serve yet waits for one. Here L can never serve it and A is
    the only deployment that might. Once A is complete and claimed, a2 reports a NeuronCore count no trn2 host has, so
    the orchestrator's architecture check rules A out for the request. The request then fails at once with both
    deployments' reasons, without backing off or waiting again. No host is marked unavailable, A's claim is released,
    and another request can still claim A."""
    fleet.manager.hosts_recoverable = True
    fleet.reports["a2"] = _UNEXPECTED_HOST_REPORT
    if a1_joins_during_the_wait:
        # A lacks a1 until the controller's next resolution, so the request starts by waiting.
        fleet.resolve([host for host in _FLEET if host.ssh_host != "a1"])
        clock.on_next_sleep = lambda: fleet.resolve(_FLEET)
    else:
        fleet.resolve(_FLEET)
    collector = thm._RecordingCollector()

    with pytest.raises(IncompatibleDeploymentsError) as exc:
        _orchestrator(fleet, collector)._run_inference(_kernel(), {})

    assert set(exc.value.reasons) == {"L", "A"}
    assert "no collective address is recorded for l0, l1, l2, l3" in exc.value.reasons["L"]
    assert "host a2 reports 32 NeuronCores" in exc.value.reasons["A"]
    # No back-off and no further wait: the only sleep is the poll interval during which a1 joins.
    assert clock.sleeps == ([fleet.manager._RECOVERABLE_CLAIM_POLL_SECONDS] if a1_joins_during_the_wait else [])
    assert _metric_values(collector, MetricName.DEPLOYMENT_INCOMPATIBLE_COUNT) == [1]
    # Not a host failure: only A's hosts were contacted, none is marked unavailable, and A's claim was released.
    assert _metric_values(collector, MetricName.FAILED_HOSTS_COUNT) == []
    assert set(fleet.manager.target_hosts) == set(_A_HOSTS)
    assert fleet.bookkeeping() == dict.fromkeys(_EVERY_HOST, (True, 0))
    # Ruling A out was this request's alone: another request claims it.
    assert fleet.manager._claim_unit(_PLATFORM, _CORES, lnc_config=_LNC).member_ids == _A_HOSTS
