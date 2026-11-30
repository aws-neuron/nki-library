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
"""How the host runner runs a job on a hardware host, whatever the job prepares and runs there.

``HostRunner.run`` claims a host from the host manager, has the job check it, checks the host's architecture, joins the
host's core queue for the job's hardware-hold budget, has the job prepare the host and run on it, and tries another host
when the host manager decides to.
"""

import contextlib
from collections.abc import Generator, Iterator
from enum import Enum
from types import SimpleNamespace, TracebackType
from typing import Any, cast

import pytest

from test.utils.common_dataclasses import Platforms
from test.utils.exceptions import InferenceException
from test.utils.hold_budget import HoldBudget, HoldBudgetSource
from test.utils.host_management import HostManager
from test.utils.host_runner import HostRunner
from test.utils.metrics_collector import IMetricsCollector, MetricName, MetricsCollector, NoopMetricsCollector

# A budget that a queue join can be told apart from the default 60 s by.
_BUDGET = HoldBudget(effective_seconds=900, source=HoldBudgetSource.TEST, requested_seconds=900)


class _Step(Enum):
    """The steps of an attempt, in the order it takes them."""

    HOST_ASSIGNMENT = "host assignment"
    HOST_CHECK = "host check"
    ARCHITECTURE_CHECK = "architecture check"
    QUEUE_JOIN = "queue join"
    PREPARATION = "preparation"
    RUN = "run"


class _Rotation(Exception):
    """A failure that the stand-in host manager absorbs, as the real one does a busy queue, so that the next host is
    tried."""


class _Refused(InferenceException):
    """A failure of the request that the loop reports as it is."""


class _Host:
    """A host that passes the architecture check and notes in the log it shares with its test what it is asked."""

    def __init__(self, events: list[str], host_id: str) -> None:
        self.events = events
        self.host_id = host_id
        self.queue_joins: list[dict[str, Any]] = []
        self.architecture_error: Exception | None = None
        self.queue_join_error: Exception | None = None

    @property
    def hosts(self) -> tuple["_Host", ...]:
        return (self,)

    def get_host_id(self) -> str:
        return self.host_id

    def get_neuron_device_info(self) -> list[SimpleNamespace]:
        self.events.append(f"{self.host_id}: architecture check")
        if self.architecture_error is not None:
            raise self.architecture_error
        # One device of 8 cores, a size the architecture check accepts.
        return [SimpleNamespace(nc_count=8)]

    def soft_join_queue(
        self, collector: IMetricsCollector, collective_ranks: int = 1, lnc_config: int = 2, *, hold_budget_seconds: int
    ) -> None:
        self.events.append(f"{self.host_id}: queue join")
        if self.queue_join_error is not None:
            raise self.queue_join_error
        self.queue_joins.append(
            {
                "collector": collector,
                "collective_ranks": collective_ranks,
                "lnc_config": lnc_config,
                "hold_budget_seconds": hold_budget_seconds,
            }
        )


class _Offer:
    """One offer of a host. Like the host manager's, it absorbs a ``_Rotation`` raised in its body, so that the loop
    goes on to the next offer."""

    def __init__(self, host: _Host) -> None:
        self._host = host

    def __enter__(self) -> _Host:
        return self._host

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> bool:
        return exc_type is not None and issubclass(exc_type, _Rotation)


class _HostManager:
    """Offers each of its hosts once, in order, records every request for them and notes when its offers are closed."""

    def __init__(self, events: list[str], hosts: list[_Host]) -> None:
        self.events = events
        self.offered_hosts = hosts
        self.assignment_requests: list[dict[str, Any]] = []
        self.assignment_error: Exception | None = None

    def get_host_assignment_with_retry(self, **request: Any) -> Generator[_Offer, None, None]:
        self.assignment_requests.append(request)
        return self._offers()

    def _offers(self) -> Generator[_Offer, None, None]:
        try:
            if self.assignment_error is not None:
                raise self.assignment_error
            for host in self.offered_hosts:
                yield _Offer(host)
        finally:
            self.events.append("offers closed")


class _TimedCollector(NoopMetricsCollector):
    """Notes in the log it shares with its test when each timer starts and when its time is recorded."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def timer(self, name: str):
        self.events.append(f"{name} started")
        return super().timer(name)

    def record_timer(self, name: str, duration_seconds: float) -> None:
        self.events.append(f"{name} recorded")


class _Loop:
    """``HostRunner.run`` on stand-in hosts, running itself as the job: its check, preparation and run note what they
    are asked in the same log as the hosts and the host manager."""

    def __init__(self, host_count: int = 1, *, timed: bool = False) -> None:
        self.events: list[str] = []
        self.hosts = [_Host(self.events, f"host-{index}") for index in range(host_count)]
        self.manager = _HostManager(self.events, self.hosts)
        self.collector: IMetricsCollector = _TimedCollector(self.events) if timed else MetricsCollector()
        self.runner = HostRunner(cast(HostManager, self.manager), self.collector)
        # The request of the job, as ``run`` sets it.
        self.platform_target = Platforms.TRN2
        self.collective_ranks = 1
        self.lnc_config = 2
        self.hold_budget = _BUDGET
        # What the preparation yields and what the run returns.
        self.prepared = object()
        self.result = "collected"
        self.preparation_error: Exception | None = None
        self.run_errors: list[Exception] = []
        # Whether the job's host check notes itself in the log, and what it raises on each attempt, in order.
        self.checks_hosts = False
        self.check_errors: list[Exception | None] = []
        self.prepared_hosts: list[Any] = []
        self.runs: list[tuple[Any, object]] = []

    def fail_at(self, step: _Step, error: Exception) -> None:
        """Make ``step`` of the first attempt fail with ``error``."""
        match step:
            case _Step.HOST_ASSIGNMENT:
                self.manager.assignment_error = error
            case _Step.HOST_CHECK:
                self.checks_hosts = True
                self.check_errors.append(error)
            case _Step.ARCHITECTURE_CHECK:
                self.hosts[0].architecture_error = error
            case _Step.QUEUE_JOIN:
                self.hosts[0].queue_join_error = error
            case _Step.PREPARATION:
                self.preparation_error = error
            case _Step.RUN:
                self.run_errors.append(error)

    def prepare_host(self, host: Any) -> contextlib.AbstractContextManager[object]:
        return self._preparation(host)

    @contextlib.contextmanager
    def _preparation(self, host: _Host) -> Iterator[object]:
        self.events.append(f"{host.host_id}: prepare entered")
        self.prepared_hosts.append(host)
        if self.preparation_error is not None:
            raise self.preparation_error
        try:
            yield self.prepared
        finally:
            self.events.append(f"{host.host_id}: prepare exited")

    def check_host(self, host: Any) -> None:
        if not self.checks_hosts:
            return
        self.events.append(f"{host.host_id}: host check")
        if self.check_errors:
            error = self.check_errors.pop(0)
            if error is not None:
                raise error

    def run_on_host(self, host: Any, prepared: object) -> str:
        self.events.append(f"{host.host_id}: run")
        self.runs.append((host, prepared))
        if self.run_errors:
            raise self.run_errors.pop(0)
        return self.result

    def run(
        self,
        *,
        platform_target: Platforms = Platforms.TRN2,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        hold_budget: HoldBudget = _BUDGET,
    ) -> str | None:
        self.platform_target = platform_target
        self.collective_ranks = collective_ranks
        self.lnc_config = lnc_config
        self.hold_budget = hold_budget
        return self.runner.run(self)


def _attempt_on(host: str) -> list[str]:
    """What the loop asks of ``host`` in an attempt that runs to its end, in order."""
    return [
        f"{host}: architecture check",
        f"{host}: queue join",
        f"{host}: prepare entered",
        f"{host}: run",
        f"{host}: prepare exited",
    ]


class TestAttempt:
    def test_the_host_manager_is_asked_for_a_host_of_the_platform_and_size_of_the_request(self) -> None:
        """The host manager is given, by keyword, exactly the request's platform, the collector, the ranks and the
        logical core configuration."""
        loop = _Loop()

        loop.run(platform_target=Platforms.TRN3, collective_ranks=4, lnc_config=1)

        assert loop.manager.assignment_requests == [
            {"platform_target": Platforms.TRN3, "collector": loop.collector, "collective_ranks": 4, "lnc_config": 1}
        ]

    def test_a_host_is_checked_then_queued_then_prepared_and_run_then_released(self) -> None:
        """An offered host has its architecture checked, joins the core queue, is prepared, runs, and stays prepared
        until the run has ended; its offers are closed last."""
        loop = _Loop()

        loop.run()

        assert loop.events == [*_attempt_on("host-0"), "offers closed"]

    def test_the_host_joins_the_queue_for_the_request_and_its_hold_budget(self) -> None:
        loop = _Loop()

        loop.run(collective_ranks=4, lnc_config=1, hold_budget=_BUDGET)

        assert loop.hosts[0].queue_joins == [
            {"collector": loop.collector, "collective_ranks": 4, "lnc_config": 1, "hold_budget_seconds": 900}
        ]

    def test_the_run_gets_the_host_and_what_its_preparation_yielded_and_its_result_is_returned(self) -> None:
        loop = _Loop()

        result = loop.run()

        assert result == loop.result
        assert loop.prepared_hosts == loop.hosts
        assert loop.runs == [(loop.hosts[0], loop.prepared)]

    def test_an_attempt_the_host_manager_absorbs_is_repeated_on_the_next_host(self) -> None:
        """When the host manager absorbs the failure of an attempt, the whole attempt is made again on the host it
        offers next, after the first host's preparation has been left; the result is the second run's."""
        loop = _Loop(host_count=2)
        loop.run_errors.append(_Rotation())

        result = loop.run()

        assert loop.events == [*_attempt_on("host-0"), *_attempt_on("host-1"), "offers closed"]
        assert result == loop.result
        assert [join["hold_budget_seconds"] for host in loop.hosts for join in host.queue_joins] == [900, 900]

    def test_a_host_check_comes_first_in_every_attempt(self) -> None:
        """The host check is asked of each offered host before anything else the attempt does with it."""
        loop = _Loop(host_count=2)
        loop.checks_hosts = True
        loop.run_errors.append(_Rotation())

        loop.run()

        assert loop.events == [
            "host-0: host check",
            *_attempt_on("host-0"),
            "host-1: host check",
            *_attempt_on("host-1"),
            "offers closed",
        ]

    def test_a_host_that_fails_its_check_is_neither_queued_nor_prepared(self) -> None:
        """A check that fails ends the attempt as any failure of it does: absorbed by the host manager, the loop goes
        on to the next host, and the first host is never checked for its architecture, queued or prepared."""
        loop = _Loop(host_count=2)
        loop.checks_hosts = True
        loop.check_errors.append(_Rotation())

        result = loop.run()

        assert loop.events == ["host-0: host check", "host-1: host check", *_attempt_on("host-1"), "offers closed"]
        assert result == loop.result
        assert loop.hosts[0].queue_joins == []

    def test_no_offered_host_ends_the_loop_without_a_result(self) -> None:
        loop = _Loop(host_count=0)

        assert loop.run() is None

        assert (loop.events, loop.runs) == (["offers closed"], [])

    @pytest.mark.parametrize("step", _Step, ids=lambda step: step.value)
    def test_any_other_failure_of_an_attempt_is_wrapped_in_an_inference_exception(self, step: _Step) -> None:
        """Whichever step of the attempt raises, even before a host is offered, the loop raises an
        ``InferenceException`` with the same message and the failure as its cause, and closes its offers."""
        loop = _Loop()
        error = ValueError("the step failed")
        loop.fail_at(step, error)

        with pytest.raises(InferenceException) as raised:
            loop.run()

        assert type(raised.value) is InferenceException
        assert raised.value.__cause__ is error
        assert str(raised.value) == "the step failed"
        assert loop.events[-1] == "offers closed"

    @pytest.mark.parametrize("step", _Step, ids=lambda step: step.value)
    def test_an_inference_exception_is_raised_as_it_is(self, step: _Step) -> None:
        """An ``InferenceException``, or any subclass of it, is not wrapped: the very object the step raised
        propagates, with no cause, and the loop closes its offers."""
        loop = _Loop()
        error = _Refused("the request was refused")
        loop.fail_at(step, error)

        with pytest.raises(InferenceException) as raised:
            loop.run()

        assert raised.value is error
        assert error.__cause__ is None
        assert loop.events[-1] == "offers closed"


class TestAttemptTiming:
    def test_an_attempt_is_timed_as_a_whole_and_its_architecture_check_on_its_own(self) -> None:
        """The inference time covers everything an attempt does with its host, from the architecture check to leaving
        the preparation; the architecture check is timed alone."""
        loop = _Loop(timed=True)

        loop.run()

        assert loop.events == [
            f"{MetricName.INFERENCE_TIME_TOTAL} started",
            f"{MetricName.HOST_ARCH_VALIDATION_TIME} started",
            "host-0: architecture check",
            f"{MetricName.HOST_ARCH_VALIDATION_TIME} recorded",
            *_attempt_on("host-0")[1:],
            f"{MetricName.INFERENCE_TIME_TOTAL} recorded",
            "offers closed",
        ]

    def test_the_host_check_stays_outside_the_timers_of_the_attempt(self) -> None:
        """An attempt given up at its host check records no attempt time, and the next attempt's times start after
        its own check."""
        loop = _Loop(host_count=2, timed=True)
        loop.checks_hosts = True
        loop.check_errors.append(_Rotation())

        loop.run()

        assert loop.events[:3] == [
            "host-0: host check",
            "host-1: host check",
            f"{MetricName.INFERENCE_TIME_TOTAL} started",
        ]
        assert loop.events.count(f"{MetricName.INFERENCE_TIME_TOTAL} recorded") == 1

    @pytest.mark.parametrize("run_fails", [False, True], ids=["run returns", "run fails"])
    def test_both_times_are_recorded_whether_or_not_the_run_succeeds(self, run_fails: bool) -> None:
        loop = _Loop()
        if run_fails:
            loop.fail_at(_Step.RUN, ValueError("the run failed"))
            with pytest.raises(InferenceException):
                loop.run()
        else:
            loop.run()

        assert loop.collector.has_metric(MetricName.INFERENCE_TIME_TOTAL)
        assert loop.collector.has_metric(MetricName.HOST_ARCH_VALIDATION_TIME)
