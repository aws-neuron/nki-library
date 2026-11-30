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
"""``IMetricsCollector.cumulative_timer`` sums the segments it times and records the total as one data point."""

import pytest

from test.unit.fake_clock import FakeClock
from test.utils import metrics_collector as metrics_collector_module
from test.utils.metrics_collector import MetricsCollector, NoopMetricsCollector

_NAME = "SummedTime"


class _Failed(Exception):
    pass


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    clock = FakeClock()
    monkeypatch.setattr(metrics_collector_module, "time", clock)
    return clock


@pytest.fixture
def collector() -> MetricsCollector:
    collector = MetricsCollector()
    collector.start_test()
    return collector


def _datapoints(collector: MetricsCollector) -> list[float]:
    metrics_context = collector._metrics_context
    assert metrics_context is not None
    metric = metrics_context.metrics.get(_NAME)
    return [] if metric is None else list(metric.values)


def test_the_segments_are_summed_and_recorded_once_on_exit(clock: FakeClock, collector: MetricsCollector) -> None:
    with collector.cumulative_timer(_NAME) as timer:
        with timer.segment():
            clock.advance(2.0)
        clock.advance(100.0)  # Outside any segment, so not timed.
        with timer.segment():
            clock.advance(3.0)
        assert _datapoints(collector) == [], "nothing is recorded before the timer exits"

    assert _datapoints(collector) == [5.0]


def test_nothing_is_recorded_when_no_segment_ran(collector: MetricsCollector) -> None:
    with collector.cumulative_timer(_NAME):
        pass

    assert not collector.has_metric(_NAME)


def test_a_segment_that_raises_is_timed_and_its_error_passes_through(
    clock: FakeClock, collector: MetricsCollector
) -> None:
    with pytest.raises(_Failed), collector.cumulative_timer(_NAME) as timer:
        with timer.segment():
            clock.advance(1.5)
        with timer.segment():
            clock.advance(2.5)
            raise _Failed

    assert _datapoints(collector) == [4.0], "the total is recorded on the way out of a failing block"


def test_a_noop_collector_records_nothing(clock: FakeClock) -> None:
    collector = NoopMetricsCollector()

    with collector.cumulative_timer(_NAME) as timer, timer.segment():
        clock.advance(1.0)

    assert not collector.has_metric(_NAME)


def test_a_timer_that_has_recorded_its_total_times_nothing_more(clock: FakeClock, collector: MetricsCollector) -> None:
    """A segment after the exit would be summed into a total that is never recorded, and entering the timer again
    would record a second data point, so both are refused."""
    with collector.cumulative_timer(_NAME) as timer, timer.segment():
        clock.advance(1.0)

    with pytest.raises(RuntimeError, match=_NAME), timer.segment():
        clock.advance(2.0)
    with pytest.raises(RuntimeError, match=_NAME), timer:
        pass

    assert _datapoints(collector) == [1.0]
