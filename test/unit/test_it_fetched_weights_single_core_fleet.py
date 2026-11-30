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
"""Integration tests of a single-core test bound to a fetched-weight store, from the harness to a fleet of fake hosts.

The single-core harness runs on a real orchestrator in the compile-and-infer mode. The orchestrator claims inference
hosts from a real host manager over a real host-state file. The hosts are fakes with a file tree of their own: the check
of the store's files runs the real file-presence function on that tree, and a host that was never synced has an empty
one. Compilation is replaced by a step that does nothing. A host takes an inference request as any host does, but its
cores are free and it runs no capture; it keeps the capture command that it renders for the request.
"""

import os
from collections.abc import Sequence
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from test.unit.fetched_weights_fakes import (
    FakeFleet,
    datapoints,
    isolate_session,
    kernel_with_stored_weight,
    manifest_dict,
    reference_that_must_not_run,
    stand_in,
)
from test.utils import exceptions, host_management
from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.fetched_weights import clear_manifest_cache
from test.utils.metrics_collector import MetricName
from test.utils.unit_test_framework import UnitTestFramework

# A defect in the retry loop would make it claim the same host forever, so a test that is stuck there fails instead.
pytestmark = [pytest.mark.usefixtures("controller_environment"), pytest.mark.timeout(30)]

# A store of one rank with one output, the kernel argument ``w``: bfloat16 with shape (2, 3), in ``rank000/w.bin``.
MANIFEST = manifest_dict()

# The argument that the framework writes and uploads, next to the stored ``w``.
X = np.arange(4, dtype=np.float32)

# A hold budget that a test declares, which differs from the default of a test that declares none.
HOLD_BUDGET_SECONDS = 90


@pytest.fixture(autouse=True)
def _isolated_session(monkeypatch):
    """Start every test with no cached manifest and no option set by the environment, and compile nothing."""
    isolate_session(monkeypatch, compile_nothing=True)
    yield
    clear_manifest_cache()


@pytest.fixture
def no_backoff(monkeypatch):
    """Make the pause of the retry loop after a host with a busy queue instant."""
    monkeypatch.setattr(host_management.time, "sleep", lambda _seconds: None)


def _output_shapes(kernel_input):
    return {"y": np.zeros((4,), np.float32)}


def _inputs(test_config):
    """The arguments of the test: an input of its own, and in place of the weights an array with no memory behind it."""
    return {"x": X, "w": stand_in(ml_dtypes.bfloat16, (2, 3))}


def _backdate(directory: Path) -> None:
    """Give ``directory`` and everything in it the modification time 0, so that any later change shows in a snapshot."""
    for path in [directory, *directory.rglob("*")]:
        os.utime(path, ns=(0, 0))


def _snapshot(directory: Path) -> dict[str, tuple[int, int]]:
    """Every entry in ``directory``, itself included, with its size and its modification time in nanoseconds."""
    entries = {}
    for path in [directory, *sorted(directory.rglob("*"))]:
        info = path.stat()
        entries[str(path.relative_to(directory))] = (info.st_size, info.st_mtime_ns)
    return entries


def _fleet(
    tmp_path: Path,
    host_ids: list[str],
    *,
    synced: list[str],
    busy_joins: dict[str, int] | None = None,
    unreachable: Sequence[str] = (),
) -> FakeFleet:
    """Fake hosts, those in ``synced`` holding the store and the others with an empty file tree.

    The check of the files of a host in ``unreachable`` fails with a connection error. The file trees are dated 0 once
    they are set up, which is what ``_file_trees`` needs to see a change.
    """
    fleet = FakeFleet(tmp_path, host_ids, MANIFEST, busy_joins=busy_joins, unreachable=unreachable)
    for host_id in synced:
        fleet.sync(host_id)
    for host in fleet.hosts.values():
        _backdate(host.root)
    return fleet


def _file_trees(fleet: FakeFleet) -> dict[str, dict[str, tuple[int, int]]]:
    """A snapshot of the file tree of each host."""
    return {host_id: _snapshot(host.root) for host_id, host in fleet.hosts.items()}


def _run(fleet: FakeFleet, inference_args: InferenceArgs | None = None) -> None:
    """Run the test through the single-core harness, which passes the orchestrator no golden for the outputs."""
    framework = UnitTestFramework(
        fleet.orchestrator, kernel_with_stored_weight, _inputs, reference_that_must_not_run, _output_shapes
    )
    # Fake hosts render commands but produce no outputs to compare.
    framework.run_test(
        None,
        CompilerArgs(platform_target=Platforms.TRN2),
        inference_args=inference_args or InferenceArgs(enable_determinism_check=False),
    )


def test_store_on_second_host_runs_with_validation_skipped(tmp_path):
    fleet = _fleet(tmp_path, ["h1", "h2"], synced=["h2"])
    record, collector = fleet.record, fleet.collector
    file_trees = _file_trees(fleet)

    _run(fleet, InferenceArgs(enable_determinism_check=False, hold_budget_seconds=HOLD_BUDGET_SECONDS))

    # The first host lacks the store, so the test gives it up before it takes a place in the queue or uploads anything.
    # The host is healthy and stays in the pool.
    assert fleet.journal == [
        ("h1", "check_files"),
        ("h2", "check_files"),
        ("h2", "soft_join_queue"),
        ("h2", "prepare_host"),
        ("h2", "execute_inference"),
    ]
    assert fleet.rows() == {"h1": (True, 0), "h2": (True, 0)}
    # The input that the framework generated is written for upload. The weights are not written: the command names their
    # file on the host, by its absolute path.
    assert (fleet.work_directory / "inp-x-000.bin").read_bytes() == X.tobytes()
    assert not (fleet.work_directory / "inp-w-000.bin").exists()
    serving = fleet.hosts["h2"]
    (command,) = serving.commands
    assert f"x inp-x-000.bin w {record.host_dir}/rank000/w.bin" in command
    # The hold budget that the test declares is the one the host that serves it is given: its place in the queue is
    # quoted for it, its cores are locked for it, and the request that carries the command holds it.
    (request,) = serving.requests
    assert request.hold_budget.effective_seconds == HOLD_BUDGET_SECONDS
    assert serving.join_budgets == serving.lock_budgets == [HOLD_BUDGET_SECONDS]
    assert collector.get_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == HOLD_BUDGET_SECONDS
    # Without a golden to compare with, validation records that it was skipped.
    assert collector.get_metric(MetricName.IS_VALIDATION_SKIPPED) == 1
    assert collector.dimensions[MetricName.FETCHED_WEIGHT_ID] == record.store_id
    assert collector.dimensions["Status"] == exceptions.TestStatus.SUCCESS.value
    assert datapoints(collector, MetricName.FETCHED_WEIGHT_HOST_ROTATION_COUNT) == [1.0]
    # The manifest was read once. The presence check ran on two hosts and recorded one time, summed over both. A phase
    # that did not run would read -1.
    for name in (MetricName.FETCHED_WEIGHT_MANIFEST_TIME, MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME):
        (seconds,) = datapoints(collector, name)
        assert seconds >= 0, name
    # The results keep a metric's first data point. The first host was given up before the timed part of the run, so the
    # inference time reported is that of the host that served the test.
    for name in (MetricName.INFERENCE_TIME_TOTAL, MetricName.HOST_ARCH_VALIDATION_TIME):
        assert len(datapoints(collector, name)) == 1, f"{name} is timed for the serving host alone"
    # The framework only reads the files of a store.
    assert _file_trees(fleet) == file_trees


def test_store_missing_everywhere_fails_with_the_final_error(tmp_path):
    fleet = _fleet(tmp_path, ["h1", "h2"], synced=[])

    with pytest.raises(exceptions.FetchedWeightUnavailableError) as raised:
        _run(fleet)

    lines = str(raised.value).splitlines()
    record = fleet.record
    assert record.label in lines[0]
    for host_id in ("h1", "h2"):
        (line,) = [line for line in lines if line.startswith(f"  - {host_id}: ")]
        assert f"{record.host_dir}/manifest.json (missing)" in line
        assert f"{record.host_dir}/rank000/w.bin (missing)" in line
    # Each host was tried once. Neither took a place in the queue, and neither was marked unavailable.
    assert fleet.journal == [("h1", "check_files"), ("h2", "check_files")]
    assert fleet.rows() == {"h1": (True, 0), "h2": (True, 0)}
    assert fleet.collector.dimensions["Status"] == exceptions.TestStatus.INFERENCE_FAILURE.value
    # No attempt reached the timed part of the run, so the metrics report it as a phase that did not run.
    for name in (MetricName.INFERENCE_TIME_TOTAL, MetricName.HOST_ARCH_VALIDATION_TIME):
        assert datapoints(fleet.collector, name) == [-1.0], name


def test_host_whose_file_check_times_out_is_marked_unavailable_and_the_test_runs_on_the_next_host(tmp_path):
    """A check that does not finish in time raises a connection error, as one that cannot reach the host does. The
    host holds the store here, so it is the failed check that gives it up, not a finding."""
    fleet = _fleet(tmp_path, ["h1", "h2"], synced=["h1", "h2"], unreachable=["h1"])

    _run(fleet)

    assert fleet.journal == [
        ("h1", "check_files"),
        ("h2", "check_files"),
        ("h2", "soft_join_queue"),
        ("h2", "prepare_host"),
        ("h2", "execute_inference"),
    ]
    # The failed host is out of the pool, and its claim is released. The other host served the test.
    assert fleet.rows() == {"h1": (False, 0), "h2": (True, 0)}
    assert fleet.collector.dimensions["Status"] == exceptions.TestStatus.SUCCESS.value
    assert datapoints(fleet.collector, MetricName.FETCHED_WEIGHT_HOST_ROTATION_COUNT) == [], "the store was not missing"


def test_an_interrupted_presence_check_releases_its_claim(tmp_path, monkeypatch):
    """An interrupt that arrives while a host is checked ends the run. The claim is released, and the host stays in the
    pool, since an interrupt is not a failure of the host."""
    fleet = _fleet(tmp_path, ["h1", "h2"], synced=["h1", "h2"])

    def interrupted(expected):
        fleet.journal.append(("h1", "check_files"))
        raise KeyboardInterrupt

    monkeypatch.setattr(fleet.hosts["h1"], "check_files", interrupted)

    with pytest.raises(KeyboardInterrupt):
        _run(fleet)

    assert fleet.journal == [("h1", "check_files")], "nothing follows the interrupt, and no other host is tried"
    assert fleet.rows() == {"h1": (True, 0), "h2": (True, 0)}


def test_busy_fallback_never_retries_the_host_without_the_store(tmp_path, no_backoff):
    """The only host that holds the store has a busy queue, and the two hosts that lack it are idle. The claim falls
    back to the busy host. It does not fall back to a host that lacks the store, however idle that host is."""
    fleet = _fleet(tmp_path, ["h1", "h2", "h3"], synced=["h2"], busy_joins={"h2": 1})

    _run(fleet)

    assert fleet.journal == [
        ("h1", "check_files"),  # lacks the store
        ("h2", "check_files"),
        ("h2", "soft_join_queue"),  # busy
        ("h3", "check_files"),  # lacks the store, and is the one host not yet found busy
        ("h2", "check_files"),
        ("h2", "soft_join_queue"),
        ("h2", "prepare_host"),
        ("h2", "execute_inference"),
    ]
    assert fleet.rows() == {"h1": (True, 0), "h2": (True, 0), "h3": (True, 0)}
