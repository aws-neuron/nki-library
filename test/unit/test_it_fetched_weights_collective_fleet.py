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
"""Integration tests of a two-rank collective test bound to a fetched-weight store, from the harness to a fleet of fake
hosts.

The collective harness runs on a real orchestrator in the compile-and-infer mode. The orchestrator claims an inference
host from a real host manager over a real host-state file. The hosts are fakes with a file tree of their own: the check
of the store's files runs the real file-presence function on that tree, and a host that was never synced has an empty
one. The store holds one file of the weights for each rank. Compilation is replaced by a step that does nothing. A host
takes an inference request as any host does, but its cores are free and it runs no capture; it keeps the capture
command that it renders for the request.
"""

import logging
from typing import Any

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
from test.utils.common_dataclasses import CompilerArgs, InferenceArgs, Platforms
from test.utils.fetched_weights import clear_manifest_cache
from test.utils.metrics_collector import MetricName
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

# A defect in the retry loop would make it claim the same host forever, so a test that is stuck there fails instead.
pytestmark = [pytest.mark.usefixtures("controller_environment"), pytest.mark.timeout(30)]

RANKS = 2
# A store of two ranks with one output, the kernel argument ``w``: bfloat16 with shape (2, 3), in ``rank000/w.bin`` and
# ``rank001/w.bin``. Each file is the 12 bytes of one rank's piece.
MANIFEST = manifest_dict(rank_count=RANKS)
FILE_BYTES = {entry["rank"]: entry["bytes"] for entry in MANIFEST["files"]}


@pytest.fixture(autouse=True)
def _isolated_session(monkeypatch):
    """Start every test with no cached manifest and no option set by the environment, and compile nothing."""
    isolate_session(monkeypatch, compile_nothing=True)
    yield
    clear_manifest_cache()


def _x(rank: int) -> np.ndarray:
    """The input that the framework generates for ``rank``. It differs from rank to rank, and no rank's is all zeros."""
    return np.full((4,), rank + 1, np.float32)


def _inputs_of_rank(*, rank_id: int) -> dict[str, Any]:
    """The arguments of ``rank_id``: an input of its own, and an array with no memory behind it for the weights."""
    return {"x": _x(rank_id), "w": stand_in(ml_dtypes.bfloat16, (2, 3))}


def _run(fleet: FakeFleet) -> None:
    """Run the test through the collective harness, which computes no golden for the outputs."""
    framework = CollectiveUnitTestFramework(
        fleet.orchestrator,
        kernel_with_stored_weight,
        reference_that_must_not_run,
        _inputs_of_rank,
        RANKS,
        check_unused_params=False,
    )
    # Fake hosts render commands but produce no outputs to compare.
    framework.run_test(
        None,
        CompilerArgs(platform_target=Platforms.TRN2),
        output_keys=["y"],
        inference_args=InferenceArgs(collective_ranks=RANKS, enable_determinism_check=False),
    )


def test_per_rank_file_points_each_rank_at_its_store_files(tmp_path):
    fleet = FakeFleet(tmp_path, ["h1"], MANIFEST)
    fleet.sync("h1")
    host_dir = fleet.record.host_dir

    _run(fleet)

    # The host is asked about the manifest and the files of both ranks.
    (expected,) = fleet.hosts["h1"].checks
    assert [(file.path, file.bytes) for file in expected] == [
        (f"{host_dir}/manifest.json", None),
        (f"{host_dir}/rank000/w.bin", FILE_BYTES[0]),
        (f"{host_dir}/rank001/w.bin", FILE_BYTES[1]),
    ]
    # The framework writes the input that it generated for each rank and not the weights. Line r of the file that the
    # command's --multi-input option names gives rank r its own input, by file name in the work directory, and its own
    # file of the store, by absolute path on the host.
    work = fleet.work_directory
    assert sorted(path.name for path in work.glob("inp-*")) == ["inp-x-rank0.bin", "inp-x-rank1.bin"]
    for rank in range(RANKS):
        assert (work / f"inp-x-rank{rank}.bin").read_bytes() == _x(rank).tobytes()
    assert (work / "2rank_inputs.txt").read_text().splitlines() == [
        f"x inp-x-rank0.bin w {host_dir}/rank000/w.bin",
        f"x inp-x-rank1.bin w {host_dir}/rank001/w.bin",
    ]
    (command,) = fleet.hosts["h1"].commands
    assert "--multi-input 2rank_inputs.txt" in command
    # Without a golden to compare with, validation records that it was skipped. The reference raises if it runs.
    assert fleet.collector.get_metric(MetricName.IS_VALIDATION_SKIPPED) == 1


def test_partial_copy_on_one_host_rotates(tmp_path, caplog):
    fleet = FakeFleet(tmp_path, ["h1", "h2"], MANIFEST)
    # The first host holds the manifest and the whole file of rank 0, but only half of the file of rank 1, as it does
    # while it is being synced. The second host holds the whole store.
    partial_bytes = FILE_BYTES[1] // 2
    (fleet.sync("h1") / "rank001" / "w.bin").write_bytes(bytes(partial_bytes))
    fleet.sync("h2")
    host_dir = fleet.record.host_dir

    with caplog.at_level(logging.WARNING):
        _run(fleet)

    # The first host is given up as soon as it is checked, before the test takes a place in its queue or uploads
    # anything, and the test runs on the second host. The cores claimed on the first host are released, and it stays in
    # the pool.
    assert fleet.journal == [
        ("h1", "check_files"),
        ("h2", "check_files"),
        ("h2", "soft_join_queue"),
        ("h2", "prepare_host"),
        ("h2", "execute_inference"),
    ]
    assert fleet.rows() == {"h1": (True, 0), "h2": (True, 0)}
    # The rotation is counted once, and the file check records its time once, summed over the two hosts.
    assert datapoints(fleet.collector, MetricName.FETCHED_WEIGHT_HOST_ROTATION_COUNT) == [1.0]
    assert len(datapoints(fleet.collector, MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME)) == 1
    # The only finding on the first host is the half of the file of rank 1 that it holds.
    finding = f"{host_dir}/rank001/w.bin ({partial_bytes} bytes, expected {FILE_BYTES[1]})"
    assert f"h1: 1 missing or wrong-size file(s): {finding}" in caplog.text
