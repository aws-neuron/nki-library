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
"""Unit tests for QoR collector."""

import csv
import fcntl
import json
import tempfile
from pathlib import Path

from ..utils import qor_collector
from ..utils.qor_collector import DIMENSION_FIELDS, QOR_METRICS, collect_qor_from_test_dir


def test_qor_collector_from_metrics_json():
    """Test QoR collection from metrics JSON file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_dir = Path(tmpdir) / "test_output" / "test_example"
        metrics_dir = test_dir / "metrics"
        metrics_dir.mkdir(parents=True)

        # Create metrics JSON (as produced by --metric-output)
        metrics_data = {
            "TestName": "test_example",
            "TpbSgCyclesSum": 12345.0,
            "MbuEstimatedPercent": 75.5,
            "ProfilerMFU": 0.5,
            "InferenceTime": 0.001,
        }
        with open(metrics_dir / "test_example_01-01_00-00-00-UTC.json", "w") as f:
            json.dump(metrics_data, f)

        qor_dir = Path(tmpdir) / "qor_output"
        result = collect_qor_from_test_dir(str(test_dir), str(qor_dir))

        assert result is True

        csv_files = list(qor_dir.glob("*.csv"))
        assert len(csv_files) == 1

        with open(csv_files[0], "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 1
        assert rows[0]["TestName"] == "test_example"
        assert float(rows[0]["TpbSgCyclesSum"]) == 12345.0
        assert float(rows[0]["MbuEstimatedPercent"]) == 75.5
        assert float(rows[0]["ProfilerMFU"]) == 0.5
        assert float(rows[0]["InferenceTime"]) == 0.001


def test_qor_collector_no_metrics_dir():
    """Test QoR collector with no metrics directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_dir = Path(tmpdir) / "test_output" / "test_empty"
        test_dir.mkdir(parents=True)

        qor_dir = Path(tmpdir) / "qor"
        result = collect_qor_from_test_dir(str(test_dir), str(qor_dir))

        assert result is False
        assert not qor_dir.exists()


def test_header_written_once_when_another_worker_wrote_after_open(tmp_path, monkeypatch):
    """xdist workers share one qor_data_<session>.csv. Worker B opens it (empty) for append,
    worker A then takes the lock and writes the header and its row, and B, once it has the
    lock, must see A's write and append only its row."""
    path = tmp_path / "qor_data_S.csv"
    b_handle = open(path, "a", newline="")  # worker B: open() done, lock not yet taken

    qor_collector._append_qor_record({"TestName": "test_a"}, str(tmp_path), "S")  # worker A
    monkeypatch.setattr(qor_collector, "open", lambda *args, **kwargs: b_handle, raising=False)
    qor_collector._append_qor_record({"TestName": "test_b"}, str(tmp_path), "S")  # worker B resumes
    monkeypatch.undo()

    lines = path.read_text().splitlines()
    assert lines[0] == ",".join(DIMENSION_FIELDS + QOR_METRICS)
    assert lines.count(lines[0]) == 1
    with open(path, newline="") as f:
        assert [row["TestName"] for row in csv.DictReader(f)] == ["test_a", "test_b"]


def test_header_written_once_when_another_worker_appends_inside_the_unlock(tmp_path, monkeypatch):
    """Worker A releases the lock before its `with` block closes the handle. Worker B takes
    the lock in that window (here: runs inside A's LOCK_UN) and must already see A's header
    and row on disk, so A has to flush before unlocking."""
    real_flock = fcntl.flock
    b_ran = []

    def flock(fd, operation):
        real_flock(fd, operation)
        if operation == fcntl.LOCK_UN and not b_ran:
            b_ran.append(True)  # worker A has unlocked but not yet closed its handle
            qor_collector._append_qor_record({"TestName": "test_b"}, str(tmp_path), "S")  # worker B

    monkeypatch.setattr(qor_collector.fcntl, "flock", flock)
    qor_collector._append_qor_record({"TestName": "test_a"}, str(tmp_path), "S")  # worker A
    monkeypatch.undo()

    assert b_ran
    path = tmp_path / "qor_data_S.csv"
    lines = path.read_text().splitlines()
    assert lines.count(",".join(DIMENSION_FIELDS + QOR_METRICS)) == 1
    with open(path, newline="") as f:
        assert [row["TestName"] for row in csv.DictReader(f)] == ["test_a", "test_b"]


def test_csv_write_failure_is_not_reported_as_a_parse_failure(tmp_path, monkeypatch, caplog):
    test_dir = tmp_path / "test_example"
    (test_dir / "metrics").mkdir(parents=True)
    (test_dir / "metrics" / "m.json").write_text(json.dumps({"TestName": "test_example"}))

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(qor_collector, "_append_qor_record", fail)

    assert collect_qor_from_test_dir(str(test_dir), str(tmp_path / "qor")) is False
    assert "Failed to append the QoR record" in caplog.text
    assert "disk full" in caplog.text
    assert "Failed to parse" not in caplog.text
