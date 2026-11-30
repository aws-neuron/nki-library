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
"""Summary Parquet metrics: same formulas, per-capture selection, and failure handling."""

import json

import pandas as pd
import pytest

from ..utils.metrics_collector import MetricName, MetricsCollector
from ..utils.profiler_tables import ProfileTableError, read_profile_summary

_SUMMARY = {
    "total_time": 1e-3,
    "total_exec_time": 8e-4,
    # Active work's wall-clock span is NOT the union of active engine intervals.
    "total_active_time": 2e-4,
    "mbu_estimated_percent": 0.375,
    "adjusted_hardware_flops": 100_000_000,
    "adjusted_transpose_flops": 20_000_000,
}


def _write_summary(directory, summary=None, *, filename="Summary.parquet"):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([_SUMMARY if summary is None else summary]).to_parquet(directory / filename, index=False)


@pytest.fixture
def collector():
    collector = MetricsCollector()
    collector.start_test()
    collector.add_dimension({"LNCCores": "2"})
    return collector


@pytest.mark.parametrize("target", ["trn2", "trn3_a0"])
@pytest.mark.parametrize("filename", ["Summary.parquet", "Summary_3.parquet"])
def test_summary_metrics_match_legacy_formulas(tmp_path, collector, target, filename):
    _write_summary(tmp_path / "profiler_db", filename=filename)
    # Old artifacts are not a fallback or a source of extra samples.
    (tmp_path / "ntff.json").write_text(json.dumps({"old": {"total_time": 99, "total_exec_time": 99}}))

    collector._parse_profile_summaries(tmp_path, target)

    assert collector.get_metric(MetricName.INFERENCE_TIME) == pytest.approx(1e-3)
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME) == pytest.approx(8e-4)
    assert collector.get_metric(MetricName.MBU_ESTIMATED_PERCENT) == 37.5
    expected_mfu = (100_000_000 - 20_000_000) / (2 * 128 * 128 * 2.4e9 * 1e-3 * 2) * 100
    assert collector.get_metric(MetricName.PROFILER_MFU) == pytest.approx(expected_mfu)
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME_SAMPLES) == 1


def test_capture_order_and_iqr_filtering(tmp_path, collector):
    # Capture suffixes and table-shard suffixes are independent. Capture 10 is last.
    for i, active in zip([0, 2, 3, 9, 10], [1, 1, 1, 1, 100], strict=True):
        _write_summary(
            tmp_path / f"profiler_db_{i}",
            {**_SUMMARY, "total_time": i + 1, "total_exec_time": active},
            filename="Summary_7.parquet",
        )
    _write_summary(tmp_path / "profiler_db_backup", {**_SUMMARY, "total_time": 1000})
    collector._parse_profile_summaries(tmp_path, "trn2")
    assert collector.get_metric(MetricName.INFERENCE_TIME) == 11
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME) == 1
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME_SAMPLES) == 5
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME_OUTLIERS) == 1
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME_QCD) == 0


@pytest.mark.parametrize("failure", ["missing", "corrupt", "empty", "multiple"])
@pytest.mark.parametrize("timer_duration", [None, 2.5])
def test_failed_last_capture_does_not_select_earlier_summary(tmp_path, collector, failure, timer_duration):
    if timer_duration is not None:
        collector.record_timer(MetricName.INFERENCE_TIME, timer_duration)
    _write_summary(tmp_path / "profiler_db_0")
    last = tmp_path / "profiler_db_1"
    last.mkdir()
    if failure == "corrupt":
        (last / "Summary.parquet").write_bytes(b"not parquet")
    elif failure in ("empty", "multiple"):
        pd.DataFrame([_SUMMARY] * (0 if failure == "empty" else 2)).to_parquet(last / "Summary.parquet")
    collector._parse_profile_summaries(tmp_path, "trn2")
    assert collector.get_metric(MetricName.INFERENCE_TIME) == (timer_duration if timer_duration is not None else -1)
    for name in (MetricName.MBU_ESTIMATED_PERCENT, MetricName.PROFILER_MFU):
        assert collector.get_metric(name) == -1
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME) == pytest.approx(8e-4)
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME_SAMPLES) == 1


def test_disabled_profiling_preserves_inference_timer(tmp_path, collector):
    collector.record_timer(MetricName.INFERENCE_TIME, 2.5)
    (tmp_path / "info.json").write_text('{"num_tpb": 2}')
    collector.parse_artifacts(str(tmp_path), "infer_result", "trn2")

    assert collector.get_metric(MetricName.INFERENCE_TIME) == 2.5
    context = collector.get_finalized_metrics_context()
    assert context is not None
    assert context.metrics[MetricName.INFERENCE_TIME].values == [2.5]
    for name in (MetricName.MBU_ESTIMATED_PERCENT, MetricName.PROFILER_MFU, MetricName.ACTIVE_INFERENCE_TIME):
        assert collector.get_metric(name) == -1


@pytest.mark.parametrize("total_time", ["missing", None, 0.0, -1.0, float("nan"), float("inf")])
def test_invalid_profile_duration_preserves_timer_but_does_not_use_it_for_mfu(tmp_path, collector, total_time):
    summary = {**_SUMMARY, "total_time": total_time}
    if total_time == "missing":
        del summary["total_time"]
    _write_summary(tmp_path / "profiler_db", summary)
    collector.record_timer(MetricName.INFERENCE_TIME, 2.5)

    collector._parse_profile_summaries(tmp_path, "trn2")

    assert collector.get_metric(MetricName.INFERENCE_TIME) == 2.5
    assert collector.get_metric(MetricName.PROFILER_MFU) == -1
    assert collector.get_metric(MetricName.MBU_ESTIMATED_PERCENT) == 37.5
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME) == pytest.approx(8e-4)


def test_disabled_profiling_has_sentinel_metrics(tmp_path, collector):
    collector._parse_profile_summaries(tmp_path, "trn2")
    for name in (
        MetricName.INFERENCE_TIME,
        MetricName.MBU_ESTIMATED_PERCENT,
        MetricName.PROFILER_MFU,
        MetricName.ACTIVE_INFERENCE_TIME,
    ):
        assert collector.get_metric(name) == -1
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME_SAMPLES) is None


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1.0])
def test_invalid_fields_do_not_emit_nonfinite_metrics(tmp_path, collector, value):
    _write_summary(
        tmp_path / "profiler_db",
        {**_SUMMARY, "total_time": value, "total_exec_time": value, "mbu_estimated_percent": value},
    )
    collector._parse_profile_summaries(tmp_path, "trn2")
    for name in (
        MetricName.INFERENCE_TIME,
        MetricName.ACTIVE_INFERENCE_TIME,
        MetricName.MBU_ESTIMATED_PERCENT,
        MetricName.PROFILER_MFU,
    ):
        assert collector.get_metric(name) == -1


def test_no_tensor_engine_work_is_zero_mfu_and_zero_mbu_is_valid(tmp_path, collector):
    _write_summary(
        tmp_path / "profiler_db",
        {**_SUMMARY, "adjusted_hardware_flops": None, "adjusted_transpose_flops": None, "mbu_estimated_percent": 0},
    )
    collector._parse_profile_summaries(tmp_path, "trn2")
    assert collector.get_metric(MetricName.PROFILER_MFU) == 0
    assert collector.get_metric(MetricName.MBU_ESTIMATED_PERCENT) == 0


def test_missing_active_time_does_not_use_total_active_time(tmp_path, collector):
    _write_summary(tmp_path / "profiler_db", {k: v for k, v in _SUMMARY.items() if k != "total_exec_time"})
    collector._parse_profile_summaries(tmp_path, "trn2")
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME) == -1
    assert collector.get_metric(MetricName.INFERENCE_TIME) == pytest.approx(1e-3)


def test_summary_preserves_int64_and_normalizes_nulls(tmp_path):
    large_flops = 2**60 + 1
    _write_summary(tmp_path, {**_SUMMARY, "adjusted_hardware_flops": large_flops, "mbu_estimated_percent": None})
    summary = read_profile_summary(tmp_path)
    assert summary["adjusted_hardware_flops"] == large_flops
    assert isinstance(summary["adjusted_hardware_flops"], int)
    assert summary["mbu_estimated_percent"] is None


@pytest.mark.parametrize("rows", [0, 2])
def test_summary_requires_one_row(tmp_path, rows):
    pd.DataFrame([_SUMMARY] * rows).to_parquet(tmp_path / "Summary.parquet")
    with pytest.raises(ProfileTableError, match="Expected one Summary row"):
        read_profile_summary(tmp_path)


def test_parse_artifacts_keeps_show_session_metrics(tmp_path, collector):
    collector.record_timer(MetricName.INFERENCE_TIME, 2.5)
    (tmp_path / "info.json").write_text('{"num_tpb": 2}')
    infer = tmp_path / "infer_result"
    _write_summary(infer / "profiler_db")
    (infer / "show_session_0.json").write_text(
        json.dumps(
            {"NeffNodes": [{"NodeInfo": {"Graphs": [{"NC": 0, "CycleCount": 100}, {"NC": 1, "CycleCount": 200}]}}]}
        )
    )
    (infer / "log-infer.txt").write_text(
        "NEURON_PROFILE_CAPTURE_TIME: 1.2\nNEURON_PROFILE_SHOW_TIME_RUN_0: 0.1\n"
        "PROFILE_PARQUET_GENERATION_TIME_RUN_0: 2.3\n"
    )
    collector.parse_artifacts(str(tmp_path), "infer_result", "trn2")
    assert collector.get_metric(MetricName.TPB_SG_CYCLES_SUM) == 200
    assert collector.get_metric(MetricName.PROFILE_PARQUET_GENERATION_TIME) == 2.3
    assert collector.get_metric(MetricName.NEURON_PROFILE_SHOW_TIME) == 0.1
    assert collector.get_metric(MetricName.INFERENCE_TIME) == pytest.approx(1e-3)
