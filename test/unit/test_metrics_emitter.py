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
"""
Unit tests for metrics_emitter module.
"""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aws_embedded_metrics.logger.metrics_context import MetricsContext

from ..utils.metrics_collector import MetricName, MetricsCollector
from ..utils.metrics_emitter import MetricsEmitter, OutputMode
from ..utils.param_extractor import extract_pytest_params, normalize_param_names


class TestMetricsEmitter:
    """Test MetricsEmitter functionality."""

    def test_file_mode_creates_metrics_files(self):
        """File mode: Metrics files created in local directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.set_namespace("NeuronCompiler")

            emitter = MetricsEmitter(
                output_mode=OutputMode.FILE,
            )

            # Create MetricsContext and add metric
            context = MetricsContext.empty()
            context.namespace = "NeuronCompiler"
            context.set_dimensions([{"TestName": "test_foo", "Target": "trn2"}])
            context.put_metric(MetricName.COMPILATION_TIME, 5.234, "Seconds")

            # Emit directly
            emitter._emit_metrics_context(context, tmpdir)

            # Verify file created
            files = list(Path(tmpdir).joinpath('metrics').glob("*.json"))
            assert len(files) == 1

            # Verify file content
            with open(files[0], "r") as f:
                data = json.load(f)

            assert "_aws" in data
            assert data["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "NeuronCompiler"
            assert data[MetricName.COMPILATION_TIME] == 5.234
            assert data["TestName"] == "test_foo"
            assert data["Target"] == "trn2"

    def test_batch_metrics(self):
        """Test recording multiple metrics in a batch."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.set_namespace("NeuronCompiler")

            emitter = MetricsEmitter(
                output_mode=OutputMode.FILE,
            )

            # Create MetricsContext with multiple metrics
            context = MetricsContext.empty()
            context.namespace = "NeuronCompiler"
            context.set_dimensions([{"TestName": "test_foo"}])
            context.put_metric(MetricName.COMPILATION_TIME, 5.234, "Seconds")
            context.put_metric(MetricName.MBU_ESTIMATED_PERCENT, 78.5, "Percent")

            # Emit
            emitter._emit_metrics_context(context, tmpdir)

            # Verify single file created with both metrics
            files = list(Path(tmpdir).joinpath('metrics').glob("*.json"))
            assert len(files) == 1

            with open(files[0], "r") as f:
                data = json.load(f)

            # Both metrics should be present
            assert data[MetricName.COMPILATION_TIME] == 5.234
            assert data[MetricName.MBU_ESTIMATED_PERCENT] == 78.5

            # Check EMF structure
            metrics = data["_aws"]["CloudWatchMetrics"][0]["Metrics"]
            metric_names = [m["Name"] for m in metrics]
            assert MetricName.COMPILATION_TIME in metric_names
            assert MetricName.MBU_ESTIMATED_PERCENT in metric_names

    def test_emf_format_structure(self):
        """Verify EMF (Embedded Metric Format) structure is correct."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.set_namespace("NeuronCompiler")

            emitter = MetricsEmitter(
                output_mode=OutputMode.FILE,
            )

            # Create MetricsContext
            context = MetricsContext.empty()
            context.namespace = "NeuronCompiler"
            context.set_dimensions([{"KernelName": "rmsnorm", "Platform": "trn2"}])
            context.put_metric("Latency", 123.45, "Milliseconds")

            # Emit
            emitter._emit_metrics_context(context, tmpdir)

            files = list(Path(tmpdir).joinpath('metrics').glob("*.json"))
            with open(files[0], "r") as f:
                data = json.load(f)

            # Verify EMF structure
            assert "_aws" in data
            assert "Timestamp" in data["_aws"]
            assert "CloudWatchMetrics" in data["_aws"]

            cw_metrics = data["_aws"]["CloudWatchMetrics"][0]
            assert cw_metrics["Namespace"] == "NeuronCompiler"
            assert len(cw_metrics["Dimensions"]) == 1
            assert set(cw_metrics["Dimensions"][0]) == {"KernelName", "Platform"}

            # Verify metric definition
            assert len(cw_metrics["Metrics"]) == 1
            assert cw_metrics["Metrics"][0]["Name"] == "Latency"
            assert cw_metrics["Metrics"][0]["Unit"] == "Milliseconds"

            # Verify dimension values
            assert data["KernelName"] == "rmsnorm"
            assert data["Platform"] == "trn2"

            # Verify metric value
            assert data["Latency"] == 123.45

    def test_custom_namespace(self):
        """Test custom CloudWatch namespace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.set_namespace("CustomNamespace")

            emitter = MetricsEmitter(
                output_mode=OutputMode.FILE,
            )

            # Create MetricsContext
            context = MetricsContext.empty()
            context.namespace = "CustomNamespace"
            context.put_metric("TestMetric", 42.0, "None")

            # Emit
            emitter._emit_metrics_context(context, tmpdir)

            files = list(Path(tmpdir).joinpath('metrics').glob("*.json"))
            with open(files[0], "r") as f:
                data = json.load(f)

            assert data["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "CustomNamespace"

    def test_kernel_param_with_nested_object_emits_without_failure(self):
        """A complex object nested in a kernel-param container emits without failure.

        Drives the real params -> collector -> emitter chain; a raw nested object
        would fail json.dumps in the emitter and drop every metric for the test.
        """

        @dataclass(frozen=True)
        class _Clamp:
            lo: float | None = None
            hi: float | None = None

            def __repr__(self):
                return f"clamp_{self.lo}_{self.hi}"

        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.set_namespace("NeuronCompiler")
            collector.start_test()
            collector.add_dimension({"TestName": "test_nested_param", "Target": "trn3_a0"})
            collector.set_output_dir(tmpdir)

            raw_params = {"feature_kwargs": {"clamp_limits": _Clamp(-0.5, 0.5)}, "hidden": 4096}
            collector.set_kernel_params(normalize_param_names(extract_pytest_params(raw_params)))
            collector.record_metric(MetricName.COMPILATION_TIME, 1.23, "Seconds")

            MetricsEmitter(output_mode=OutputMode.FILE).emit(collector)

            files = list(Path(tmpdir).joinpath("metrics").glob("*.json"))
            assert len(files) == 1, "emitter dropped the metrics (nested object not serialized)"
            with open(files[0], "r") as f:
                data = json.load(f)
            assert data["hidden"] == 4096
            assert "clamp" in data["feature_kwargs"]


def _emit_record(collector: MetricsCollector, tmpdir: str) -> dict | None:
    """Emit `collector` in file mode and return the one record written, or None if none was."""
    collector.set_namespace("NeuronCompiler")
    collector.set_output_dir(tmpdir)
    collector.start_test()
    MetricsEmitter(output_mode=OutputMode.FILE).emit(collector)
    files = list(Path(tmpdir).joinpath("metrics").glob("*.json"))
    if len(files) != 1:
        return None
    with open(files[0], "r") as f:
        return json.load(f)


class TestRecordsTheQoRFoldNeeds:
    """The QoR CSV is folded from the emitted record, so anything that makes emit raise loses it."""

    def test_numpy_float32_metric_is_emitted_as_a_float(self):
        """NumPy 2 keeps the validation accuracy float32; json.dumps rejects np.float32."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.add_dimension({"TestName": "test_float32"})
            # Typed float, but callers hand it numpy scalars that the annotation does not catch.
            collector.record_metric(MetricName.ACCURACY_HW, np.float32(0.00125), "None")  # ty: ignore[invalid-argument-type]

            record = _emit_record(collector, tmpdir)

            assert record is not None
            assert record[MetricName.ACCURACY_HW] == float(np.float32(0.00125))

    def test_numpy_int_metric_stays_an_int(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.add_dimension({"TestName": "test_int64"})
            collector.record_metric("RetryCount", np.int64(7), "Count")  # ty: ignore[invalid-argument-type]

            record = _emit_record(collector, tmpdir)

            assert record is not None
            assert record["RetryCount"] == 7
            assert type(record["RetryCount"]) is int

    def test_empty_dimension_is_written_as_unknown_and_the_record_still_emitted(self):
        """neuron-ls --output-format json without a per-device instance_type gave InstanceType=''."""
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = MetricsCollector()
            collector.add_dimension({"TestName": "test_empty_dim", MetricName.INSTANCE_TYPE: ""})
            collector.record_metric(MetricName.ACTIVE_INFERENCE_TIME, 9.1e-05, "Seconds")

            record = _emit_record(collector, tmpdir)

            assert record is not None
            assert record[MetricName.ACTIVE_INFERENCE_TIME] == 9.1e-05
            # The dimension set stays the same, so the record lands in the same CloudWatch series.
            assert record["_aws"]["CloudWatchMetrics"][0]["Dimensions"] == [["TestName", MetricName.INSTANCE_TYPE]]
            assert record[MetricName.INSTANCE_TYPE] == "unknown"
