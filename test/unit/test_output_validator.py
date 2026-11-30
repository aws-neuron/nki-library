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
"""Unit tests for output validator and terminal visualizer."""

import os
import re
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest
import torch

from ..utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    PerRankLazyGoldenGenerator,
    Platforms,
    ValidationArgs,
)
from ..utils.metrics_collector import MetricName, NoopMetricsCollector
from ..utils.output_validator import OutputValidator
from ..utils.rng import NKITestsRNG
from ..utils.tensor_histogram import TensorHistogram

# No per-test reset(): these tests only smoke-check the validator and never assert on
# RNG values, so cross-test draw order is irrelevant. Add a reset() before any draw that
# a future value assertion would depend on.
_rng = NKITestsRNG()


class TestTensorHistogram:
    """Test cases for TensorHistogram."""

    def test_visualizer_initialization(self):
        """Test that visualizer initializes with correct defaults."""
        viz = TensorHistogram()
        assert viz.histogram_width == 120
        assert viz.num_bins == 100

    def test_visualizer_custom_params(self):
        """Test that visualizer accepts custom parameters."""
        viz = TensorHistogram(histogram_width=80, num_bins=20)
        assert viz.histogram_width == 80
        assert viz.num_bins == 20

    def test_print_histogram_with_valid_data(self):
        """Test histogram printing with valid data."""
        viz = TensorHistogram()
        data = _rng.randn(1000, dtype=torch.float32)

        # Should not raise any exceptions
        viz.print_histogram(data, "Test Histogram")

    def test_print_histogram_with_empty_data(self):
        """Test histogram printing with empty data."""
        viz = TensorHistogram()
        data = torch.tensor([])

        # Should handle empty data gracefully
        viz.print_histogram(data, "Empty Histogram")

    def test_print_histogram_with_nan_inf(self):
        """Test histogram printing with NaN and Inf values."""
        viz = TensorHistogram()
        data = torch.tensor([1.0, 2.0, float('nan'), float('inf'), float('-inf'), 3.0])

        # Should filter out NaN/Inf and plot valid data
        viz.print_histogram(data, "NaN/Inf Histogram")

    def test_print_comparison_histogram(self):
        """Test overlaid comparison histogram."""
        viz = TensorHistogram()
        actual = _rng.randn(1000, dtype=torch.float32)
        expected = actual + _rng.randn(1000, dtype=torch.float32) * 0.1

        # Should not raise any exceptions
        viz.print_comparison_histogram(actual, expected, "Comparison Test")

    def test_print_comparison_stats(self):
        """Test statistics table printing."""
        viz = TensorHistogram()
        actual = _rng.randn(100, 100, dtype=torch.float32)
        expected = actual + _rng.randn(100, 100, dtype=torch.float32) * 0.01

        # Should not raise any exceptions
        viz.print_comparison_stats(actual, expected, atol=1e-5, rtol=1e-3)

    def test_print_full_comparison_report(self):
        """Test full comparison report."""
        viz = TensorHistogram()
        actual = _rng.randn(100, 100, dtype=torch.float32)
        expected = actual + _rng.randn(100, 100, dtype=torch.float32) * 0.01

        # Should not raise any exceptions
        viz.print_full_comparison_report(actual, expected, "test_output", atol=1e-5, rtol=1e-3, passed=True)

    def test_print_to_logfile(self):
        """Test that output is written to logfile."""
        viz = TensorHistogram()
        actual = _rng.randn(100, dtype=torch.float32)
        expected = actual + _rng.randn(100, dtype=torch.float32) * 0.01

        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            logfile_path = f.name

        try:
            with open(logfile_path, 'w') as logfile:
                viz.print_full_comparison_report(
                    actual, expected, "test_output", atol=1e-5, rtol=1e-3, passed=True, logfile=logfile
                )

            # Verify logfile was written
            assert os.path.exists(logfile_path)
            with open(logfile_path, 'r') as f:
                content = f.read()
                assert len(content) > 0
                assert "COMPARISON: test_output" in content
        finally:
            if os.path.exists(logfile_path):
                os.remove(logfile_path)

    def test_print_full_comparison_report_quantile_too_large(self):
        """Test full comparison report."""
        viz = TensorHistogram()
        actual = _rng.randn(5000, 5000, dtype=torch.float32)
        expected = actual + _rng.randn(5000, 5000, dtype=torch.float32) * 0.01

        # Should not raise any exceptions
        viz.print_full_comparison_report(actual, expected, "test_output", atol=1e-5, rtol=1e-3, passed=True)


class FailingCustomValidator(CustomValidator):
    """A custom validator that always fails."""

    def validate(self, inference_output: npt.NDArray[Any]) -> bool:
        return False


class PassingCustomValidator(CustomValidator):
    """A custom validator that always passes."""

    def validate(self, inference_output: npt.NDArray[Any]) -> bool:
        return True


class TestOutputValidatorCustomValidator:
    """Tests for OutputValidator with custom validators."""

    def _create_mock_collector(self):
        """Create a mock metrics collector."""
        collector = MagicMock()
        collector.timer.return_value.__enter__ = MagicMock()
        collector.timer.return_value.__exit__ = MagicMock()
        return collector

    def test_custom_validator_failure_does_not_raise_name_error(self, tmp_path):
        """
        Test that a failing custom validator raises AssertionError, not NameError.

        This is a regression test for a bug where failing custom validators would
        cause a NameError because 'expected_output' was not defined in the custom
        validator code path, but was referenced in the error handling code.
        """
        # Create a temporary output file
        output_file = tmp_path / "test_output.bin"
        test_data = np.array([1, 2, 3], dtype=np.uint8)
        test_data.tofile(output_file)

        # Create kernel args with a failing custom validator
        kernel_args = KernelArgs(
            kernel_func=lambda: None,
            compiler_input=CompilerArgs(platform_target=Platforms.TRN2),
            collector=self._create_mock_collector(),
            validation_args=ValidationArgs(
                golden_output={
                    "test_output": CustomValidatorWithOutputTensorData(
                        validator=FailingCustomValidator,
                        output_ndarray=np.zeros(3, dtype=np.uint8),
                    )
                },
            ),
        )

        validator = OutputValidator(
            kernels_args=kernel_args,
            output_file_list=[str(output_file)],
        )

        # Create a logfile path for the test
        logfile_path = str(tmp_path / "log-validate.txt")

        # The validator should raise AssertionError for failed validation,
        # NOT NameError for undefined 'expected_output'
        try:
            validator.validate(logfile_path=logfile_path)
            raise AssertionError("Expected AssertionError to be raised")
        except AssertionError as e:
            assert "Validation failed" in str(e), f"Expected 'Validation failed' error, got: {e}"
        except NameError as e:
            raise AssertionError(f"Got NameError instead of AssertionError - this is the bug: {e}") from e

        # Verify that no golden-*.bin file was created (since custom validators
        # don't have expected_output to save)
        golden_files = list(tmp_path.glob("golden-*.bin"))
        assert len(golden_files) == 0, "No golden file should be saved for custom validators"

    def test_custom_validator_success(self, tmp_path):
        """Test that a passing custom validator completes without error."""
        # Create a temporary output file
        output_file = tmp_path / "test_output.bin"
        test_data = np.array([1, 2, 3], dtype=np.uint8)
        test_data.tofile(output_file)

        # Create kernel args with a passing custom validator
        kernel_args = KernelArgs(
            kernel_func=lambda: None,
            compiler_input=CompilerArgs(platform_target=Platforms.TRN2),
            collector=self._create_mock_collector(),
            validation_args=ValidationArgs(
                golden_output={
                    "test_output": CustomValidatorWithOutputTensorData(
                        validator=PassingCustomValidator,
                        output_ndarray=np.zeros(3, dtype=np.uint8),
                    )
                },
            ),
        )

        validator = OutputValidator(
            kernels_args=kernel_args,
            output_file_list=[str(output_file)],
        )

        # Should complete without error
        validator.validate()


class TestOutputValidatorEqualNanInf:
    """Test that equal_nan_inf is plumbed through to maxAllClose."""

    def _create_mock_collector(self):
        collector = MagicMock()
        collector.timer.return_value.__enter__ = MagicMock()
        collector.timer.return_value.__exit__ = MagicMock()
        return collector

    def test_equal_nan_inf_passes_with_matching_nans(self, tmp_path):
        """With equal_nan_inf=True, matching NaN values should pass validation."""
        # Create output with a NaN value
        output_data = np.array([1.0, 2.0, float('nan'), 4.0], dtype=np.float32)
        output_file = tmp_path / "test_output.bin"
        output_data.tofile(output_file)

        # Golden has the same NaN
        golden_data = {"test_output": np.array([1.0, 2.0, float('nan'), 4.0], dtype=np.float32)}
        output_ndarray = {"test_output": np.zeros(4, dtype=np.float32)}

        kernel_args = KernelArgs(
            kernel_func=lambda: None,
            compiler_input=CompilerArgs(platform_target=Platforms.TRN2),
            collector=self._create_mock_collector(),
            validation_args=ValidationArgs(
                golden_output=LazyGoldenGenerator(
                    lazy_golden_generator=lambda: golden_data,
                    output_ndarray=output_ndarray,
                ),
                equal_nan_inf=True,
            ),
        )

        validator = OutputValidator(
            kernels_args=kernel_args,
            output_file_list=[str(output_file)],
        )
        # Should pass — NaN == NaN with equal_nan_inf=True
        validator.validate()

    def test_equal_nan_inf_false_fails_with_matching_nans(self, tmp_path):
        """With equal_nan_inf=False (default), matching NaN values should fail validation."""
        output_data = np.array([1.0, 2.0, float('nan'), 4.0], dtype=np.float32)
        output_file = tmp_path / "test_output.bin"
        output_data.tofile(output_file)

        golden_data = {"test_output": np.array([1.0, 2.0, float('nan'), 4.0], dtype=np.float32)}
        output_ndarray = {"test_output": np.zeros(4, dtype=np.float32)}

        kernel_args = KernelArgs(
            kernel_func=lambda: None,
            compiler_input=CompilerArgs(platform_target=Platforms.TRN2),
            collector=self._create_mock_collector(),
            validation_args=ValidationArgs(
                golden_output=LazyGoldenGenerator(
                    lazy_golden_generator=lambda: golden_data,
                    output_ndarray=output_ndarray,
                ),
                equal_nan_inf=False,
            ),
        )

        validator = OutputValidator(
            kernels_args=kernel_args,
            output_file_list=[str(output_file)],
        )
        with pytest.raises(AssertionError, match="Validation failed"):
            validator.validate()


# Ranks of the collective run the rank-policy tests validate. Each rank writes the kernel's one output, ``out``, into
# its own output directory.
_COLLECTIVE_RANKS = 2
# What a shared golden expects from every rank; a per-rank golden expects ``_OUT + rank`` from each rank.
_OUT = np.arange(8, dtype=np.float32)
# Added to a rank's output to put it far outside the default accuracy tolerance.
_CORRUPTION = 100.0


class _RecordingCollector(NoopMetricsCollector):
    """Keeps every value recorded for a metric or timer, in order, so the values a validation emits can be read back."""

    def __init__(self) -> None:
        self.recorded: list[tuple[str, float]] = []

    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        self.recorded.append((name, value))

    def record_timer(self, name: str, duration_seconds: float) -> None:
        self.recorded.append((name, duration_seconds))

    def values(self, name: str) -> list[float]:
        """Every value recorded for ``name``, in the order recorded."""
        return [value for recorded, value in self.recorded if recorded == name]


def _shared_golden() -> ValidationArgs:
    """Validation arguments whose one golden, ``_OUT``, applies to every rank."""
    return ValidationArgs(
        golden_output=LazyGoldenGenerator(
            output_ndarray={"out": np.zeros_like(_OUT)},
            lazy_golden_generator=lambda: {"out": _OUT},
        )
    )


def _per_rank_golden() -> ValidationArgs:
    """Validation arguments whose golden for rank ``r`` is ``_OUT + r``."""
    return ValidationArgs(
        golden_output=PerRankLazyGoldenGenerator(generator=lambda *, rank_id: {"out": _OUT + rank_id})
    )


def _write_rank_outputs(directory: Path, outputs: dict[int, npt.NDArray[Any]]) -> list[str]:
    """Write each rank's ``out`` into ``output_worker_<rank>/`` under ``directory``, the layout of a collective run's
    downloaded outputs, and return the written paths."""
    paths = []
    for rank, values in outputs.items():
        path = directory / f"output_worker_{rank}" / "out"
        path.parent.mkdir()
        values.astype(np.float32).tofile(path)
        paths.append(str(path))
    return paths


def _collective_kernel_args(collector: _RecordingCollector, validation_args: ValidationArgs | None) -> KernelArgs:
    """Arguments of a ``_COLLECTIVE_RANKS``-rank kernel run, validated with ``validation_args``."""
    return KernelArgs(
        kernel_func=lambda: None,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2),
        collector=collector,
        validation_args=validation_args,
        inference_args=InferenceArgs(collective_ranks=_COLLECTIVE_RANKS),
    )


# Validation information that leaves nothing to validate against: no validation arguments at all, or a golden output
# without a generator.
_MISSING_VALIDATION_INFORMATION = pytest.mark.parametrize(
    "validation_args",
    [
        pytest.param(None, id="no_validation_args"),
        pytest.param(
            ValidationArgs(golden_output=LazyGoldenGenerator(output_ndarray={"out": np.zeros_like(_OUT)})),
            id="golden_without_generator",
        ),
    ],
)


class TestRankSelection:
    """Which ranks of a collective run the validator compares, and how it treats missing validation information."""

    def test_a_shared_golden_is_compared_on_rank_zero_only(self, tmp_path):
        """A shared golden is compared on rank 0 alone, so a corrupted rank 1 still passes."""
        output_files = _write_rank_outputs(tmp_path, {0: _OUT, 1: _OUT + _CORRUPTION})
        collector = _RecordingCollector()

        OutputValidator(_collective_kernel_args(collector, _shared_golden()), output_files).validate()

        # One accuracy sample: rank 0's comparison.
        assert len(collector.values(MetricName.ACCURACY_HW)) == 1

    def test_per_rank_golden_passes_when_each_rank_matches_its_own_golden(self, tmp_path):
        """Rank 1's output matches only rank 1's golden, so passing proves each rank is compared with its own."""
        output_files = _write_rank_outputs(tmp_path, {0: _OUT, 1: _OUT + 1})
        collector = _RecordingCollector()

        OutputValidator(_collective_kernel_args(collector, _per_rank_golden()), output_files).validate()

        assert len(collector.values(MetricName.ACCURACY_HW)) == _COLLECTIVE_RANKS

    def test_per_rank_golden_fails_a_rank_that_differs_from_its_own_golden(self, tmp_path):
        output_files = _write_rank_outputs(tmp_path, {0: _OUT, 1: _OUT + 1 + _CORRUPTION})
        validator = OutputValidator(_collective_kernel_args(_RecordingCollector(), _per_rank_golden()), output_files)

        with pytest.raises(AssertionError, match=re.escape("Validation failed for ['rank1:out']")):
            validator.validate()

    def test_per_rank_golden_fails_a_rank_without_outputs(self, tmp_path):
        output_files = _write_rank_outputs(tmp_path, {0: _OUT})
        validator = OutputValidator(_collective_kernel_args(_RecordingCollector(), _per_rank_golden()), output_files)

        with pytest.raises(AssertionError, match="No output files found for rank 1"):
            validator.validate()

    @_MISSING_VALIDATION_INFORMATION
    def test_validation_is_skipped_without_validation_information(self, tmp_path, validation_args):
        output_files = _write_rank_outputs(tmp_path, {0: _OUT, 1: _OUT})
        collector = _RecordingCollector()

        OutputValidator(_collective_kernel_args(collector, validation_args), output_files).validate()

        assert collector.values(MetricName.IS_VALIDATION_SKIPPED) == [1]
