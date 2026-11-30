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
import logging
import math
import os
import pathlib
from contextlib import nullcontext
from typing import Any, Union

import numpy as np
import numpy.typing as npt

# Unpack functions for packed x4 MX dtypes → float32 numpy arrays for histogram visualization
from nkilib_src.nkilib.core.utils.mx_torch_common import (
    unpack_float4_x4,
    unpack_float8_e4m3fn_x4,
    unpack_float8_e5m2_x4,
)

from .common_dataclasses import (
    CustomValidatorWithOutputTensorData,
    KernelArgs,
    LazyGoldenGenerator,
    PerRankLazyGoldenGenerator,
)
from .comparators import max_all_close_with_accuracy
from .metrics_collector import IMetricsCollector, MetricName
from .tensor_histogram import TensorHistogram

_X4_UNPACKERS = {
    "float8_e4m3fn_x4": unpack_float8_e4m3fn_x4,
    "float8_e5m2_x4": unpack_float8_e5m2_x4,
    "float4_e2m1fn_x4": unpack_float4_x4,
}


def load_output_tensor_as_bytes(filepath: Union[str, pathlib.Path]) -> npt.NDArray[np.uint8]:
    """
    Load an output tensor file as raw bytes.

    Used for byte-level comparison and determinism checking.

    Args:
        filepath: Path to the output tensor file

    Returns:
        Numpy array of uint8 bytes
    """
    return np.fromfile(filepath, dtype=np.uint8)


class OutputValidator:
    def __init__(
        self,
        kernels_args: KernelArgs,
        output_file_list: list[str],
    ):
        self.kernels_args: KernelArgs = kernels_args
        self.output_file_list: list[str] = output_file_list
        self.LOGGER: logging.Logger = logging.getLogger(__name__)

    def validate(self, logfile_path: str | None = None, enable_histograms: bool = False):
        """Validate the outputs against the golden output: every rank against a per-rank golden, rank 0 only against
        a golden every rank shares. Missing validation arguments or golden output skip validation and record it as
        skipped.

        Raises:
            AssertionError: An output is missing or does not match its golden.
        """
        assert self.kernels_args.collector
        metrics_collector: IMetricsCollector = self.kernels_args.collector

        params = self.kernels_args.validation_args

        if params is None or (
            isinstance(params.golden_output, LazyGoldenGenerator) and params.golden_output.golden is None
        ):
            metrics_collector.record_metric(MetricName.IS_VALIDATION_SKIPPED, 1, "None")
            self.LOGGER.warning(
                "Validation is disabled because no validation arguments were passed or golden output is missing"
            )
            return

        collective_ranks = self.kernels_args.inference_args.collective_ranks
        is_per_rank_golden = isinstance(params.golden_output, PerRankLazyGoldenGenerator)

        # A per-rank golden is compared on every rank; a shared golden on rank 0 only.
        ranks_to_validate = range(collective_ranks) if is_per_rank_golden else range(1)

        all_failed_keys: list[str] = []

        # Calculate and record AccuracyHw, write results to logfile
        with open(logfile_path, "a") if logfile_path else nullcontext() as logfile:
            for rank_id in ranks_to_validate:
                golden_output, dtype_source = self._get_golden_for_rank_and_dtype_source(
                    params, rank_id, metrics_collector
                )

                if collective_ranks > 1:
                    self.LOGGER.info(f"Validating rank {rank_id}")
                    if logfile:
                        print(f"\n{'=' * 60}\nValidating rank {rank_id}\n{'=' * 60}", file=logfile)
                    rank_dir = f"output_worker_{rank_id}/"
                    rank_files = [f for f in self.output_file_list if rank_dir in f]
                    assert rank_files, f"No output files found for rank {rank_id}"
                else:
                    rank_files = self.output_file_list
                with metrics_collector.timer(MetricName.VALIDATION_OUTPUT_LOAD_TIME):
                    actual_outputs = self.__read_all_output_tensors__(rank_files, golden_output, dtype_source)
                with metrics_collector.timer(MetricName.VALIDATION_COMPARE_TIME):
                    failed_keys = self._compare_outputs(
                        actual_outputs,
                        golden_output,
                        params,
                        metrics_collector,
                        logfile,
                        enable_histograms,
                        rank_id=rank_id if collective_ranks > 1 else None,
                        logfile_path=logfile_path,
                    )
                if collective_ranks > 1:
                    all_failed_keys.extend([f"rank{rank_id}:{k}" for k in failed_keys])
                else:
                    all_failed_keys.extend(failed_keys)

        assert len(all_failed_keys) == 0, f"Validation failed for {all_failed_keys}"
        self.LOGGER.info(f"Validation comparison results written to: {logfile_path}")

    def _get_golden_for_rank_and_dtype_source(
        self,
        params,
        rank_id: int,
        metrics_collector: IMetricsCollector,
    ) -> tuple[
        dict[str, CustomValidatorWithOutputTensorData | npt.NDArray[Any]],
        dict[str, npt.NDArray[Any]] | None,
    ]:
        """Get golden output and dtype source for a specific rank.

        Returns:
            Tuple of (golden_output, dtype_source). dtype_source is used to determine
            dtype when loading output tensors, and may be None if not available.
        """
        if isinstance(params.golden_output, PerRankLazyGoldenGenerator):
            golden = params.golden_output.for_rank(rank_id)
            if rank_id in params.golden_output.computation_times:
                metrics_collector.record_timer(
                    MetricName.GOLDEN_ACQUISITION_TIME, params.golden_output.computation_times[rank_id]
                )
            return golden, None
        elif isinstance(params.golden_output, LazyGoldenGenerator):
            golden = params.golden_output.golden
            assert golden
            # The shared golden is generated once, so its acquisition time is recorded once, with rank 0, however many
            # ranks it is compared on.
            if params.golden_output.computation_time is not None and rank_id == 0:
                metrics_collector.record_timer(
                    MetricName.GOLDEN_ACQUISITION_TIME, params.golden_output.computation_time
                )
            return golden, params.golden_output.output_ndarray
        elif isinstance(params.golden_output, dict):
            return params.golden_output, None
        else:
            raise AssertionError("Unknown golden generator/validator found")

    def _compare_raw_byte(
        self,
        actual: npt.NDArray[Any],
        expected: npt.NDArray[Any],
        label: str,
        dtype_name: str,
        metrics_collector: IMetricsCollector,
        logfile,
        failed_keys: list[str],
        output_key: str,
        logfile_path: str | None = None,
    ) -> None:
        """Compare two arrays as raw bytes when float casting is not possible.

        Appends output_key to failed_keys and saves golden on failure.

        Args:
            actual: Actual output array (any dtype).
            expected: Expected golden array (any dtype).
            label: Display label for log messages (e.g. "rank0:output_0").
            dtype_name: String name of the original dtype for logging.
            metrics_collector: Metrics collector to record accuracy.
            logfile: Optional open file handle for writing results.
            failed_keys: List to append output_key to on failure.
            output_key: Key name for this output tensor.
            logfile_path: Path to logfile directory for saving golden on failure.
        """
        actual_raw = actual.view(np.uint8)
        expected_raw = expected.view(np.uint8)
        passed = np.array_equal(actual_raw, expected_raw)
        mismatches = int(np.count_nonzero(actual_raw != expected_raw))
        msg = (
            f"Results for {label} "
            f"(raw byte comparison, dtype={dtype_name}): "
            f"{'PASSED' if passed else f'FAILED ({mismatches} byte mismatches)'}"
        )
        self.LOGGER.info(msg)
        if logfile:
            print(msg, file=logfile)
        metrics_collector.record_metric(
            MetricName.ACCURACY_HW,
            0.0 if passed else -1.0,
            "None",
        )
        if not passed:
            failed_keys.append(output_key)
            if logfile_path:
                golden_dir = os.path.dirname(logfile_path)
                golden_path = os.path.join(golden_dir, f"golden-{label}.bin")
                expected.tofile(golden_path)
                self.LOGGER.info(f"Golden output saved to: {golden_path}")

    def _compare_outputs(
        self,
        actual_outputs: dict[str, npt.NDArray[Any]],
        golden_output: dict[str, CustomValidatorWithOutputTensorData | npt.NDArray[Any]],
        params,
        metrics_collector: IMetricsCollector,
        logfile,
        enable_histograms: bool,
        rank_id: int | None = None,
        logfile_path: str | None = None,
    ) -> list[str]:
        """Compare actual outputs against golden, return list of failed keys."""
        visualizer = TensorHistogram()
        failed_keys = []
        rank_prefix = f"rank{rank_id}:" if rank_id is not None else ""
        for output_key, expected_value in golden_output.items():
            assert output_key in actual_outputs, (
                f"{rank_prefix}{output_key} was not emitted by neuron-explorer capture. Double check the names of golden outputs and variable names of what {self.kernels_args.kernel_func.__name__} returns "
            )

            if isinstance(expected_value, CustomValidatorWithOutputTensorData):
                expected_value_validator = expected_value.validator(logfile)
                comparison_passed = expected_value_validator.validate(actual_outputs[output_key])
                if not comparison_passed:
                    failed_keys.append(output_key)
            else:
                """
                Convert both arrays to float32 to avoid NumPy dtype promotion issues.
                Packed x4 dtypes (e.g. float8_e4m3fn_x4) cannot be cast to float32;
                those are handled via _compare_x4_dtype which unpacks or falls back
                to raw byte comparison.
                """
                try:
                    actual_output = actual_outputs[output_key].astype(np.float32)
                    expected_output = expected_value.astype(np.float32)
                except TypeError:
                    dtype_name = str(actual_outputs[output_key].dtype)
                    label = f"{rank_prefix}{output_key}"
                    unpacker = _X4_UNPACKERS.get(dtype_name)
                    if unpacker is None:
                        if enable_histograms:
                            self.LOGGER.info(
                                f"Histogram skipped for {label}: no unpacker available for dtype '{dtype_name}'"
                            )
                        self._compare_raw_byte(
                            actual_outputs[output_key],
                            expected_value,
                            label,
                            dtype_name,
                            metrics_collector,
                            logfile,
                            failed_keys,
                            output_key,
                            logfile_path,
                        )
                        continue

                    actual_output = unpacker(actual_outputs[output_key]).numpy().astype(np.float32)
                    expected_output = unpacker(expected_value).numpy().astype(np.float32)

                # max_all_close_with_accuracy hands back the largest-abs-diff accuracy
                # metric it already computes internally, so we avoid a second
                # full-array pass that a separate get_largest_abs_diff call would
                # cost (significant for large unpacked MX outputs).
                self.LOGGER.info(f"Results for {rank_prefix}{output_key}:")
                if logfile:
                    print(f"Results for {rank_prefix}{output_key}:", file=logfile)
                result = max_all_close_with_accuracy(
                    actual_output,
                    expected_output,
                    params.relative_accuracy,
                    params.absolute_accuracy,
                    equal_nan_inf=params.equal_nan_inf,
                    verbose=1,
                    logfile=logfile,
                )
                comparison_passed = result.passed
                largest_abs_diff = result.accuracy

                # Record -1 if accuracy metric is invalid
                if math.isfinite(largest_abs_diff):
                    metrics_collector.record_metric(MetricName.ACCURACY_HW, largest_abs_diff, "None")
                else:
                    metrics_collector.record_metric(MetricName.ACCURACY_HW, -1.0, "None")

                # Print visualization report (always if enabled, regardless of pass/fail)
                visualizer.print_full_comparison_report(
                    actual=actual_output,
                    expected=expected_output,
                    name=f"{rank_prefix}{output_key}",
                    atol=params.absolute_accuracy,
                    rtol=params.relative_accuracy,
                    passed=comparison_passed,
                    logfile=logfile,
                    enable_histograms=enable_histograms,
                )

                # Save golden output to file for debug if comparison failed
                if not comparison_passed:
                    failed_keys.append(output_key)
                    if logfile_path:
                        golden_dir = os.path.dirname(logfile_path)
                        golden_path = os.path.join(golden_dir, f"golden-{rank_prefix}{output_key}.bin")
                        expected_output.tofile(golden_path)
                        self.LOGGER.info(f"Golden output saved to: {golden_path}")

        return failed_keys

    def __read_all_output_tensors__(
        self,
        output_file_list: list[str],
        golden_output: dict[str, CustomValidatorWithOutputTensorData | npt.NDArray[Any]],
        dtype_source: dict[str, npt.NDArray[Any]] | None = None,
    ):
        result: dict[str, npt.NDArray[Any]] = {}

        for output_file_path in output_file_list:
            # neuron-explorer names files the same as output variable name
            file_name_without_extension = os.path.splitext(os.path.basename(output_file_path))[0]

            if file_name_without_extension not in golden_output:
                continue

            golden_value = golden_output[file_name_without_extension]

            if isinstance(golden_value, CustomValidatorWithOutputTensorData):
                result[file_name_without_extension] = load_output_tensor_as_bytes(output_file_path)
            else:
                # Use dtype from dtype_source if available, otherwise fall back to golden_value
                # Shape always comes from golden_value since output_ndarray may have placeholder shape
                dtype_to_use = (
                    dtype_source.get(file_name_without_extension, golden_value).dtype
                    if dtype_source
                    else golden_value.dtype
                )
                result[file_name_without_extension] = np.fromfile(
                    file=output_file_path,
                    dtype=dtype_to_use,
                ).reshape(golden_value.shape)

        return result
