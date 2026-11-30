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
import os
import shutil
from dataclasses import dataclass
from typing import Any, Callable, Optional

import pytest
from _pytest.config import Config

from . import feature_flag_helper
from .backend import Backend, BackendFactory, TestContext
from .common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    JunitProperty,
    TraceMode,
)
from .compilation import (
    CompileContext,
    timed_compile,
)
from .exceptions import (
    CompilationException,
    InferenceException,
    TestStatus,
    ValidationException,
)
from .fetched_weights import FetchedWeightRecord
from .host_management import HostManager
from .host_runner import HostRunner
from .metrics_collector import IMetricsCollector, MetricName
from .negative_test_helpers import is_in_negative_test_context
from .s3_utils import parse_s3_uri

# What pytest raises to end a test without failing it: a skip or an xfail.
_PYTEST_NON_FAILURES = (pytest.skip.Exception, pytest.xfail.Exception)


class _Breakpoints:
    """Python's breakpoints, which ``turn_off`` turns off and ``turn_back_on`` turns back on as they were."""

    def __init__(self) -> None:
        self._off = False
        # PYTHONBREAKPOINT as it was before breakpoints were turned off; None when it was not set.
        self._saved: str | None = None

    def turn_off(self) -> None:
        """Save PYTHONBREAKPOINT and set it to "0", which makes ``breakpoint()`` do nothing."""
        self._saved = os.environ.get("PYTHONBREAKPOINT")
        self._off = True
        os.environ["PYTHONBREAKPOINT"] = "0"

    def turn_back_on(self) -> None:
        """Set PYTHONBREAKPOINT back to its value before ``turn_off``, or unset it if it was not set. Nothing changes
        when breakpoints are not off."""
        if not self._off:
            return
        self._off = False
        if self._saved is None:
            os.environ.pop("PYTHONBREAKPOINT", None)
        else:
            os.environ["PYTHONBREAKPOINT"] = self._saved


@dataclass
class FilesystemArgs:
    base_output_directory_path: str
    host_manager: HostManager
    skip_remote_cleanup: bool
    force_local_cleanup: bool = False
    artifacts_output_directory_path: Optional[str] = None


class Orchestrator[Request]:
    """Runs the tests of a session, each through the stages of ``execute``, on the backend that ``backend_factory``
    makes for the test's request."""

    def __init__(
        self,
        config: Config,
        trace_mode: TraceMode,
        host_manager: HostManager,
        collector: IMetricsCollector,
        backend_factory: BackendFactory[Request],
        *,
        # Reports a junit property on the running test. None records nothing.
        record_property: Callable[[JunitProperty], None] | None = None,
        kernel_name: str | None = None,
        fetched_weight: FetchedWeightRecord | None = None,
    ):
        self.fs_config: FilesystemArgs = FilesystemArgs(
            base_output_directory_path=feature_flag_helper.resolve_base_output_directory(config),
            host_manager=host_manager,
            skip_remote_cleanup=feature_flag_helper.get_feature_flag(config, "skip_remote_cleanup"),
            force_local_cleanup=feature_flag_helper.get_feature_flag(config, "force_local_cleanup", False),
        )
        self.trace_mode: TraceMode = trace_mode
        self.collector = collector
        self.kernel_name: str | None = kernel_name
        # Whether a debugger-mode test replays the results an earlier run of it left in its output directory, which
        # every test of the session then keeps (--debugger-replay).
        self._debugger_replay: bool = feature_flag_helper.get_feature_flag(config, "debugger_replay", False)

        self.neuron_ls_binary_path: str = feature_flag_helper.resolve_neuron_binary_path(config, "neuron-ls")
        self.record_property = record_property
        # The fetched-weight store holding the weights of the session's test, which the test's framework reads when it
        # sets the test up; None when the test generates them.
        self.fetched_weight = fetched_weight
        # Makes the backend of each test from the test's context and request (see execute).
        self._backend_factory = backend_factory
        self.torch_ref_cache_path: str | None = feature_flag_helper.get_feature_flag(config, "s3_torch_ref_cache_path")
        # Validate the URI up front so a malformed path fails loudly instead of
        # silently becoming a cache miss. Empty/unset disables caching.
        if self.torch_ref_cache_path:
            parse_s3_uri(self.torch_ref_cache_path)

    def execute(self, request: Request) -> None:
        """Run one test of ``request`` in this session through the stages of a test that the session's trace mode runs,
        in order. Before anything else, the session's backend factory makes the test's backend from the request and the
        context the session lends the test; the backend supplies what each stage does (see ``Backend`` for the stages,
        the hook of each, and the trace modes that run them).

        Raises:
            CompilationException: The compile of the backend's request failed; the compiler's error is its cause.
            InferenceException: A debugger replay finds no results of an earlier run in the test's output directory.
            BaseException: Whatever the backend factory or the backend raises, or preparing the test's output directory
                raises, as it is. Once the test has started, the end of the test runs first: its status is recorded and
                the backend's ``parse_artifacts`` and ``finish`` are called. A ``CompilationException``,
                ``InferenceException`` or ``ValidationException`` is recorded with its status, or as
                ``EXPECTED_FAILURE`` in a negative test, and any other exception, an interrupt included, as
                ``TEST_EXECUTION_FAILURE``, except pytest's skip and xfail, which keep the status ``SUCCESS``. An
                exception raised while the test ends, by ``parse_artifacts``, the -1 fills or ``finish``, is raised
                once ``finish`` has run, in place of any the test raised; unless it is a pytest skip or xfail, it
                records a successful test as ``TEST_EXECUTION_FAILURE``.
        """
        context = self._test_context()
        backend = self._backend_factory(context, request)
        trace_mode = context.trace_mode
        collector = context.collector

        # A test the backend rejects raises here, outside the try block below, so it reports no status or phase metrics.
        backend.admit()

        self.__prepare_output_directory(context)

        # Start timing right before compilation stage
        collector.start_test()

        status = TestStatus.SUCCESS
        breakpoints = _Breakpoints()

        try:
            # Debugger replay: skip compile+infer, reuse artifacts from previous run
            if trace_mode == TraceMode.Debugger and self._debugger_replay:
                result_dir = os.path.join(context.output_directory, INF_ARTIFACT_DIR_NAME)
                if not os.path.isdir(result_dir):
                    raise InferenceException(
                        f"--debugger-replay requires existing inference artifacts at "
                        f"{result_dir} from a previous debugger run"
                    )
                logging.info(f"Debugger replay: reusing artifacts from {result_dir}")
                backend.debug(result_dir)
                return

            # The debugger mode runs the test's code while it compiles and runs it, where a breakpoint would stop the
            # test, so breakpoints are off until the debug stage. They go off only once the test has started, since
            # the end of the test, which turns them back on if they are still off, runs only for a started test.
            if trace_mode == TraceMode.Debugger:
                breakpoints.turn_off()
            backend.plan()
            compiler = backend.compiler()
            artifact: Any = None
            if compiler is not None:
                compile_context = CompileContext(trace_mode, context.output_directory, collector)
                artifact = timed_compile(compiler, backend.request, compile_context)
            backend.compiled(artifact)

            # Return early if trace-only or compile-only mode
            if trace_mode in (TraceMode.TraceOnly, TraceMode.CompileOnly):
                return

            # Create inputs
            with collector.timer(MetricName.INPUT_DUMP_TIME):
                inputs = backend.dump_inputs()
            # Run Inference
            result_dir = backend.infer(inputs)

            try:
                backend.collect(result_dir)
                if trace_mode == TraceMode.CompileAndInferAndSeparate:
                    backend.separate(inputs)
                elif trace_mode == TraceMode.Debugger:
                    # Breakpoints are back on for the debug stage.
                    breakpoints.turn_back_on()
                    backend.debug(result_dir)
                else:
                    backend.validate(result_dir)
            finally:
                # Inference, including any host-rotation retries, has succeeded, so this directory is not uploaded
                # again. The separation pass does copy the input tensors out of it for a second inference. Under
                # --force-local-cleanup their local disk is therefore freed only once the steps above have run,
                # however they end; deleting earlier makes that second inference fail with neuron-explorer's
                # "open inp-*.bin: no such file or directory".
                if context.force_local_cleanup:
                    from .host_io import cleanup_input_bins

                    cleanup_input_bins(context.output_directory)
        except (CompilationException, InferenceException, ValidationException) as e:
            # Use EXPECTED_FAILURE for negative tests, otherwise use actual failure status
            status = TestStatus.EXPECTED_FAILURE if is_in_negative_test_context() else e.status
            raise
        except BaseException as e:
            # Any other error, an interrupt included, fails the test's execution, in a negative test too. A test that
            # skips or xfails itself through pytest is not failed by that.
            if not isinstance(e, _PYTEST_NON_FAILURES):
                status = TestStatus.TEST_EXECUTION_FAILURE
            raise
        finally:
            # A debugger-mode test that failed before its debug stage still has breakpoints off. They are turned back on
            # first so that nothing raised while the test ends can leave them off.
            breakpoints.turn_back_on()
            self._record_status(collector, backend, status)
            # finish runs however the parse of the artifacts and the -1 fills end.
            try:
                with collector.timer(MetricName.ARTIFACT_PARSE_TIME):
                    backend.parse_artifacts()
                # Record -1 for phases that didn't run (must follow the parse, which may record phase metrics)
                self._record_missing_phase_metrics(collector)
            except BaseException as e:
                status = self._record_end_error(collector, backend, status, e)
                raise
            finally:
                try:
                    backend.finish(status)
                except BaseException as e:
                    self._record_end_error(collector, backend, status, e)
                    raise

    def _record_status(
        self, collector: IMetricsCollector, backend: Backend[Request, Any, Any], status: TestStatus
    ) -> None:
        """Record on ``collector`` the dimensions of a test of ``backend`` with ``status``: what it runs, the logical
        NeuronCore configuration it runs at, its status and whether that is a success."""
        collector.add_dimension(
            {
                "KernelAPI": backend.name,
                "LNCCores": str(backend.logical_nc_config),
                "Status": status.value,
                "IsSuccessful": "true" if status == TestStatus.SUCCESS else "false",
            }
        )

    def _record_end_error(
        self,
        collector: IMetricsCollector,
        backend: Backend[Request, Any, Any],
        status: TestStatus,
        error: BaseException,
    ) -> TestStatus:
        """The status of a test of ``backend`` with ``status`` once ``error`` is raised while the test ends. An error
        other than a pytest skip or xfail fails the execution of a successful test, whose dimensions are recorded again
        on ``collector``; a failed test keeps its status."""
        if status != TestStatus.SUCCESS or isinstance(error, _PYTEST_NON_FAILURES):
            return status
        self._record_status(collector, backend, TestStatus.TEST_EXECUTION_FAILURE)
        return TestStatus.TEST_EXECUTION_FAILURE

    def _test_context(self) -> TestContext:
        """What the session lends the test about to run, whose output directory is named but not made yet, and whose
        host runner runs on the session's host manager and collector as they are now."""
        test_directory_name = feature_flag_helper.construct_test_output_directory_name()
        return TestContext(
            trace_mode=self.trace_mode,
            collector=self.collector,
            output_directory=os.path.join(self.fs_config.base_output_directory_path, test_directory_name),
            test_directory_name=test_directory_name,
            record_property=self.record_property,
            hosts=HostRunner(self.fs_config.host_manager, self.collector),
            host_manager=self.fs_config.host_manager,
            skip_remote_cleanup=self.fs_config.skip_remote_cleanup,
            force_local_cleanup=self.fs_config.force_local_cleanup,
        )

    def get_test_artifact_output_path(self) -> str:
        assert self.fs_config.artifacts_output_directory_path, "Test has to be executed first"

        return self.fs_config.artifacts_output_directory_path

    def _record_missing_phase_metrics(self, collector: IMetricsCollector) -> None:
        """
        Record -1 values for metrics of phases that didn't execute.
        Ensures all tests have consistent metric structure
        """
        timing_metrics = [
            MetricName.HOST_LOCK_TIME,
            MetricName.FILE_TRANSFER_UPLOAD_TIME,
            MetricName.FILE_TRANSFER_DOWNLOAD_TIME,
            MetricName.INFERENCE_TIME_TOTAL,
            MetricName.PROFILE_PARQUET_GENERATION_TIME,
            MetricName.NEURON_PROFILE_CAPTURE_TIME,
            MetricName.NEURON_PROFILE_SHOW_TIME,
            MetricName.CORE_ALLOCATION_TIME,
            MetricName.CORE_LOCK_HOLD_TIME,
            MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS,
            MetricName.CAPTURE_LEASE_HEADROOM_TIME,
            MetricName.GROUP_LAUNCH_TIME,
            MetricName.GROUP_CAPTURE_TIME,
            MetricName.INFERENCE_TIME,
            MetricName.VALIDATION_TIME,
            MetricName.SIMULATION_TIME,
            MetricName.HOST_ARCH_VALIDATION_TIME,
            MetricName.FRONTEND_TRACE_TIME,
            MetricName.MLIR_TO_BIR_TIME,
            MetricName.BIR_TO_NEFF_TIME,
            MetricName.INPUT_DUMP_TIME,
            MetricName.ARTIFACT_PARSE_TIME,
            MetricName.DETERMINISM_CHECK_TIME,
            MetricName.VALIDATION_OUTPUT_LOAD_TIME,
            MetricName.VALIDATION_COMPARE_TIME,
            MetricName.GOLDEN_ACQUISITION_TIME,
            MetricName.GOLDEN_COMPUTATION_TIME,
            MetricName.FETCHED_WEIGHT_MANIFEST_TIME,
            MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME,
        ]

        for metric_name in timing_metrics:
            if not collector.has_metric(metric_name):
                collector.record_metric(metric_name, -1.0, "Seconds")

        if not collector.has_metric(MetricName.ACCURACY_HW):
            collector.record_metric(MetricName.ACCURACY_HW, -1.0, "None")

    def __prepare_output_directory(self, context: TestContext) -> None:
        self.fs_config.artifacts_output_directory_path = context.output_directory
        # Do not clean output directory if the user wants to replay device prints from a previous run
        if not self._debugger_replay:
            shutil.rmtree(self.fs_config.artifacts_output_directory_path, ignore_errors=True)
        os.makedirs(self.fs_config.artifacts_output_directory_path, exist_ok=True)

        context.collector.set_output_dir(self.fs_config.artifacts_output_directory_path)
