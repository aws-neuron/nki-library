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
"""Kernel tests: the backend (see ``Backend``) through which ``Orchestrator.execute`` tests one NKI kernel, which
``kernel_backend_factory`` makes for each kernel test of a session.

In the stages the orchestrator runs, a kernel test checks its arguments against the fetched-weight store it is bound to
before it starts, then applies the session's options to them. It reports what the kernel invocation compiles for
(``CompileConfig``) as a coverage item of the test, then compiles the kernel with ``NkiKernelCompiler`` in every trace
mode but the simulator's. A test whose trace mode runs the kernel dumps the kernel's inputs, runs the kernel in the
simulator or on a host, renames its outputs to their Python names and analyzes its performance when the session asks
for it, then runs the separation pass, ``nki.debug`` or the validation of the outputs. It parses the test's artifacts
into its metrics, and uploads its profile when the session asks for it.
"""

import json
import logging
import os
import pathlib
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from .backend import TestContext
from .common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    NEFF_NAME,
    InferenceArgs,
    JunitProperty,
    KernelArgs,
    LazyGoldenGenerator,
    PerRankLazyGoldenGenerator,
    PerRankLazyInputGenerator,
    Platforms,
    SeparationPassMode,
    TraceMode,
    UploadProfileMode,
    normalize_golden_output,
    normalize_kernel_input,
)
from .compilation import ModeSupport, NkiKernelCompiler, kernel_output_names, requests_birsim
from .core_lock.manager import calculate_total_needed_physical_cores
from .determinism_checker import DeterminismChecker
from .exceptions import (
    FetchedWeightError,
    FetchedWeightMissing,
    InferenceException,
    TestStatus,
    ValidationException,
)
from .fetched_weights import BoundStore, FetchedWeightModeError, check_contract
from .file_presence import FilePresenceReport, describe_by_host
from .hold_budget import (
    SINGLE_HOST_HOLD_BUDGET_MINIMUM,
    HoldBudget,
    HoldBudgetError,
    reject_removed_lock_timeout_variable,
    resolve_hold_budget,
)
from .host_io import UploadSelection
from .host_management import (
    PLACEMENT_RESERVED_ENV,
    Host,
    SshHostGroup,
    minimum_group_hold_budget,
    tag_failed_host,
)
from .host_runner import record_hold_budget
from .host_state import MULTINODE_CORE_THRESHOLD, SUPPORTED_GROUP_LNC_CONFIG, SUPPORTED_GROUP_MEMBER_COUNTS
from .inference_execution import (
    RANK_OUTPUT_DIRECTORY_PREFIX,
    InferenceExecutionRequest,
    MemberExecutionSpec,
    MemberLaunchPlan,
    declared_capture_artifacts,
    rank_output_directory,
    run_output_file_name,
    saved_run_indices,
)
from .input_manifest import (
    build_member_payload,
    member_manifest_name,
    member_rows,
    read_manifest,
    write_member_manifest,
)
from .kernel_inputs import MULTI_INPUT_ARG, dump_kernel_inputs, format_kernel_input_args, single_core_kernel_input
from .kernel_options import KernelOptions
from .kernel_outputs import neff_output_names, rank_output_dirs, saves_all_outputs
from .metrics_collector import CumulativeTimer, IMetricsCollector, MetricName
from .output_validator import OutputValidator
from .profiler_utils import (
    NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB,
    NEURON_RT_ENABLE_DGE_NOTIFICATIONS,
    NEURON_RT_INSTR_FETCH_ON_H2D,
    NEURON_RT_UCODE_LIB_PATH,
    NEURON_RT_ULTRASERVER_MODE,
    CaptureTimeout,
    MemberLayout,
    ProfilerCommands,
    extract_and_filter_output_files,
    logged_capture,
)
from .separation_analysis import record_separation_pass_metrics, run_separated_perf_analysis
from .tensor_files import dump_tensors

if TYPE_CHECKING:
    from .bir_neff_cache import CompiledKernel
    from .simulation_setup import SimulatorOutputs

# Trace modes that run the compiled kernel on hardware hosts.
_HARDWARE_TRACE_MODES = frozenset({TraceMode.CompileAndInfer, TraceMode.CompileAndInferAndSeparate, TraceMode.Debugger})

# Member of a multi-node request that records the profile: global rank 0 is the first worker of member 0, and only
# global rank 0 is profiled.
_PROFILED_MEMBER_INDEX = 0

#: junit ``<property>`` name for an item a test covers beyond its branch arcs: an opaque
#: string that a coverage-based analysis of the fast set keeps at least one test for.
COVERAGE_ITEM_PROPERTY = "coverage_item"


@dataclass(frozen=True)
class CompileConfig:
    """What one kernel invocation compiles for beyond the lines its Python runs.

    The LNC and the input and output dtypes pick the program each core runs, its
    instructions and the dtypes they must accept, mostly without changing the kernel's
    control flow, so branch coverage cannot tell two such configurations apart. Each
    kernel invocation reports its configuration as a coverage item, so a coverage-based
    analysis of the fast set keeps at least one fast test per configuration.

    This is the place for any other property of a kernel invocation that changes what
    it compiles to but not which lines run: add a field and fill it in ``of``. The
    analysis compares coverage items without reading them, so it needs no change. Only
    properties with few values per kernel belong here, since a field that differs on
    every test, like a shape, leaves no test redundant; a kernel-specific case keeps its
    test with ``keep_fast`` instead.
    """

    kernel: str
    lnc: int
    input_dtypes: dict[str, str]
    output_dtypes: dict[str, str]

    @classmethod
    def of(cls, kernel_args: KernelArgs) -> "CompileConfig":
        """The configuration of ``kernel_args``, over the array inputs and the outputs the kernel is given."""
        inputs = normalize_kernel_input(kernel_args.kernel_input)
        validation_args = kernel_args.validation_args
        outputs = normalize_golden_output(validation_args.golden_output) if validation_args is not None else {}
        return cls(
            kernel=kernel_args.kernel_func.__name__,
            lnc=kernel_args.compiler_input.logical_nc_config,
            input_dtypes={name: str(value.dtype) for name, value in inputs.items() if isinstance(value, np.ndarray)},
            output_dtypes={name: str(value.dtype) for name, value in outputs.items()},
        )

    def to_json(self) -> str:
        """A canonical encoding, so equal configurations always produce equal strings."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


def is_multi_node_request(kernel_under_test: KernelArgs) -> bool:
    """True if the test's inference needs more physical cores than one host is selected for, so that it runs across
    the hosts of a multi-node deployment."""
    physical_cores = calculate_total_needed_physical_cores(
        collectives_ranks=kernel_under_test.inference_args.collective_ranks,
        lnc_config=kernel_under_test.compiler_input.logical_nc_config,
    )
    return physical_cores > MULTINODE_CORE_THRESHOLD


@dataclass(frozen=True)
class _StagedMember:
    """The share of the test's inputs that one member of a multi-node request runs, chosen before its host is
    prepared.

    Attributes:
        global_ranks: Global ranks the member runs.
        kernel_input_args: Kernel input arguments of the member's capture.
        upload_selection: Exactly the files the member's working directory receives.
    """

    global_ranks: range
    kernel_input_args: str
    upload_selection: UploadSelection


def _post_lock_command(profiler_cmds: ProfilerCommands) -> str | None:
    """Profile processing to run after the cores are released for a capture of ``profiler_cmds``, its output appended to
    the capture's log; None when the capture records no profile to process."""
    command = profiler_cmds.get_post_lock_command()
    return f"( {command} ) 2>&1 | tee -a log-infer.txt" if command else None


def _files_to_copy(profiler_cmds: ProfilerCommands, save_all_outputs: bool) -> Callable[[str], list[str]]:
    """Selection of the files to download from where a capture of ``profiler_cmds`` ran, given the capture's output:
    the outputs it reports saving (only the last execution's unless ``save_all_outputs``), its raw traces and log, the
    files processing the traces after the cores are released derives from them, and its debug output."""

    def files_to_copy(stdout: str) -> list[str]:
        return [
            *extract_and_filter_output_files(stdout, save_all_outputs),
            *profiler_cmds.expected_ntff_files,
            "log-infer.txt",
            *profiler_cmds.expected_parquet_dirs,
            *profiler_cmds.expected_show_session_json_files,
            "debug_output",
        ]

    return files_to_copy


@dataclass(frozen=True)
class _InferenceJob:
    """One inference of the kernel of ``backend`` on hardware, as ``HostRunner.run`` runs it: on the inputs
    ``input_file_paths`` names, from the artifact directory ``artifacts_dir``, its cores held for ``hold_budget``.

    A host without the files of ``bound_store`` cannot serve the test, so the files are the first thing asked of a
    claimed host, each check timed as a segment of ``presence_check_timer``; a test bound to no store checks nothing.
    """

    backend: "KernelBackend"
    platform_target: Platforms
    collective_ranks: int
    lnc_config: int
    hold_budget: HoldBudget
    input_file_paths: dict[str, str]
    artifacts_dir: str
    bound_store: BoundStore | None
    presence_check_timer: CumulativeTimer

    def check_host(self, host: Host) -> None:
        """Check that every physical host of ``host`` holds the files of the bound store (see
        ``KernelBackend._check_fetched_weight_presence``)."""
        if self.bound_store is None:
            return
        with self.presence_check_timer.segment():
            self.backend._check_fetched_weight_presence(host, self.bound_store)

    def prepare_host(self, host: Host) -> AbstractContextManager[tuple[_StagedMember, ...] | None]:
        """Prepare ``host`` for the capture (see ``KernelBackend._prepared``)."""
        return self.backend._prepared(host, self.input_file_paths, self.artifacts_dir)

    def run_on_host(self, host: Host, prepared: tuple[_StagedMember, ...] | None) -> str | None:
        """Run the capture on the prepared ``host``, given the members its preparation staged, and return the local
        artifact directory (see ``KernelBackend._run_profiler_on_host``)."""
        return self.backend._run_profiler_on_host(
            host,
            self.input_file_paths,
            self.backend.context.collector,
            artifacts_dir=self.artifacts_dir,
            hold_budget=self.hold_budget,
            staged_members=prepared,
        )


class KernelBackend:
    """A test of one NKI kernel, ``request``, that ``Orchestrator.execute`` runs with the ``context`` the session lends
    the test and the session's kernel ``options``.

    In the debugger mode the kernel compiles with device dumps on, which ``debug`` replays with ``nki.debug``.
    """

    def __init__(self, context: TestContext, kernel_args: KernelArgs, options: KernelOptions) -> None:
        self._context = context
        self._kernel_args = kernel_args
        self._options = options
        # The Python names of the kernel's outputs, in output order; None for a test without validation arguments.
        self._output_names: list[str] | None = None
        # The fetched-weight store once the kernel's arguments have been checked against its manifest; None for a test
        # that generates its weights, and before the check.
        self._bound_store: BoundStore | None = None
        # Hardware-hold budget resolved before the kernel is compiled (see _reject_unsupported_request), which its
        # inference then holds the cores for; None until then.
        self._hold_budget: HoldBudget | None = None
        # The kernel the compile returned (see compiled); None before that, and when nothing was compiled.
        self._compiled_kernel: "CompiledKernel | None" = None
        # Whether the test's profile was uploaded before the test ends (see mark_profile_uploaded).
        self._profile_uploaded = False

    @property
    def context(self) -> TestContext:
        """What the session lends the test."""
        return self._context

    @property
    def options(self) -> KernelOptions:
        """The options every kernel test of the session runs with."""
        return self._options

    @property
    def name(self) -> str:
        """The name of the kernel function."""
        return self._kernel_args.kernel_func.__name__

    @property
    def logical_nc_config(self) -> int:
        """The logical NeuronCore configuration the kernel is compiled for."""
        return self._kernel_args.compiler_input.logical_nc_config

    @property
    def request(self) -> KernelArgs:
        """The kernel under test, with its inputs and how it is compiled, run and validated."""
        return self._kernel_args

    def admit(self) -> None:
        """Check the test against the fetched-weight store it is bound to, then apply the session's options to the
        kernel's arguments: kernel debugging, the collector, the device dumps of the debugger mode, the perf-sim backend
        option of a performance analysis and the cap on neuronx-cc's jobs.

        Raises:
            FetchedWeightError: The test contradicts the store it is bound to (see ``_bind_fetched_weight``), before
                anything is changed.
        """
        options = self.options
        # A test bound to a fetched-weight store is checked first, before anything is changed, compiled or timed.
        self._bound_store = self._bind_fetched_weight()

        compiler_input = self.request.compiler_input
        compiler_input.enable_debugging = options.enable_kernel_debugging
        # Assign current collector to kernel_args (used by output_validator)
        self.request.collector = self.context.collector

        # Debugger mode: force device dump during compile+infer
        if self.context.trace_mode == TraceMode.Debugger:
            compiler_input.enable_device_dump = True

        # Inject perf sim backend option when perf analysis is enabled
        if options.perf_analysis_enabled:
            perf_sim_flag = "--internal-backend-options=--enable-perf-sim"
            if perf_sim_flag not in compiler_input.additional_cmd_args:
                compiler_input.additional_cmd_args.append(perf_sim_flag)

        # Cap neuronx-cc thread count so xdist workers share CPUs without thrashing
        if options.neuronx_cc_jobs is not None:
            jobs_flag = f"--jobs={options.neuronx_cc_jobs}"
            if not any(a.startswith("--jobs") for a in compiler_input.additional_cmd_args):
                compiler_input.additional_cmd_args.append(jobs_flag)
                logging.info("neuronx-cc jobs capped to %d", options.neuronx_cc_jobs)

    def plan(self) -> None:
        """Name the kernel's outputs and report the test's compile configuration. In a trace mode that runs the kernel
        on hardware, fail a request that cannot run there as declared and resolve its hardware-hold budget.

        Raises:
            InferenceException: The request cannot run on hardware as declared (see ``_reject_unsupported_request``).
        """
        # Named before the compile, which names them again: naming the outputs of a per-rank golden generates it,
        # and that stays outside the compile. The names also rename the outputs after inference.
        self._output_names = kernel_output_names(self.request)
        self._record_compile_config()

        # A request that cannot run on hardware as declared fails here, before its kernel is compiled. The checks
        # also resolve the hardware-hold budget its inference then holds the cores for.
        if self.context.trace_mode in _HARDWARE_TRACE_MODES:
            self._reject_unsupported_request()

    def compiler(self) -> NkiKernelCompiler | None:
        """The kernel compiler, made with the session's compile settings; None in a trace mode the kernel compiler
        skips.

        Raises:
            ImportError: The tracer cannot be imported.
        """
        # Asked of the class, since making a kernel compiler imports the tracer, which a skipped mode never loads.
        if NkiKernelCompiler.supports(self.context.trace_mode) is ModeSupport.SKIP:
            logging.info("Skipping compilation in simulator mode")
            return None

        # Made outside the timed compilation, so loading the tracer is neither timed nor reported as a compilation
        # failure.
        compiler = NkiKernelCompiler(self.options.compile_settings)

        logging.info(
            f"Running compilation for self.fs_config.artifacts_output_directory_path={self.context.output_directory!r}"
        )
        return compiler

    def compiled(self, artifact: "CompiledKernel | None") -> None:
        """Keep the kernel the compile returned, None when nothing was compiled, and record its MLIR-to-BIR and
        BIR-to-NEFF times."""
        self._compiled_kernel = artifact
        # Record MLIR→BIR and BIR→NEFF sub-phase timings from the compiled kernel
        if artifact is not None:
            collector = self.context.collector
            collector.record_timer(MetricName.MLIR_TO_BIR_TIME, artifact.mlir_time)
            collector.record_timer(MetricName.BIR_TO_NEFF_TIME, artifact.neuronx_cc_time)

    def dump_inputs(self) -> dict[str, str]:
        """Dump the kernel's inputs into the test's output directory, and return the input arguments that name them
        (see ``dump_kernel_inputs``)."""
        artifacts_dir = self.context.output_directory
        logging.info(f"Dumping kernel arguments for self.fs_config.artifacts_output_directory_path={artifacts_dir!r}")
        return dump_kernel_inputs(artifacts_dir, self.request, self._bound_store)

    def collect(self, local_artifact_download_path: str | None) -> None:
        """Rename the outputs that inference collected into ``local_artifact_download_path`` to their Python names (see
        ``_rename_neff_outputs_to_python_names``), then, when the session asks for a performance analysis, run it and,
        for a kernel that runs a separation pass, record the pass's metrics."""
        self._rename_neff_outputs_to_python_names(
            local_artifact_download_path, self._output_names, self.request.inference_args
        )
        # Run performance analysis if perf analysis is enabled
        if self.options.perf_analysis_enabled:
            artifacts_dir = self.context.output_directory
            logging.info("Running performance analysis")
            run_separated_perf_analysis(
                artifacts_dir,
                self.request.compiler_input.platform_target.value,
            )
            if self.request.compiler_input.separation_pass_mode != SeparationPassMode.NONE:
                record_separation_pass_metrics(self.context.collector, artifacts_dir)

    def separate(self, input_file_paths: dict[str, str]) -> None:
        """Run the single-compile separation pass, which runs the kernel again on the inputs ``input_file_paths`` names
        and validates no output; nothing when the pass is not available."""
        # single compile separation pass: hoist DMAs from the compiled unseparated NEFF and re-run on
        # hardware, without needing to re-compile to get a separated NEFF
        try:
            from .single_compile_separation_private import run_single_compile_separation_pass
        except ImportError:
            logging.warning("single_compile_separation_private not available, skipping single compile separation pass")
            return

        run_single_compile_separation_pass(self, input_file_paths)
        logging.info("Skipping output validation in compile-and-infer-and-separate mode")

    def parse_artifacts(self) -> None:
        """Parse the test's artifacts into its metrics."""
        self.context.collector.parse_artifacts(
            artifact_dir=self.context.output_directory,
            inference_artifact_dir=INF_ARTIFACT_DIR_NAME,
            target=self.request.compiler_input.platform_target.value,
        )

    def finish(self, status: TestStatus) -> None:
        """Upload the test's profile to Neuron Explorer when the session asks for it: always, or only for a test whose
        ``status`` is not a success. A profile uploaded before the test ends (see ``mark_profile_uploaded``) is not
        uploaded again."""
        # A separation run in ALWAYS mode uploads the separated pair itself and marks the profile uploaded, so that the
        # unseparated pair is not uploaded here.
        if self._profile_uploaded:
            return
        upload = self.options.upload_profile_to_explorer
        if upload:
            should_upload = upload == UploadProfileMode.ALWAYS or (
                upload == UploadProfileMode.ON_FAIL_ONLY and status != TestStatus.SUCCESS
            )
            if should_upload:
                self._upload_profile_to_explorer()

    def mark_profile_uploaded(self) -> None:
        """Note that the test's profile has been uploaded, so that ``finish`` uploads none when the test ends."""
        self._profile_uploaded = True

    def _bind_fetched_weight(self) -> BoundStore | None:
        """Check the test against the fetched-weight store it is bound to, and return the bound store.

        Returns ``None`` when the test generates its weights. Otherwise the store's id is first added as a dimension of
        the test's metrics, so that a test that fails here can be filtered like the others. Then:

        * the choices of the test that contradict the store are reported together in one ``FetchedWeightModeError``;
        * only if there are none, the test's arguments are checked against the store's manifest, which raises a
          ``FetchedWeightContractError`` on a mismatch.

        The test has as many ranks as it has collective ranks when its inputs come from a per-rank generator, and one
        rank when they are a plain mapping.
        """
        record = self.options.fetched_weight
        if record is None:
            return None
        self.context.collector.add_dimension({MetricName.FETCHED_WEIGHT_ID: record.store_id})

        problems = self._fetched_weight_mode_problems()
        if problems:
            listed = "".join(f"\n  - {problem}" for problem in problems)
            raise FetchedWeightModeError(f"Fetched-weight store {record.label} cannot be used with this test:{listed}")

        kernel_input = self.request.kernel_input
        per_rank = isinstance(kernel_input, PerRankLazyInputGenerator)
        rank_count = self.request.inference_args.collective_ranks if per_rank else 1
        return check_contract(record, normalize_kernel_input(kernel_input), rank_count)

    def _fetched_weight_mode_problems(self) -> list[str]:
        """List the choices of the test that contradict a fetched-weight store, which keeps the weights on the hosts.

        The simulator and birsim need the values of the weights on the controller, and a reused input directory is a
        second source for the inputs. An output comparison would use values derived from the arrays that only stand in
        for the weights, so a test may pass no validation arguments, or output shapes with no golden generator, and
        nothing else.
        """
        trace_mode = self.context.trace_mode
        problems = []
        if trace_mode in (TraceMode.Simulator, TraceMode.Debugger):
            problems.append(
                f"the {trace_mode.value} trace mode simulates the kernel on the controller, "
                "which needs the values of the weights"
            )

        if requests_birsim(self.request.compiler_input):
            problems.append(
                "birsim dumps are enabled (enable_birsim or a birsim compiler argument), "
                "and a dump needs the values of the weights"
            )

        kernel_input = self.request.kernel_input
        if isinstance(kernel_input, PerRankLazyInputGenerator) and kernel_input.input_artifacts_directory:
            problems.append(
                f"the per-rank inputs are reused from {kernel_input.input_artifacts_directory} "
                "(input_artifacts_directory), which would give the test two sources of inputs: that directory "
                "and the store"
            )

        validation_args = self.request.validation_args
        if validation_args is not None:
            golden = validation_args.golden_output
            if not (isinstance(golden, LazyGoldenGenerator) and golden.lazy_golden_generator is None):
                kind = type(golden).__name__
                if isinstance(golden, LazyGoldenGenerator):
                    kind += " with a lazy_golden_generator"
                problems.append(
                    f"validation_args.golden_output is a {kind}, which checks the outputs against values derived from "
                    "the arrays that only stand in for the stored weights; pass no validation_args, or a "
                    "LazyGoldenGenerator without a lazy_golden_generator"
                )
        return problems

    def _record_compile_config(self) -> None:
        """Report the kernel invocation's :class:`CompileConfig` as a coverage item of the test, when the session
        records junit properties."""
        record_property = self.context.record_property
        if record_property is not None:
            config = CompileConfig.of(self.request)
            record_property(JunitProperty(COVERAGE_ITEM_PROPERTY, config.to_json()))

    def _reject_unsupported_request(self) -> None:
        """Fail, before its kernel is compiled, a request whose inference cannot run on hardware as declared, and
        resolve the hardware-hold budget that inference holds its cores for.

        A multi-node request (see ``is_multi_node_request``) fails if it uses any setting multi-node execution does not
        support, and the failure names each one. The budget is resolved here, once, so a budget that is not allowed
        fails before compilation too; ``infer`` then holds the cores for this budget without resolving or
        recording it again.

        Raises:
            InferenceException: The request is a multi-node request using a setting multi-node execution does not
                support, or its hold budget is rejected (see ``_resolve_hold_budget``).
        """
        if is_multi_node_request(self.request):
            unsupported = self._unsupported_multi_node_settings()
            if unsupported:
                ranks = self.request.inference_args.collective_ranks
                lnc_config = self.request.compiler_input.logical_nc_config
                raise InferenceException(
                    f"Unsupported multi-node request: {ranks} ranks at lnc_config={lnc_config} need "
                    f"{calculate_total_needed_physical_cores(ranks, lnc_config)} physical cores, more than the "
                    f"{MULTINODE_CORE_THRESHOLD} one host is selected for, and multi-node execution does not support "
                    + "; ".join(unsupported)
                )
        self._hold_budget = self._resolve_hold_budget()

    def _unsupported_multi_node_settings(self) -> list[str]:
        """Each setting of the test that multi-node execution does not support, named with the option that selects it;
        empty if the test uses none.

        Multi-node execution runs at ``SUPPORTED_GROUP_LNC_CONFIG``, profiles global rank 0 only and validates the
        output of every rank against a golden of that rank's own, so it needs validation arguments with a per-rank
        golden: an accuracy run that would skip validation, or validate a golden every rank shares, is not supported.
        It runs no separation pass, device dumps, debugger or performance analysis. The placement of each host's
        capture sets the runtime variables in ``PLACEMENT_RESERVED_ENV``, so the test may not set any of them, whatever
        the value.
        """
        compiler_input = self.request.compiler_input
        inference_args = self.request.inference_args
        unsupported: list[str] = []
        if compiler_input.logical_nc_config != SUPPORTED_GROUP_LNC_CONFIG:
            unsupported.append(
                f"lnc_config={compiler_input.logical_nc_config} (it runs at lnc_config={SUPPORTED_GROUP_LNC_CONFIG})"
            )
        if inference_args.profile_all_ranks:
            unsupported.append("profiling every rank (profile_all_ranks; it profiles global rank 0 only)")
        if self.context.trace_mode == TraceMode.CompileAndInferAndSeparate:
            unsupported.append(f"the {TraceMode.CompileAndInferAndSeparate.value} trace mode")
        if compiler_input.separation_pass_mode != SeparationPassMode.NONE:
            unsupported.append(f"a separation pass (separation_pass_mode={compiler_input.separation_pass_mode.value})")
        if self.context.trace_mode == TraceMode.Debugger:
            # The debugger mode turns device dumps on itself, so they are not named apart from it.
            unsupported.append(f"the {TraceMode.Debugger.value} trace mode")
        elif compiler_input.enable_device_dump:
            unsupported.append("device dumps (enable_device_dump)")
        if self.options.perf_analysis_enabled:
            unsupported.append("performance analysis (--enable-perf-analysis)")
        validation_args = self.request.validation_args
        if validation_args is None:
            unsupported.append("an accuracy run without validation arguments, which would skip validating every rank")
        elif (
            isinstance(validation_args.golden_output, LazyGoldenGenerator)
            and validation_args.golden_output.lazy_golden_generator is None
        ):
            # Inspects the generator rather than the golden, which would be generated now rather than after inference.
            unsupported.append(
                "an accuracy run whose golden output has no generator, which would skip validating every rank"
            )
        elif not isinstance(validation_args.golden_output, PerRankLazyGoldenGenerator):
            # A golden every rank shares is compared on rank 0 only, on one host as on a group, so a test would mean
            # one thing on one host and another on a group if the group applied it to every rank instead.
            unsupported.append(
                "a golden output every rank shares (it validates each rank against a golden of its own, so pass a "
                "PerRankLazyGoldenGenerator as the collective test framework does)"
            )
        reserved = sorted(PLACEMENT_RESERVED_ENV.intersection(inference_args.env_vars or {}))
        if reserved:
            unsupported.append(
                f"setting {', '.join(reserved)} in env_vars (the placement of each host's capture sets them)"
            )
        return unsupported

    def infer(self, input_file_paths: dict[str, str], *, artifacts_dir: str | None = None) -> str | None:
        """Run the compiled kernel on the inputs ``input_file_paths`` names, from the artifact directory
        ``artifacts_dir``, by default the test's output directory, and return the directory its outputs were collected
        to: in the simulator in that trace mode, and on hardware using neuron-explorer in any other.

        The test's hardware-hold budget is resolved before any host is requested, so a budget that is not allowed
        fails the test without contacting a host: when the test is executed, before its kernel was compiled (see
        ``_reject_unsupported_request``), and otherwise here. Every attempt queues for, and locks, its cores for that
        one budget (see ``HostRunner.run``). The hosts of a multi-node target are each sent only the files of the ranks
        they run (see ``_prepared``).
        """
        if artifacts_dir is None:
            artifacts_dir = self.context.output_directory

        logging.info(f"Running inference for self.fs_config.artifacts_output_directory_path={artifacts_dir!r}")

        if self.context.trace_mode == TraceMode.Simulator:
            return self._run_simulator_inference(artifacts_dir)

        hold_budget = self._hold_budget if self._hold_budget is not None else self._resolve_hold_budget()

        # Stage uCode lib into the artifacts dir
        ucode_lib_path = self.options.ucode_lib_path
        if ucode_lib_path:
            dest = os.path.join(artifacts_dir, os.path.basename(ucode_lib_path))
            shutil.copy(ucode_lib_path, dest)
            logging.info(f"Staged uCode lib for upload: {dest}")

        # Stage the test's extra files (e.g. GPSIMD kernel libraries) into the artifacts dir
        for extra_file in self.request.inference_args.extra_artifact_files or []:
            dest = os.path.join(artifacts_dir, os.path.basename(extra_file))
            shutil.copy(extra_file, dest)
            logging.info(f"Staged extra artifact for upload: {dest}")

        # Timed over every attempt of this call and recorded once, as the sum: a metric reaches the results by its first
        # data point only. Nothing is recorded when no check ran, so that the phase is reported as not run.
        with self.context.collector.cumulative_timer(
            MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME
        ) as presence_check_timer:
            job = _InferenceJob(
                backend=self,
                platform_target=self.request.compiler_input.platform_target,
                collective_ranks=self.request.inference_args.collective_ranks,
                lnc_config=self.request.compiler_input.logical_nc_config,
                hold_budget=hold_budget,
                input_file_paths=input_file_paths,
                artifacts_dir=artifacts_dir,
                bound_store=self._bound_store,
                presence_check_timer=presence_check_timer,
            )
            return self.context.hosts.run(job)

    @staticmethod
    def _check_fetched_weight_presence(execution_host: Host, bound: BoundStore) -> None:
        """Check that every physical host of ``execution_host`` holds the files of the bound store.

        Each host reports the files it lacks or holds with another size, and nothing on it changes. A host that holds
        them all is logged with the number of files and the seconds its check took. Raises ``FetchedWeightMissing``
        with the report of every host that lacks files, once all the hosts have been checked.

        An error from a host that cannot be checked is tagged with that host and raised at once, and the hosts after
        it are not checked. The hosts before it that lack files are logged first, because the error is all the caller
        gets. An answer that is not a report raises a ``FetchedWeightError`` that cannot say which host gave it, so
        the error raised in its place names the host.
        """
        label = bound.record.label
        expected = bound.expected_files()
        reports: dict[str, FilePresenceReport] = {}
        for host in execution_host.hosts:
            host_id = host.get_host_id()
            started = time.perf_counter()
            try:
                report = host.check_files(expected)
            except Exception as e:
                if reports:
                    logging.warning(
                        f"Fetched-weight store {label} is incomplete on {', '.join(reports)}, and the file check of "
                        f"{host_id} then failed, which ends the check of the target. {describe_by_host(reports)}"
                    )
                if isinstance(e, FetchedWeightError):
                    named = FetchedWeightError(f"[{host_id}] {e}")
                    tag_failed_host(named, host_id)
                    raise named from e
                tag_failed_host(e, host_id)
                raise
            if report.ok:
                seconds = time.perf_counter() - started
                logging.info(
                    f"Fetched-weight store {label} is present on {host_id}: {len(expected)} files checked in "
                    f"{seconds:.2f} s"
                )
            else:
                reports[host_id] = report
        if reports:
            raise FetchedWeightMissing(label, reports)

    @contextmanager
    def _prepared(
        self, target: Host, input_file_paths: dict[str, str], artifacts_path: str
    ) -> Iterator[tuple[_StagedMember, ...] | None]:
        """Prepare ``target`` for the test's capture from the artifact directory ``artifacts_path``, and yield what each
        member of a multi-node target runs.

        A single host is sent the whole artifact directory, and None is yielded. The inputs of a multi-node target are
        first split among its hosts (see ``_stage_member_inputs``); the k-th host is then sent exactly the files staged
        for member k, and the staged members are yielded in rank order.
        """
        context = self.context
        if not isinstance(target, SshHostGroup):
            with target.prepare_host(
                target_directory=artifacts_path,
                skip_remote_cleanup=context.skip_remote_cleanup,
                collector=context.collector,
                force_local_cleanup=context.force_local_cleanup,
            ):
                yield None
            return
        staged_members = self._stage_member_inputs(target, input_file_paths, artifacts_path)
        with target.prepare_host(
            target_directory=artifacts_path,
            skip_remote_cleanup=context.skip_remote_cleanup,
            collector=context.collector,
            force_local_cleanup=context.force_local_cleanup,
            upload_selections=[member.upload_selection for member in staged_members],
        ):
            yield staged_members

    def _stage_member_inputs(
        self, group: SshHostGroup, input_file_paths: dict[str, str], artifacts_path: str
    ) -> tuple[_StagedMember, ...]:
        """Split the test's inputs among the hosts of ``group`` and choose the files each host is sent from the artifact
        directory ``artifacts_path``.

        Member k, on the k-th host, runs the k-th of equal consecutive runs of the global ranks. Per-rank inputs are
        listed in a manifest with one row per rank: it is sliced into a manifest per member, written into the artifact
        directory, whose row j is the member's worker j, and the member is sent the tensors its rows name and that
        manifest. Inputs every rank shares are sent to every member, which runs them with the test's own input
        arguments. Every member is also sent the NEFF, the uCode library when one is staged, and the test's extra
        artifact files. Nothing is copied: each file is sent from where it is, which for inputs replayed from an earlier
        run is that run's directory.

        Raises:
            InferenceException: The ranks do not split evenly across the hosts, or the manifest cannot be read or does
                not list one row per rank, or a file a member needs does not exist or has the name of another file it
                is sent. Nothing was sent to any host, and no other host would find the inputs different.
        """
        world_size = self.request.inference_args.collective_ranks
        member_count = len(group.hosts)
        ranks_per_member, uneven = divmod(world_size, member_count)
        if uneven or not ranks_per_member:
            raise InferenceException(
                f"{world_size} ranks do not split evenly across the {member_count} hosts of group {group.get_host_id()}"
            )
        manifest = input_file_paths.get(MULTI_INPUT_ARG)
        shared_files = [NEFF_NAME]
        ucode_lib_path = self.options.ucode_lib_path
        if ucode_lib_path:
            shared_files.append(os.path.basename(ucode_lib_path))
        # infer staged these next to the NEFF.
        shared_files += [
            os.path.basename(extra_file) for extra_file in self.request.inference_args.extra_artifact_files or []
        ]
        shared_files += [path for arg_name, path in input_file_paths.items() if arg_name != MULTI_INPUT_ARG]
        shared_input_args = format_kernel_input_args(self.request, input_file_paths)
        staged: list[_StagedMember] = []
        try:
            rows = None if manifest is None else read_manifest(os.path.join(artifacts_path, manifest), artifacts_path)
            for index in range(member_count):
                global_ranks = range(index * ranks_per_member, (index + 1) * ranks_per_member)
                if rows is None:
                    selection = build_member_payload(
                        member_index=index,
                        rows=(),
                        shared_files=shared_files,
                        artifact_dir=artifacts_path,
                        manifest_path=None,
                    )
                    staged.append(_StagedMember(global_ranks, shared_input_args, selection))
                    continue
                own_rows = member_rows(rows, index, ranks_per_member, world_size=world_size)
                own_manifest = member_manifest_name(index)
                write_member_manifest(own_rows, os.path.join(artifacts_path, own_manifest))
                selection = build_member_payload(
                    member_index=index,
                    rows=own_rows,
                    shared_files=shared_files,
                    artifact_dir=artifacts_path,
                    manifest_path=own_manifest,
                )
                staged.append(_StagedMember(global_ranks, f"{MULTI_INPUT_ARG} {own_manifest}", selection))
        except (OSError, ValueError) as e:
            # A local failure: raised as an inference failure so that it is not taken for a failure of the host.
            raise InferenceException(
                f"Staging the inputs of the {member_count} hosts of group {group.get_host_id()} failed: {e}"
            ) from e
        return tuple(staged)

    def _resolve_hold_budget(self) -> HoldBudget:
        """Resolve the hardware-hold budget of the test's inference, then record it and log where it came from (see
        ``record_hold_budget``).

        A multi-node request (see ``is_multi_node_request``) is held to the minimum of a capture across the hosts of
        the smallest deployment multi-node execution runs on: its launch checks the rendezvous on every host inside the
        lease before its capture starts (see ``minimum_group_hold_budget``). Any other request is held to the minimum
        of a capture on one host.

        Raises:
            InferenceException: The test declares a budget that is not a positive number of seconds, that exceeds
                ``MAX_HOLD_BUDGET_SECONDS`` or that is shorter than the request's minimum, or declares none and the
                default is shorter than that minimum (see ``resolve_hold_budget``); or the removed lock-timeout variable
                is set (see ``reject_removed_lock_timeout_variable``).
        """
        minimum = (
            minimum_group_hold_budget(min(SUPPORTED_GROUP_MEMBER_COUNTS))
            if is_multi_node_request(self.request)
            else SINGLE_HOST_HOLD_BUDGET_MINIMUM
        )
        try:
            reject_removed_lock_timeout_variable(os.environ)
            hold_budget = resolve_hold_budget(self.request.inference_args.hold_budget_seconds, minimum=minimum)
        except HoldBudgetError as e:
            raise InferenceException(f"Hardware-hold budget rejected before requesting a host: {e}") from e
        record_hold_budget(self.context.collector, hold_budget)
        return hold_budget

    def _run_profiler_on_host(
        self,
        execution_host: Host,
        input_file_paths: dict[str, str],
        collector: IMetricsCollector,
        *,
        artifacts_dir: str,
        hold_budget: HoldBudget,
        staged_members: Sequence[_StagedMember] | None = None,
    ) -> str | None:
        """Run neuron-explorer on the prepared target, from the artifact directory ``artifacts_dir``, as one inference
        request whose cores stay locked for ``hold_budget``, and return the local artifact directory.

        On a single host, which ``staged_members`` None stands for, the request's one member runs every rank. On a
        multi-node target, member k of the request runs ``staged_members[k]``, as its host was prepared for (see
        ``_multi_node_members``). The target renders each member's capture with ``render_member`` once the member's
        cores are committed, under its launch plan's deadline, which the capture cuts on its host, as it starts, so that
        it ends before the member's lock expires there; a local host's lock never expires, and its capture runs for
        the planned duration.
        """
        options = self.options
        kernel_input_args = format_kernel_input_args(self.request, input_file_paths)

        env_vars: dict[str, str] = self.request.inference_args.env_vars or {}
        separation_pass_enabled = self.request.compiler_input.separation_pass_mode != SeparationPassMode.NONE
        single_compile_separation_enabled = self.context.trace_mode == TraceMode.CompileAndInferAndSeparate
        if (
            options.enable_kernel_debugging
            or options.enable_dge_notifs
            or separation_pass_enabled
            or single_compile_separation_enabled
            or options.perf_analysis_enabled
        ):
            if NEURON_RT_ENABLE_DGE_NOTIFICATIONS not in env_vars:
                env_vars[NEURON_RT_ENABLE_DGE_NOTIFICATIONS] = "1"

        # The placement of every member of a multi-node capture sets the UltraServer mode itself and refuses a request
        # that sets it, so the request keeps the test's value for that refusal to name.
        if staged_members is None and env_vars.get(NEURON_RT_ULTRASERVER_MODE) is not None:
            env_vars[NEURON_RT_ULTRASERVER_MODE] = "4"  # force single node mode on Ultraservers by default

        if self.request.compiler_input.platform_target.value == "trn3_a0":
            env_vars["NEURON_RT_ALLOW_LEGACY_NEFF"] = "1"

        # Point the runtime at the uploaded uCode lib
        if options.ucode_lib_path:
            env_vars[NEURON_RT_UCODE_LIB_PATH] = f"./{os.path.basename(options.ucode_lib_path)}"

        # Forward the IRAM cache block size config to the execution host if set locally.
        # Value-only passthrough — no file to stage.
        iram_block_size = os.environ.get(NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB)
        if iram_block_size:
            env_vars[NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB] = iram_block_size

        # Forward the instruction-fetch-on-H2D toggle to the execution host if set locally.
        # Value-only passthrough — no file to stage.
        instr_fetch_on_h2d = os.environ.get(NEURON_RT_INSTR_FETCH_ON_H2D)
        if instr_fetch_on_h2d is not None:
            env_vars[NEURON_RT_INSTR_FETCH_ON_H2D] = instr_fetch_on_h2d

        # Save and download all outputs when determinism check or profile all runs is enabled.
        # Otherwise, only save/download the last execution's outputs.
        save_all_outputs = saves_all_outputs(self.request.inference_args)

        force_clean_input_writes: bool = (
            self.request.inference_args.num_runs > 1 if self.request.inference_args.num_runs is not None else False
        )

        def profiler_commands(
            member_input_args: str,
            member_layout: MemberLayout | None = None,
            capture_timeout: CaptureTimeout | None = None,
        ) -> ProfilerCommands:
            """The commands of a capture of ``member_input_args``, as the part of the world ``member_layout`` describes
            (the whole world when None) and under ``capture_timeout``."""
            return ProfilerCommands(
                num_runs=self.request.inference_args.resolved_num_runs,
                profile_all_runs=self.request.inference_args.profile_all_runs,
                profiler_binary_path=options.profiler_binary_path,
                kernel_input_args=member_input_args,
                metrics_enabled=self.context.collector.metrics_enabled
                or separation_pass_enabled
                or single_compile_separation_enabled,
                collective_ranks=self.request.inference_args.collective_ranks,
                profile_all_ranks=self.request.inference_args.profile_all_ranks,
                env_vars=env_vars,
                perf_analysis_enabled=options.perf_analysis_enabled,
                hw_profile_enabled=options.hw_profile_enabled,
                save_all_outputs=save_all_outputs,
                force_clean_input_writes=force_clean_input_writes,
                separation_pass_enabled=separation_pass_enabled or single_compile_separation_enabled,
                explorer_binary_path=options.explorer_binary_path,
                capture_timeout=capture_timeout,
                member_layout=member_layout,
            )

        if staged_members is None:
            members, render_member = self._single_host_member(kernel_input_args, profiler_commands, save_all_outputs)
        else:
            members, render_member = self._multi_node_members(staged_members, profiler_commands, save_all_outputs)

        request = InferenceExecutionRequest(
            collective_ranks=self.request.inference_args.collective_ranks,
            lnc_config=self.request.compiler_input.logical_nc_config,
            hold_budget=hold_budget,
            skip_core_reset=options.skip_core_reset,
            env_vars=env_vars,
            members=members,
            target_directory=artifacts_dir,
        )
        return execution_host.execute_inference(request, render_member, collector)

    def _single_host_member(
        self,
        kernel_input_args: str,
        profiler_commands: Callable[..., ProfilerCommands],
        save_all_outputs: bool,
    ) -> tuple[tuple[MemberExecutionSpec, ...], Callable[[MemberLaunchPlan], str]]:
        """The one member of a single host's request, running every rank, and the rendering of its capture."""
        profiler_cmds = profiler_commands(kernel_input_args)

        def render_member(plan: MemberLaunchPlan) -> str:
            return logged_capture(profiler_cmds.hardware_command_for(plan.capture_timeout))

        member = self._member_spec(
            member_index=0,
            global_ranks=range(self.request.inference_args.collective_ranks),
            profiled=self.options.hw_profile_enabled,
            kernel_input_args=kernel_input_args,
            profiler_cmds=profiler_cmds,
            save_all_outputs=save_all_outputs,
        )
        return (member,), render_member

    def _multi_node_members(
        self,
        staged_members: Sequence[_StagedMember],
        profiler_commands: Callable[..., ProfilerCommands],
        save_all_outputs: bool,
    ) -> tuple[tuple[MemberExecutionSpec, ...], Callable[[MemberLaunchPlan], str]]:
        """The members of a multi-node request, member k running ``staged_members[k]``, and the rendering of each
        member's capture.

        Each member runs its ranks as its part of the world, from its own inputs. Only global rank 0, the first worker
        of member 0, is profiled, and only while hardware profiling is enabled: that member alone collects traces and
        processes them once its cores are released. A member's capture is rendered as the part of the world its launch
        plan runs, under the plan's deadline.
        """
        world_size = self.request.inference_args.collective_ranks

        def layout(member_index: int, global_ranks: range) -> MemberLayout:
            return MemberLayout(
                world_size=world_size,
                workers_on_member=len(global_ranks),
                global_rank_offset=global_ranks.start,
                profile_this_member=(member_index == _PROFILED_MEMBER_INDEX and self.options.hw_profile_enabled),
            )

        members: list[MemberExecutionSpec] = []
        for index, staged in enumerate(staged_members):
            member_layout = layout(index, staged.global_ranks)
            members.append(
                self._member_spec(
                    member_index=index,
                    global_ranks=staged.global_ranks,
                    profiled=member_layout.profile_this_member,
                    kernel_input_args=staged.kernel_input_args,
                    profiler_cmds=profiler_commands(staged.kernel_input_args, member_layout),
                    save_all_outputs=save_all_outputs,
                )
            )

        def render_member(plan: MemberLaunchPlan) -> str:
            member_cmds = profiler_commands(
                members[plan.member_index].kernel_input_args,
                layout(plan.member_index, plan.global_rank_range),
                plan.capture_timeout,
            )
            return logged_capture(member_cmds.get_hardware_command())

        return tuple(members), render_member

    def _member_spec(
        self,
        *,
        member_index: int,
        global_ranks: range,
        profiled: bool,
        kernel_input_args: str,
        profiler_cmds: ProfilerCommands,
        save_all_outputs: bool,
    ) -> MemberExecutionSpec:
        """Member ``member_index`` of the request, running ``global_ranks`` with the capture of ``profiler_cmds``.

        It collects what ``_files_to_copy`` selects, processes its profile after the lock when the capture records one,
        and is declared to write every output the capture saves for its ranks and the raw traces it records.
        """
        return MemberExecutionSpec(
            member_index=member_index,
            global_rank_offset=global_ranks.start,
            workers=len(global_ranks),
            profiled=profiled,
            kernel_input_args=kernel_input_args,
            post_lock_command=_post_lock_command(profiler_cmds),
            files_to_copy=_files_to_copy(profiler_cmds, save_all_outputs),
            required_capture_artifacts=declared_capture_artifacts(
                self._capture_output_names(),
                # A collective capture writes each rank's outputs into a directory of that rank.
                global_ranks if self.request.inference_args.collective_ranks > 1 else None,
                self.request.inference_args.resolved_num_runs,
                save_all_outputs,
                profiler_cmds.expected_ntff_files,
            ),
        )

    def _capture_output_names(self) -> list[str]:
        """Names under which the capture saves the outputs the test names, in output order; none when it names none."""
        output_names = kernel_output_names(self.request)
        if not output_names:
            return []
        compiled = self._compiled_kernel
        return neff_output_names(output_names, compiled.input_output_aliases if compiled is not None else None)

    def _run_simulator_inference(self, artifacts_dir: str) -> str | None:
        """Run the kernel in the simulator (``nki.simulate``, or ``nki.multi_rank_simulate`` for a test with
        collective ranks) and dump its outputs for validation into the artifact directory
        ``artifacts_dir`` (see ``_dump_output_tensors``), and return the directory they were dumped to; None when no
        rank returns an output.

        Raises:
            InferenceException: The simulation or the dump of its outputs failed; the failure is its cause.
        """
        from .simulation_setup import run_simulator_inference

        try:
            with self.context.collector.timer(MetricName.SIMULATION_TIME):
                outputs = run_simulator_inference(self.request)
            if outputs.is_empty:
                return None
            return self._dump_output_tensors(outputs, artifacts_dir)
        except Exception as e:
            raise InferenceException(str(e)) from e

    @staticmethod
    def _dump_output_tensors(outputs: "SimulatorOutputs", artifacts_dir: str) -> str:
        """Dump ``outputs`` into the inference artifact directory of ``artifacts_dir``, each to a file named after its
        output, and return that directory. The outputs of a multi-rank simulation are dumped into each rank's
        directory, as a capture with collectives saves them."""
        output_path = os.path.join(artifacts_dir, INF_ARTIFACT_DIR_NAME)
        if outputs.is_multi_rank:
            for rank_id, rank_outputs in enumerate(outputs.ranks):
                dump_tensors(os.path.join(output_path, rank_output_directory(rank_id)), rank_outputs, lambda name: name)
        else:
            (single_rank_outputs,) = outputs.ranks
            dump_tensors(output_path, single_rank_outputs, lambda name: name)
        return output_path

    def _saved_output_runs(self, inference_args: InferenceArgs) -> tuple[int, ...]:
        """Executions, counted from 1 and in order, whose outputs a capture of ``inference_args`` saves (see
        ``saved_run_indices``): every one when the executions are compared for determinism or each is profiled, else
        only the last. A backend that runs the kernel another way says which executions its outputs come from.

        Raises:
            ValueError: ``inference_args`` sets no positive number of executions.
        """
        return saved_run_indices(inference_args.resolved_num_runs, saves_all_outputs(inference_args))

    def _rename_neff_outputs_to_python_names(
        self, artifact_path: str | None, output_names: list[str] | None, inference_args: InferenceArgs
    ) -> None:
        """Rename the files of each output the capture saved under a name other than its Python-level name, which
        validation reads, to that name. The compiled kernel names an output written in place over an input after that
        input (see ``neff_output_names``).

        The files of every execution whose outputs were saved (see ``_saved_output_runs``) are renamed. Execution k > 1
        saves its outputs with the suffix ``.k`` (see ``run_output_file_name``), which the renamed file keeps: with
        three executions saved, ``x``, ``x.2`` and ``x.3`` become ``x_out``, ``x_out.2`` and ``x_out.3``. Files are
        renamed at the top of the artifact directory and in each rank's output directory, where a capture with
        collectives saves the outputs of that rank. The saved executions are looked up only when an output needs
        renaming.
        """
        if artifact_path is None or self._compiled_kernel is None or not output_names:
            # The simulation mode does not compile the kernel and produces no
            # downloaded artifact directory, so there is nothing to rename.
            return

        neff_names = neff_output_names(output_names, self._compiled_kernel.input_output_aliases)
        renamed_outputs = [
            (python_name, neff_name)
            for python_name, neff_name in zip(output_names, neff_names, strict=True)
            if neff_name != python_name
        ]
        if not renamed_outputs:
            return
        saved_runs = self._saved_output_runs(inference_args)
        rank_dirs = rank_output_dirs(artifact_path)
        output_dirs = [artifact_path, *rank_dirs]
        for python_name, neff_name in renamed_outputs:
            renames = [
                (run_output_file_name(neff_name, run_index), run_output_file_name(python_name, run_index))
                for run_index in saved_runs
            ]
            renamed = 0
            for output_dir in output_dirs:
                for saved_name, python_file_name in renames:
                    src = os.path.join(output_dir, saved_name)
                    if os.path.exists(src):
                        os.rename(src, os.path.join(output_dir, python_file_name))
                        renamed += 1
            if renamed:
                file_count = "" if renamed == 1 else f" ({renamed} files)"
                logging.info(f"Renamed output {neff_name} -> {python_name}{file_count}")
            else:
                # A capture with collectives saves each rank's outputs in that rank's directory, never at the top.
                first_dir = (
                    os.path.join(artifact_path, f"{RANK_OUTPUT_DIRECTORY_PREFIX}*") if rank_dirs else artifact_path
                )
                looked_for = len(output_dirs) * len(renames)
                more = f" and {looked_for - 1} more" if looked_for > 1 else ""
                logging.warning(f"Expected output file not found: {os.path.join(first_dir, renames[0][0])}{more}")

    def validate(self, local_artifact_download_path: str | None) -> None:
        """Run output validation phase."""
        if local_artifact_download_path is None:
            logging.warning("Skipping output validation due to missing output artifact path")
            return

        # Skip validation if separation pass is enabled (invalidates output)
        if self.request.compiler_input.separation_pass_mode != SeparationPassMode.NONE:
            logging.info("Skipping output validation because separation_pass_mode is enabled")
            return

        collector = self.context.collector
        artifacts_dir = self.context.output_directory
        logging.info(f"Running validation for self.fs_config.artifacts_output_directory_path={artifacts_dir!r}")
        # Time the validation phase
        with collector.timer(MetricName.VALIDATION_TIME):
            try:
                abs_out_file_paths = []
                output_path = pathlib.Path(local_artifact_download_path)
                for file_name in output_path.iterdir():
                    if file_name.is_file():
                        abs_out_file_paths.append(file_name.absolute().as_posix())
                    elif file_name.is_dir() and file_name.name.startswith("output_worker_"):
                        # Include files from per-rank output directories
                        for rank_file in file_name.iterdir():
                            if rank_file.is_file():
                                abs_out_file_paths.append(rank_file.absolute().as_posix())

                validation_log_filepath = os.path.join(
                    artifacts_dir,
                    INF_ARTIFACT_DIR_NAME,
                    "log-validate.txt",
                )

                # Run determinism check if enabled and not simulating
                if self.request.inference_args.enable_determinism_check:
                    if self.context.trace_mode == TraceMode.Simulator:
                        logging.warning("Skipping determinism check; simulation does not produce multiple outputs.")
                    else:
                        # Build list of paths to check (per-rank for collectives, single path otherwise)
                        if self.request.inference_args.collective_ranks > 1:
                            check_paths = [
                                (
                                    rank,
                                    os.path.join(local_artifact_download_path, f"output_worker_{rank}"),
                                )
                                for rank in range(self.request.inference_args.collective_ranks)
                            ]
                        else:
                            check_paths = [(None, local_artifact_download_path)]

                        for rank, path in check_paths:
                            checker = DeterminismChecker(
                                self.request,
                                path,
                                self.request.inference_args.resolved_num_runs,
                                collector,
                                logfile_path=validation_log_filepath,
                                rank_id=rank,
                            )
                            checker.check()

                # Every rank of a multi-node run carries a per-rank golden (see ``_unsupported_multi_node_settings``),
                # which the validator compares on every rank.
                OutputValidator(
                    self.request,
                    abs_out_file_paths,
                ).validate(
                    logfile_path=validation_log_filepath,
                    enable_histograms=self.options.enable_validation_histograms,
                )

            except Exception as e:
                raise ValidationException(str(e)) from e

    def debug(self, local_artifact_download_path: str | None) -> None:
        """Run nki.debug on the device dumps that inference collected into the ``debug_output`` directory of
        ``local_artifact_download_path``, at the tolerances of the kernel's validation arguments, or at rtol 1e-2 and
        atol 1e-1 without them.

        Raises:
            InferenceException: Inference collected no artifacts (``local_artifact_download_path`` is None).
        """
        if local_artifact_download_path is None:
            raise InferenceException("Debugger mode requires inference artifacts but none were produced")

        from .debugger_setup import run_debugger_inference

        dump_dir = os.path.join(local_artifact_download_path, "debug_output")

        rtol, atol = 1e-2, 1e-1
        validation_args = self.request.validation_args
        if validation_args is not None:
            rtol = validation_args.relative_accuracy
            atol = validation_args.absolute_accuracy

        lnc = self.request.compiler_input.logical_nc_config
        platform_target = self.request.compiler_input.platform_target

        options = self.options
        logging.info(f"Running nki.debug for {dump_dir}")
        run_debugger_inference(
            self.request.kernel_func,
            single_core_kernel_input(self.request),
            dump_dir,
            core_id=options.debugger_core_id,
            interactive=options.debugger_interactive,
            rtol=rtol,
            atol=atol,
            lnc=lnc,
            platform_target=platform_target,
        )

    def _upload_profile_to_explorer(self, *, artifacts_dir: str | None = None) -> None:
        """Upload the NEFF and NTFF profiling artifacts of the artifact directory ``artifacts_dir``, by default the
        test's output directory, to Neuron Explorer, and record the URL of the uploaded profile as a dimension."""
        try:
            from .explorer_upload_private import upload_profile_to_explorer
        except ImportError:
            logging.warning("explorer_upload_private not available, skipping explorer upload")
            return

        if artifacts_dir is None:
            artifacts_dir = self.context.output_directory
        profile_url = upload_profile_to_explorer(artifacts_dir)
        if profile_url:
            self.context.collector.add_dimension({MetricName.EXPLORER_PROFILE_URL: profile_url})


def kernel_backend_factory(options: KernelOptions) -> Callable[[TestContext, KernelArgs], KernelBackend]:
    """The factory of the backends of the kernel tests of a session with ``options``: it makes the backend of each test
    from the test's context and kernel arguments (see ``Orchestrator``)."""

    def make(context: TestContext, kernel_args: KernelArgs) -> KernelBackend:
        return KernelBackend(context, kernel_args, options)

    return make
