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
import json
import logging
import math
import multiprocessing
import os
import pathlib
import pickle
import re
import shutil
import subprocess
import time
import traceback
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
from _pytest.config import Config

from . import feature_flag_helper
from .bir_neff_cache import CompiledKernel
from .common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    NEFF_NAME,
    CompilerArgs,
    InferenceArgs,
    JunitProperty,
    KernelArgs,
    LazyGoldenGenerator,
    NeuronDeviceInfo,
    NKICompilationMode,
    PerRankLazyGoldenGenerator,
    PerRankLazyInputGenerator,
    Platforms,
    SeparationPassMode,
    TraceMode,
    UploadProfileMode,
    normalize_golden_output,
    normalize_kernel_input,
)
from .core_lock_manager import calculate_total_needed_physical_cores
from .determinism_checker import DeterminismChecker
from .exceptions import (
    CompilationException,
    DeploymentIncompatibleError,
    FetchedWeightError,
    FetchedWeightMissing,
    InferenceException,
    TestStatus,
    ValidationException,
)
from .fetched_weights import (
    BoundStore,
    FetchedWeightModeError,
    FetchedWeightRecord,
    HostPath,
    check_contract,
)
from .file_presence import FilePresenceReport, describe_by_host
from .hold_budget import (
    MAX_HOLD_BUDGET_SECONDS,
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
    HostManager,
    SshHostGroup,
    minimum_group_hold_budget,
    tag_failed_host,
)
from .host_state import MULTINODE_CORE_THRESHOLD, SUPPORTED_GROUP_LNC_CONFIG, SUPPORTED_GROUP_MEMBER_COUNTS
from .inference_execution import (
    RANK_OUTPUT_DIRECTORY_PREFIX,
    InferenceExecutionRequest,
    MemberExecutionSpec,
    MemberLaunchPlan,
    declared_capture_artifacts,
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
from .metrics_collector import IMetricsCollector, MetricName
from .negative_test_helpers import is_in_negative_test_context
from .output_validator import OutputValidator
from .persistent_input_cache import link_raw_memmap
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
)
from .s3_utils import parse_s3_uri

# NeuronCore counts, summed over its devices, that a host of a supported platform reports.
_HOST_NEURON_CORE_COUNTS = (4, 8, 16, 32, 64, 128)

# Trace modes that run the compiled kernel on hardware hosts.
_HARDWARE_TRACE_MODES = frozenset({TraceMode.CompileAndInfer, TraceMode.CompileAndInferAndSeparate, TraceMode.Debugger})

# Kernel input argument naming a manifest that lists the inputs of every rank, one row per rank.
_MULTI_INPUT_ARG = "--multi-input"

# Member of a multi-node request that records the profile: global rank 0 is the first worker of member 0, and only
# global rank 0 is profiled.
_PROFILED_MEMBER_INDEX = 0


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


def _logged_capture(hardware_command: str) -> str:
    """``hardware_command`` writing everything it prints to the capture's log, then printing the log and exiting with
    the command's status.

    The capture never writes to the connection that started it, so losing that connection leaves its writes nothing to
    fail on: it runs on to its own deadline, in the process group ``timeout`` gives it, which neither a hang-up of the
    starting shell nor an interrupt of the controller reaches, and its outputs can still be found once it ends. Its
    output reaches the caller only once it ends, not as it is printed. Being one subshell, it runs only when the
    commands chained before it succeed.
    """
    return f'( ( {hardware_command} ) > log-infer.txt 2>&1; __rc=$?; cat log-infer.txt; exit "$__rc" )'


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
            *profiler_cmds.expected_profiler_view_json_files,
            *profiler_cmds.expected_detailed_parquet_dirs,
            *profiler_cmds.expected_show_session_json_files,
            "debug_output",
        ]

    return files_to_copy


def _rank_output_dirs(artifact_path: str) -> list[str]:
    """Paths of the rank output directories in ``artifact_path``, in name order; none when it is not a directory."""
    if not os.path.isdir(artifact_path):
        return []
    return sorted(
        entry.path
        for entry in os.scandir(artifact_path)
        if entry.is_dir() and entry.name.startswith(RANK_OUTPUT_DIRECTORY_PREFIX)
    )


def _saves_all_outputs(inference_args: InferenceArgs) -> bool:
    """Whether a capture of ``inference_args`` saves the outputs of every execution rather than only the last's: when
    the executions are compared for determinism or every one of them is profiled."""
    return inference_args.enable_determinism_check or inference_args.profile_all_runs


def is_multi_node_request(kernel_under_test: KernelArgs) -> bool:
    """True if the test's inference needs more physical cores than one host is selected for, so that it runs across
    the hosts of a multi-node deployment."""
    physical_cores = calculate_total_needed_physical_cores(
        collectives_ranks=kernel_under_test.inference_args.collective_ranks,
        lnc_config=kernel_under_test.compiler_input.logical_nc_config,
    )
    return physical_cores > MULTINODE_CORE_THRESHOLD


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


def _resolve_neuronx_cc_jobs(config) -> int | None:
    """Return --jobs N to pass to neuronx-cc, or None to leave it unset.

    'auto' divides available CPUs by the number of xdist workers so concurrent
    compilations share cores without thrashing.  '0' disables the flag entirely.
    """
    raw = feature_flag_helper.get_feature_flag(config, "neuronx_cc_jobs", "auto")
    if raw == "0":
        return None
    if raw != "auto":
        return int(raw)
    cpu_count = multiprocessing.cpu_count()
    workerinput = getattr(config, "workerinput", None)
    if workerinput:
        num_workers = workerinput.get("workercount", 1)
    else:
        num_workers = getattr(config.option, "numprocesses", None) or 1
        if num_workers == "auto":
            num_workers = cpu_count
    jobs = max(1, math.ceil(cpu_count / int(num_workers)))
    logging.debug("neuronx-cc jobs: cpu_count=%d num_workers=%s -> --jobs=%d", cpu_count, num_workers, jobs)
    return jobs


_BIRSIM_BOOL_FLAG_RE = re.compile(
    r"--enable-birsim(?:-after-all|-at-begin|-at-end|-with-kernel-inline|-sync-only)?"
    r"(?:\s*=\s*(\S+))?(?=\s|$)",
    re.IGNORECASE,
)
_BIRSIM_CHECKER_FLAG_RE = re.compile(r"--enable-checker-after(?=[=\s]|$)", re.IGNORECASE)
_BIRSIM_BOOL_TRUE_VALUES = {"true", "1"}
_BIRSIM_BOOL_FALSE_VALUES = {"false", "0"}


def _has_user_birsim_flag(additional_cmd_args: list[str]) -> bool:
    """Return True if the user-supplied compiler args contain an affirmative birsim opt-in.

    Recognized forms:
      - --enable-birsim is the master switch; --enable-birsim-{after-all,at-begin,
        at-end,sync-only,with-kernel-inline} are timing variants. All are
        cl::opt<bool>, so LLVM accepts the bare flag (=true) or =true/=1/=false/=0
        (case-insensitive).
      - --enable-checker-after=<passes> is a cl::list<std::string>; with the master
        flag also enabled, the named passes run birsim/birverifier. Treat any presence
        of the flag as opt-in: the compiler asserts if a checker variant is set
        without the master, so a user who passes only --enable-checker-after almost
        certainly intends birsim to run too.
    """
    for arg in additional_cmd_args:
        for match in _BIRSIM_BOOL_FLAG_RE.finditer(arg):
            value = match.group(1)
            if value is None:
                # bare flag, equivalent to =true under cl::opt<bool>
                return True
            value_lower = value.lower()
            if value_lower in _BIRSIM_BOOL_TRUE_VALUES:
                return True
            if value_lower not in _BIRSIM_BOOL_FALSE_VALUES:
                # cl::opt<bool> rejects unrecognized values at parse time, but be
                # conservative here so the dump is created if the compiler accepts.
                return True
        if _BIRSIM_CHECKER_FLAG_RE.search(arg):
            return True
    return False


def _neff_output_names(output_names: Sequence[str], input_output_aliases: Mapping[int, str] | None) -> list[str]:
    """Names the compiled kernel gives its outputs, in output order.

    An output aliased to an input keeps that input's name; every other output keeps its Python name.
    """
    aliases = input_output_aliases or {}
    return [aliases.get(index, python_name) for index, python_name in enumerate(output_names)]


def _requests_birsim(compiler_input: CompilerArgs) -> bool:
    """Return True if the test asks for birsim dumps, through the framework flag or through raw compiler args."""
    return compiler_input.enable_birsim or _has_user_birsim_flag(compiler_input.additional_cmd_args or [])


@dataclass
class FilesystemArgs:
    base_output_directory_path: str
    host_manager: HostManager
    skip_remote_cleanup: bool
    force_local_cleanup: bool = False
    test_directory_name: Optional[str] = None
    artifacts_output_directory_path: Optional[str] = None


class SeparationTraceCandidates(NamedTuple):
    """Where to look for the perf-sim trace of one subgraph."""

    subgraph: str
    log_name: str
    # Glob patterns under artifacts/, in priority order. The BB name in the file name varies
    # by compiler version (e.g. "bb", "Block1"), hence the globs.
    patterns: tuple[str, ...]
    # Every kernel has this subgraph, so finding no trace for it is a warning (sg01 exists
    # only for LNC2).
    always_present: bool


class SeparationTrace(NamedTuple):
    """The perf-sim trace chosen for one subgraph, and the analysis log written from it."""

    trace: Path
    subgraph: str
    log_name: str


SEPARATION_TRACE_CANDIDATES = (
    SeparationTraceCandidates(
        subgraph="sg00",
        log_name="analysis_nc00.log",
        patterns=(
            # vnc_2 (LNC2): one trace per NeuronCore, directly in artifacts/.
            "perf_sim_at_end_trace.nc00_sg00.sg0000.*.json",
            # vnc_1 (LNC1): one module-level trace, directly in artifacts/ (compilers in the
            # nightly from about 2026-09-30) or in artifacts/sg00/ (earlier ones).
            "perf_sim_at_end_trace.module.sg0000.*.json",
            "sg00/perf_sim_at_end_trace.module.sg0000.*.json",
        ),
        always_present=True,
    ),
    SeparationTraceCandidates(
        subgraph="sg01",
        log_name="analysis_nc01.log",
        patterns=("perf_sim_at_end_trace.nc01_sg00.sg0000.*.json",),
        always_present=False,
    ),
)


def find_separation_traces(artifacts_dir: Path) -> list[SeparationTrace]:
    """Return the perf-sim trace to analyze for each subgraph that has one.

    At most one trace per subgraph: the first pattern in SEPARATION_TRACE_CANDIDATES with a
    match wins, and within it the first match in sorted order, so a subgraph is analyzed
    and its log written once, deterministically. No trace for sg00 is logged as a warning
    naming the patterns tried: without it the separated leg records no SeparatedComputeTime
    or SeparatedMemoryTime.
    """
    found = []
    for candidates in SEPARATION_TRACE_CANDIDATES:
        for pattern in candidates.patterns:
            matches = sorted(artifacts_dir.glob(pattern))
            if matches:
                if len(matches) > 1:
                    logging.info(
                        f"Perf analysis for {candidates.subgraph}: using {matches[0]} of {len(matches)} matches"
                    )
                found.append(SeparationTrace(matches[0], candidates.subgraph, candidates.log_name))
                break
        else:
            message = (
                f"Perf analysis: no perf-sim trace for {candidates.subgraph} in {artifacts_dir} "
                f"(tried {', '.join(candidates.patterns)}); {candidates.log_name} is not written"
            )
            if candidates.always_present:
                logging.warning(message)
            else:
                logging.debug(message)
    return found


def run_separated_perf_analysis(test_dir: str, target_instance_family: str, profiled_file: str = "profiler_db"):
    """Run performance analysis on separation pass trace files.

    The separation pass splits a kernel's execution trace into distinct memory (DMA) and
    compute sections. By analyzing these separately, we can determine whether a kernel is
    memory-bounded or compute-bounded, quantify DMA bandwidth utilization vs compute
    throughput (e.g. matmul initiation intervals) for each section, and estimate the
    maximum achievable performance.

    This function analyzes one trace per NeuronCore (nc00/nc01), correlating postscheduler
    trace events with profiled runtime data from infer_result artifacts. The trace for each
    NeuronCore is chosen by find_separation_traces.

    Args:
        test_dir: Path to the test output directory containing trace files and infer_result/.
        target_instance_family: Instance family (e.g. 'trn2', 'trn3') for DMA bandwidth selection.
    """
    test_root = Path(test_dir)
    for found in find_separation_traces(test_root / "artifacts"):
        try:
            from .perf_analysis_private import analyze_trace

            analyze_trace(
                input_file=found.trace,
                profiled_file=test_root / INF_ARTIFACT_DIR_NAME / profiled_file,
                subgraph=found.subgraph,
                base_dir=test_root,
                output_filename=found.log_name,
                target_instance_family=target_instance_family,
            )
        except Exception as e:
            logging.exception(e)


class Orchestrator:
    # Hardware-hold budget of the test being executed, resolved before its kernel is compiled (see
    # _reject_unsupported_request) so that its inference holds the cores for that same budget; None until then.
    _hold_budget: HoldBudget | None = None
    # Class-level defaults, so that an orchestrator built without its constructor has no store.
    # The store holding the weights of the test being run; None when the test generates them.
    fetched_weight: FetchedWeightRecord | None = None
    # The store once the test's kernel arguments have been checked against its manifest; None before that.
    _bound_store: BoundStore | None = None

    def __init__(
        self,
        config: Config,
        trace_mode: TraceMode,
        host_manager: HostManager,
        collector: IMetricsCollector,
        nki_compilation_mode: NKICompilationMode,
        perf_analysis_enabled: bool = False,
        hw_profile_enabled: bool = True,
        kernel_name: str | None = None,
        # Allocator/scheduler flow, one of nki.compiler.ncc_driver.COMPILE_MODES.
        # None means unspecified; kernel_tracer resolves it to DEFAULT_COMPILE_MODE.
        compile_mode: str | None = None,
        # Reports a junit property on the running test; each execute() reports its
        # CompileConfig through it. None records nothing.
        record_property: Callable[[JunitProperty], None] | None = None,
        fetched_weight: FetchedWeightRecord | None = None,
    ):
        # Perf analysis reads NTFF artifacts, so it requires HW profiling enabled.
        if perf_analysis_enabled and not hw_profile_enabled:
            raise ValueError(
                "--enable-perf-analysis requires --enable-hw-profile=True; perf analysis "
                "reads NTFF artifacts produced by neuron-explorer capture."
            )

        self.fs_config: FilesystemArgs = FilesystemArgs(
            base_output_directory_path=feature_flag_helper.resolve_base_output_directory(config),
            host_manager=host_manager,
            skip_remote_cleanup=feature_flag_helper.get_feature_flag(config, "skip_remote_cleanup"),
            force_local_cleanup=feature_flag_helper.get_feature_flag(config, "force_local_cleanup", False),
        )
        self.trace_mode: TraceMode = trace_mode
        self.collector = collector
        self.kernel_under_test: Optional[KernelArgs] = None
        self._compiled_kernel: Optional[CompiledKernel] = None
        self.perf_analysis_enabled: bool = perf_analysis_enabled
        self.hw_profile_enabled: bool = hw_profile_enabled
        self.kernel_name: str | None = kernel_name

        self.profiler_binary_path: str = self.__get_neuron_binary_path_for__(config, "neuron-explorer")
        self.explorer_binary_path: str = self.__get_neuron_binary_path_for__(config, "neuron-explorer")
        self.neuron_ls_binary_path: str = self.__get_neuron_binary_path_for__(config, "neuron-ls")
        self.enable_kernel_debugging: bool = feature_flag_helper.get_feature_flag(config, "debug_kernels", False)
        self.skip_core_reset: bool = feature_flag_helper.get_feature_flag(config, "skip_core_reset", False)
        self.enable_dge_notifs: bool = feature_flag_helper.get_feature_flag(config, "enable_dge_notifs", False)
        self.enable_validation_histograms: bool = feature_flag_helper.get_feature_flag(
            config, "validation_histograms", False
        )
        self.nki_compilation_mode = nki_compilation_mode
        self.compile_mode = compile_mode
        self.record_property = record_property
        self.fetched_weight = fetched_weight
        self.debugger_interactive: bool = feature_flag_helper.get_feature_flag(config, "debugger_interactive", False)
        self.debugger_core_id: int = feature_flag_helper.get_feature_flag(config, "debugger_core_id", 0)
        self.debugger_replay: bool = feature_flag_helper.get_feature_flag(config, "debugger_replay", False)
        self.neuronx_cc_jobs: int | None = _resolve_neuronx_cc_jobs(config)
        self.neuronx_cc_cache_path: str | None = feature_flag_helper.get_feature_flag(
            config, "s3_neuronx_cc_cache_path"
        )
        self.torch_ref_cache_path: str | None = feature_flag_helper.get_feature_flag(config, "s3_torch_ref_cache_path")
        # Validate the URI up front so a malformed path fails loudly instead of
        # silently becoming a cache miss. Empty/unset disables caching.
        if self.torch_ref_cache_path:
            parse_s3_uri(self.torch_ref_cache_path)
        self.upload_profile_to_explorer: Optional[UploadProfileMode] = (
            UploadProfileMode.from_str(val)
            if (val := feature_flag_helper.get_feature_flag(config, "upload_profile_to_explorer", None))
            else None
        )
        self.ucode_lib_path: Optional[str] = feature_flag_helper.get_feature_flag(config, "ucode_lib_path", None)
        if self.ucode_lib_path and not os.path.isfile(self.ucode_lib_path):
            raise ValueError(f"--ucode-lib-path does not exist: {self.ucode_lib_path}")
        if self.upload_profile_to_explorer and not hw_profile_enabled:
            raise ValueError(
                "--upload-profile-to-explorer requires --enable-hw-profile=True; "
                "explorer upload bundles the NTFF trace from neuron-explorer capture."
            )

    def execute(self, kernel_under_test: KernelArgs):
        # A test bound to a fetched-weight store is checked first, before anything is changed, compiled or timed.
        # A test that is rejected raises here, outside the try block below, so it reports no status or phase metrics.
        self._bound_store = self._bind_fetched_weight(kernel_under_test)

        kernel_under_test.compiler_input.enable_debugging = self.enable_kernel_debugging
        # Assign current collector to kernel_args (used by output_validator)
        kernel_under_test.collector = self.collector

        # Debugger mode: force device dump and disable breakpoints during compile+infer
        is_debugger = self.trace_mode == TraceMode.Debugger
        saved_breakpoint = None
        if is_debugger:
            kernel_under_test.compiler_input.enable_device_dump = True
            saved_breakpoint = os.environ.get("PYTHONBREAKPOINT")
            os.environ["PYTHONBREAKPOINT"] = "0"

        # Inject perf sim backend option when perf analysis is enabled
        if self.perf_analysis_enabled:
            perf_sim_flag = "--internal-backend-options=--enable-perf-sim"
            if perf_sim_flag not in kernel_under_test.compiler_input.additional_cmd_args:
                kernel_under_test.compiler_input.additional_cmd_args.append(perf_sim_flag)

        # Cap neuronx-cc thread count so xdist workers share CPUs without thrashing
        if self.neuronx_cc_jobs is not None:
            jobs_flag = f"--jobs={self.neuronx_cc_jobs}"
            if not any(a.startswith("--jobs") for a in kernel_under_test.compiler_input.additional_cmd_args):
                kernel_under_test.compiler_input.additional_cmd_args.append(jobs_flag)
                logging.info("neuronx-cc jobs capped to %d", self.neuronx_cc_jobs)

        self.__prepare_output_directory()
        assert self.fs_config.artifacts_output_directory_path

        # Start timing right before compilation stage
        self.collector.start_test()

        status = TestStatus.SUCCESS

        try:
            # Debugger replay: skip compile+infer, reuse artifacts from previous run
            if is_debugger and self.debugger_replay:
                local_artifact_download_path = os.path.join(
                    self.fs_config.artifacts_output_directory_path, INF_ARTIFACT_DIR_NAME
                )
                if not os.path.isdir(local_artifact_download_path):
                    raise InferenceException(
                        f"--debugger-replay requires existing inference artifacts at "
                        f"{local_artifact_download_path} from a previous debugger run"
                    )
                logging.info(f"Debugger replay: reusing artifacts from {local_artifact_download_path}")
                self._run_debugger_inference(kernel_under_test, local_artifact_download_path)
                return

            output_names = self._kernel_output_names(kernel_under_test)
            self._record_compile_config(kernel_under_test)

            # A request that cannot run on hardware as declared fails here, before its kernel is compiled. The checks
            # also resolve the hardware-hold budget its inference then holds the cores for.
            self._hold_budget = None
            if self.trace_mode in _HARDWARE_TRACE_MODES:
                self._reject_unsupported_request(kernel_under_test)

            # Run Compilation
            self._run_compilation(self.collector, kernel_under_test, output_names)

            # Return early if trace-only or compile-only mode
            if self.trace_mode in (TraceMode.TraceOnly, TraceMode.CompileOnly):
                return

            # Create inputs
            with self.collector.timer(MetricName.INPUT_DUMP_TIME):
                input_file_paths = self.__dump_kernel_inputs__(
                    self.fs_config.artifacts_output_directory_path, kernel_under_test
                )
            # Run Inference
            local_artifact_download_path = self._run_inference(kernel_under_test, input_file_paths)

            try:
                self._rename_neff_outputs_to_python_names(
                    local_artifact_download_path, output_names, kernel_under_test.inference_args
                )
                # Run performance analysis if perf analysis is enabled
                if self.perf_analysis_enabled:
                    logging.info("Running performance analysis")
                    run_separated_perf_analysis(
                        self.fs_config.artifacts_output_directory_path,
                        kernel_under_test.compiler_input.platform_target.value,
                    )
                    if kernel_under_test.compiler_input.separation_pass_mode != SeparationPassMode.NONE:
                        self._record_separation_pass_metrics(
                            self.collector, self.fs_config.artifacts_output_directory_path
                        )

                # single compile separation pass: hoist DMAs from the compiled unseparated NEFF and re-run on
                # hardware, without needing to re-compile to get a separated NEFF
                if self.trace_mode == TraceMode.CompileAndInferAndSeparate:
                    try:
                        from .single_compile_separation_private import run_single_compile_separation_pass
                    except ImportError:
                        logging.warning(
                            "single_compile_separation_private not available, skipping single compile separation pass"
                        )
                        return

                    run_single_compile_separation_pass(self, kernel_under_test, input_file_paths)
                    logging.info("Skipping output validation in compile-and-infer-and-separate mode")
                elif is_debugger:
                    # Restore breakpoints after compile+infer, before nki.debug()
                    self._restore_breakpoint(saved_breakpoint)
                    self._run_debugger_inference(kernel_under_test, local_artifact_download_path)
                else:
                    self._run_validation(
                        kernel_under_test,
                        local_artifact_download_path,
                    )
            finally:
                # Inference, including any host-rotation retries, has succeeded, so this directory is not uploaded
                # again. The separation pass does copy the input tensors out of it for a second inference. Under
                # --force-local-cleanup their local disk is therefore freed only once the steps above have run,
                # however they end; deleting earlier makes that second inference fail with neuron-explorer's
                # "open inp-*.bin: no such file or directory".
                if self.fs_config.force_local_cleanup:
                    from .host_io import cleanup_input_bins

                    cleanup_input_bins(self.fs_config.artifacts_output_directory_path)

        except (CompilationException, InferenceException, ValidationException) as e:
            # Use EXPECTED_FAILURE for negative tests, otherwise use actual failure status
            status = TestStatus.EXPECTED_FAILURE if is_in_negative_test_context() else e.status
            raise
        finally:
            # Restore breakpoints if disabled for debugger mode (safety net for error path)
            if is_debugger:
                self._restore_breakpoint(saved_breakpoint)

            self.collector.add_dimension(
                {
                    "KernelAPI": kernel_under_test.kernel_func.__name__,
                    "LNCCores": str(kernel_under_test.compiler_input.logical_nc_config),
                    "Status": status.value,
                    "IsSuccessful": "true" if status == TestStatus.SUCCESS else "false",
                }
            )
            with self.collector.timer(MetricName.ARTIFACT_PARSE_TIME):
                self.collector.parse_artifacts(
                    artifact_dir=self.fs_config.artifacts_output_directory_path,
                    inference_artifact_dir=INF_ARTIFACT_DIR_NAME,
                    target=kernel_under_test.compiler_input.platform_target.value,
                )

            # Record -1 for phases that didn't run (must happen AFTER parse_artifacts)
            self._record_missing_phase_metrics(self.collector)

            # Upload profile to Neuron Explorer if requested. A separation run in ALWAYS
            # mode has already uploaded the separated pair (and disabled further uploads),
            # so this block only fires when no separation upload occurred.
            if self.upload_profile_to_explorer:
                should_upload = self.upload_profile_to_explorer == UploadProfileMode.ALWAYS or (
                    self.upload_profile_to_explorer == UploadProfileMode.ON_FAIL_ONLY and status != TestStatus.SUCCESS
                )
                if should_upload:
                    self._upload_profile_to_explorer()

    def _record_compile_config(self, kernel_under_test: KernelArgs) -> None:
        """Report this invocation's :class:`CompileConfig` as a coverage item of the test."""
        if self.record_property is not None:
            config = CompileConfig.of(kernel_under_test)
            self.record_property(JunitProperty(COVERAGE_ITEM_PROPERTY, config.to_json()))

    def _bind_fetched_weight(self, kernel_under_test: KernelArgs) -> BoundStore | None:
        """Check the test against the fetched-weight store it is bound to, and return the bound store.

        Returns ``None`` when the test generates its weights. Otherwise the store's id is first added as a dimension of
        the test's metrics, so that a test that fails here can be filtered like the others. Then:

        * the choices of the test that contradict the store are reported together in one ``FetchedWeightModeError``;
        * only if there are none, the test's arguments are checked against the store's manifest, which raises a
          ``FetchedWeightContractError`` on a mismatch.

        The test has as many ranks as it has collective ranks when its inputs come from a per-rank generator, and one
        rank when they are a plain mapping.
        """
        record = self.fetched_weight
        if record is None:
            return None
        self.collector.add_dimension({MetricName.FETCHED_WEIGHT_ID: record.store_id})

        problems = self._fetched_weight_mode_problems(kernel_under_test)
        if problems:
            listed = "".join(f"\n  - {problem}" for problem in problems)
            raise FetchedWeightModeError(f"Fetched-weight store {record.label} cannot be used with this test:{listed}")

        kernel_input = kernel_under_test.kernel_input
        per_rank = isinstance(kernel_input, PerRankLazyInputGenerator)
        rank_count = kernel_under_test.inference_args.collective_ranks if per_rank else 1
        return check_contract(record, normalize_kernel_input(kernel_input), rank_count)

    def _fetched_weight_mode_problems(self, kernel_under_test: KernelArgs) -> list[str]:
        """List the choices of the test that contradict a fetched-weight store, which keeps the weights on the hosts.

        The simulator and birsim need the values of the weights on the controller, and a reused input directory is a
        second source for the inputs. An output comparison would use values derived from the arrays that only stand in
        for the weights, so a test may pass no validation arguments, or output shapes with no golden generator, and
        nothing else.
        """
        problems = []
        if self.trace_mode in (TraceMode.Simulator, TraceMode.Debugger):
            problems.append(
                f"the {self.trace_mode.value} trace mode simulates the kernel on the controller, "
                "which needs the values of the weights"
            )

        if _requests_birsim(kernel_under_test.compiler_input):
            problems.append(
                "birsim dumps are enabled (enable_birsim or a birsim compiler argument), "
                "and a dump needs the values of the weights"
            )

        kernel_input = kernel_under_test.kernel_input
        if isinstance(kernel_input, PerRankLazyInputGenerator) and kernel_input.input_artifacts_directory:
            problems.append(
                f"the per-rank inputs are reused from {kernel_input.input_artifacts_directory} "
                "(input_artifacts_directory), which would give the test two sources of inputs: that directory "
                "and the store"
            )

        validation_args = kernel_under_test.validation_args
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
            MetricName.PROFILE_JSON_GENERATION_TIME,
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

    @staticmethod
    def _record_separation_pass_metrics(collector: IMetricsCollector, test_dir: str) -> None:
        """Parse analysis_nc*.log files and record max compute/memory time across cores."""
        compute_times = []
        memory_times = []
        for log_name in ("analysis_nc00.log", "analysis_nc01.log"):
            log_path = Path(test_dir) / log_name
            if not log_path.exists():
                continue
            content = log_path.read_text()
            m = re.search(r"Duration excluding overlap \(profiled\):\s+(\d+)", content)
            if m:
                compute_times.append(float(m.group(1)))
            m = re.search(r"DMA duration.*?:\s+(\d+)", content)
            if m:
                memory_times.append(float(m.group(1)))
        if compute_times:
            collector.record_metric(MetricName.SEPARATED_COMPUTE_TIME, max(compute_times) / 1e9, "Seconds")
        if memory_times:
            collector.record_metric(MetricName.SEPARATED_MEMORY_TIME, max(memory_times) / 1e9, "Seconds")

    def _upload_profile_to_explorer(self) -> None:
        """Upload NEFF and NTFF profiling artifacts to Neuron Explorer."""
        try:
            from .explorer_upload_private import upload_profile_to_explorer
        except ImportError:
            logging.warning("explorer_upload_private not available, skipping explorer upload")
            return

        artifact_dir = self.fs_config.artifacts_output_directory_path
        if artifact_dir is None:
            logging.warning("No artifact directory available, skipping explorer upload")
            return

        profile_url = upload_profile_to_explorer(artifact_dir)
        if profile_url:
            self.collector.add_dimension({MetricName.EXPLORER_PROFILE_URL: profile_url})

    def _reject_unsupported_request(self, kernel_under_test: KernelArgs) -> None:
        """Fail, before its kernel is compiled, a request whose inference cannot run on hardware as declared, and
        resolve the hardware-hold budget that inference holds its cores for.

        A multi-node request (see ``is_multi_node_request``) fails if it uses any setting multi-node execution does not
        support, and the failure names each one. The budget is resolved here, once, so a budget that is not allowed
        fails before compilation too; ``_run_inference`` then holds the cores for this budget without resolving or
        recording it again.

        Raises:
            InferenceException: The request is a multi-node request using a setting multi-node execution does not
                support, or its hold budget is rejected (see ``_resolve_hold_budget``).
        """
        if is_multi_node_request(kernel_under_test):
            unsupported = self._unsupported_multi_node_settings(kernel_under_test)
            if unsupported:
                ranks = kernel_under_test.inference_args.collective_ranks
                lnc_config = kernel_under_test.compiler_input.logical_nc_config
                raise InferenceException(
                    f"Unsupported multi-node request: {ranks} ranks at lnc_config={lnc_config} need "
                    f"{calculate_total_needed_physical_cores(ranks, lnc_config)} physical cores, more than the "
                    f"{MULTINODE_CORE_THRESHOLD} one host is selected for, and multi-node execution does not support "
                    + "; ".join(unsupported)
                )
        self._hold_budget = self._resolve_hold_budget(kernel_under_test)

    def _unsupported_multi_node_settings(self, kernel_under_test: KernelArgs) -> list[str]:
        """Each setting of the test that multi-node execution does not support, named with the option that selects it;
        empty if the test uses none.

        Multi-node execution runs at ``SUPPORTED_GROUP_LNC_CONFIG``, profiles global rank 0 only and validates the
        output of every rank against a golden of that rank's own, so it needs validation arguments with a per-rank
        golden: an accuracy run that would skip validation, or validate a golden every rank shares, is not supported.
        It runs no separation pass, device dumps, debugger or performance analysis. The placement of each host's capture sets the runtime variables in ``PLACEMENT_RESERVED_ENV``, so the
        test may not set any of them, whatever the value.
        """
        compiler_input = kernel_under_test.compiler_input
        inference_args = kernel_under_test.inference_args
        unsupported: list[str] = []
        if compiler_input.logical_nc_config != SUPPORTED_GROUP_LNC_CONFIG:
            unsupported.append(
                f"lnc_config={compiler_input.logical_nc_config} (it runs at lnc_config={SUPPORTED_GROUP_LNC_CONFIG})"
            )
        if inference_args.profile_all_ranks:
            unsupported.append("profiling every rank (profile_all_ranks; it profiles global rank 0 only)")
        if self.trace_mode == TraceMode.CompileAndInferAndSeparate:
            unsupported.append(f"the {TraceMode.CompileAndInferAndSeparate.value} trace mode")
        if compiler_input.separation_pass_mode != SeparationPassMode.NONE:
            unsupported.append(f"a separation pass (separation_pass_mode={compiler_input.separation_pass_mode.value})")
        if self.trace_mode == TraceMode.Debugger:
            # The debugger mode turns device dumps on itself, so they are not named apart from it.
            unsupported.append(f"the {TraceMode.Debugger.value} trace mode")
        elif compiler_input.enable_device_dump:
            unsupported.append("device dumps (enable_device_dump)")
        if self.perf_analysis_enabled:
            unsupported.append("performance analysis (--enable-perf-analysis)")
        validation_args = kernel_under_test.validation_args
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

    def _run_compilation(
        self,
        collector: IMetricsCollector,
        kernel_under_test: KernelArgs,
        output_names: list[str] | None,
    ) -> None:
        """Run kernel compilation phase."""
        # Skip compilation for simulator mode
        if self.trace_mode == TraceMode.Simulator:
            logging.info("Skipping compilation in simulator mode")
            return

        # Lazy import to avoid loading nki.compiler.backends in simulation mode
        from .kernel_tracer import trace_kernel

        logging.info(f"Running compilation for {self.fs_config.artifacts_output_directory_path=}")
        try:
            with collector.timer(MetricName.COMPILATION_TIME):
                # Dump birsim inputs/goldens when the user opts in via the framework flag or
                # via raw compiler args. See _has_user_birsim_flag for the set of accepted forms.
                if _requests_birsim(kernel_under_test.compiler_input):
                    self._dump_birsim_artifacts(kernel_under_test)

                # A test may pin the frontend via CompilerArgs.nki_compilation_mode;
                # otherwise fall back to the session/CLI default (--nki-compilation-mode).
                frontend_mode = kernel_under_test.compiler_input.nki_compilation_mode or self.nki_compilation_mode
                self._compiled_kernel = trace_kernel(
                    kernel_under_test=kernel_under_test,
                    mode=self.trace_mode,
                    output_directory=self.fs_config.artifacts_output_directory_path,
                    output_names=output_names,
                    frontendMode=frontend_mode,
                    # A test may pin the flow via CompilerArgs.compile_mode;
                    # otherwise use the session/CLI default (--compile-mode).
                    compile_mode=(kernel_under_test.compiler_input.compile_mode or self.compile_mode),
                    neuronx_cc_cache_path=self.neuronx_cc_cache_path,
                    collector=collector,
                )

            # Record MLIR→BIR and BIR→NEFF sub-phase timings from the compiled kernel
            if self._compiled_kernel is not None:
                collector.record_timer(MetricName.MLIR_TO_BIR_TIME, self._compiled_kernel.mlir_time)
                collector.record_timer(MetricName.BIR_TO_NEFF_TIME, self._compiled_kernel.neuronx_cc_time)
        except Exception as e:
            # Print full exception details including stdout, stderr, and stacktrace
            error_msg = f"Compilation failed with exception: {type(e).__name__}: {str(e)}\n"

            # If it's a CalledProcessError, include stdout and stderr
            if isinstance(e, subprocess.CalledProcessError):
                error_msg += f"\nReturn code: {e.returncode}\n"
                error_msg += f"\nStdout:\n{e.stdout}\n" if e.stdout else "\nStdout: (empty)\n"
                error_msg += f"\nStderr:\n{e.stderr}\n" if e.stderr else "\nStderr: (empty)\n"

            # Add full stacktrace
            error_msg += f"\nFull traceback:\n{''.join(traceback.format_tb(e.__traceback__))}"

            logging.error(error_msg)
            raise CompilationException(error_msg) from e

    def _run_inference(self, kernel_under_test: KernelArgs, input_file_paths: dict[str, str]) -> str | None:
        """Run compiled kernel on hardware using neuron-explorer.

        The test's hardware-hold budget is resolved before any host is requested, so a budget that is not allowed
        fails the test without contacting a host: when the test is executed, before its kernel was compiled (see
        ``_reject_unsupported_request``), and otherwise here. Every attempt queues for, and locks, its cores for
        that one budget. The hosts of a multi-node target are each sent only the files of the ranks they run (see
        ``_prepared``).
        """
        assert self.fs_config.artifacts_output_directory_path

        logging.info(f"Running inference for {self.fs_config.artifacts_output_directory_path=}")

        if self.trace_mode == TraceMode.Simulator:
            return self._run_simulator_inference(kernel_under_test)

        hold_budget = (
            self._hold_budget if self._hold_budget is not None else self._resolve_hold_budget(kernel_under_test)
        )

        # Stage uCode lib into the artifacts dir
        if self.ucode_lib_path:
            dest = os.path.join(self.fs_config.artifacts_output_directory_path, os.path.basename(self.ucode_lib_path))
            shutil.copy(self.ucode_lib_path, dest)
            logging.info(f"Staged uCode lib for upload: {dest}")

        # Stage the test's extra files (e.g. GPSIMD kernel libraries) into the artifacts dir
        for extra_file in kernel_under_test.inference_args.extra_artifact_files or []:
            dest = os.path.join(self.fs_config.artifacts_output_directory_path, os.path.basename(extra_file))
            shutil.copy(extra_file, dest)
            logging.info(f"Staged extra artifact for upload: {dest}")

        # Seconds spent checking hosts for the weight store, summed over the attempts of this call. None when no check
        # ran, so that the phase is reported as not run.
        presence_check_seconds: float | None = None
        try:
            with closing(
                self.fs_config.host_manager.get_host_assignment_with_retry(
                    platform_target=kernel_under_test.compiler_input.platform_target,
                    collector=self.collector,
                    collective_ranks=kernel_under_test.inference_args.collective_ranks,
                    lnc_config=kernel_under_test.compiler_input.logical_nc_config,
                )
            ) as host_assignment_generator:
                for host_assignment_attempt in host_assignment_generator:
                    with host_assignment_attempt as execution_host:
                        # A host without the weight files cannot serve the test, so the files are the first thing asked
                        # of a claimed host: before its architecture check, its place in the core queue and any upload.
                        # The check stays outside the timers below. A timer records even when its block raises, and a
                        # metric reaches the results by its first data point only, so an attempt given up here would
                        # otherwise stand for the whole inference time.
                        bound_store = self._bound_store
                        if bound_store is not None:
                            presence_check_started = time.perf_counter()
                            try:
                                self._check_fetched_weight_presence(execution_host, bound_store)
                            finally:
                                presence_check_seconds = (presence_check_seconds or 0.0) + (
                                    time.perf_counter() - presence_check_started
                                )

                        with self.collector.timer(MetricName.INFERENCE_TIME_TOTAL):
                            with self.collector.timer(MetricName.HOST_ARCH_VALIDATION_TIME):
                                self.__confirm_host_arch__(
                                    execution_host, kernel_under_test.compiler_input.platform_target
                                )

                            # Soft-join the core-allocation FIFO queue before
                            # uploading artifacts so upload latency does not cost
                            # this attempt its FIFO position. The
                            # later get_core_allocation reuses the same cached
                            # manager/entry_id to commit, and preparing the host
                            # refreshes the slot while the artifacts upload so it
                            # does not go stale. If it is pruned anyway, as when
                            # those refreshes fail, the first ready=True poll
                            # re-enqueues it at the tail (poll verb), so no resume
                            # code is needed. The poll itself
                            # is best-effort (genuine failures are swallowed), but
                            # if the joined slot's queue ETA already exceeds
                            # patience it raises to rotate to another host before
                            # this attempt pays the upload cost. The slot carries
                            # the hold budget the commit locks the cores for, so
                            # callers queued behind it are quoted that duration. A
                            # multi-node target's members join without setting cores
                            # aside, so their hosts stay usable while they upload, and
                            # each sets its cores aside once its own upload has ended.
                            execution_host.soft_join_queue(
                                collector=self.collector,
                                collective_ranks=kernel_under_test.inference_args.collective_ranks,
                                lnc_config=kernel_under_test.compiler_input.logical_nc_config,
                                hold_budget_seconds=hold_budget.effective_seconds,
                            )

                            with self._prepared(execution_host, kernel_under_test, input_file_paths) as staged_members:
                                return self.__run_profiler_on_host__(
                                    execution_host,
                                    kernel_under_test,
                                    input_file_paths,
                                    self.collector,
                                    hold_budget=hold_budget,
                                    staged_members=staged_members,
                                )
        except Exception as e:
            if isinstance(e, InferenceException):
                raise e
            raise InferenceException(e) from e
        finally:
            # Recorded once for the call, as the sum over its attempts: a metric reaches the results by its first data
            # point only.
            if presence_check_seconds is not None:
                self.collector.record_timer(MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME, presence_check_seconds)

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
        self, target: Host, kernel_under_test: KernelArgs, input_file_paths: dict[str, str]
    ) -> Iterator[tuple[_StagedMember, ...] | None]:
        """Prepare ``target`` for the test's capture and yield what each member of a multi-node target runs.

        A single host is sent the whole artifact directory, and None is yielded. The inputs of a multi-node target are
        first split among its hosts (see ``_stage_member_inputs``); the k-th host is then sent exactly the files staged
        for member k, and the staged members are yielded in rank order.
        """
        artifacts_path = self.fs_config.artifacts_output_directory_path
        assert artifacts_path
        if not isinstance(target, SshHostGroup):
            with target.prepare_host(
                target_directory=artifacts_path,
                skip_remote_cleanup=self.fs_config.skip_remote_cleanup,
                collector=self.collector,
                force_local_cleanup=self.fs_config.force_local_cleanup,
            ):
                yield None
            return
        staged_members = self._stage_member_inputs(target, kernel_under_test, input_file_paths)
        with target.prepare_host(
            target_directory=artifacts_path,
            skip_remote_cleanup=self.fs_config.skip_remote_cleanup,
            collector=self.collector,
            force_local_cleanup=self.fs_config.force_local_cleanup,
            upload_selections=[member.upload_selection for member in staged_members],
        ):
            yield staged_members

    def _stage_member_inputs(
        self, group: SshHostGroup, kernel_under_test: KernelArgs, input_file_paths: dict[str, str]
    ) -> tuple[_StagedMember, ...]:
        """Split the test's inputs among the hosts of ``group`` and choose the files each host is sent.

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
        artifacts_path = self.fs_config.artifacts_output_directory_path
        assert artifacts_path
        world_size = kernel_under_test.inference_args.collective_ranks
        member_count = len(group.hosts)
        ranks_per_member, uneven = divmod(world_size, member_count)
        if uneven or not ranks_per_member:
            raise InferenceException(
                f"{world_size} ranks do not split evenly across the {member_count} hosts of group {group.get_host_id()}"
            )
        manifest = input_file_paths.get(_MULTI_INPUT_ARG)
        shared_files = [NEFF_NAME]
        if self.ucode_lib_path:
            shared_files.append(os.path.basename(self.ucode_lib_path))
        # _run_inference staged these next to the NEFF.
        shared_files += [
            os.path.basename(extra_file) for extra_file in kernel_under_test.inference_args.extra_artifact_files or []
        ]
        shared_files += [path for arg_name, path in input_file_paths.items() if arg_name != _MULTI_INPUT_ARG]
        shared_input_args = self.__format_profiler_kernel_input_args__(kernel_under_test, input_file_paths)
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
                staged.append(_StagedMember(global_ranks, f"{_MULTI_INPUT_ARG} {own_manifest}", selection))
        except (OSError, ValueError) as e:
            # A local failure: raised as an inference failure so that it is not taken for a failure of the host.
            raise InferenceException(
                f"Staging the inputs of the {member_count} hosts of group {group.get_host_id()} failed: {e}"
            ) from e
        return tuple(staged)

    def _resolve_hold_budget(self, kernel_under_test: KernelArgs) -> HoldBudget:
        """Resolve the hardware-hold budget of the test's inference, record it and log where it came from.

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
            if is_multi_node_request(kernel_under_test)
            else SINGLE_HOST_HOLD_BUDGET_MINIMUM
        )
        try:
            reject_removed_lock_timeout_variable(os.environ)
            hold_budget = resolve_hold_budget(kernel_under_test.inference_args.hold_budget_seconds, minimum=minimum)
        except HoldBudgetError as e:
            raise InferenceException(f"Hardware-hold budget rejected before requesting a host: {e}") from e
        self.collector.record_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS, hold_budget.effective_seconds, "Seconds")
        logging.info(
            f"Hardware-hold budget {hold_budget.effective_seconds}s "
            f"(source: {hold_budget.source.value}, maximum {MAX_HOLD_BUDGET_SECONDS}s)"
        )
        return hold_budget

    def __run_profiler_on_host__(
        self,
        execution_host: Host,
        kernel_under_test: KernelArgs,
        input_file_paths: dict[str, str],
        collector,
        *,
        hold_budget: HoldBudget,
        staged_members: Sequence[_StagedMember] | None = None,
    ) -> str | None:
        """Run neuron-explorer on the prepared target as one inference request whose cores stay locked for
        ``hold_budget``, and return the local artifact directory.

        On a single host, which ``staged_members`` None stands for, the request's one member runs every rank. On a
        multi-node target, member k of the request runs ``staged_members[k]``, as its host was prepared for (see
        ``_multi_node_members``). The target renders each member's capture with ``render_member`` once the member's
        cores are committed, under its launch plan's deadline, which the capture cuts on its host, as it starts, so that
        it ends before the member's lock expires there; a local host's lock never expires, and its capture runs for
        the planned duration.
        """
        kernel_input_args = self.__format_profiler_kernel_input_args__(kernel_under_test, input_file_paths)

        env_vars: dict[str, str] = kernel_under_test.inference_args.env_vars or {}
        separation_pass_enabled = kernel_under_test.compiler_input.separation_pass_mode != SeparationPassMode.NONE
        single_compile_separation_enabled = self.trace_mode == TraceMode.CompileAndInferAndSeparate
        if (
            self.enable_kernel_debugging
            or self.enable_dge_notifs
            or separation_pass_enabled
            or single_compile_separation_enabled
            or self.perf_analysis_enabled
        ):
            if NEURON_RT_ENABLE_DGE_NOTIFICATIONS not in env_vars:
                env_vars[NEURON_RT_ENABLE_DGE_NOTIFICATIONS] = "1"

        # The placement of every member of a multi-node capture sets the UltraServer mode itself and refuses a request
        # that sets it, so the request keeps the test's value for that refusal to name.
        if staged_members is None and env_vars.get(NEURON_RT_ULTRASERVER_MODE) is not None:
            env_vars[NEURON_RT_ULTRASERVER_MODE] = "4"  # force single node mode on Ultraservers by default

        if kernel_under_test.compiler_input.platform_target.value == "trn3_a0":
            env_vars["NEURON_RT_ALLOW_LEGACY_NEFF"] = "1"

        # Point the runtime at the uploaded uCode lib
        if self.ucode_lib_path:
            env_vars[NEURON_RT_UCODE_LIB_PATH] = f"./{os.path.basename(self.ucode_lib_path)}"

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
        save_all_outputs = _saves_all_outputs(kernel_under_test.inference_args)

        force_clean_input_writes: bool = (
            kernel_under_test.inference_args.num_runs > 1
            if kernel_under_test.inference_args.num_runs is not None
            else False
        )

        def profiler_commands(
            member_input_args: str,
            member_layout: MemberLayout | None = None,
            capture_timeout: CaptureTimeout | None = None,
        ) -> ProfilerCommands:
            """The commands of a capture of ``member_input_args``, as the part of the world ``member_layout`` describes
            (the whole world when None) and under ``capture_timeout``."""
            return ProfilerCommands(
                num_runs=kernel_under_test.inference_args.resolved_num_runs,
                profile_all_runs=kernel_under_test.inference_args.profile_all_runs,
                profiler_binary_path=self.profiler_binary_path,
                kernel_input_args=member_input_args,
                metrics_enabled=self.collector.metrics_enabled
                or separation_pass_enabled
                or single_compile_separation_enabled,
                collective_ranks=kernel_under_test.inference_args.collective_ranks,
                profile_all_ranks=kernel_under_test.inference_args.profile_all_ranks,
                env_vars=env_vars,
                perf_analysis_enabled=self.perf_analysis_enabled,
                hw_profile_enabled=self.hw_profile_enabled,
                save_all_outputs=save_all_outputs,
                force_clean_input_writes=force_clean_input_writes,
                separation_pass_enabled=separation_pass_enabled or single_compile_separation_enabled,
                explorer_binary_path=self.explorer_binary_path,
                capture_timeout=capture_timeout,
                member_layout=member_layout,
            )

        if staged_members is None:
            members, render_member = self._single_host_member(
                kernel_under_test, kernel_input_args, profiler_commands, save_all_outputs
            )
        else:
            members, render_member = self._multi_node_members(
                kernel_under_test, staged_members, profiler_commands, save_all_outputs
            )

        assert self.fs_config.artifacts_output_directory_path

        request = InferenceExecutionRequest(
            collective_ranks=kernel_under_test.inference_args.collective_ranks,
            lnc_config=kernel_under_test.compiler_input.logical_nc_config,
            hold_budget=hold_budget,
            skip_core_reset=self.skip_core_reset,
            env_vars=env_vars,
            members=members,
            target_directory=self.fs_config.artifacts_output_directory_path,
        )
        return execution_host.execute_inference(request, render_member, collector)

    def _single_host_member(
        self,
        kernel_under_test: KernelArgs,
        kernel_input_args: str,
        profiler_commands: Callable[..., ProfilerCommands],
        save_all_outputs: bool,
    ) -> tuple[tuple[MemberExecutionSpec, ...], Callable[[MemberLaunchPlan], str]]:
        """The one member of a single host's request, running every rank, and the rendering of its capture."""
        profiler_cmds = profiler_commands(kernel_input_args)

        def render_member(plan: MemberLaunchPlan) -> str:
            return _logged_capture(profiler_cmds.hardware_command_for(plan.capture_timeout))

        member = self._member_spec(
            kernel_under_test,
            member_index=0,
            global_ranks=range(kernel_under_test.inference_args.collective_ranks),
            profiled=self.hw_profile_enabled,
            kernel_input_args=kernel_input_args,
            profiler_cmds=profiler_cmds,
            save_all_outputs=save_all_outputs,
        )
        return (member,), render_member

    def _multi_node_members(
        self,
        kernel_under_test: KernelArgs,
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
        world_size = kernel_under_test.inference_args.collective_ranks

        def layout(member_index: int, global_ranks: range) -> MemberLayout:
            return MemberLayout(
                world_size=world_size,
                workers_on_member=len(global_ranks),
                global_rank_offset=global_ranks.start,
                profile_this_member=member_index == _PROFILED_MEMBER_INDEX and self.hw_profile_enabled,
            )

        members: list[MemberExecutionSpec] = []
        for index, staged in enumerate(staged_members):
            member_layout = layout(index, staged.global_ranks)
            members.append(
                self._member_spec(
                    kernel_under_test,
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
            return _logged_capture(member_cmds.get_hardware_command())

        return tuple(members), render_member

    def _member_spec(
        self,
        kernel_under_test: KernelArgs,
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
                self._capture_output_names(kernel_under_test),
                # A collective capture writes each rank's outputs into a directory of that rank.
                global_ranks if kernel_under_test.inference_args.collective_ranks > 1 else None,
                kernel_under_test.inference_args.resolved_num_runs,
                save_all_outputs,
                profiler_cmds.expected_ntff_files,
            ),
        )

    @staticmethod
    def _kernel_output_names(kernel_under_test: KernelArgs) -> list[str] | None:
        """Python names of the kernel's outputs, in output order, as its golden lists them; None without validation."""
        if kernel_under_test.validation_args is None:
            return None
        return list(normalize_golden_output(kernel_under_test.validation_args.golden_output).keys())

    def _capture_output_names(self, kernel_under_test: KernelArgs) -> list[str]:
        """Names under which the capture saves the outputs the test names, in output order; none when it names none."""
        output_names = self._kernel_output_names(kernel_under_test)
        if not output_names:
            return []
        compiled = self._compiled_kernel
        return _neff_output_names(output_names, compiled.input_output_aliases if compiled is not None else None)

    def _dump_output_tensors(self, output_tensors: dict[str, np.ndarray]) -> str:
        """Dump output tensors to inference artifact directory.

        Returns path to output directory.
        """
        assert self.fs_config.artifacts_output_directory_path, "Test has to be executed first"
        output_path = os.path.join(self.fs_config.artifacts_output_directory_path, INF_ARTIFACT_DIR_NAME)
        self.__dump_tensors__(output_path, output_tensors, lambda name: name)
        return output_path

    def _run_simulator_inference(self, kernel_under_test: KernelArgs) -> Optional[str]:
        """Run kernel using nki.simulate and dump outputs for validation."""
        from .simulation_setup import run_simulator_inference

        try:
            with self.collector.timer(MetricName.SIMULATION_TIME):
                output_tensors = run_simulator_inference(kernel_under_test)
            if not output_tensors:
                return None
            return self._dump_output_tensors(output_tensors)
        except Exception as e:
            raise InferenceException(str(e)) from e

    @staticmethod
    def _restore_breakpoint(saved_breakpoint: Optional[str]) -> None:
        """Restore PYTHONBREAKPOINT env var to its original value."""
        if saved_breakpoint is None:
            os.environ.pop("PYTHONBREAKPOINT", None)
        else:
            os.environ["PYTHONBREAKPOINT"] = saved_breakpoint

    def _run_debugger_inference(
        self, kernel_under_test: KernelArgs, local_artifact_download_path: Optional[str]
    ) -> None:
        """Run nki.debug on device dumps produced by inference."""
        if local_artifact_download_path is None:
            raise InferenceException("Debugger mode requires inference artifacts but none were produced")

        from .debugger_setup import run_debugger_inference

        dump_dir = os.path.join(local_artifact_download_path, "debug_output")

        rtol, atol = 1e-2, 1e-1
        if kernel_under_test.validation_args is not None:
            rtol = kernel_under_test.validation_args.relative_accuracy
            atol = kernel_under_test.validation_args.absolute_accuracy

        lnc = kernel_under_test.compiler_input.logical_nc_config
        platform_target = kernel_under_test.compiler_input.platform_target

        logging.info(f"Running nki.debug for {dump_dir}")
        run_debugger_inference(
            kernel_under_test.kernel_func,
            self._single_core_kernel_input(kernel_under_test),
            dump_dir,
            core_id=self.debugger_core_id,
            interactive=self.debugger_interactive,
            rtol=rtol,
            atol=atol,
            lnc=lnc,
            platform_target=platform_target,
        )

    def _saved_output_runs(self, inference_args: InferenceArgs) -> tuple[int, ...]:
        """Executions, counted from 1 and in order, whose outputs a capture of ``inference_args`` saves (see
        ``saved_run_indices``): every one when the executions are compared for determinism or each is profiled, else
        only the last. A backend that runs the kernel another way says which executions its outputs come from.

        Raises:
            ValueError: ``inference_args`` sets no positive number of executions.
        """
        return saved_run_indices(inference_args.resolved_num_runs, _saves_all_outputs(inference_args))

    def _rename_neff_outputs_to_python_names(
        self, artifact_path: str | None, output_names: list[str] | None, inference_args: InferenceArgs
    ) -> None:
        """Rename the files of each output the capture saved under a name other than its Python-level name, which
        validation reads, to that name. The compiled kernel names an output written in place over an input after that
        input (see ``_neff_output_names``).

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

        neff_names = _neff_output_names(output_names, self._compiled_kernel.input_output_aliases)
        renamed_outputs = [
            (python_name, neff_name)
            for python_name, neff_name in zip(output_names, neff_names, strict=True)
            if neff_name != python_name
        ]
        if not renamed_outputs:
            return
        saved_runs = self._saved_output_runs(inference_args)
        rank_dirs = _rank_output_dirs(artifact_path)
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

    def _run_validation(
        self,
        kernel_under_test: KernelArgs,
        local_artifact_download_path: Optional[str],
    ) -> None:
        """Run output validation phase."""
        if local_artifact_download_path is None:
            logging.warning("Skipping output validation due to missing output artifact path")
            return

        # Skip validation if separation pass is enabled (invalidates output)
        if kernel_under_test.compiler_input.separation_pass_mode != SeparationPassMode.NONE:
            logging.info("Skipping output validation because separation_pass_mode is enabled")
            return

        logging.info(f"Running validation for {self.fs_config.artifacts_output_directory_path=}")
        # Time the validation phase
        assert self.fs_config.artifacts_output_directory_path
        with self.collector.timer(MetricName.VALIDATION_TIME):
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
                    self.fs_config.artifacts_output_directory_path,
                    INF_ARTIFACT_DIR_NAME,
                    "log-validate.txt",
                )

                # Run determinism check if enabled and not simulating
                if kernel_under_test.inference_args.enable_determinism_check:
                    if self.trace_mode == TraceMode.Simulator:
                        logging.warning("Skipping determinism check; simulation does not produce multiple outputs.")
                    else:
                        # Build list of paths to check (per-rank for collectives, single path otherwise)
                        if kernel_under_test.inference_args.collective_ranks > 1:
                            check_paths = [
                                (
                                    rank,
                                    os.path.join(local_artifact_download_path, f"output_worker_{rank}"),
                                )
                                for rank in range(kernel_under_test.inference_args.collective_ranks)
                            ]
                        else:
                            check_paths = [(None, local_artifact_download_path)]

                        for rank, path in check_paths:
                            checker = DeterminismChecker(
                                kernel_under_test,
                                path,
                                kernel_under_test.inference_args.resolved_num_runs,
                                self.collector,
                                logfile_path=validation_log_filepath,
                                rank_id=rank,
                            )
                            checker.check()

                # Every rank of a multi-node run carries a per-rank golden (see ``_unsupported_multi_node_settings``),
                # which the validator compares on every rank.
                OutputValidator(
                    kernel_under_test,
                    abs_out_file_paths,
                ).validate(
                    logfile_path=validation_log_filepath,
                    enable_histograms=self.enable_validation_histograms,
                )

            except Exception as e:
                raise ValidationException(str(e)) from e

    def __dump_simulation_artifacts__(
        self, base_path: str, kernel_output: list[Any], golden_output: dict[str, Any]
    ) -> str:
        assert len(kernel_output) == 1 and len(golden_output) == 1, (
            "Simulator does not label outputs with tensor names, so it's ambigious when more than a single output is present"
        )

        golden_output_key = next(iter(golden_output))

        simulation_output_path = os.path.join(base_path, "simulation_output")
        os.makedirs(simulation_output_path, exist_ok=True)

        with open(os.path.join(simulation_output_path, golden_output_key), "wb") as f:
            kernel_output[0].tofile(f)

        return simulation_output_path

    def __get_neuron_binary_path_for__(self, config: Config, binary: str):
        neuron_base_binary_path: str = feature_flag_helper.get_feature_flag(config, "neuron_tools_bin_path")
        if os.path.isabs(neuron_base_binary_path):
            return os.path.join(neuron_base_binary_path, binary)
        else:
            return binary  # assume that binary is going to be inside PATH

    def __confirm_host_arch__(self, target: Host, platform_target: Platforms) -> None:
        """Check that every physical host of ``target`` reports a NeuronCore count a host of ``platform_target`` has.

        The check is per node, so a multi-node target passes when each of its hosts does. A failure is attributed to
        the host it occurred on (see ``tag_failed_host``), except that a host of a multi-node target reporting another
        core count raises ``DeploymentIncompatibleError`` for the deployment as claimed: the deployment cannot run the
        request, but its hosts have not failed, so the request moves on to another deployment.

        Raises:
            DeploymentIncompatibleError: A host of a multi-node target reports an unexpected NeuronCore count.
            AssertionError: A single-host target reports an unexpected NeuronCore count.
            Exception: ``platform_target`` is unsupported, or a host's devices could not be listed.
        """
        for host in target.hosts:
            try:
                mismatch = self.__host_arch_mismatch__(host, platform_target)
            except Exception as e:
                tag_failed_host(e, host.get_host_id())
                raise
            if mismatch is None:
                continue
            if isinstance(target, SshHostGroup):
                raise DeploymentIncompatibleError(
                    unit_id=target.get_host_id(),
                    fingerprint=target.require_placement().fingerprint,
                    reason=mismatch,
                )
            error = AssertionError(mismatch)
            tag_failed_host(error, host.get_host_id())
            raise error

    def __host_arch_mismatch__(self, host: Host, platform_target: Platforms) -> str | None:
        """Why ``host`` does not report the NeuronCore count of a ``platform_target`` host, or None if it does.

        Raises:
            Exception: ``platform_target`` is unsupported by this test framework.
        """
        # TODO: Make host architecture validation more robust by adding the ability to query the host type from the host
        attached_neuron_devices: list[NeuronDeviceInfo] = host.get_neuron_device_info()

        if platform_target not in (
            Platforms.TRN2,
            Platforms.TRN3,
            Platforms.TRN3_A0,
            Platforms.TRN3_PDS,
            Platforms.TRN3_PDS_A0,
        ):
            raise Exception(f"{platform_target} is currently unsupported by this test framework!")
        core_count = sum(neuron_info.nc_count for neuron_info in attached_neuron_devices)
        if core_count in _HOST_NEURON_CORE_COUNTS:
            return None
        expected = ", ".join(str(count) for count in _HOST_NEURON_CORE_COUNTS)
        return (
            f"host {host.get_host_id()} reports {core_count} NeuronCores, "
            f"but a {platform_target.value} host reports one of {expected}"
        )

    @staticmethod
    def _named_on_host(file_path: str) -> str:
        """Return how a neuron-explorer argument names the file at ``file_path``.

        The framework uploads the files it wrote to the work directory of the host, where neuron-explorer runs, so it
        names them by file name. A ``HostPath`` is the path of a file that is already on the host, such as a file of a
        fetched-weight store, and is named whole.
        """
        return file_path if isinstance(file_path, HostPath) else os.path.basename(file_path)

    def __format_profiler_kernel_input_args__(self, kernel_input: KernelArgs, input_file_paths: dict[str, str]) -> str:
        """Format kernel input arguments for neuron-explorer command.

        A file that the framework wrote is named by its file name. A ``HostPath``, the path of a file of a
        fetched-weight store, is named by its absolute path.

        Args:
            kernel_input: Kernel arguments
            input_file_paths: Dict mapping arg names to file paths
                For single input: {"input": "/path/inp-input-000.bin", "weights": "/path/inp-weights-000.bin"}
                With a fetched-weight store: {"input": "/path/inp-input-000.bin", "weights": HostPath("/store/w.bin")}
                For per-rank inputs: {"--multi-input": "4rank_inputs.txt"}

        Returns:
            Formatted string for neuron-explorer command:
                For single input: "input inp-input-000.bin weights inp-weights-000.bin"
                With a fetched-weight store: "input inp-input-000.bin weights /store/w.bin"
                For per-rank inputs: "--multi-input 4rank_inputs.txt"
        """
        if kernel_input.kernel_input is None:
            return ""
        return " ".join(
            f"{arg_name} {self._named_on_host(file_path)}" for arg_name, file_path in input_file_paths.items()
        )

    def _written_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return the arguments that the framework writes for upload.

        These are all of ``arguments`` except those that the bound fetched-weight store supplies. The arrays given for
        those only stand in for the weights while the kernel is compiled, so they are never written.
        """
        bound = self._bound_store
        if bound is None:
            return arguments
        stored = bound.argument_names
        return {name: value for name, value in arguments.items() if name not in stored}

    @staticmethod
    def _single_core_kernel_input(kernel_under_test: KernelArgs) -> dict[str, Any]:
        """Kernel inputs as a plain mapping, for paths that inspect a single core.

        Per-rank inputs are materialised for rank 0, the rank these paths look at.
        """
        return normalize_kernel_input(kernel_under_test.kernel_input)

    def __dump_tensors__(
        self,
        target_directory: str,
        tensors: dict[str, Any],
        name_fn: Callable[[str], str],
        force_numpy_arrays: bool = False,
    ) -> dict[str, str]:
        """
        Dump tensors to target directory using provided naming function.

        For numpy arrays, saves as raw .bin files for neuron-explorer compatibility.
        """
        os.makedirs(target_directory, exist_ok=True)
        dumped_files = {}
        for name, value in tensors.items():
            if isinstance(value, np.ndarray):
                if force_numpy_arrays:
                    file_name = name_fn(name) + ".npy"
                    file_path = os.path.join(target_directory, file_name)
                    np.save(file_path, value)
                else:
                    # Save as raw binary for neuron-explorer
                    file_name = name_fn(name) + ".bin"
                    file_path = os.path.join(target_directory, file_name)
                    if not link_raw_memmap(value, file_path):
                        with open(file_path, "wb") as f:
                            value.tofile(f)

                dumped_files[name] = file_path
            else:
                file_name = name_fn(name)
                file_path = os.path.join(target_directory, file_name)
                with open(file_path, "wb") as f:
                    pickle.dump(value, f)
                dumped_files[name] = file_path
        return dumped_files

    def _dump_birsim_artifacts(self, kernel_under_test: KernelArgs) -> None:
        """Dump kernel inputs and golden outputs in birsim format for debugging."""
        assert self.fs_config.artifacts_output_directory_path
        logical_nc_config = kernel_under_test.compiler_input.logical_nc_config
        artifacts_root = os.path.join(self.fs_config.artifacts_output_directory_path, "artifacts")
        for nc_idx in range(logical_nc_config):
            nc_dir = f"nc{nc_idx:02d}"
            birsim_dir = os.path.join(artifacts_root, nc_dir, "sg00")
            # Birsim requires naming convention: value_{name}.npy
            if kernel_under_test.kernel_input:
                _ = self.__dump_tensors__(
                    birsim_dir, self._single_core_kernel_input(kernel_under_test), lambda name: f"value_{name}", True
                )
            if kernel_under_test.validation_args:
                if (
                    isinstance(kernel_under_test.validation_args.golden_output, LazyGoldenGenerator)
                    and kernel_under_test.validation_args.golden_output.golden is not None
                ):
                    output_golden = kernel_under_test.validation_args.golden_output.golden
                    # Drop CustomValidatorWithOutputTensorData entries: birsim has no golden to
                    # compare against, but input dumps still feed sanitizer/race/barrier checks.
                    output_golden = {k: v for k, v in output_golden.items() if isinstance(v, np.ndarray)}
                    if output_golden:
                        # Cast goldens to the kernel's output dtype (torch_ref often returns fp32
                        # but birsim expects the dtype to match the kernel output).
                        output_ndarray = kernel_under_test.validation_args.golden_output.output_ndarray
                        for k in output_golden:
                            if k in output_ndarray and output_golden[k].dtype != output_ndarray[k].dtype:
                                output_golden[k] = output_golden[k].astype(output_ndarray[k].dtype)
                        # birsim is looking for files with specific naming pattern. moreover, they
                        # have to be numpy files, not binary files
                        _ = self.__dump_tensors__(birsim_dir, output_golden, lambda name: f"value_{name}", True)
                else:
                    raise AssertionError(
                        "Birsim does not support custom validator as golden output! Please disable bir sim or switch to a different golden generator"
                    )

    def __dump_kernel_inputs__(self, target_directory: str, kernel_under_test: KernelArgs) -> dict[str, str]:
        """
        Dump kernel inputs to target directory.

        The arguments that a bound fetched-weight store supplies are not dumped. Their entries are the absolute host
        paths of the store's files.

        Returns:
            Dict mapping arg names to file paths.
            For single input: {"input": "/path/inp-input-000.bin", "weights": "/path/inp-weights-000.bin"}
            With a fetched-weight store: {"input": "/path/inp-input-000.bin", "weights": HostPath("/store/w.bin")}
            For per-rank inputs: {"--multi-input": "4rank_inputs.txt"}
        """
        logging.info(f"Dumping kernel arguments for {self.fs_config.artifacts_output_directory_path=}")

        if kernel_under_test.kernel_input is None:
            return {}

        if isinstance(kernel_under_test.kernel_input, PerRankLazyInputGenerator):
            return self.__dump_per_rank_inputs__(target_directory, kernel_under_test)

        # Standard single-input case: {"input": "/path/inp-input-000.bin", ...}
        input_paths = self.__dump_tensors__(
            target_directory, self._written_arguments(kernel_under_test.kernel_input), lambda name: f"inp-{name}-000"
        )
        if self._bound_store is not None:
            input_paths.update(self._bound_store.host_paths(0))
        return input_paths

    def __dump_per_rank_inputs__(self, target_directory: str, kernel_under_test: KernelArgs) -> dict[str, str]:
        """
        Dump per-rank inputs and generate multi-input file for neuron-explorer.

        The --multi-input neuron-explorer flag is used for collectives with per-rank inputs.
        It specifies a file where each line provides inputs for one rank (line 1 = rank 0,
        line 2 = rank 1, etc.). Each line has space-separated pairs: "arg_name filename ..."

        Example 2rank_inputs.txt for 2 ranks with 'input' and 'replica_group' args:
            input inp-input-rank0.bin replica_group inp-replica_group-rank0.bin
            input inp-input-rank1.bin replica_group inp-replica_group-rank1.bin

        The arguments that a bound fetched-weight store supplies are not dumped. Each line names the absolute host path
        of that rank's file of the store instead:
            input inp-input-rank0.bin weights /store/rank000/w.bin
            input inp-input-rank1.bin weights /store/rank001/w.bin

        Returns:
            Dict with "--multi-input" key mapping to the multi-input filename.
            This gets formatted to "--multi-input 4rank_inputs.txt" by __format_profiler_kernel_input_args__.
        """
        assert isinstance(kernel_under_test.kernel_input, PerRankLazyInputGenerator)
        num_ranks = kernel_under_test.inference_args.collective_ranks

        if source_directory := kernel_under_test.kernel_input.input_artifacts_directory:
            return self.__reuse_per_rank_inputs__(target_directory, source_directory, num_ranks)

        multi_input_lines = []

        for rank_id in range(num_ranks):
            rank_inputs = kernel_under_test.kernel_input.for_rank(rank_id)

            # Dump inputs for this rank with rank suffix
            rank_input_paths = self.__dump_tensors__(
                target_directory, self._written_arguments(rank_inputs), lambda name, r=rank_id: f"inp-{name}-rank{r}"
            )
            if self._bound_store is not None:
                rank_input_paths.update(self._bound_store.host_paths(rank_id))

            # Build line for this rank: "arg_name filename arg_name filename ...", where a stored argument has its
            # host path in place of a file name
            line_parts = []
            for arg_name, file_path in rank_input_paths.items():
                line_parts.append(f"{arg_name} {self._named_on_host(file_path)}")
            multi_input_lines.append(" ".join(line_parts))

        # Write multi-input file
        multi_input_filename = f"{num_ranks}rank_inputs.txt"
        multi_input_file = os.path.join(target_directory, multi_input_filename)
        with open(multi_input_file, "w") as f:
            f.write("\n".join(multi_input_lines) + "\n")

        logging.info(f"Created multi-input file: {multi_input_file}")
        return {_MULTI_INPUT_ARG: multi_input_filename}

    @staticmethod
    def __reuse_per_rank_inputs__(
        target_directory: str,
        source_directory: str,
        num_ranks: int,
    ) -> dict[str, str]:
        """Reuse a prior profile's inputs without recreating FSx hard links."""
        source_directory = os.path.abspath(source_directory)
        source_manifest = os.path.join(source_directory, f"{num_ranks}rank_inputs.txt")
        with open(source_manifest) as f:
            source_lines = [line.strip() for line in f if line.strip()]
        if len(source_lines) != num_ranks:
            raise ValueError(
                f"Expected {num_ranks} entries in reused input manifest, got {len(source_lines)}: {source_manifest}"
            )

        output_lines = []
        for line in source_lines:
            parts = line.split()
            if len(parts) % 2:
                raise ValueError(f"Invalid reused input manifest line: {line}")
            for index in range(1, len(parts), 2):
                if not os.path.isabs(parts[index]):
                    parts[index] = os.path.join(source_directory, parts[index])
            output_lines.append(" ".join(parts))

        output_filename = f"{num_ranks}rank_inputs.txt"
        output_manifest = os.path.join(target_directory, output_filename)
        with open(output_manifest, "w") as f:
            f.write("\n".join(output_lines) + "\n")
        logging.info("Reused per-rank inputs from %s", source_manifest)
        return {_MULTI_INPUT_ARG: output_filename}

    def __prepare_output_directory(self):
        self.fs_config.test_directory_name = feature_flag_helper.construct_test_output_directory_name()
        self.fs_config.artifacts_output_directory_path = os.path.join(
            self.fs_config.base_output_directory_path,
            self.fs_config.test_directory_name,
        )
        # Do not clean output directory if the user wants to replay device prints from a previous run
        if not self.debugger_replay:
            shutil.rmtree(self.fs_config.artifacts_output_directory_path, ignore_errors=True)
        os.makedirs(self.fs_config.artifacts_output_directory_path, exist_ok=True)

        self.collector.set_output_dir(self.fs_config.artifacts_output_directory_path)
