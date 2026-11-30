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
Utility functions for neuron-explorer command generation.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional

from .core_lock.client import DEFAULT_LOCK_TIMEOUT_SECONDS

NEURON_RT_ENABLE_DGE_NOTIFICATIONS: str = "NEURON_RT_ENABLE_DGE_NOTIFICATIONS"
NEURON_RT_UCODE_LIB_PATH: str = "NEURON_RT_UCODE_LIB_PATH"
NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB: str = "NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB"
NEURON_RT_INSTR_FETCH_ON_H2D: str = "NEURON_RT_INSTR_FETCH_ON_H2D"
NEURON_RT_ULTRASERVER_MODE: str = "NEURON_RT_ULTRASERVER_MODE"

# Seconds `timeout` waits after sending TERM before it sends KILL to a capture that is still running.
KILL_GRACE_SECONDS = 3
# Seconds of the hold budget that neither the capture nor its kill grace may use, left for launching
# the capture and tearing it down inside the lease.
CLEANUP_MARGIN_SECONDS = 2
# Seconds the controller keeps waiting past the remote cutoff for the capture's result to arrive. A capture's output is
# written to its log while it runs, and the log is printed only once the capture has ended (see `logged_capture`), so
# the result arrives after the cutoff by the time that replay takes, which grows with the log. 15 s leaves room to
# replay a large log, as one with debug logging across many ranks is; a wait sized for the exit status alone could
# expire during the replay and take a capture its remote deadline stopped for one whose result was lost.
RESPONSE_DELIVERY_ALLOWANCE_SECONDS = 15
# Shortest capture duration worth launching.
MIN_CAPTURE_SECONDS = 5
# Exit status of a capture command that refused to start because less than `MIN_CAPTURE_SECONDS` was left before its
# core lock expires. Distinct from timeout's 124 (TERM) and 137 (KILL) and from the shell's 126/127.
CAPTURE_START_REFUSED_EXIT_CODE = 97
# Exit statuses of the explorer that the capture command reports as others, so that each status the command's wrapping
# gives a meaning to can only come from that wrapping: the explorer's own `CAPTURE_START_REFUSED_EXIT_CODE` would read
# as a refused start, and its own 255 as a lost connection to a host reached over native ssh, which reports such a loss
# as 255. timeout's 124 and 137 pass through unchanged, as does every other status.
CAPTURE_EXIT_CODE_REMAP: Mapping[int, int] = MappingProxyType({CAPTURE_START_REFUSED_EXIT_CODE: 96, 255: 254})
# Shell variable holding the duration a capture fixes on its execution host as it starts.
_CAPTURE_SECONDS_VARIABLE = "__D"
# Shell variable holding the execution host's clock, in epoch seconds, as the capture starts.
_HOST_CLOCK_VARIABLE = "__now"
# Shell variable holding the exit status the capture command reports.
_CAPTURE_STATUS_VARIABLE = "__rc"
# Shell variable holding the pid of the capture's `timeout`, which is also the id of the process group `timeout` runs
# the capture in.
_CAPTURE_GROUP_VARIABLE = "__pg"
# Statement with which the capture command's subshell ignores an interrupt or hang-up of the session that started it,
# so that it is still there to kill the capture's process group once `timeout` returns (see `_run_then_kill_group`).
# Neither reaches the capture itself: a terminal signals its foreground process group, and `timeout` runs the capture
# in a group of its own.
_IGNORE_SESSION_SIGNALS = "trap '' INT HUP;"


class InsufficientCaptureBudgetError(ValueError):
    """The hold budget cannot fit the minimum capture plus its kill grace and cleanup margin."""


def _run_then_kill_group(timed_capture: str) -> str:
    """Brace group that runs `timed_capture`, a `timeout` invocation, keeps its exit status in
    `_CAPTURE_STATUS_VARIABLE`, then sends KILL to the process group `timeout` ran the capture in.

    `timeout` makes itself and the capture a process group of their own, whose id is its pid, and signals that group
    only at its deadline or when it is signalled itself. It returns as soon as the capture process ends, on TERM, on its
    own or killed from outside, so a process the capture started that is still running then would run on, on cores the
    reported status releases. Killing the group once `timeout` has returned, as `timeout` itself does when its kill
    grace lapses, ends such a process before the status is reported; KILL cannot be caught, though a killed process may
    still be finishing its exit, and holding its device, when the status is reported. The kill is sent by the subshell
    that waits for `timeout`, so it holds only while that subshell lives: a kill of the subshell itself, as a SIGKILL of
    the whole process tree, leaves only `timeout`'s own bound on the capture, and the shells around it report the
    subshell's death as an ordinary status. A process that moved to another group is not reached. The id of a group
    that still has a member is not reused, and killing a group that has none fails quietly. `timeout` runs in the
    background, inside the braces `time` measures, so that `$!` is its own pid; a shell without job control gives a
    command it runs in the background /dev/null as its standard input.
    """
    group, status = _CAPTURE_GROUP_VARIABLE, _CAPTURE_STATUS_VARIABLE
    return f'{{ {timed_capture} & {group}=$!; wait "${group}"; {status}=$?; kill -KILL -- "-${group}" 2>/dev/null; }}'


def _exit_with_remapped_status() -> str:
    """Shell statements that exit with the status `_run_then_kill_group` kept, remapped by `CAPTURE_EXIT_CODE_REMAP`."""
    status = _CAPTURE_STATUS_VARIABLE
    arms = " ".join(f"{code}) {status}={reported} ;;" for code, reported in CAPTURE_EXIT_CODE_REMAP.items())
    return f'case "${status}" in {arms} esac; exit "${status}"'


@dataclass(frozen=True)
class CaptureTimeout:
    """Deadline for one capture: TERM after `duration_seconds`, then KILL `kill_after_seconds` later.

    `timeout` enforces the deadline on the execution host, so it still holds if the controller or its connection goes
    away. It sends KILL only while the capture process itself is still running; whatever the capture leaves in its
    process group once `timeout` returns, at the deadline or before, the capture command kills (see
    `bounded_capture_command`), as long as the command's subshell that waits for `timeout` lives: a kill of that
    subshell itself, as a SIGKILL of the whole process tree, leaves the capture only `timeout`'s own bound. A
    killed process may still be finishing its exit when the command reports its status.

    `remote_expiry_epoch` is the epoch second, on the execution host's clock, at which the capture's core lock expires.
    With it, the capture fixes its duration on that host as it starts: the time left until the expiry less the kill
    grace and the cleanup margin, and at most `duration_seconds`, so a start delayed after planning still ends inside
    the lock. A start that leaves less than `MIN_CAPTURE_SECONDS`, or that reads no time from the host's clock, exits
    with `CAPTURE_START_REFUSED_EXIT_CODE` without launching the capture. `None` runs every capture for
    `duration_seconds`.
    """

    duration_seconds: int
    kill_after_seconds: int
    remote_expiry_epoch: int | None = None

    def __post_init__(self) -> None:
        # `timeout` reads a zero duration as "no limit" and a zero kill-after as "never send KILL",
        # so either would silently drop the deadline.
        for name, value in (
            ("duration_seconds", self.duration_seconds),
            ("kill_after_seconds", self.kill_after_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer number of seconds, got {value!r}")
        # The duration is computed by integer arithmetic in the shell, which fails on any other value.
        epoch = self.remote_expiry_epoch
        if epoch is not None and (isinstance(epoch, bool) or not isinstance(epoch, int)):
            raise ValueError(f"remote_expiry_epoch must be an integer epoch second, got {epoch!r}")

    @classmethod
    def within(cls, hold_budget_seconds: float, *, remote_expiry_epoch: int | None = None) -> "CaptureTimeout":
        """Longest capture whose duration, kill grace and cleanup margin fit in `hold_budget_seconds`.

        A fractional budget is floored, so the capture never outlasts it.

        Raises:
            InsufficientCaptureBudgetError: Less than `MIN_CAPTURE_SECONDS` would remain for the capture.
        """
        duration = math.floor(hold_budget_seconds) - KILL_GRACE_SECONDS - CLEANUP_MARGIN_SECONDS
        if duration < MIN_CAPTURE_SECONDS:
            raise InsufficientCaptureBudgetError(
                f"hold budget {hold_budget_seconds:g}s leaves {duration}s for capture after the "
                f"{KILL_GRACE_SECONDS}s kill grace and {CLEANUP_MARGIN_SECONDS}s cleanup margin; "
                f"at least {MIN_CAPTURE_SECONDS}s is required"
            )
        return cls(duration, KILL_GRACE_SECONDS, remote_expiry_epoch)

    @property
    def controller_wait_seconds(self) -> int:
        """Controller-side wait for the result: the longest remote cutoff (duration plus kill grace) plus delivery
        time."""
        return self.duration_seconds + self.kill_after_seconds + RESPONSE_DELIVERY_ALLOWANCE_SECONDS

    def earliest_term_seconds(self, lease_left_seconds: float) -> float:
        """Soonest this deadline can stop the capture with TERM, counted from a launch that began with at least
        `lease_left_seconds` left on the capture's lock.

        That is `duration_seconds`, unless the lock expires on its own: `start_guard` then cuts the duration of a
        capture that starts late to the time left until the expiry less the kill grace and cleanup margin, so TERM can
        come that much before an expiry at least `lease_left_seconds` after the launch. A status of `timeout` that
        arrives sooner did not come from this deadline.
        """
        if self.remote_expiry_epoch is None:
            return float(self.duration_seconds)
        left = lease_left_seconds - self.kill_after_seconds - CLEANUP_MARGIN_SECONDS
        return max(0.0, min(float(self.duration_seconds), left))

    def shell_prefix(self) -> str:
        """`timeout` invocation that sends TERM at the deadline and KILL after the grace; with a lock expiry, the
        deadline is the duration `start_guard` fixed."""
        duration = self.duration_seconds if self.remote_expiry_epoch is None else f'"${_CAPTURE_SECONDS_VARIABLE}"'
        return f"timeout --kill-after={self.kill_after_seconds} {duration}"

    def start_guard(self) -> str:
        """Shell statements that fix the capture's duration from the host clock as the capture starts, or exit with
        `CAPTURE_START_REFUSED_EXIT_CODE` when too little is left before the lock expires; empty without an expiry.

        A clock that reads nothing refuses the start too: the arithmetic would count the missing time as 0, leaving the
        capture its whole planned duration however late it started.
        """
        if self.remote_expiry_epoch is None:
            return ""
        seconds, now, refused = _CAPTURE_SECONDS_VARIABLE, _HOST_CLOCK_VARIABLE, CAPTURE_START_REFUSED_EXIT_CODE
        left = f"{self.remote_expiry_epoch} - {now} - {self.kill_after_seconds} - {CLEANUP_MARGIN_SECONDS}"
        return (
            f'{now}=$(date +%s); [ -n "${now}" ] || exit {refused}; '
            f"{seconds}=$(( {left} )); "
            f'[ "${seconds}" -ge {MIN_CAPTURE_SECONDS} ] || exit {refused}; '
            f'[ "${seconds}" -le {self.duration_seconds} ] || {seconds}={self.duration_seconds};'
        )


def bounded_capture_command(invocation: str, capture_timeout: CaptureTimeout, time_format: str = "") -> str:
    """Subshell command that runs `invocation` bounded by `capture_timeout`.

    `invocation` is one simple command with its arguments, which `timeout` runs directly; in a list such as `a && b`
    only `a` would be bounded, and no group would be killed afterwards. `time_format` is the statements that set
    `TIMEFORMAT` and end with the `time` keyword, so that the seconds the bounded invocation takes are reported on
    standard error; empty leaves it untimed.

    The start guard (`CaptureTimeout.start_guard`) runs first, fixing the duration the invocation runs for, so a
    refused start neither launches nor times the invocation; its `exit` leaves only this command's subshell. The
    subshell then ignores an interrupt or hang-up of the session that started it, which do not reach the invocation,
    so that once `timeout` returns it is still there, even after the session was lost, to kill the process group
    `timeout` ran the invocation in (see `_run_then_kill_group`): when the command reports a status, no process the
    invocation started in that group runs on, unless the subshell itself was killed, whose death the shells around it
    report as a status. It then exits with that status, remapped by `CAPTURE_EXIT_CODE_REMAP`.
    """
    parts = [
        capture_timeout.start_guard(),
        _IGNORE_SESSION_SIGNALS,
        time_format,
        _run_then_kill_group(f"{capture_timeout.shell_prefix()} {invocation}"),
    ]
    return f"({' '.join(filter(None, parts))}; {_exit_with_remapped_status()})"


def logged_capture(hardware_command: str) -> str:
    """``hardware_command`` writing everything it prints to the capture's log, then printing the log and exiting with
    the command's status.

    The capture never writes to the connection that started it, so losing that connection leaves its writes nothing to
    fail on: it runs on to its own deadline, in the process group ``timeout`` gives it, which neither a hang-up of the
    starting shell nor an interrupt of the controller reaches, and its outputs can still be found once it ends. Its
    output reaches the caller only once it ends, not as it is printed. Being one subshell, it runs only when the
    commands chained before it succeed.
    """
    return f'( ( {hardware_command} ) > log-infer.txt 2>&1; __rc=$?; cat log-infer.txt; exit "$__rc" )'


@dataclass(frozen=True)
class MemberLayout:
    """Ranks that one capture process runs in a collective world that may span several hosts.

    The process runs `workers_on_member` workers, and worker j has global rank `global_rank_offset + j` in a
    world of `world_size` ranks. `profile_this_member` selects whether this process profiles its first worker
    or runs without profiling.
    """

    world_size: int
    workers_on_member: int
    global_rank_offset: int
    profile_this_member: bool

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("world_size", self.world_size, 1),
            ("workers_on_member", self.workers_on_member, 1),
            ("global_rank_offset", self.global_rank_offset, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
        last_rank = self.global_rank_offset + self.workers_on_member - 1
        if last_rank >= self.world_size:
            raise ValueError(
                f"ranks {self.global_rank_offset}..{last_rank} do not fit in a world of {self.world_size} ranks"
            )

    @property
    def is_single_node(self) -> bool:
        """Whether this process runs every rank of the world."""
        return self.workers_on_member == self.world_size


def extract_and_filter_output_files(stdout: str, download_all: bool) -> list[str]:
    """
    Extract output files from neuron-explorer stdout and filter based on profiling configuration.

    Args:
        stdout: stdout from neuron-explorer execution
        download_all: If True, return all outputs. If False, return only last execution.

    Returns:
        List of output filenames to copy from remote host
    """
    # Extract output files from neuron-explorer stdout
    output_files = re.findall(r'saved output "[^"]+" as "([^"]+)"', stdout)

    # Filter output files based on download_all flag.
    # When download_all=False, neuron-explorer still generates all outputs,
    # but we only want to copy outputs from the last execution for validation.
    # For kernels with multiple outputs (e.g., out + k_out), we need to keep
    # ALL outputs from the last execution, not just the very last file.
    if not download_all and len(output_files) > 0:
        # Determine number of outputs per execution by counting unique base names
        # Example: ['out', 'k_out', 'out.2', 'k_out.2'] has 2 unique outputs
        base_names = set()
        for filename in output_files:
            # Strip execution number suffix (e.g., "out.2" -> "out")
            base_name = re.sub(r'\.\d+$', '', filename)
            base_names.add(base_name)

        num_outputs_per_execution = len(base_names)

        # Keep only the last N files, where N = number of kernel outputs
        # Example: with 2 outputs and 3 executions, keep last 2 files
        # ['out', 'k_out', 'out.2', 'k_out.2', 'out.3', 'k_out.3'] -> ['out.3', 'k_out.3']
        if num_outputs_per_execution > 0:
            output_files = output_files[-num_outputs_per_execution:]

    return output_files


@dataclass
class ProfilerCommands:
    """Container for all neuron-explorer commands and expected files."""

    capture_cmd: str
    capture_timeout: CaptureTimeout
    show_cmd: str
    parquet_generation_cmd: str
    env_vars_cmd: str
    expected_ntff_files: list[str]
    expected_parquet_dirs: list[str]
    expected_show_session_json_files: list[str]

    def __init__(
        self,
        num_runs: int,
        profile_all_runs: bool,
        profiler_binary_path: str,
        kernel_input_args: str,
        metrics_enabled: bool,
        collective_ranks: int = 1,
        profile_all_ranks: bool = False,
        env_vars: Optional[dict[str, str]] = None,
        perf_analysis_enabled: bool = False,
        hw_profile_enabled: bool = True,
        save_all_outputs: bool = False,
        force_clean_input_writes: bool = False,
        separation_pass_enabled: bool = False,
        explorer_binary_path: str = "neuron-explorer",
        capture_timeout: Optional[CaptureTimeout] = None,
        member_layout: Optional[MemberLayout] = None,
    ):
        """
        Build all neuron-explorer commands for capture, show-session, and Parquet generation.

        Args:
            num_runs: Total number of kernel executions
            profile_all_runs: Whether to profile all executions or just the last (controls --profile-nth-exec)
            profiler_binary_path: Path to neuron-explorer binary
            kernel_input_args: Formatted kernel input arguments for profiler
                For single input: "input inp-input-000.bin weights inp-weights-000.bin"
                For per-rank inputs: "--multi-input 4rank_inputs.txt"
            metrics_enabled: Whether metrics collection is enabled
            collective_ranks: Number of collective ranks (each rank is a logical NeuronCore). Default 1 = no collectives
            profile_all_ranks: Whether to profile all ranks or just rank 0 (controls --collectives-profile-id)
            env_vars: Optional environment variables to set
            hw_profile_enabled: Whether HW profile capture runs. When False, `capture_cmd`
                adds `--disable-profile` (skips NTFF trace, saves ~18-20s/test), `expected_ntff_files`
                is empty (post-lock show-session/Parquet commands become no-ops), and
                profile-derived metrics (MBU, MFU, cycles, ActiveInferenceTime) are recorded as -1.
            save_all_outputs: Whether to save outputs from all executions or just the last (controls --save-nth-output)
            force_clean_input_writes: Force neuron-explorer to re-read all input tensors between N
                executions, so that tensors from previous runs don't clobber subsequent executions.
                Useful for kernels with aliased input tensors AND using tensor cache.
            separation_pass_enabled: Whether separation pass is enabled (adds --ignore-exec-errors)
            capture_timeout: Deadline for the capture in `capture_cmd` and `get_hardware_command()`. Defaults
                to the longest capture that fits in the default lock timeout. `capture_command_for` and
                `hardware_command_for` render the same capture under another deadline.
            member_layout: Ranks this capture process runs when the collective world may span several
                processes. `None` or a whole-world layout renders the single-process collective arguments; a
                partial layout renders the world size, this process's worker count and its first global rank.
                A member not selected for profiling runs as if `hw_profile_enabled` were False.

        Raises:
            ValueError: `member_layout` disagrees with `collective_ranks`, or `profile_all_ranks` is set for a
                layout that covers only part of the world.
        """
        if member_layout is not None:
            if member_layout.world_size != collective_ranks:
                raise ValueError(
                    f"member_layout.world_size={member_layout.world_size} does not match "
                    f"collective_ranks={collective_ranks}"
                )
            if profile_all_ranks and not member_layout.is_single_node:
                raise ValueError("profiling all ranks is not supported when the world spans several capture processes")
        profiles_capture = hw_profile_enabled and (member_layout is None or member_layout.profile_this_member)

        self.hw_profile_enabled = hw_profile_enabled
        self.collective_ranks = collective_ranks
        if profiles_capture:
            self.expected_ntff_files = self._generate_expected_ntff_files(
                num_runs,
                profile_all_runs,
                profile_all_ranks,
                first_global_rank=0 if member_layout is None else member_layout.global_rank_offset,
            )
        else:
            self.expected_ntff_files = []
        profiler_exec_args = self._generate_profiler_exec_args(num_runs, profile_all_runs, save_all_outputs)
        collective_args = self._generate_collective_args(
            collective_ranks, profile_all_ranks, member_layout, profiles_capture
        )

        self.capture_timeout = (
            capture_timeout if capture_timeout is not None else CaptureTimeout.within(DEFAULT_LOCK_TIMEOUT_SECONDS)
        )
        # Parts of the capture command that do not depend on its deadline; capture_command_for adds the
        # start guard and the wrapper that bounds the capture and kills what it leaves in its process group.
        self._capture_time_format = (
            "TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; time"
            if profiles_capture
            else "TIMEFORMAT='NEFF_EXECUTION_TIME: %R'; time"
        )
        capture_invocation_parts = [
            profiler_binary_path,
            "capture",
            "" if profiles_capture else "--disable-profile",
            "--save-output",
            "--neff file.neff",
            "--write-tensors-per-exec alias" if force_clean_input_writes else "",
            "--ignore-exec-errors" if separation_pass_enabled else "",
            profiler_exec_args,
            collective_args,
            kernel_input_args,
        ]
        self._capture_invocation = " ".join(filter(None, capture_invocation_parts))
        self.capture_cmd = self.capture_command_for(self.capture_timeout)

        # Build show-session commands for each ntff file
        # Use -j flag to output JSON to stdout, redirect to file, stderr (logs) goes to console
        # Add header to log output to identify which run is being processed
        self.expected_show_session_json_files = []
        show_cmd_parts = []
        for i, ntff_file in enumerate(self.expected_ntff_files):
            json_file = f"show_session_{i}.json"
            self.expected_show_session_json_files.append(json_file)
            header = f"echo '===== SHOW-SESSION RUN {i} ({ntff_file}) ====='"
            show_parts = [
                f"TIMEFORMAT='NEURON_PROFILE_SHOW_TIME_RUN_{i}: %R'; time",
                profiler_binary_path,
                "show-session",
                f"-s {ntff_file}",
                "--show-errors",
                "-j",
                f"> {json_file}",
            ]
            show_cmd_parts.append(f"({header} && {' '.join(show_parts)})")
        self.show_cmd = " && ".join(show_cmd_parts)

        # One export supplies both summary metrics and detailed performance analysis.
        # Parquet output is a directory, not stdout. Only analysis/separation needs
        # the full database locally; stage a Summary-only directory for other runs.
        full_parquet_download = perf_analysis_enabled or separation_pass_enabled
        self.expected_parquet_dirs = []
        parquet_cmd_parts = []
        if metrics_enabled or perf_analysis_enabled:
            for i, ntff_file in enumerate(self.expected_ntff_files):
                parquet_dir = "profiler_db" if len(self.expected_ntff_files) == 1 else f"profiler_db_{i}"
                self.expected_parquet_dirs.append(parquet_dir)
                export_dir = parquet_dir if full_parquet_download else f"{parquet_dir}_full"
                parquet_parts = [
                    f"TIMEFORMAT='PROFILE_PARQUET_GENERATION_TIME_RUN_{i}: %R'; time",
                    explorer_binary_path,
                    "view",
                    "-n file.neff",
                    f"-s {ntff_file}",
                    "--output-format=parquet",
                    f"--output-file={export_dir}",
                    "--ingest-only",
                ]
                parquet_command = ' '.join(parquet_parts)
                if not full_parquet_download:
                    # Keep full tables on the execution host, but transfer only the
                    # Summary table (including numbered shards and empty placeholders).
                    parquet_command += (
                        f" && mkdir -p {parquet_dir}"
                        f" && find -L {export_dir} -maxdepth 1 -regextype posix-extended -type f"
                        " -regex '.*/Summary(_[0-9]+)?[.]parquet'"
                        f" -exec cp -t {parquet_dir} -- {{}} +"
                    )
                parquet_cmd_parts.append(f"({parquet_command})")
        self.parquet_generation_cmd = " && ".join(parquet_cmd_parts)

        # Build environment variables command if env_vars is not None
        if env_vars:
            env_vars_str = " ".join([f"{key}={value}" for key, value in env_vars.items()])
            self.env_vars_cmd = f"export {env_vars_str}"
        else:
            self.env_vars_cmd = ""

    def capture_command_for(self, capture_timeout: CaptureTimeout) -> str:
        """The capture command bounded by `capture_timeout` (must run inside core lock).

        The explorer invocation is bounded as `bounded_capture_command` bounds any invocation.
        """
        return bounded_capture_command(self._capture_invocation, capture_timeout, self._capture_time_format)

    def hardware_command_for(self, capture_timeout: CaptureTimeout) -> str:
        """Environment setup plus the capture bounded by `capture_timeout` (must run inside core lock)."""
        return " && ".join(filter(None, [self.env_vars_cmd, self.capture_command_for(capture_timeout)]))

    def get_hardware_command(self) -> str:
        """Commands that require Neuron hardware (must run inside core lock)."""
        return self.hardware_command_for(self.capture_timeout)

    def get_post_lock_command(self) -> str:
        """Commands that do NOT require hardware (can run after core lock release)."""
        return " && ".join(filter(None, [self.show_cmd, self.parquet_generation_cmd]))

    def _generate_expected_ntff_files(
        self, num_runs: int, profile_all_runs: bool, profile_all_ranks: bool, first_global_rank: int = 0
    ) -> list[str]:
        """
        Generate list of expected ntff file names based on configuration.

        neuron-explorer naming behavior:
        - --num-exec=1: creates profile.ntff
        - --num-exec=N (N>1): creates profile.ntff for exec 1, profile_exec_2.ntff, ..., profile_exec_N.ntff
        - --num-exec=N --profile-nth-exec=M: creates profile_exec_M.ntff (or profile.ntff if N=1)
        - For collectives with --collectives-profile-id=all: creates profile_rank_N.ntff for each rank
        - For collectives with --collectives-profile-id=0: creates profile_rank_R.ntff, where R is the global
          rank of the process's first worker (0 unless the world spans several capture processes)

        Args:
            num_runs: Total number of kernel executions
            profile_all_runs: Whether to profile all executions or just the last (controls --profile-nth-exec)
            profile_all_ranks: Whether to profile all ranks or just rank 0 (controls --collectives-profile-id)
            first_global_rank: Global rank of this process's first worker

        Returns:
            List of expected ntff file names
        """
        # Determine base names: for collectives, one per rank or just the first worker; otherwise just "profile"
        if self.collective_ranks > 1:
            if profile_all_ranks:
                bases = [f"profile_rank_{rank}" for rank in range(self.collective_ranks)]
            else:
                bases = [f"profile_rank_{first_global_rank}"]
        else:
            bases = ["profile"]

        ntff_files = []
        for base in bases:
            if profile_all_runs:
                ntff_files.append(f"{base}.ntff")
                for exec_num in range(2, num_runs + 1):
                    ntff_files.append(f"{base}_exec_{exec_num}.ntff")
            else:
                if num_runs == 1:
                    ntff_files.append(f"{base}.ntff")
                else:
                    ntff_files.append(f"{base}_exec_{num_runs}.ntff")

        return ntff_files

    def _generate_profiler_exec_args(self, num_runs: int, profile_all_runs: bool, save_all_outputs: bool) -> str:
        """
        Generate neuron-explorer execution arguments.

        Args:
            num_runs: Total number of kernel executions
            profile_all_runs: Whether to profile all executions or just the last
            save_all_outputs: Whether to save all executions' outputs or just the last

        Returns:
            String of neuron-explorer arguments (e.g., "--num-exec=3 --profile-nth-exec=3")
        """

        args = f"--num-exec={num_runs}"

        if not profile_all_runs:
            # Profile only the last execution
            args += f" --profile-nth-exec={num_runs}"

        if not save_all_outputs:
            args += f" --save-nth-output={num_runs}"

        return args

    def _generate_collective_args(
        self,
        collective_ranks: int,
        profile_all_ranks: bool,
        member_layout: Optional[MemberLayout],
        profiles_capture: bool,
    ) -> str:
        """
        Generate neuron-explorer collective arguments.

        Args:
            collective_ranks: Number of collective ranks
            profile_all_ranks: Whether to profile all ranks or just rank 0 (controls --collectives-profile-id)
            member_layout: Ranks this process runs when the world may span several capture processes
            profiles_capture: Whether this process records a hardware profile

        Returns:
            String of neuron-explorer arguments for collectives
        """
        if member_layout is not None and not member_layout.is_single_node:
            # --collectives-worker-count: ranks in the whole world
            # --collectives-workers-per-node: workers in this process
            # --collectives-worker-start-id: global rank of this process's first worker
            args = (
                f"--collectives-worker-count={member_layout.world_size} "
                f"--collectives-workers-per-node={member_layout.workers_on_member} "
                f"--collectives-worker-start-id={member_layout.global_rank_offset}"
            )
            # The profile id is a worker index within this process, so 0 selects its first worker. An
            # unprofiled process omits it: --disable-profile already applies to every worker.
            return f"{args} --collectives-profile-id=0" if profiles_capture else args

        if collective_ranks <= 1:
            return ""

        profile_id = "all" if profile_all_ranks else "0"
        # --collectives-workers-per-node: number of workers on the current node
        # --collectives-profile-id: profile all ranks or just rank 0
        return f"--collectives-workers-per-node={collective_ranks} --collectives-profile-id={profile_id}"
