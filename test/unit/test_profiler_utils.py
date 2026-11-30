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
Unit tests for profiler command generation.
"""

import contextlib
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from ..utils.profiler_utils import (
    CAPTURE_START_REFUSED_EXIT_CODE,
    CLEANUP_MARGIN_SECONDS,
    KILL_GRACE_SECONDS,
    MIN_CAPTURE_SECONDS,
    CaptureTimeout,
    InsufficientCaptureBudgetError,
    MemberLayout,
    ProfilerCommands,
    bounded_capture_command,
    extract_and_filter_output_files,
)

# What the capture command runs right after the explorer's arguments: it waits for the `timeout` it started in the
# background, kills what is left in the process group `timeout` ran the explorer in, then exits with the explorer's
# status, except that the explorer's own 97 and 255, which would read as a start the wrapper refused and as a connection
# lost on native ssh, are reported as 96 and 254.
_KILL_GROUP_AND_EXIT = (
    ' & __pg=$!; wait "$__pg"; __rc=$?; kill -KILL -- "-$__pg" 2>/dev/null; }; '
    'case "$__rc" in 97) __rc=96 ;; 255) __rc=254 ;; esac; exit "$__rc"'
)


def test_no_warmup_profile_last():
    """No warmup, profile last -> single ntff file, with --profile-nth-exec."""
    cmds = ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert "neuron-explorer capture" in cmds.capture_cmd
    assert "--num-exec=1 --profile-nth-exec=1" in cmds.capture_cmd
    assert cmds.expected_ntff_files == ["profile.ntff"]
    assert cmds.expected_parquet_dirs == []
    assert cmds.expected_show_session_json_files == ["show_session_0.json"]
    assert "SHOW-SESSION RUN 0 (profile.ntff)" in cmds.show_cmd
    assert "show-session -s profile.ntff --show-errors -j > show_session_0.json" in cmds.show_cmd


def test_no_warmup_profile_all():
    """No warmup, profile all -> same as profile last (single execution)."""
    cmds = ProfilerCommands(
        num_runs=1,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert "--num-exec=1" in cmds.capture_cmd
    assert "--profile-nth-exec" not in cmds.capture_cmd
    assert cmds.expected_ntff_files == ["profile.ntff"]
    assert "SHOW-SESSION RUN 0 (profile.ntff)" in cmds.show_cmd


def test_warmup_profile_last():
    """With warmup, profile last -> only final ntff file."""
    cmds = ProfilerCommands(
        num_runs=3,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert "--num-exec=3 --profile-nth-exec=3" in cmds.capture_cmd
    assert cmds.expected_ntff_files == ["profile_exec_3.ntff"]
    assert cmds.expected_show_session_json_files == ["show_session_0.json"]
    assert "SHOW-SESSION RUN 0 (profile_exec_3.ntff)" in cmds.show_cmd
    assert "show-session -s profile_exec_3.ntff --show-errors -j > show_session_0.json" in cmds.show_cmd


def test_warmup_profile_all():
    """With warmup, profile all -> multiple ntff files."""
    cmds = ProfilerCommands(
        num_runs=3,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert "--num-exec=3" in cmds.capture_cmd
    assert "--profile-nth-exec" not in cmds.capture_cmd
    assert cmds.expected_ntff_files == ["profile.ntff", "profile_exec_2.ntff", "profile_exec_3.ntff"]
    assert cmds.expected_show_session_json_files == [
        "show_session_0.json",
        "show_session_1.json",
        "show_session_2.json",
    ]
    # Verify headers for each run
    assert "SHOW-SESSION RUN 0 (profile.ntff)" in cmds.show_cmd
    assert "SHOW-SESSION RUN 1 (profile_exec_2.ntff)" in cmds.show_cmd
    assert "SHOW-SESSION RUN 2 (profile_exec_3.ntff)" in cmds.show_cmd
    assert "show-session -s profile.ntff --show-errors -j > show_session_0.json" in cmds.show_cmd
    assert "show-session -s profile_exec_2.ntff --show-errors -j > show_session_1.json" in cmds.show_cmd
    assert "show-session -s profile_exec_3.ntff --show-errors -j > show_session_2.json" in cmds.show_cmd


def test_metrics_enabled_generates_parquet_commands():
    """With metrics enabled, export one Parquet database for each trace."""
    cmds = ProfilerCommands(
        num_runs=3,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=True,
    )

    assert cmds.expected_parquet_dirs == ["profiler_db_0", "profiler_db_1", "profiler_db_2"]
    for trace, db in zip(cmds.expected_ntff_files, cmds.expected_parquet_dirs, strict=True):
        assert (
            f"view -n file.neff -s {trace} --output-format=parquet --output-file={db}_full --ingest-only"
            in cmds.parquet_generation_cmd
        )
    assert "summary-json" not in cmds.get_post_lock_command()
    assert "ntff.json" not in cmds.get_post_lock_command()


def test_metrics_disabled_no_parquet_commands():
    """With metrics and analysis disabled, no Parquet export."""
    cmds = ProfilerCommands(
        num_runs=3,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert cmds.expected_parquet_dirs == []
    assert cmds.parquet_generation_cmd == ""


def test_profile_all_runs_single_warmup():
    """Profile all runs with single warmup -> two ntff files."""
    cmds = ProfilerCommands(
        num_runs=2,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert "--num-exec=2" in cmds.capture_cmd
    assert "--profile-nth-exec" not in cmds.capture_cmd
    assert cmds.expected_ntff_files == ["profile.ntff", "profile_exec_2.ntff"]


def test_profile_all_runs_many_warmups():
    """Profile all runs with many warmups -> many ntff files."""
    cmds = ProfilerCommands(
        num_runs=6,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert "--num-exec=6" in cmds.capture_cmd
    assert "--profile-nth-exec" not in cmds.capture_cmd
    expected = [
        "profile.ntff",
        "profile_exec_2.ntff",
        "profile_exec_3.ntff",
        "profile_exec_4.ntff",
        "profile_exec_5.ntff",
        "profile_exec_6.ntff",
    ]
    assert cmds.expected_ntff_files == expected


def test_profile_all_runs_show_commands():
    """Profile all runs -> show commands generated for each ntff."""
    cmds = ProfilerCommands(
        num_runs=4,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    # Should have 4 total executions (3 warmup + 1 actual)
    assert "--num-exec=4" in cmds.capture_cmd

    # Should have show commands for all 4 ntff files
    assert cmds.show_cmd.count("show-session") == 4
    assert "show-session -s profile.ntff --show-errors -j > show_session_0.json" in cmds.show_cmd
    assert "show-session -s profile_exec_2.ntff --show-errors -j > show_session_1.json" in cmds.show_cmd
    assert "show-session -s profile_exec_3.ntff --show-errors -j > show_session_2.json" in cmds.show_cmd
    assert "show-session -s profile_exec_4.ntff --show-errors -j > show_session_3.json" in cmds.show_cmd
    assert cmds.expected_show_session_json_files == [
        "show_session_0.json",
        "show_session_1.json",
        "show_session_2.json",
        "show_session_3.json",
    ]


def test_profile_all_runs_parquet_generation():
    """Profile all runs with metrics -> Parquet directory for each NTFF."""
    cmds = ProfilerCommands(
        num_runs=3,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=True,
    )

    assert len(cmds.expected_ntff_files) == 3
    assert len(cmds.expected_parquet_dirs) == 3
    assert cmds.parquet_generation_cmd.count(" view ") == 3


def test_profile_all_false_with_warmup_only_profiles_last():
    """Profile all=False with warmup -> only last execution profiled."""
    cmds = ProfilerCommands(
        num_runs=4,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    # Should run 4 times but only profile the last one
    assert "--num-exec=4" in cmds.capture_cmd
    assert "--profile-nth-exec=4" in cmds.capture_cmd
    assert cmds.expected_ntff_files == ["profile_exec_4.ntff"]
    assert cmds.expected_show_session_json_files == ["show_session_0.json"]

    # Only one show command
    assert cmds.show_cmd.count("show-session") == 1


def test_get_output_files_single_output_single_execution():
    """Test extraction with single output, single execution."""
    stdout = 'saved output "out" as "out"'

    # Test download_all=True
    result = extract_and_filter_output_files(stdout, download_all=True)
    assert result == ["out"]

    # Test download_all=False (should be same for single execution)
    result = extract_and_filter_output_files(stdout, download_all=False)
    assert result == ["out"]


def test_get_output_files_single_output_multiple_executions_download_all():
    """Test extraction with single output, multiple executions, download_all=True."""
    stdout = '''
    saved output "out" as "out"
    saved output "out" as "out.2"
    saved output "out" as "out.3"
    '''

    result = extract_and_filter_output_files(stdout, download_all=True)
    assert result == ["out", "out.2", "out.3"]


def test_get_output_files_single_output_multiple_executions_last_only():
    """Test extraction with single output, multiple executions, download_all=False."""
    stdout = '''
    saved output "out" as "out"
    saved output "out" as "out.2"
    saved output "out" as "out.3"
    '''

    result = extract_and_filter_output_files(stdout, download_all=False)
    assert result == ["out.3"]


def test_get_output_files_multiple_outputs_download_all():
    """Test extraction with multiple outputs (e.g., out + k_out), download_all=True."""
    stdout = '''
    saved output "out" as "out"
    saved output "k_out" as "k_out"
    saved output "out" as "out.2"
    saved output "k_out" as "k_out.2"
    saved output "out" as "out.3"
    saved output "k_out" as "k_out.3"
    '''

    result = extract_and_filter_output_files(stdout, download_all=True)
    assert result == ["out", "k_out", "out.2", "k_out.2", "out.3", "k_out.3"]


def test_get_output_files_multiple_outputs_last_only():
    """Test extraction with multiple outputs (e.g., out + k_out), download_all=False.

    This is the critical test case - we need to keep BOTH outputs from the last execution,
    not just the very last file.
    """
    stdout = '''
    saved output "out" as "out"
    saved output "k_out" as "k_out"
    saved output "out" as "out.2"
    saved output "k_out" as "k_out.2"
    saved output "out" as "out.3"
    saved output "k_out" as "k_out.3"
    '''

    result = extract_and_filter_output_files(stdout, download_all=False)
    assert result == ["out.3", "k_out.3"]


def test_get_output_files_empty_stdout():
    """Test extraction with empty stdout."""
    stdout = ""

    result = extract_and_filter_output_files(stdout, download_all=True)
    assert result == []

    result = extract_and_filter_output_files(stdout, download_all=False)
    assert result == []


def test_get_output_files_no_matches():
    """Test extraction with stdout that doesn't match the pattern."""
    stdout = "some random output without saved output lines"

    result = extract_and_filter_output_files(stdout, download_all=True)
    assert result == []

    result = extract_and_filter_output_files(stdout, download_all=False)
    assert result == []


def test_get_output_files_collectives_download_all():
    """Test extraction with collectives output format (output_worker_N/), download_all=True."""
    stdout = '''
    saved output "out" as "output_worker_0/out"
    saved output "out" as "output_worker_1/out"
    saved output "out" as "output_worker_0/out.2"
    saved output "out" as "output_worker_1/out.2"
    '''

    result = extract_and_filter_output_files(stdout, download_all=True)
    assert result == [
        "output_worker_0/out",
        "output_worker_1/out",
        "output_worker_0/out.2",
        "output_worker_1/out.2",
    ]


def test_get_output_files_collectives_last_only():
    """Test extraction with collectives output format (output_worker_N/), download_all=False."""
    stdout = '''
    saved output "out" as "output_worker_0/out"
    saved output "out" as "output_worker_1/out"
    saved output "out" as "output_worker_0/out.2"
    saved output "out" as "output_worker_1/out.2"
    saved output "out" as "output_worker_0/out.3"
    saved output "out" as "output_worker_1/out.3"
    '''

    # With 2 workers, we have 2 outputs per execution, so keep last 2
    result = extract_and_filter_output_files(stdout, download_all=False)
    assert result == ["output_worker_0/out.3", "output_worker_1/out.3"]


def test_timeout_included_in_capture_cmd():
    """The default capture gets TERM after 55 s and KILL 3 s later, inside the 60 s lock lease. Contract pin: it pins
    the wrapper's ``timeout --kill-after=3 55`` tokens before the capture on their own, apart from the whole rendering
    pinned below."""
    cmds = ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert "timeout --kill-after=3 55 neuron-explorer capture" in cmds.capture_cmd


def test_default_hardware_command_changes_only_the_capture_wrapper():
    """Existing callers get the previous command with `timeout 55` replaced by the capture wrapper: a subshell that
    ignores the session's interrupt and hang-up runs the TERM-then-KILL `timeout` in the background, waits for it, kills
    what is left in its process group, then exits with the explorer's status, remapped where it would read as the
    wrapper's own."""
    profiled = ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )
    unprofiled = ProfilerCommands(
        num_runs=3,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--multi-input 4rank_inputs.txt",
        metrics_enabled=True,
        collective_ranks=4,
        env_vars={"VAR1": "value1"},
        hw_profile_enabled=False,
        save_all_outputs=True,
        force_clean_input_writes=True,
        separation_pass_enabled=True,
    )

    assert profiled.get_hardware_command() == (
        "(trap '' INT HUP; TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; time { timeout --kill-after=3 55 "
        "neuron-explorer capture --save-output --neff file.neff --num-exec=1 --profile-nth-exec=1 --save-nth-output=1 "
        '--arg1 val1 & __pg=$!; wait "$__pg"; __rc=$?; kill -KILL -- "-$__pg" 2>/dev/null; }; '
        'case "$__rc" in 97) __rc=96 ;; 255) __rc=254 ;; esac; exit "$__rc")'
    )
    assert unprofiled.get_hardware_command() == (
        "export VAR1=value1 && (trap '' INT HUP; TIMEFORMAT='NEFF_EXECUTION_TIME: %R'; "
        "time { timeout --kill-after=3 55 neuron-explorer capture --disable-profile --save-output --neff file.neff "
        "--write-tensors-per-exec alias --ignore-exec-errors --num-exec=3 --profile-nth-exec=3 "
        "--collectives-workers-per-node=4 --collectives-profile-id=0 "
        f"--multi-input 4rank_inputs.txt{_KILL_GROUP_AND_EXIT})"
    )


def test_collectives_profile_all_ranks():
    """Test collectives with profile_all_ranks=True profiles all ranks."""
    ranks = 2
    cmds = ProfilerCommands(
        num_runs=2,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args=f"--multi-input {ranks}rank_inputs.txt",
        metrics_enabled=False,
        collective_ranks=ranks,
        profile_all_ranks=True,
    )

    assert f"--collectives-workers-per-node={ranks}" in cmds.capture_cmd
    assert "--collectives-profile-id=all" in cmds.capture_cmd
    assert f"--multi-input {ranks}rank_inputs.txt" in cmds.capture_cmd
    # All 2 ranks × 2 runs = 4 ntff files
    expected = [
        "profile_rank_0.ntff",
        "profile_rank_0_exec_2.ntff",
        "profile_rank_1.ntff",
        "profile_rank_1_exec_2.ntff",
    ]
    assert cmds.expected_ntff_files == expected


def test_collectives_profile_rank0_only():
    """Test collectives with profile_all_ranks=False profiles only rank 0."""
    ranks = 4
    cmds = ProfilerCommands(
        num_runs=3,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args=f"--multi-input {ranks}rank_inputs.txt",
        metrics_enabled=False,
        collective_ranks=ranks,
        profile_all_ranks=False,
    )

    assert f"--collectives-workers-per-node={ranks}" in cmds.capture_cmd
    assert "--collectives-profile-id=0" in cmds.capture_cmd
    assert f"--multi-input {ranks}rank_inputs.txt" in cmds.capture_cmd
    # Only rank 0, last run
    assert cmds.expected_ntff_files == ["profile_rank_0_exec_3.ntff"]


def test_collectives_all_runs_rank0_only():
    """Test collectives with profile_all_runs=True but profile_all_ranks=False."""
    ranks = 8
    cmds = ProfilerCommands(
        num_runs=2,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args=f"--multi-input {ranks}rank_inputs.txt",
        metrics_enabled=False,
        collective_ranks=ranks,
        profile_all_ranks=False,
    )

    assert "--collectives-profile-id=0" in cmds.capture_cmd
    # All runs but only rank 0
    expected = ["profile_rank_0.ntff", "profile_rank_0_exec_2.ntff"]
    assert cmds.expected_ntff_files == expected


def test_collectives_single_run():
    """Test collectives with single run - no _exec_N suffix."""
    ranks = 16
    cmds = ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args=f"--multi-input {ranks}rank_inputs.txt",
        metrics_enabled=False,
        collective_ranks=ranks,
    )

    assert "--collectives-profile-id=0" in cmds.capture_cmd
    # Single run, rank 0 only - no _exec_N suffix
    assert cmds.expected_ntff_files == ["profile_rank_0.ntff"]


def test_setting_env_vars():
    """Test that environment variables are set correctly in env_vars_cmd."""
    cmds0 = ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
        env_vars={"VAR1": "value1", "VAR2": "value2"},
    )

    cmds1 = ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )

    assert cmds0.env_vars_cmd == "export VAR1=value1 VAR2=value2"
    assert cmds1.env_vars_cmd == ""


def test_save_nth_output():
    """Test --save-nth-output flag across save_all_outputs and profile_all_runs combinations."""
    # Default (save_all_outputs=False) adds --save-nth-output={num_runs}
    cmds_default = ProfilerCommands(
        num_runs=10,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )
    assert "--save-nth-output=10" in cmds_default.capture_cmd

    # save_all_outputs=True omits --save-nth-output (e.g., determinism check)
    cmds_save_all = ProfilerCommands(
        num_runs=10,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
        save_all_outputs=True,
    )
    assert "--save-nth-output" not in cmds_save_all.capture_cmd

    # profile_all_runs=True still adds --save-nth-output when save_all_outputs=False
    cmds_profile_all = ProfilerCommands(
        num_runs=5,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
    )
    assert "--save-nth-output=5" in cmds_profile_all.capture_cmd

    # Both profile_all_runs and save_all_outputs=True: no --save-nth-output
    cmds_both = ProfilerCommands(
        num_runs=5,
        profile_all_runs=True,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
        save_all_outputs=True,
    )
    assert "--save-nth-output" not in cmds_both.capture_cmd


@pytest.mark.parametrize("metrics_enabled", [True, False])
def test_perf_analysis_uses_output_file_flag(metrics_enabled):
    """Summary and detailed analysis share one export, including analysis without metrics."""
    cmds = ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--arg1 val1",
        metrics_enabled=metrics_enabled,
        perf_analysis_enabled=True,
    )

    assert "neuron-explorer" in cmds.parquet_generation_cmd
    assert "--output-format=parquet" in cmds.parquet_generation_cmd
    assert "--output-file=profiler_db" in cmds.parquet_generation_cmd
    assert "--ingest-only" in cmds.parquet_generation_cmd
    assert cmds.expected_parquet_dirs == ["profiler_db"]
    assert cmds.get_post_lock_command().count(" view ") == 1


def _single_run_commands(
    *,
    capture_timeout: CaptureTimeout | None = None,
    profiler_binary_path: str = "neuron-explorer",
    env_vars: dict[str, str] | None = None,
) -> ProfilerCommands:
    return ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path=profiler_binary_path,
        kernel_input_args="--arg1 val1",
        metrics_enabled=False,
        env_vars=env_vars,
        capture_timeout=capture_timeout,
    )


class TestCaptureTimeoutWithin:
    """`within` sizes the capture so its duration, kill grace and cleanup margin fit the hold budget."""

    @pytest.mark.parametrize(
        ("hold_budget_seconds", "expected_duration"),
        [
            (60, 55),  # the default 60 s lease still allows a 55 s capture
            (900, 895),
            (57.9, 52),  # a fractional remaining budget is floored, never rounded up
            (10, 5),  # the smallest budget that still leaves the minimum capture
        ],
    )
    def test_capture_duration_leaves_kill_grace_and_cleanup_margin(self, hold_budget_seconds, expected_duration):
        timeout = CaptureTimeout.within(hold_budget_seconds)

        assert timeout == CaptureTimeout(duration_seconds=expected_duration, kill_after_seconds=3)
        assert timeout.duration_seconds + timeout.kill_after_seconds + CLEANUP_MARGIN_SECONDS <= hold_budget_seconds

    @pytest.mark.parametrize(
        ("hold_budget_seconds", "leftover_seconds"),
        [(9.99, 4), (9, 4), (0, -5), (-1, -6)],
    )
    def test_budget_below_minimum_capture_is_rejected(self, hold_budget_seconds, leftover_seconds):
        with pytest.raises(
            InsufficientCaptureBudgetError,
            match=(
                rf"leaves {leftover_seconds}s for capture after the 3s kill grace and 2s cleanup margin; "
                r"at least 5s is required"
            ),
        ):
            CaptureTimeout.within(hold_budget_seconds)

    @pytest.mark.parametrize(("hold_budget_seconds", "expected_wait"), [(60, 73), (900, 913)])
    def test_controller_wait_covers_remote_cutoff_and_result_delivery(self, hold_budget_seconds, expected_wait):
        """Contract pin: past the remote cutoff (the duration and the kill grace), the controller waits 15 s more for
        the result. The capture command prints the log it wrote only once the capture has ended, so a large log is
        still being replayed when the capture's own deadline has passed."""
        assert CaptureTimeout.within(hold_budget_seconds).controller_wait_seconds == expected_wait


class TestCaptureTimeoutEarliestTerm:
    def test_a_deadline_whose_lock_never_expires_sends_term_at_its_planned_duration_however_little_is_left(self):
        """Only a lock that expires on its own cuts the planned duration of a capture as it starts (see
        ``TestRenderedCaptureCommandExecution.test_the_deadline_sends_term_no_sooner_than_its_earliest_term``), so
        without an expiry TERM comes the planned 55 s after the launch, even with only 40 s left on the lease."""
        assert CaptureTimeout.within(60).earliest_term_seconds(40.0) == 55.0


class TestCaptureTimeoutInvariants:
    @pytest.mark.parametrize(
        ("duration_seconds", "kill_after_seconds", "remote_expiry_epoch"),
        [
            (0, 3, None),  # timeout reads a zero duration as "no limit"
            (55, 0, None),  # a zero kill-after never escalates to KILL
            (-1, 3, None),
            (True, 3, None),
            (55.5, 3, None),
            (55, 3, 1_700_000_060.5),  # the shell's integer arithmetic would fail and refuse every start
            (55, 3, True),
        ],
    )
    def test_values_that_would_weaken_the_wrapper_are_rejected(
        self, duration_seconds, kill_after_seconds, remote_expiry_epoch
    ):
        with pytest.raises(ValueError):
            CaptureTimeout(duration_seconds, kill_after_seconds, remote_expiry_epoch)


class TestCaptureTimeoutRendering:
    def test_duration_is_fixed_on_the_host_only_for_a_lock_that_expires(self):
        cmds = _single_run_commands()

        plain = cmds.capture_command_for(CaptureTimeout.within(60))
        expiring = cmds.capture_command_for(CaptureTimeout.within(60, remote_expiry_epoch=1_700_000_060))

        assert plain == (
            "(trap '' INT HUP; TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; time { timeout --kill-after=3 55 "
            "neuron-explorer capture --save-output --neff file.neff --num-exec=1 --profile-nth-exec=1 "
            f"--save-nth-output=1 --arg1 val1{_KILL_GROUP_AND_EXIT})"
        )
        # The duration is computed first in the capture's subshell, from the host's clock: the time left until the
        # lock expires less the kill grace and cleanup margin, at most the planned 55 s. A start that reads no time from
        # the clock, or has less than the shortest capture left, neither times nor launches the capture.
        assert expiring == plain.replace(
            "(",
            '(__now=$(date +%s); [ -n "$__now" ] || exit 97; __D=$(( 1700000060 - __now - 3 - 2 )); '
            '[ "$__D" -ge 5 ] || exit 97; [ "$__D" -le 55 ] || __D=55; ',
            1,
        ).replace("timeout --kill-after=3 55 ", 'timeout --kill-after=3 "$__D" ')

    def test_hardware_command_for_differs_from_default_only_in_timeout_tokens(self):
        cmds = _single_run_commands(capture_timeout=CaptureTimeout.within(120), env_vars={"VAR1": "value1"})
        default = cmds.get_hardware_command()

        rendered = cmds.hardware_command_for(CaptureTimeout.within(60))

        # The instance's own deadline drives the existing entry points.
        assert default == f"export VAR1=value1 && {cmds.capture_cmd}"
        assert "time { timeout --kill-after=3 115 neuron-explorer capture" in default
        # Another deadline changes only the timeout tokens and leaves the instance untouched.
        assert rendered == default.replace("timeout --kill-after=3 115 ", "timeout --kill-after=3 55 ")
        assert rendered != default
        assert cmds.get_hardware_command() == default

    def test_post_lock_and_environment_commands_ignore_capture_timeout(self):
        def build(capture_timeout: CaptureTimeout) -> ProfilerCommands:
            return ProfilerCommands(
                num_runs=3,
                profile_all_runs=True,
                profiler_binary_path="neuron-explorer",
                kernel_input_args="--arg1 val1",
                metrics_enabled=True,
                env_vars={"VAR1": "value1"},
                perf_analysis_enabled=True,
                capture_timeout=capture_timeout,
            )

        short = build(CaptureTimeout.within(60))
        long_guarded = build(CaptureTimeout.within(900, remote_expiry_epoch=1_700_000_900))

        assert "show-session" in short.get_post_lock_command()
        assert "timeout" not in short.get_post_lock_command()
        assert long_guarded.get_post_lock_command() == short.get_post_lock_command()
        assert long_guarded.env_vars_cmd == short.env_vars_cmd == "export VAR1=value1"
        assert long_guarded.expected_ntff_files == short.expected_ntff_files
        assert long_guarded.expected_show_session_json_files == short.expected_show_session_json_files
        assert long_guarded.expected_parquet_dirs == short.expected_parquet_dirs


# Time format with which the tests of `bounded_capture_command` measure the invocation they bound.
_SERVE_TIME_FORMAT = "TIMEFORMAT='SERVE_TIME: %R'; time"


class TestBoundedCaptureCommandRendering:
    """`bounded_capture_command` bounds any invocation as the capture command bounds the explorer."""

    def test_an_invocation_is_rendered_inside_the_wrapper_the_capture_runs_in(self):
        """Contract pin: what surrounds `bash serve.sh 4,5` is what surrounds the explorer in the capture command: the
        subshell ignores the session's interrupt and hang-up, `timeout` runs the invocation in the background inside
        the braces `time` measures, the group is killed after it, and the status is reported, remapped. Without a time
        format nothing is measured."""
        timeout = CaptureTimeout.within(60)

        timed = bounded_capture_command("bash serve.sh 4,5", timeout, _SERVE_TIME_FORMAT)
        untimed = bounded_capture_command("bash serve.sh 4,5", timeout)

        assert timed == (
            f"(trap '' INT HUP; {_SERVE_TIME_FORMAT} {{ timeout --kill-after=3 55 bash serve.sh 4,5"
            f"{_KILL_GROUP_AND_EXIT})"
        )
        assert untimed == f"(trap '' INT HUP; {{ timeout --kill-after=3 55 bash serve.sh 4,5{_KILL_GROUP_AND_EXIT})"

    def test_a_lock_expiry_fixes_the_duration_on_the_host_before_anything_else_runs(self):
        timeout = CaptureTimeout.within(60, remote_expiry_epoch=1_700_000_060)

        command = bounded_capture_command("bash serve.sh 4,5", timeout, _SERVE_TIME_FORMAT)

        assert command.startswith(f"({timeout.start_guard()} trap '' INT HUP; {_SERVE_TIME_FORMAT} {{ ")
        assert ' timeout --kill-after=3 "$__D" bash serve.sh 4,5 & ' in command


# Shell line with which a stub explorer starts a process that ignores TERM, HUP, INT and QUIT, as a process the explorer
# started might, so that only KILL ends it, and records its pid in straggler.pid in the directory the explorer runs in.
# The process holds none of the explorer's streams open, so it cannot keep a caller waiting for the explorer's output.
_STRAGGLER = "( trap '' TERM HUP INT QUIT; exec sleep 30 ) </dev/null >/dev/null 2>&1 & echo $! > straggler.pid"

# Marks a test that reads the state of a process from /proc.
_READS_PROCESS_STATES = pytest.mark.skipif(
    not Path("/proc/self/status").exists(), reason="reads process states from /proc"
)


def _ends_within(pid: int, seconds: float) -> bool:
    """Whether process ``pid`` ends within ``seconds``: no process has its id any more, or it is a zombie its parent has
    not reaped yet. A process that a signal kills ends some time after the signal was sent."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except (FileNotFoundError, ProcessLookupError):
            return True
        if re.search(r"^State:\s+[ZX]", status, re.MULTILINE):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _kill_if_running(pid: int) -> None:
    """Kill process ``pid`` unless it has ended, so that a failing test leaves nothing running."""
    if not _ends_within(pid, 0):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


# Marks a test that runs a rendered command under bash with coreutils `timeout`.
_NEEDS_BASH_AND_TIMEOUT = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("timeout") is None,
    reason="needs bash and coreutils timeout, as on execution hosts",
)


@_NEEDS_BASH_AND_TIMEOUT
class TestRenderedCaptureCommandExecution:
    """Runs rendered capture commands under bash against a stub explorer, as an execution host would.

    The stub records its arguments in started.log and the host-clock second it started at in started_at.log, so a
    missing log proves the capture never launched. A `timeout` shim first on the command's PATH records the arguments
    the rendered command passes to `timeout` in timeout.log, then hands over to the real `timeout`, so the recorded
    arguments are the command's own however the host packages coreutils.
    """

    @staticmethod
    def _stub_explorer(tmp_path, body: str) -> str:
        stub = tmp_path / "neuron-explorer"
        stub.write_text(f"#!/bin/sh\necho \"$@\" > started.log\ndate +%s > started_at.log\n{body}\n")
        stub.chmod(0o755)
        return str(stub)

    @staticmethod
    def _run(command: str, cwd, *, session_input: str | None = None) -> subprocess.CompletedProcess:
        shim_dir = Path(cwd) / "bin"
        shim_dir.mkdir(exist_ok=True)
        shim = shim_dir / "timeout"
        shim.write_text(f'#!/bin/sh\nprintf "%s " "$@" > timeout.log\nexec {shutil.which("timeout")} "$@"\n')
        shim.chmod(0o755)
        env = {**os.environ, "PATH": f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
        # Generous next to the stops under test; a wrapper that never stops the stub times out here.
        return subprocess.run(
            ["bash", "-c", command], cwd=cwd, env=env, input=session_input, capture_output=True, text=True, timeout=20
        )

    @staticmethod
    def _capture_seconds(tmp_path) -> int:
        """The duration the rendered command gave `timeout`: TERM after that many seconds."""
        args = (tmp_path / "timeout.log").read_text().split()
        assert args[:1] == [f"--kill-after={KILL_GRACE_SECONDS}"], args
        return int(args[1])

    def test_capture_started_on_time_runs_for_its_planned_duration(self, tmp_path):
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "exit 0"))
        timeout = CaptureTimeout.within(60, remote_expiry_epoch=int(time.time()) + 3600)

        result = self._run(cmds.capture_command_for(timeout), tmp_path)

        assert result.returncode == 0
        assert (tmp_path / "started.log").read_text().startswith("capture --save-output --neff file.neff")
        assert self._capture_seconds(tmp_path) == timeout.duration_seconds == 55
        assert "NEURON_PROFILE_CAPTURE_TIME:" in result.stderr

    def test_capture_started_late_runs_for_the_time_left_until_its_lock_expires(self, tmp_path):
        """A start later than planned is not refused while the shortest capture still fits: the capture runs, for the
        time left until the lock expires less the kill grace and cleanup margin, so it still ends inside the lock."""
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "exit 0"))
        before = int(time.time())
        expiry = before + 20
        timeout = CaptureTimeout.within(60, remote_expiry_epoch=expiry)

        result = self._run(cmds.capture_command_for(timeout), tmp_path)

        assert result.returncode == 0
        started_at = int((tmp_path / "started_at.log").read_text())
        reserved = KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS
        seconds = self._capture_seconds(tmp_path)
        assert MIN_CAPTURE_SECONDS <= seconds < timeout.duration_seconds
        # Computed from the host's clock between the planning and the explorer's start.
        assert expiry - started_at <= seconds + reserved <= expiry - before
        assert "NEURON_PROFILE_CAPTURE_TIME:" in result.stderr

    @pytest.mark.parametrize(
        "expires_in",
        [KILL_GRACE_SECONDS + CLEANUP_MARGIN_SECONDS + MIN_CAPTURE_SECONDS - 1, -3600],
        ids=["less_than_the_shortest_capture_left", "lock_already_expired"],
    )
    def test_capture_is_refused_when_less_than_the_shortest_capture_is_left(self, tmp_path, expires_in):
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "exit 0"))
        timeout = CaptureTimeout.within(60, remote_expiry_epoch=int(time.time()) + expires_in)

        result = self._run(cmds.capture_command_for(timeout), tmp_path)

        assert result.returncode == CAPTURE_START_REFUSED_EXIT_CODE
        assert not (tmp_path / "started.log").exists()
        assert "NEURON_PROFILE_CAPTURE_TIME" not in result.stderr

    @pytest.mark.parametrize(
        "date_body",
        ["return 0", "echo 'date: cannot read the clock' >&2; return 1"],
        ids=["prints_nothing", "fails"],
    )
    def test_capture_is_refused_when_the_host_clock_reads_nothing(self, tmp_path, date_body):
        """A start that reads no time from its host's clock cannot tell how much of its lock is left, so it is refused
        as one with too little left, rather than run for its planned duration. ``date`` here is a shell function that
        prints nothing."""
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "exit 0"))
        timeout = CaptureTimeout.within(60, remote_expiry_epoch=int(time.time()) + 3600)

        result = self._run(f"date() {{ {date_body}; }}; {cmds.capture_command_for(timeout)}", tmp_path)

        assert result.returncode == CAPTURE_START_REFUSED_EXIT_CODE
        assert not (tmp_path / "started.log").exists()
        assert "NEURON_PROFILE_CAPTURE_TIME" not in result.stderr

    def test_capture_started_late_that_ignores_term_is_killed_before_its_lock_expires(self, tmp_path):
        """Real time: the planned 55 s are cut to what is left of the lock, and KILL follows TERM inside it."""
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "trap '' TERM; sleep 30"))
        expiry = int(time.time()) + 10

        result = self._run(cmds.capture_command_for(CaptureTimeout(55, 1, remote_expiry_epoch=expiry)), tmp_path)

        finished = time.time()
        assert result.returncode == 137
        assert (tmp_path / "started.log").exists()
        assert finished < expiry

    def test_capture_without_a_lock_expiry_runs_for_its_planned_duration(self, tmp_path):
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "exit 0"))
        timeout = CaptureTimeout.within(60)

        result = self._run(cmds.capture_command_for(timeout), tmp_path)

        assert result.returncode == 0
        assert self._capture_seconds(tmp_path) == 55
        assert "date +%s" not in cmds.capture_command_for(timeout)

    @pytest.mark.parametrize(
        ("explorer_exit", "expected_exit"),
        [
            (CAPTURE_START_REFUSED_EXIT_CODE, 96),  # would read as a start the wrapper refused
            (255, 254),  # would read as a connection lost on the way to a host reached over native ssh
            (0, 0),
            (3, 3),
            (96, 96),
            (254, 254),
        ],
        ids=["explorer-97", "explorer-255", "success", "failure", "explorer-96", "explorer-254"],
    )
    @pytest.mark.parametrize("lock_expires", [False, True], ids=["no-lock-expiry", "lock-expiry"])
    def test_explorer_status_that_would_read_as_the_wrappers_own_is_reported_as_another(
        self, tmp_path, explorer_exit, expected_exit, lock_expires
    ):
        """The command exits with the status the explorer exits with, except for the two that only the wrapper may
        report. The wrapper's own statuses pass through unchanged: see the refused start and the overrunning captures."""
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, f"exit {explorer_exit}"))
        expiry = int(time.time()) + 3600 if lock_expires else None

        result = self._run(cmds.capture_command_for(CaptureTimeout.within(60, remote_expiry_epoch=expiry)), tmp_path)

        assert result.returncode == expected_exit
        assert (tmp_path / "started.log").exists()

    @pytest.mark.parametrize(
        ("stub_body", "expected_exit"),
        [
            ("exec sleep 30", 124),  # stops on TERM at the deadline
            ("trap '' TERM; sleep 30", 137),  # ignores TERM, so KILL follows after the grace
        ],
        ids=["honours-term", "ignores-term"],
    )
    def test_overrunning_capture_is_stopped(self, tmp_path, stub_body, expected_exit):
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, stub_body))
        timeout = CaptureTimeout(duration_seconds=1, kill_after_seconds=1)

        result = self._run(cmds.capture_command_for(timeout), tmp_path)

        assert result.returncode == expected_exit
        assert (tmp_path / "started.log").exists()

    def test_a_capture_killed_from_elsewhere_ends_with_the_deadlines_kill_status_long_before_its_deadline(
        self, tmp_path
    ):
        """Contract pin: an explorer that a SIGKILL from elsewhere ends, as the out-of-memory killer's or a kill -9, gives
        the command the 137 `timeout` gives a capture it killed, at once, long before the 30 s deadline could have sent
        TERM; the status passes through as every status does but the two the wrapper alone may report (see
        ``test_explorer_status_that_would_read_as_the_wrappers_own_is_reported_as_another``). Only when the status
        arrived tells such a capture from one its deadline stopped."""
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "kill -KILL $$"))

        result = self._run(cmds.capture_command_for(CaptureTimeout(30, 1)), tmp_path)

        assert result.returncode == 137
        assert (tmp_path / "started.log").exists()

    @_READS_PROCESS_STATES
    @pytest.mark.parametrize(
        ("explorer_end", "expected_exit"),
        [
            ("exit 0", 0),  # the explorer ends on its own
            ("exec sleep 30", 124),  # its deadline stops it with TERM, which the process it started ignores
        ],
        ids=["ends-on-its-own", "stopped-at-its-deadline"],
    )
    def test_process_the_explorer_leaves_in_its_group_does_not_outlive_the_reported_status(
        self, tmp_path, explorer_end, expected_exit
    ):
        """`timeout` returns once the explorer itself has ended, on its own or on its deadline's TERM, and sends no
        signal after that, so a process the explorer started that ignores TERM would run on. The command kills it before
        it reports the status of the explorer or of its deadline."""
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, f"{_STRAGGLER}\n{explorer_end}"))

        result = self._run(cmds.capture_command_for(CaptureTimeout(1, 1)), tmp_path)

        straggler = int((tmp_path / "straggler.pid").read_text())
        try:
            assert result.returncode == expected_exit
            assert _ends_within(straggler, 2), "a process the explorer left in its group outlived the reported status"
        finally:
            _kill_if_running(straggler)

    @_READS_PROCESS_STATES
    def test_the_explorer_starts_as_timeout_alone_starts_it_but_reads_nothing_from_the_session(self, tmp_path):
        """Running `timeout` in the background changes one thing for the explorer: its standard input is /dev/null, not
        the session's. bash ignores INT and QUIT in a command it runs in the background, and the command's subshell
        ignores INT and HUP, but `timeout` handles all three itself, so none of them stays ignored for the explorer."""
        stub = self._stub_explorer(
            tmp_path, "readlink /proc/$$/fd/0 > stdin.log; grep '^SigIgn:' /proc/$$/status > ignored.log; exit 0"
        )
        wrapped, alone = tmp_path / "wrapped", tmp_path / "alone"
        wrapped.mkdir()
        alone.mkdir()
        capture = _single_run_commands(profiler_binary_path=stub).capture_command_for(CaptureTimeout(30, 1))

        results = [
            self._run(capture, wrapped, session_input="the session's input"),
            self._run(f"timeout --kill-after=1 30 {stub} capture", alone, session_input="the session's input"),
        ]

        assert [result.returncode for result in results] == [0, 0]
        assert (wrapped / "stdin.log").read_text() == "/dev/null\n"
        assert (alone / "stdin.log").read_text().startswith("pipe:")
        assert (wrapped / "ignored.log").read_text() == (alone / "ignored.log").read_text()

    @pytest.mark.parametrize(
        ("lease_left", "expires_after", "started_after_launch", "earliest_term"),
        [
            (60.0, 60, 0, 55.0),
            (59.2, 60, 1, 54.2),
            (40.0, 40, 3, 35.0),
        ],
        ids=["started-at-the-launch", "started-late", "cut-to-what-the-lock-has-left"],
    )
    def test_the_deadline_sends_term_no_sooner_than_its_earliest_term(
        self, tmp_path, lease_left, expires_after, started_after_launch, earliest_term
    ):
        """A capture planned for 55 s is launched with ``lease_left`` seconds left on its lease, whose lock expires
        ``expires_after`` seconds after the launch on the host's clock, and starts ``started_after_launch`` seconds after
        the launch; ``date`` here is a shell function reading that clock. Whatever duration the start guard gives
        `timeout`, TERM comes no sooner after the launch than ``earliest_term_seconds`` says."""
        launched_at = 1_700_000_000
        timeout = CaptureTimeout.within(60, remote_expiry_epoch=launched_at + expires_after)
        cmds = _single_run_commands(profiler_binary_path=self._stub_explorer(tmp_path, "exit 0"))
        host_clock = f"date() {{ echo {launched_at + started_after_launch}; }}; "

        result = self._run(host_clock + cmds.capture_command_for(timeout), tmp_path)

        assert result.returncode == 0
        assert timeout.earliest_term_seconds(lease_left) == pytest.approx(earliest_term)
        assert started_after_launch + self._capture_seconds(tmp_path) >= earliest_term


@_NEEDS_BASH_AND_TIMEOUT
class TestBoundedInvocationExecution:
    """Runs `bounded_capture_command` under bash around `bash serve.sh 4,5`, an invocation other than the explorer.

    The stub script records its arguments in args.log, so a missing log proves the invocation never launched.
    """

    @staticmethod
    def _run_stub(
        tmp_path, body: str, capture_timeout: CaptureTimeout, time_format: str = ""
    ) -> subprocess.CompletedProcess:
        (tmp_path / "serve.sh").write_text(f'echo "$@" > args.log\n{body}\n')
        command = bounded_capture_command("bash serve.sh 4,5", capture_timeout, time_format)
        return TestRenderedCaptureCommandExecution._run(command, tmp_path)

    @pytest.mark.parametrize(
        ("stub_exit", "expected_exit"),
        [
            (0, 0),
            (3, 3),
            (82, 82),
            (CAPTURE_START_REFUSED_EXIT_CODE, 96),  # would read as a start the wrapper refused
            (255, 254),  # would read as a connection lost on the way to a host reached over native ssh
        ],
        ids=["success", "failure", "other-status", "97", "255"],
    )
    def test_the_invocation_runs_with_its_arguments_and_reports_its_status_as_a_capture_does(
        self, tmp_path, stub_exit, expected_exit
    ):
        result = self._run_stub(tmp_path, f"exit {stub_exit}", CaptureTimeout(30, 1))

        assert result.returncode == expected_exit
        assert (tmp_path / "args.log").read_text() == "4,5\n"

    def test_the_time_format_measures_the_invocation_and_no_format_measures_nothing(self, tmp_path):
        timed = self._run_stub(tmp_path, "exit 0", CaptureTimeout(30, 1), _SERVE_TIME_FORMAT)
        untimed = self._run_stub(tmp_path, "exit 0", CaptureTimeout(30, 1))

        assert re.search(r"^SERVE_TIME: \d+\.\d+$", timed.stderr, re.MULTILINE)
        assert untimed.stderr == ""

    def test_a_start_the_lock_leaves_no_room_for_is_refused_before_the_invocation_launches_or_is_timed(self, tmp_path):
        expired = CaptureTimeout.within(60, remote_expiry_epoch=int(time.time()) - 3600)

        result = self._run_stub(tmp_path, "exit 0", expired, _SERVE_TIME_FORMAT)

        assert result.returncode == CAPTURE_START_REFUSED_EXIT_CODE
        assert not (tmp_path / "args.log").exists()
        assert "SERVE_TIME" not in result.stderr

    @_READS_PROCESS_STATES
    @pytest.mark.parametrize(
        ("stub_end", "expected_exit"),
        [
            ("exit 82", 82),  # the invocation ends on its own
            ("exec sleep 30", 124),  # its deadline stops it with TERM, which the process it started ignores
        ],
        ids=["ends-on-its-own", "stopped-at-its-deadline"],
    )
    def test_process_the_invocation_leaves_in_its_group_does_not_outlive_the_reported_status(
        self, tmp_path, stub_end, expected_exit
    ):
        result = self._run_stub(tmp_path, f"{_STRAGGLER}\n{stub_end}", CaptureTimeout(1, 1))

        straggler = int((tmp_path / "straggler.pid").read_text())
        try:
            assert result.returncode == expected_exit
            assert _ends_within(straggler, 2), "a process the invocation left in its group outlived the reported status"
        finally:
            _kill_if_running(straggler)


def _member_commands(
    member_layout: MemberLayout | None,
    *,
    collective_ranks: int = 256,
    num_runs: int = 1,
    profile_all_runs: bool = False,
    profile_all_ranks: bool = False,
    hw_profile_enabled: bool = True,
) -> ProfilerCommands:
    return ProfilerCommands(
        num_runs=num_runs,
        profile_all_runs=profile_all_runs,
        profiler_binary_path="neuron-explorer",
        kernel_input_args="--multi-input member_inputs.txt",
        metrics_enabled=True,
        collective_ranks=collective_ranks,
        profile_all_ranks=profile_all_ranks,
        perf_analysis_enabled=True,
        hw_profile_enabled=hw_profile_enabled,
        capture_timeout=CaptureTimeout.within(60),
        member_layout=member_layout,
    )


def _rendering(cmds: ProfilerCommands) -> dict[str, object]:
    """Every command and expected-file list that callers read from `ProfilerCommands`."""
    return {
        "capture": cmds.capture_cmd,
        "hardware": cmds.get_hardware_command(),
        "post_lock": cmds.get_post_lock_command(),
        "ntff": cmds.expected_ntff_files,
        "show_session_json": cmds.expected_show_session_json_files,
        "parquet": cmds.expected_parquet_dirs,
    }


class TestMemberLayout:
    @pytest.mark.parametrize(
        ("world_size", "workers_on_member", "global_rank_offset"),
        [
            (256, 64, 193),  # the member's last rank would be 256 in a world of ranks 0..255
            (256, 0, 0),
            (256, 64, -64),
            (True, 1, 0),
            (256, 64.0, 0),
        ],
    )
    def test_invalid_layouts_are_rejected(self, world_size, workers_on_member, global_rank_offset):
        with pytest.raises(ValueError):
            MemberLayout(world_size, workers_on_member, global_rank_offset, profile_this_member=False)

    def test_only_a_member_running_every_rank_is_single_node(self):
        assert MemberLayout(64, 64, 0, profile_this_member=True).is_single_node
        assert not MemberLayout(256, 64, 0, profile_this_member=True).is_single_node
        # The last member's ranks end exactly at the end of the world.
        assert not MemberLayout(256, 64, 192, profile_this_member=False).is_single_node


class TestMemberLayoutRendering:
    """A capture process that runs part of a collective world renders its own slice of ranks."""

    @pytest.mark.parametrize(
        ("profile_this_member", "hw_profile_enabled"),
        [(False, True), (True, False), (False, False)],
        ids=["member-not-profiled", "profiling-disabled", "both"],
    )
    def test_unprofiled_member_runs_its_rank_slice_without_profiling(self, profile_this_member, hw_profile_enabled):
        layout = MemberLayout(256, 64, 64, profile_this_member=profile_this_member)

        cmds = _member_commands(layout, hw_profile_enabled=hw_profile_enabled)

        # Exactly one --disable-profile; it covers every worker, so no profile selector is rendered.
        assert cmds.capture_cmd == (
            "(trap '' INT HUP; TIMEFORMAT='NEFF_EXECUTION_TIME: %R'; time { timeout --kill-after=3 55 neuron-explorer "
            "capture --disable-profile --save-output --neff file.neff --num-exec=1 --profile-nth-exec=1 "
            "--save-nth-output=1 --collectives-worker-count=256 --collectives-workers-per-node=64 "
            f"--collectives-worker-start-id=64 --multi-input member_inputs.txt{_KILL_GROUP_AND_EXIT})"
        )
        assert cmds.expected_ntff_files == []
        assert cmds.expected_show_session_json_files == []
        assert cmds.expected_parquet_dirs == []
        assert (cmds.show_cmd, cmds.parquet_generation_cmd) == ("", "")
        assert cmds.get_post_lock_command() == ""

    @pytest.mark.parametrize(
        ("global_rank_offset", "trace"),
        [(0, "profile_rank_0.ntff"), (64, "profile_rank_64.ntff")],
    )
    def test_profiled_member_profiles_its_first_worker(self, global_rank_offset, trace):
        cmds = _member_commands(MemberLayout(256, 64, global_rank_offset, profile_this_member=True))

        # neuron-explorer matches the profile selector against this process's worker indices but names
        # each trace after the worker's global rank.
        assert cmds.capture_cmd == (
            "(trap '' INT HUP; TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; time { timeout --kill-after=3 55 "
            "neuron-explorer capture --save-output --neff file.neff --num-exec=1 --profile-nth-exec=1 "
            "--save-nth-output=1 --collectives-worker-count=256 --collectives-workers-per-node=64 "
            f"--collectives-worker-start-id={global_rank_offset} --collectives-profile-id=0 "
            f"--multi-input member_inputs.txt{_KILL_GROUP_AND_EXIT})"
        )
        assert cmds.expected_ntff_files == [trace]
        assert cmds.expected_show_session_json_files == ["show_session_0.json"]
        assert cmds.expected_parquet_dirs == ["profiler_db"]
        assert f"show-session -s {trace} --show-errors -j > show_session_0.json" in cmds.show_cmd
        assert f"-s {trace} --output-format=parquet --output-file=profiler_db" in cmds.parquet_generation_cmd

    @pytest.mark.parametrize(
        ("profile_all_runs", "expected_traces"),
        [
            (False, ["profile_rank_0_exec_3.ntff"]),
            (True, ["profile_rank_0.ntff", "profile_rank_0_exec_2.ntff", "profile_rank_0_exec_3.ntff"]),
        ],
        ids=["last-run", "all-runs"],
    )
    def test_profiled_member_keeps_the_requested_executions(self, profile_all_runs, expected_traces):
        layout = MemberLayout(256, 64, 0, profile_this_member=True)

        cmds = _member_commands(layout, num_runs=3, profile_all_runs=profile_all_runs)

        assert cmds.expected_ntff_files == expected_traces

    @pytest.mark.parametrize(
        ("collective_ranks", "options"),
        [
            (1, {}),
            (4, {}),
            (4, {"num_runs": 2, "profile_all_runs": True, "profile_all_ranks": True}),
            (4, {"hw_profile_enabled": False}),
        ],
        ids=["no-collectives", "rank-0-profile", "all-ranks-all-runs", "profiling-disabled"],
    )
    def test_whole_world_layout_renders_like_no_layout(self, collective_ranks, options):
        whole_world = MemberLayout(collective_ranks, collective_ranks, 0, profile_this_member=True)

        with_layout = _member_commands(whole_world, collective_ranks=collective_ranks, **options)
        without_layout = _member_commands(None, collective_ranks=collective_ranks, **options)

        assert _rendering(with_layout) == _rendering(without_layout)

    def test_whole_world_member_left_unprofiled_renders_like_profiling_disabled(self):
        unprofiled = _member_commands(MemberLayout(4, 4, 0, profile_this_member=False), collective_ranks=4)
        profiling_disabled = _member_commands(None, collective_ranks=4, hw_profile_enabled=False)

        assert _rendering(unprofiled) == _rendering(profiling_disabled)

    def test_profiling_all_ranks_across_members_is_rejected(self):
        with pytest.raises(ValueError, match="all ranks"):
            _member_commands(MemberLayout(256, 64, 0, profile_this_member=True), profile_all_ranks=True)

    def test_layout_world_must_match_collective_ranks(self):
        with pytest.raises(ValueError, match=r"world_size=256 .*collective_ranks=128"):
            _member_commands(MemberLayout(256, 64, 0, profile_this_member=True), collective_ranks=128)
