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
"""How the orchestrator hands a hardware test to its execution host as one inference request.

``Orchestrator._run_inference`` resolves the test's hardware-hold budget before it asks for a host, joins the host's
core queue for that budget and gives the host one ``InferenceExecutionRequest``: the budget, the test's runtime
settings and a single member running every rank, with the capture artifacts that member is declared to write. The
host renders the capture with the ``render_member`` it is given, once its launch plan has fixed the deadline.
"""

import contextlib
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from _pytest.config import Config

from test.unit.test_profiler_utils import _READS_PROCESS_STATES, _STRAGGLER, _ends_within, _kill_if_running
from test.utils.bir_neff_cache import CachedCompiledKernel
from test.utils.common_dataclasses import (
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    NKICompilationMode,
    Platforms,
    TraceMode,
    ValidationArgs,
)
from test.utils.core_lock_manager import LeaseBudget
from test.utils.exceptions import InferenceException
from test.utils.hold_budget import (
    MAX_HOLD_BUDGET_SECONDS,
    MIN_HOLD_BUDGET_SECONDS,
    HoldBudget,
    HoldBudgetError,
    HoldBudgetSource,
)
from test.utils.host_management import HostManager
from test.utils.inference_execution import InferenceExecutionRequest, MemberLaunchPlan
from test.utils.metrics_collector import IMetricsCollector, MetricName, MetricsCollector
from test.utils.profiler_utils import (
    CAPTURE_START_REFUSED_EXIT_CODE,
    NEURON_RT_ULTRASERVER_MODE,
    CaptureTimeout,
    ProfilerCommands,
)
from test.utils.test_orchestrator import Orchestrator, _logged_capture

_INPUT_FILES = {"x": "/local/artifacts/inp-x-000.bin"}
# The kernel's second output, `x_out`, is written in place over its input `x`, so the compiled kernel names it `x`.
_OUTPUT_ALIASES = {1: "x"}
# Post-lock processing of a profiled two-rank capture, with its output appended to the capture's log.
_TWO_RANK_POST_LOCK_COMMAND = (
    "( (echo '===== SHOW-SESSION RUN 0 (profile_rank_0.ntff) =====' && "
    "TIMEFORMAT='NEURON_PROFILE_SHOW_TIME_RUN_0: %R'; time neuron-explorer show-session -s profile_rank_0.ntff "
    "--show-errors -j > show_session_0.json) && "
    "(TIMEFORMAT='PROFILE_JSON_GENERATION_TIME_RUN_0: %R'; time neuron-explorer view -n file.neff "
    "-s profile_rank_0.ntff --output-format=summary-json > ntff.json) ) 2>&1 | tee -a log-infer.txt"
)


class _NotPassed:
    """What a stand-in records for an argument its caller did not pass, so a test cannot read it as the default."""

    def __repr__(self) -> str:
        return "<not passed>"


_NOT_PASSED = _NotPassed()


class _ExecutionHost:
    """A single host that passes the per-node architecture check and records what the orchestrator asks of it.

    ``execute_inference`` returns ``artifact_dir`` as the directory it collected the artifacts into.
    """

    def __init__(self, artifact_dir: str) -> None:
        self.artifact_dir = artifact_dir
        self.queue_joins: list[dict[str, int | _NotPassed]] = []
        self.inferences: list[tuple[InferenceExecutionRequest, Callable[[MemberLaunchPlan], str]]] = []

    @property
    def hosts(self) -> tuple["_ExecutionHost", ...]:
        return (self,)

    def get_host_id(self) -> str:
        return "trn2-host"

    def get_neuron_device_info(self) -> list[SimpleNamespace]:
        # One device of 8 cores, a size the per-node architecture check accepts.
        return [SimpleNamespace(nc_count=8)]

    def soft_join_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        *,
        hold_budget_seconds: int | _NotPassed = _NOT_PASSED,
    ) -> None:
        self.queue_joins.append(
            {"collective_ranks": collective_ranks, "lnc_config": lnc_config, "hold_budget_seconds": hold_budget_seconds}
        )

    @contextlib.contextmanager
    def prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
    ) -> Iterator[None]:
        yield

    def execute_inference(
        self,
        request: InferenceExecutionRequest,
        render_member: Callable[[MemberLaunchPlan], str],
        collector: IMetricsCollector,
    ) -> str:
        self.inferences.append((request, render_member))
        return self.artifact_dir


class _HostManager:
    """Assigns ``host`` once, and records every request for a host assignment."""

    def __init__(self, host: _ExecutionHost) -> None:
        self._host = host
        self.assignment_requests: list[dict[str, Any]] = []

    def get_host_assignment_with_retry(
        self, **request: Any
    ) -> Generator[contextlib.AbstractContextManager[_ExecutionHost], None, None]:
        self.assignment_requests.append(request)
        return self._assignments()

    def _assignments(self) -> Generator[contextlib.AbstractContextManager[_ExecutionHost], None, None]:
        yield contextlib.nullcontext(self._host)


def _kernel(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which inference never calls."""


def _kernel_args(inference_args: InferenceArgs, *, names_outputs: bool = True, lnc_config: int = 2) -> KernelArgs:
    """A kernel with input ``x`` and outputs ``out`` and ``x_out``. Its golden names the outputs, unless
    ``names_outputs`` is False and the test runs without validation."""
    tensor = np.zeros(4, dtype=np.float32)
    golden = LazyGoldenGenerator(output_ndarray={"out": tensor, "x_out": tensor})
    return KernelArgs(
        kernel_func=_kernel,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=lnc_config),
        kernel_input={"x": tensor},
        validation_args=ValidationArgs(golden_output=golden) if names_outputs else None,
        inference_args=inference_args,
    )


def _orchestrator(
    tmp_path: Path,
    host_manager: _HostManager,
    collector: IMetricsCollector,
    *,
    hw_profile_enabled: bool = True,
    feature_flags: dict[str, Any] | None = None,
) -> Orchestrator:
    """A compile-and-infer orchestrator with the default feature flags, updated by ``feature_flags``, whose kernel was
    compiled with ``_OUTPUT_ALIASES``. Its artifact directory is tmp_path/artifacts."""
    flags = {"neuron_tools_bin_path": "", "neuronx_cc_jobs": "0", **(feature_flags or {})}
    with (
        patch(
            "test.utils.test_orchestrator.feature_flag_helper.get_feature_flag",
            side_effect=lambda _config, key, default_value=None: flags.get(key, default_value),
        ),
        patch(
            "test.utils.test_orchestrator.feature_flag_helper.resolve_base_output_directory",
            return_value=str(tmp_path),
        ),
    ):
        orchestrator = Orchestrator(
            config=cast(Config, MagicMock()),
            trace_mode=TraceMode.CompileAndInfer,
            host_manager=cast(HostManager, host_manager),
            collector=collector,
            nki_compilation_mode=NKICompilationMode.tracer,
            hw_profile_enabled=hw_profile_enabled,
        )
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    orchestrator.fs_config.artifacts_output_directory_path = str(artifacts)
    orchestrator._compiled_kernel = CachedCompiledKernel(
        neff_path=str(artifacts / "file.neff"), input_output_aliases=dict(_OUTPUT_ALIASES)
    )
    return orchestrator


@dataclass
class _Run:
    """One inference of the test kernel on one execution host: what it returned, what the host was asked for and
    what was recorded."""

    orchestrator: Orchestrator
    host: _ExecutionHost
    collector: MetricsCollector
    artifact_dir: str | None

    @property
    def request(self) -> InferenceExecutionRequest:
        (inference,) = self.host.inferences
        return inference[0]

    @property
    def render_member(self) -> Callable[[MemberLaunchPlan], str]:
        (inference,) = self.host.inferences
        return inference[1]


def _run(
    tmp_path: Path,
    inference_args: InferenceArgs,
    *,
    hw_profile_enabled: bool = True,
    names_outputs: bool = True,
    lnc_config: int = 2,
    feature_flags: dict[str, Any] | None = None,
) -> _Run:
    """Run inference of the test kernel on one execution host, which collects its artifacts into tmp_path/collected."""
    host = _ExecutionHost(str(tmp_path / "collected"))
    collector = MetricsCollector()
    orchestrator = _orchestrator(
        tmp_path, _HostManager(host), collector, hw_profile_enabled=hw_profile_enabled, feature_flags=feature_flags
    )
    kernel = _kernel_args(inference_args, names_outputs=names_outputs, lnc_config=lnc_config)
    artifact_dir = orchestrator._run_inference(kernel, dict(_INPUT_FILES))
    return _Run(orchestrator, host, collector, artifact_dir)


def _plan(capture_timeout: CaptureTimeout) -> MemberLaunchPlan:
    """A single-host launch plan whose capture deadline is ``capture_timeout``."""
    return MemberLaunchPlan(
        member_index=0,
        host_id="trn2-host",
        global_rank_range=range(1),
        logical_core_ids=(0,),
        lnc_config=2,
        root_address="localhost",
        root_endpoint="localhost:61234",
        topology_mode=None,
        remote_working_dir="/remote/attempt",
        attempt_id="attempt",
        capture_timeout=capture_timeout,
        lease=LeaseBudget(hold_seconds=60, remote_expiry_epoch=None, local_deadline_monotonic=60.0),
        reset_cores=True,
    )


class TestHoldBudget:
    """The test's hardware-hold budget is resolved before any host is requested, and that one value bounds both the
    queue join and the request."""

    def test_a_declared_budget_longer_than_the_default_bounds_the_queue_join_and_the_request(
        self, tmp_path, caplog
    ) -> None:
        """A test declaring 900 s, longer than the 60 s default, holds its cores for 900 s with nothing set in the
        environment: the queue join and the request carry that budget, which is recorded as the effective budget and
        logged with its source and the maximum. Inference returns the directory the host collected the artifacts
        into."""
        with caplog.at_level(logging.INFO):
            run = _run(tmp_path, InferenceArgs(hold_budget_seconds=900))

        assert run.request.hold_budget == HoldBudget(
            effective_seconds=900, source=HoldBudgetSource.TEST, requested_seconds=900
        )
        assert run.host.queue_joins == [{"collective_ranks": 1, "lnc_config": 2, "hold_budget_seconds": 900}]
        assert run.collector.get_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == 900
        assert "Hardware-hold budget 900s (source: test, maximum 3600s)" in caplog.text
        assert run.artifact_dir == run.host.artifact_dir

    def test_undeclared_budget_is_the_default(self, tmp_path) -> None:
        """A test that declares no budget holds its cores for the 60 s default."""
        run = _run(tmp_path, InferenceArgs())

        assert run.request.hold_budget == HoldBudget(60, HoldBudgetSource.DEFAULT, None)
        assert [join["hold_budget_seconds"] for join in run.host.queue_joins] == [60]
        assert run.collector.get_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == 60

    def test_budget_above_the_maximum_fails_before_any_host_is_requested(self, tmp_path) -> None:
        """A declared budget above the maximum is rejected, not clamped: inference fails naming both values before a
        host assignment is even requested, and no effective budget is recorded."""
        host_manager = _HostManager(_ExecutionHost(str(tmp_path / "collected")))
        collector = MetricsCollector()
        orchestrator = _orchestrator(tmp_path, host_manager, collector)
        kernel = _kernel_args(InferenceArgs(hold_budget_seconds=MAX_HOLD_BUDGET_SECONDS + 1))

        with pytest.raises(InferenceException, match=r"3601s exceeds the maximum 3600s") as failure:
            orchestrator._run_inference(kernel, dict(_INPUT_FILES))

        assert isinstance(failure.value.__cause__, HoldBudgetError)
        assert host_manager.assignment_requests == []
        assert not collector.has_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS)

    @pytest.mark.parametrize("hold_budget_seconds", [1, MIN_HOLD_BUDGET_SECONDS - 1])
    def test_budget_too_short_for_the_shortest_capture_fails_before_any_host_is_requested(
        self, tmp_path, hold_budget_seconds
    ) -> None:
        """A declared budget that cannot fit the shortest capture in its lease is rejected naming the minimum before a
        host assignment is even requested, so the test never joins a queue for cores it could not use."""
        host = _ExecutionHost(str(tmp_path / "collected"))
        host_manager = _HostManager(host)
        collector = MetricsCollector()
        orchestrator = _orchestrator(tmp_path, host_manager, collector)
        kernel = _kernel_args(InferenceArgs(hold_budget_seconds=hold_budget_seconds))

        with pytest.raises(
            InferenceException, match=rf"{hold_budget_seconds}s is below the minimum {MIN_HOLD_BUDGET_SECONDS}s"
        ) as failure:
            orchestrator._run_inference(kernel, dict(_INPUT_FILES))

        assert isinstance(failure.value.__cause__, HoldBudgetError)
        assert (host_manager.assignment_requests, host.queue_joins, host.inferences) == ([], [], [])
        assert not collector.has_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS)

    def test_shortest_budget_joins_the_queue(self, tmp_path) -> None:
        run = _run(tmp_path, InferenceArgs(hold_budget_seconds=MIN_HOLD_BUDGET_SECONDS))

        assert [join["hold_budget_seconds"] for join in run.host.queue_joins] == [MIN_HOLD_BUDGET_SECONDS]
        assert run.request.hold_budget.effective_seconds == MIN_HOLD_BUDGET_SECONDS


class TestCaptureRendering:
    def test_capture_is_rendered_under_the_deadline_of_its_launch_plan(self, tmp_path) -> None:
        """The host renders the test's capture, its environment exported and its output written to its log and printed
        from there once it ends, under the deadline of the launch plan fixed once the cores were committed; nothing
        else in the command depends on the plan. A plan fixed late in its lease shortens the deadline, and a lock that
        expires on its own has the capture cut, as it starts, to the time left before the expiry. An UltraServer mode
        the test sets is forced to single-node mode."""
        run = _run(tmp_path, InferenceArgs(env_vars={"MY_FLAG": "1", NEURON_RT_ULTRASERVER_MODE: "1"}))

        whole_lease = run.render_member(_plan(CaptureTimeout(duration_seconds=55, kill_after_seconds=3)))
        late_in_lease = run.render_member(
            _plan(CaptureTimeout(duration_seconds=41, kill_after_seconds=3, remote_expiry_epoch=1_700_000_146))
        )

        explorer_capture = (
            "neuron-explorer capture --save-output --neff file.neff --num-exec=1 --profile-nth-exec=1 "
            "--save-nth-output=1 x inp-x-000.bin"
        )
        kill_group_and_exit = (
            '& __pg=$!; wait "$__pg"; __rc=$?; kill -KILL -- "-$__pg" 2>/dev/null; }; '
            'case "$__rc" in 97) __rc=96 ;; 255) __rc=254 ;; esac; exit "$__rc"'
        )
        assert whole_lease == (
            "( ( export MY_FLAG=1 NEURON_RT_ULTRASERVER_MODE=4 && "
            "(trap '' INT HUP; TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; "
            f"time {{ timeout --kill-after=3 55 {explorer_capture} "
            f'{kill_group_and_exit}) ) > log-infer.txt 2>&1; __rc=$?; cat log-infer.txt; exit "$__rc" )'
        )
        assert late_in_lease == (
            "( ( export MY_FLAG=1 NEURON_RT_ULTRASERVER_MODE=4 && "
            '(__now=$(date +%s); [ -n "$__now" ] || exit 97; __D=$(( 1700000146 - __now - 3 - 2 )); '
            '[ "$__D" -ge 5 ] || exit 97; [ "$__D" -le 41 ] || __D=41; '
            "trap '' INT HUP; TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; "
            f"time {{ timeout --kill-after=3 \"$__D\" {explorer_capture} "
            f'{kill_group_and_exit}) ) > log-infer.txt 2>&1; __rc=$?; cat log-infer.txt; exit "$__rc" )'
        )


def _stand_in_explorer(directory: Path, body: str) -> str:
    """An explorer in ``directory`` whose capture runs ``body`` under bash. Returns its path."""
    explorer = directory / "neuron-explorer"
    explorer.write_text(f"#!/bin/bash\n{body}\n")
    explorer.chmod(0o755)
    return str(explorer)


def _hardware_command(explorer: str, capture_timeout: CaptureTimeout) -> str:
    """The hardware command of a one-execution capture by ``explorer`` under ``capture_timeout``."""
    return ProfilerCommands(
        num_runs=1,
        profile_all_runs=False,
        profiler_binary_path=explorer,
        kernel_input_args="x inp-x-000.bin",
        metrics_enabled=False,
        env_vars={"MY_FLAG": "1"},
        capture_timeout=capture_timeout,
    ).get_hardware_command()


def _as_a_host_runs(working_dir: Path, command: str) -> str:
    """``command`` as an execution host runs it: under pipefail, in ``working_dir``, after the runtime's exports."""
    return f'set -o pipefail; cd {working_dir} && export NEURON_RT_VISIBLE_CORES="0" && {command}'


def _untimed(text: str) -> str:
    """``text`` with the elapsed seconds that ``time`` reports replaced, since no two runs take as long."""
    return re.sub(r"(_TIME: )\d+\.\d+", r"\1<seconds>", text)


def _wait_for(path: Path, seconds: float = 10.0) -> None:
    """Wait until ``path`` exists, failing the test after ``seconds``."""
    deadline = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() > deadline:
            raise pytest.fail.Exception(f"{path.name} did not appear within {seconds}s")
        time.sleep(0.05)


@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("timeout") is None,
    reason="needs bash and coreutils timeout, as on execution hosts",
)
class TestLoggedCaptureExecution:
    """The logged capture the orchestrator renders, run under bash as an execution host runs it, around the capture of a
    stand-in explorer."""

    @pytest.mark.parametrize(
        ("explorer_exit", "capture_timeout", "status"),
        [
            pytest.param("exit 0", CaptureTimeout(30, 1), 0, id="success"),
            pytest.param("exit 3", CaptureTimeout(30, 1), 3, id="failure"),
            pytest.param("exit 97", CaptureTimeout(30, 1), 96, id="explorer-exits-97"),
            pytest.param("exit 255", CaptureTimeout(30, 1), 254, id="explorer-exits-255"),
            pytest.param("exec sleep 30", CaptureTimeout(1, 1), 124, id="deadline"),
            pytest.param(
                "exit 0",
                CaptureTimeout(30, 1, remote_expiry_epoch=0),
                CAPTURE_START_REFUSED_EXIT_CODE,
                id="refused-start",
            ),
        ],
    )
    def test_prints_and_logs_what_teeing_did_and_exits_with_the_captures_status(
        self, tmp_path, explorer_exit, capture_timeout, status
    ) -> None:
        """Writing the capture's output to its log and printing the log once the capture ends prints and logs exactly
        what teeing the output into the log did, both streams in the order they were written, and the command exits
        with the capture's own status as the tee pipeline did under pipefail."""
        explorer = _stand_in_explorer(
            tmp_path,
            'echo "capture output"\necho "capture warning" >&2\necho \'saved output "out" as "out"\'\n' + explorer_exit,
        )
        hardware = _hardware_command(explorer, capture_timeout)
        forms = {"tee": f"( {hardware} ) 2>&1 | tee log-infer.txt", "logged": _logged_capture(hardware)}
        runs = {}
        for form, command in forms.items():
            working_dir = tmp_path / form
            working_dir.mkdir()
            result = subprocess.run(
                ["bash", "-c", _as_a_host_runs(working_dir, command)], capture_output=True, text=True, timeout=20
            )
            log = (working_dir / "log-infer.txt").read_text()
            runs[form] = (result.returncode, _untimed(result.stdout), result.stderr, _untimed(log))

        assert runs["logged"] == runs["tee"]
        returncode, stdout, stderr, log = runs["logged"]
        assert (returncode, stdout, stderr) == (status, log, "")
        if status != CAPTURE_START_REFUSED_EXIT_CODE:
            assert stdout.startswith('capture output\ncapture warning\nsaved output "out" as "out"\n')

    def test_nothing_runs_when_a_command_chained_before_it_fails(self, tmp_path) -> None:
        """The logged capture is one command: when the change into the working directory fails, neither the capture
        nor the printing of a log runs, so a log left where the shell happens to be is never printed as its output."""
        explorer = _stand_in_explorer(tmp_path, ": > started")
        (tmp_path / "log-infer.txt").write_text('saved output "out" as "out" by an earlier capture\n')
        command = _as_a_host_runs(
            tmp_path / "absent", _logged_capture(_hardware_command(explorer, CaptureTimeout(30, 1)))
        )

        result = subprocess.run(["bash", "-c", command], cwd=tmp_path, capture_output=True, text=True, timeout=20)

        assert (result.returncode, result.stdout) == (1, "")
        assert not (tmp_path / "started").exists()

    @_READS_PROCESS_STATES
    def test_capture_outlives_the_loss_of_the_session_that_started_it(self, tmp_path) -> None:
        """A lost SSH session hangs up the shell that started the capture: SIGHUP reaches the shell's process group, and
        nothing reads what the shell prints any more. The capture runs in the process group timeout gives it, which the
        hang-up does not reach, and writes only to its log, so it runs on past the hang-up, saves its outputs and logs
        all it printed. The subshell that waits for it ignores the hang-up, so once the capture ends it still kills what
        the capture left running in its process group."""
        working_dir = tmp_path / "work"
        working_dir.mkdir()
        explorer = _stand_in_explorer(
            tmp_path,
            f"{_STRAGGLER}\n"
            "echo $$ > explorer.pid.part && mv explorer.pid.part explorer.pid\n"
            'echo "capture started"\n'
            "until [ -e hung_up ]; do sleep 0.05; done\n"
            'echo "capture running after the hang-up"\n'
            "printf x > out\n"
            "echo 'saved output \"out\" as \"out\"'\n"
            ": > finished",
        )
        command = _as_a_host_runs(working_dir, _logged_capture(_hardware_command(explorer, CaptureTimeout(30, 1))))
        shell = subprocess.Popen(
            ["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
        )
        capture_group: int | None = None
        straggler: int | None = None
        try:
            _wait_for(working_dir / "explorer.pid")
            straggler = int((working_dir / "straggler.pid").read_text())
            capture_group = os.getpgid(int((working_dir / "explorer.pid").read_text()))
            # timeout runs the capture in a process group of its own, apart from the shell's.
            assert capture_group != os.getpgid(shell.pid)
            # The session is lost: nothing reads what the shell prints, and the shell's process group is hung up.
            for stream in (shell.stdout, shell.stderr):
                assert stream is not None, "stdout=PIPE and stderr=PIPE were requested"
                stream.close()
            os.killpg(shell.pid, signal.SIGHUP)
            assert shell.wait(timeout=10) == -signal.SIGHUP
            (working_dir / "hung_up").touch()

            _wait_for(working_dir / "finished")
            assert _ends_within(straggler, 5), (
                "the capture's process group was not killed once the capture ended after the hang-up"
            )
        finally:
            # Only groups that may still have members: a group that ended could share its id with a new one.
            if shell.poll() is None:
                os.killpg(shell.pid, signal.SIGKILL)
                shell.wait(timeout=10)
            if capture_group is not None and not (working_dir / "finished").exists():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(capture_group, signal.SIGKILL)
            if straggler is not None:
                _kill_if_running(straggler)

        assert (working_dir / "out").read_text() == "x"
        log = (working_dir / "log-infer.txt").read_text()
        assert log.startswith('capture started\ncapture running after the hang-up\nsaved output "out" as "out"\n'), log

    @_READS_PROCESS_STATES
    def test_an_interrupt_of_the_session_is_swallowed_and_the_capture_group_still_killed(self, tmp_path) -> None:
        """An interrupt the controller forwards to the session's terminal (paramiko sends a Ctrl-C as one) reaches the
        shells' process group, not the capture's. As before, the command runs on to the capture's end and reports its
        status and output; the subshell that waits for the capture ignores the interrupt, so it still kills what the
        capture left in its process group."""
        working_dir = tmp_path / "work"
        working_dir.mkdir()
        explorer = _stand_in_explorer(
            tmp_path,
            f"{_STRAGGLER}\n"
            "echo $$ > explorer.pid.part && mv explorer.pid.part explorer.pid\n"
            "until [ -e interrupted ]; do sleep 0.05; done\n"
            "echo 'saved output \"out\" as \"out\"'\n"
            "exit 3",
        )
        command = _as_a_host_runs(working_dir, _logged_capture(_hardware_command(explorer, CaptureTimeout(30, 1))))
        shell = subprocess.Popen(
            ["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
        )
        straggler: int | None = None
        try:
            _wait_for(working_dir / "explorer.pid")
            straggler = int((working_dir / "straggler.pid").read_text())
            os.killpg(shell.pid, signal.SIGINT)
            (working_dir / "interrupted").touch()
            stdout, stderr = shell.communicate(timeout=20)

            assert (shell.returncode, stderr) == (3, "")
            assert stdout.startswith('saved output "out" as "out"\n'), stdout
            assert _ends_within(straggler, 5), "the capture's process group was not killed once the capture ended"
        finally:
            # A capture still waiting for the interrupt ends on its own.
            (working_dir / "interrupted").touch()
            if shell.poll() is None:
                os.killpg(shell.pid, signal.SIGKILL)
                shell.wait(timeout=10)
            if straggler is not None:
                _kill_if_running(straggler)

    @_READS_PROCESS_STATES
    def test_a_terminated_session_ends_the_subshell_that_waits_for_the_capture_but_not_the_capture(
        self, tmp_path
    ) -> None:
        """Unlike a hang-up or an interrupt, TERM, as a kill of the session's process tree sends, is not ignored: it ends
        every shell that started the capture, the subshell that waits for it included, while the capture runs on in the
        process group timeout gives it, until it ends on its own."""
        working_dir = tmp_path / "work"
        working_dir.mkdir()
        explorer = _stand_in_explorer(
            tmp_path,
            "echo $$ > explorer.pid.part && mv explorer.pid.part explorer.pid\n"
            "until [ -e terminated ]; do sleep 0.05; done\n"
            ": > finished",
        )
        command = _as_a_host_runs(working_dir, _logged_capture(_hardware_command(explorer, CaptureTimeout(30, 1))))
        shell = subprocess.Popen(
            ["bash", "-c", command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
        capture_group: int | None = None
        try:
            _wait_for(working_dir / "explorer.pid")
            explorer_pid = int((working_dir / "explorer.pid").read_text())
            capture_group = os.getpgid(explorer_pid)
            assert capture_group != os.getpgid(shell.pid)
            # timeout leads the capture's process group, and the subshell that waits for it started it.
            parent = re.search(r"^PPid:\s+(\d+)$", Path(f"/proc/{capture_group}/status").read_text(), re.MULTILINE)
            assert parent is not None, "/proc/<pid>/status names the parent"
            waiting_subshell = int(parent.group(1))

            os.killpg(shell.pid, signal.SIGTERM)

            assert shell.wait(timeout=10) == -signal.SIGTERM
            assert _ends_within(waiting_subshell, 5), "the subshell that waits for the capture outlived TERM"
            assert not _ends_within(explorer_pid, 0), "TERM sent to the session's shells ended the capture"
            (working_dir / "terminated").touch()
            _wait_for(working_dir / "finished")
        finally:
            # A capture still waiting for the session's end ends on its own.
            (working_dir / "terminated").touch()
            if shell.poll() is None:
                os.killpg(shell.pid, signal.SIGKILL)
                shell.wait(timeout=10)
            if capture_group is not None and not (working_dir / "finished").exists():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(capture_group, signal.SIGKILL)


class TestDeclaredCaptureArtifacts:
    @pytest.mark.parametrize(
        ("inference_args", "hw_profile_enabled", "declared"),
        [
            pytest.param(InferenceArgs(), True, {"out", "x", "profile.ntff"}, id="one execution"),
            pytest.param(
                InferenceArgs(num_runs=3),
                True,
                {"out.3", "x.3", "profile_exec_3.ntff"},
                id="only the last of three executions saved",
            ),
            pytest.param(
                InferenceArgs(collective_ranks=2, enable_determinism_check=True),
                True,
                {
                    "output_worker_0/out",
                    "output_worker_0/out.2",
                    "output_worker_0/x",
                    "output_worker_0/x.2",
                    "output_worker_1/out",
                    "output_worker_1/out.2",
                    "output_worker_1/x",
                    "output_worker_1/x.2",
                    "profile_rank_0_exec_2.ntff",
                },
                id="two ranks with both executions saved",
            ),
            pytest.param(InferenceArgs(), False, {"out", "x"}, id="profiling disabled"),
        ],
    )
    def test_member_declares_each_saved_output_under_its_compiled_name_and_the_raw_traces(
        self, tmp_path, inference_args, hw_profile_enabled, declared
    ) -> None:
        """The member is declared to write every output its capture saves, for every rank and saved execution, under
        the name the compiled kernel gives it (the output written in place over ``x`` is saved as ``x``), and the raw
        traces the capture records, but no file derived from them once the cores are released."""
        run = _run(tmp_path, inference_args, hw_profile_enabled=hw_profile_enabled)

        (member,) = run.request.members
        assert member.required_capture_artifacts.required == frozenset(declared)

    def test_outputs_the_test_does_not_name_are_not_declared(self, tmp_path) -> None:
        """A test without validation names no outputs, so its capture is declared to write only its trace."""
        run = _run(tmp_path, InferenceArgs(), names_outputs=False)

        (member,) = run.request.members
        assert member.required_capture_artifacts.required == frozenset({"profile.ntff"})

    @pytest.mark.parametrize(
        ("inference_args", "renamed"),
        [
            pytest.param(InferenceArgs(), {"out": "out", "x_out": "x"}, id="one execution"),
            pytest.param(
                InferenceArgs(enable_determinism_check=True, num_runs=3),
                {"out": "out", "out.2": "out.2", "out.3": "out.3", "x_out": "x", "x_out.2": "x.2", "x_out.3": "x.3"},
                id="every one of three executions saved",
            ),
            pytest.param(
                InferenceArgs(profile_all_runs=True, num_runs=3),
                {"out": "out", "out.2": "out.2", "out.3": "out.3", "x_out": "x", "x_out.2": "x.2", "x_out.3": "x.3"},
                id="every one of three profiled executions saved",
            ),
            pytest.param(
                InferenceArgs(num_runs=3),
                {"out.3": "out.3", "x_out.3": "x.3"},
                id="only the last of three executions saved",
            ),
        ],
    )
    def test_declared_outputs_are_the_files_renamed_to_the_names_validation_reads(
        self, tmp_path, inference_args, renamed
    ) -> None:
        """The declared outputs are the files the rename after collection looks for: collected under their declared
        names, the outputs of every saved execution end up under the Python names validation reads, each file keeping
        its execution's suffix and its content."""
        run = _run(tmp_path, inference_args)
        collected = Path(run.host.artifact_dir)
        collected.mkdir()
        for name in run.request.members[0].required_capture_artifacts.required:
            if not name.endswith(".ntff"):
                (collected / name).write_text(name)

        run.orchestrator._rename_neff_outputs_to_python_names(str(collected), ["out", "x_out"], inference_args)

        assert {path.name: path.read_text() for path in collected.iterdir()} == renamed

    @pytest.mark.parametrize(
        ("inference_args", "collected", "record"),
        [
            pytest.param(
                InferenceArgs(), True, (logging.INFO, "Renamed output x -> x_out"), id="the one saved file renamed"
            ),
            pytest.param(
                InferenceArgs(enable_determinism_check=True, num_runs=3),
                True,
                (logging.INFO, "Renamed output x -> x_out (3 files)"),
                id="three saved files renamed",
            ),
            pytest.param(
                InferenceArgs(),
                False,
                (logging.WARNING, "Expected output file not found: {directory}/x"),
                id="the one saved file missing",
            ),
            pytest.param(
                InferenceArgs(enable_determinism_check=True, num_runs=3),
                False,
                (logging.WARNING, "Expected output file not found: {directory}/x and 2 more"),
                id="three saved files missing",
            ),
        ],
    )
    def test_the_rename_of_an_output_saved_under_its_inputs_name_is_logged_once(
        self, tmp_path, caplog, inference_args, collected, record
    ) -> None:
        """The rename logs one line for the output written in place over ``x``: that it was renamed, and how many files
        when there are several, or, when none of its files was collected, the first file looked for and how many more.
        Nothing is logged for the output whose name the compiled kernel keeps."""
        run = _run(tmp_path, inference_args)
        directory = Path(run.host.artifact_dir)
        directory.mkdir()
        if collected:
            for name in run.request.members[0].required_capture_artifacts.required:
                (directory / name).write_text(name)
        caplog.clear()

        with caplog.at_level(logging.INFO):
            run.orchestrator._rename_neff_outputs_to_python_names(str(directory), ["out", "x_out"], inference_args)

        level, message = record
        assert [(logged.levelno, logged.getMessage()) for logged in caplog.records] == [
            (level, message.format(directory=directory))
        ]


class TestSingleHostRequest:
    def test_one_member_runs_every_rank_with_the_settings_of_the_test(self, tmp_path) -> None:
        """The request's one member runs every rank from global rank 0 with the test's inputs, on the test's logical
        core configuration, in its environment and with its core-reset setting. It collects the outputs its capture
        reports, its trace and log, and the files derived from the trace once the cores are released; that
        processing's output is appended to the capture's log."""
        run = _run(
            tmp_path,
            InferenceArgs(collective_ranks=2, env_vars={"MY_FLAG": "1"}),
            lnc_config=1,
            feature_flags={"skip_core_reset": True},
        )
        request = run.request

        assert (request.collective_ranks, request.lnc_config, request.skip_core_reset) == (2, 1, True)
        assert request.target_directory == str(tmp_path / "artifacts")
        assert dict(request.env_vars) == {"MY_FLAG": "1"}
        (member,) = request.members
        assert (member.member_index, member.global_ranks, member.profiled) == (0, range(2), True)
        assert member.kernel_input_args == "x inp-x-000.bin"
        reported = "\n".join(
            f'saved output "{name}" as "output_worker_{rank}/{name}"' for rank in range(2) for name in ("out", "x")
        )
        assert member.files_to_copy(reported) == [
            "output_worker_0/out",
            "output_worker_0/x",
            "output_worker_1/out",
            "output_worker_1/x",
            "profile_rank_0.ntff",
            "log-infer.txt",
            "ntff.json",
            "show_session_0.json",
            "debug_output",
        ]
        assert member.post_lock_command == _TWO_RANK_POST_LOCK_COMMAND

    def test_member_without_a_profile_has_no_post_lock_processing(self, tmp_path) -> None:
        run = _run(tmp_path, InferenceArgs(), hw_profile_enabled=False)

        (member,) = run.request.members
        assert (member.profiled, member.post_lock_command) == (False, None)


class TestMissingPhaseMetrics:
    def test_budget_and_lease_headroom_are_minus_one_unless_recorded(self) -> None:
        """A test whose capture never ran records -1 for the lease headroom and for a group's launch and capture times,
        as for any phase that did not run, and -1 for the effective budget unless inference recorded one; a test that
        launched a group capture keeps the times it recorded."""
        orchestrator = object.__new__(Orchestrator)
        never_ran = MetricsCollector()
        budget_only = MetricsCollector()
        budget_only.record_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS, 45, "Seconds")
        group_launched = MetricsCollector()
        group_launched.record_timer(MetricName.GROUP_LAUNCH_TIME, 0.5)
        group_launched.record_timer(MetricName.GROUP_CAPTURE_TIME, 41.0)
        group_times = (MetricName.GROUP_LAUNCH_TIME, MetricName.GROUP_CAPTURE_TIME)

        orchestrator._record_missing_phase_metrics(never_ran)
        orchestrator._record_missing_phase_metrics(budget_only)
        orchestrator._record_missing_phase_metrics(group_launched)

        assert never_ran.get_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == -1.0
        assert never_ran.get_metric(MetricName.CAPTURE_LEASE_HEADROOM_TIME) == -1.0
        assert [never_ran.get_metric(name) for name in group_times] == [-1.0, -1.0]
        assert budget_only.get_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == 45
        assert budget_only.get_metric(MetricName.CAPTURE_LEASE_HEADROOM_TIME) == -1.0
        assert [group_launched.get_metric(name) for name in group_times] == [0.5, 41.0]
