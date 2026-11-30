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
"""Checks a kernel test makes before it compiles a kernel whose inference runs on hardware.

A test executed in a trace mode that runs the kernel on hardware (compile-and-infer, compile-and-infer-and-separate,
debugger) resolves its hardware-hold budget before the kernel is compiled, so a budget that is not allowed, or a
request made while the removed lock-timeout variable is set, fails the test without paying for a compilation; inference
then holds its cores for that same budget. A request that needs more physical cores than one host is selected for runs
across the hosts of a multi-node deployment, which supports only part of what a single host does: such a request using
anything else fails before compilation too, naming every unsupported setting it uses. Single-host requests, and the
trace modes that do not run on hardware, are not held to those limits.
"""

import contextlib
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from _pytest.config import Config

from test.utils.backend import BackendFactory
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    PerRankLazyGoldenGenerator,
    Platforms,
    SeparationPassMode,
    TraceMode,
    ValidationArgs,
)
from test.utils.exceptions import InferenceException
from test.utils.hold_budget import (
    MAX_HOLD_BUDGET_SECONDS,
    REMOVED_LOCK_TIMEOUT_ENV_VAR,
    HoldBudget,
    HoldBudgetError,
    HoldBudgetSource,
)
from test.utils.host_management import (
    PLACEMENT_RESERVED_ENV,
    TOPOLOGY_MODE_BY_MEMBER_COUNT,
    HostManager,
    minimum_group_hold_budget,
)
from test.utils.host_state import SUPPORTED_GROUP_MEMBER_COUNTS
from test.utils.inference_execution import InferenceExecutionRequest, MemberLaunchPlan
from test.utils.kernel_backend import KernelBackend, kernel_backend_factory
from test.utils.kernel_options import KernelOptions
from test.utils.metrics_collector import IMetricsCollector, MetricName, NoopMetricsCollector
from test.utils.profiler_utils import NEURON_RT_ULTRASERVER_MODE
from test.utils.test_orchestrator import Orchestrator

# The hold budget of a test that declares none.
_DEFAULT_BUDGET_SECONDS = 60
# Every variable the placement of a multi-node capture sets for each host, set by the request.
_ALL_PLACEMENT_RESERVED_ENV = dict.fromkeys(PLACEMENT_RESERVED_ENV, "0")
_OUTPUT = np.zeros(4, dtype=np.float32)
# The shortest hold budget of a multi-node request: what a launch across the hosts of the smallest deployment multi-node
# execution runs on needs.
_GROUP_MINIMUM_SECONDS = minimum_group_hold_budget(min(SUPPORTED_GROUP_MEMBER_COUNTS)).seconds


@pytest.fixture(autouse=True)
def _environment(monkeypatch) -> None:
    """Every test runs without the variable that turns on a separation pass for every kernel."""
    monkeypatch.delenv("NKILIB_ENABLE_SEPARATION_ANALYSIS", raising=False)


class _CompilationReached(Exception):
    """Raised in place of compiling the kernel."""


class _RecordingCollector(NoopMetricsCollector):
    """Keeps every value recorded for a metric, in order, and reports a metric as recorded once it has a value."""

    def __init__(self) -> None:
        self.recorded: list[tuple[str, float]] = []

    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        self.recorded.append((name, value))

    def record_timer(self, name: str, duration_seconds: float) -> None:
        self.recorded.append((name, duration_seconds))

    def has_metric(self, name: str) -> bool:
        return bool(self.values(name))

    def values(self, name: str) -> list[float]:
        """Every value recorded for ``name``, in the order recorded."""
        return [value for recorded, value in self.recorded if recorded == name]


def _kernel_func(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which no test here compiles or runs."""


def _validated_by_shared_golden() -> ValidationArgs:
    """Validation against one golden every rank shares, which is compared on rank 0 only."""
    return ValidationArgs(
        golden_output=LazyGoldenGenerator(
            output_ndarray={"out": _OUTPUT}, lazy_golden_generator=lambda: {"out": _OUTPUT}
        )
    )


class _AcceptingValidator(CustomValidator):
    def validate(self, inference_output: np.ndarray) -> bool:
        return True


def _validated_by_custom_validators() -> ValidationArgs:
    """Validation by a custom validator per output, which every rank shares and is compared on rank 0 only."""
    return ValidationArgs(golden_output={"out": CustomValidatorWithOutputTensorData(_AcceptingValidator, _OUTPUT)})


def _validated_by_per_rank_golden() -> ValidationArgs:
    """Validation of each rank's output against a golden of its own."""
    return ValidationArgs(
        golden_output=PerRankLazyGoldenGenerator(generator=lambda *, rank_id: {"out": _OUTPUT + rank_id})
    )


def _golden_without_generator() -> ValidationArgs:
    """Validation arguments whose golden only describes the outputs, so no output is validated."""
    return ValidationArgs(golden_output=LazyGoldenGenerator(output_ndarray={"out": _OUTPUT}))


@dataclass
class _Request:
    """What a test asks of the orchestrator. By default a request multi-node execution supports: 256 ranks at
    lnc_config=2, 512 physical cores, compiled and run on hardware and each rank validated against a golden of its own.
    ``inference_args`` holds further ``InferenceArgs`` fields and ``feature_flags`` the orchestrator's flags."""

    trace_mode: TraceMode = TraceMode.CompileAndInfer
    perf_analysis_enabled: bool = False
    hw_profile_enabled: bool = True
    feature_flags: dict[str, Any] = field(default_factory=dict)
    collective_ranks: int = 256
    lnc_config: int = 2
    separation_pass_mode: SeparationPassMode = SeparationPassMode.NONE
    enable_device_dump: bool = False
    validation_args: ValidationArgs | None = field(default_factory=_validated_by_per_rank_golden)
    inference_args: dict[str, Any] = field(default_factory=dict)

    def kernel(self) -> KernelArgs:
        return KernelArgs(
            kernel_func=_kernel_func,
            compiler_input=CompilerArgs(
                platform_target=Platforms.TRN2,
                logical_nc_config=self.lnc_config,
                separation_pass_mode=self.separation_pass_mode,
                enable_device_dump=self.enable_device_dump,
            ),
            kernel_input={"x": np.zeros(4, dtype=np.float32)},
            validation_args=self.validation_args,
            inference_args=InferenceArgs(collective_ranks=self.collective_ranks, **self.inference_args),
        )

    def orchestrator(
        self,
        tmp_path: Path,
        collector: IMetricsCollector,
        host_manager: object = None,
        *,
        backend_factory: Callable[[KernelOptions], BackendFactory[KernelArgs]] = kernel_backend_factory,
    ) -> Orchestrator[KernelArgs]:
        """An orchestrator for this request, writing under tmp_path, whose feature flags are the defaults updated by
        ``feature_flags`` and whose kernel tests run on the backends that ``backend_factory`` makes for the kernel
        options those flags give."""
        flags = {
            "nki_compilation_mode": "tracer",
            "neuron_tools_bin_path": "",
            "neuronx_cc_jobs": "0",
            **self.feature_flags,
        }
        config = cast(Config, MagicMock())
        with (
            patch(
                "test.utils.feature_flag_helper.get_feature_flag",
                side_effect=lambda _config, key, default_value=None: flags.get(key, default_value),
            ),
            patch(
                "test.utils.test_orchestrator.feature_flag_helper.resolve_base_output_directory",
                return_value=str(tmp_path),
            ),
        ):
            options = KernelOptions.from_config(
                config,
                perf_analysis_enabled=self.perf_analysis_enabled,
                hw_profile_enabled=self.hw_profile_enabled,
                fetched_weight=None,
            )
            return Orchestrator(
                config=config,
                trace_mode=self.trace_mode,
                host_manager=cast(HostManager, host_manager),
                collector=collector,
                backend_factory=backend_factory(options),
            )


def _execute_up_to_compilation(orchestrator: Orchestrator[KernelArgs], kernel: KernelArgs) -> None:
    """Execute ``kernel`` up to the making of its compiler and return there; whatever stops it earlier propagates."""
    with patch.object(KernelBackend, "compiler", side_effect=_CompilationReached):
        try:
            orchestrator.execute(kernel)
        except _CompilationReached:
            return
    raise pytest.fail.Exception("execute() returned without compiling the kernel")


def _rejected_before_compilation(tmp_path: Path, request: _Request) -> str:
    """Execute ``request``, expecting it to fail before its kernel is compiled; return the failure's message."""
    with pytest.raises(InferenceException) as failure:
        _execute_up_to_compilation(request.orchestrator(tmp_path, _RecordingCollector()), request.kernel())
    return str(failure.value)


class TestUnsupportedMultiNodeRequest:
    @pytest.mark.parametrize(
        ("setting", "named"),
        [
            pytest.param({"lnc_config": 1}, "lnc_config=1", id="lnc_config other than 2"),
            pytest.param({"inference_args": {"profile_all_ranks": True}}, "profile_all_ranks", id="all-rank profiling"),
            pytest.param(
                {"trace_mode": TraceMode.CompileAndInferAndSeparate},
                "compile_and_infer_and_separate trace mode",
                id="separating trace mode",
            ),
            pytest.param(
                {"separation_pass_mode": SeparationPassMode.DEFAULT},
                "separation_pass_mode=default",
                id="separation pass",
            ),
            pytest.param({"trace_mode": TraceMode.Debugger}, "debugger trace mode", id="debugger"),
            pytest.param({"enable_device_dump": True}, "enable_device_dump", id="device dumps"),
            pytest.param({"perf_analysis_enabled": True}, "--enable-perf-analysis", id="performance analysis"),
            pytest.param({"validation_args": None}, "without validation arguments", id="no validation arguments"),
            pytest.param(
                {"validation_args": _golden_without_generator()},
                "golden output has no generator",
                id="golden without a generator",
            ),
            pytest.param(
                {"validation_args": _validated_by_shared_golden()},
                "a golden output every rank shares",
                id="golden every rank shares",
            ),
            pytest.param(
                {"validation_args": _validated_by_custom_validators()},
                "a golden output every rank shares",
                id="custom validators every rank shares",
            ),
        ],
    )
    def test_request_using_an_unsupported_setting_fails_before_compilation(self, tmp_path, setting, named) -> None:
        """A multi-node request that otherwise uses only what multi-node execution supports fails before its kernel
        is compiled when it uses one setting multi-node execution does not support, and the failure names it. The
        variables the placement sets are covered by the two tests below: all of them at once, and the UltraServer mode
        alone."""
        message = _rejected_before_compilation(tmp_path, _Request(**setting))

        assert message.startswith("Unsupported multi-node request: 256 ranks at lnc_config=")
        assert named in message

    def test_every_unsupported_setting_of_the_request_is_named(self, tmp_path) -> None:
        """One failure names every unsupported setting the request uses, not just the first one found."""
        message = _rejected_before_compilation(
            tmp_path,
            _Request(
                trace_mode=TraceMode.Debugger,
                perf_analysis_enabled=True,
                lnc_config=1,
                separation_pass_mode=SeparationPassMode.SERIALIZE_LOADS,
                validation_args=None,
                inference_args={"profile_all_ranks": True, "env_vars": dict(_ALL_PLACEMENT_RESERVED_ENV)},
            ),
        )

        for named in (
            "lnc_config=1",
            "profile_all_ranks",
            "separation_pass_mode=serialize-loads",
            "debugger trace mode",
            "--enable-perf-analysis",
            "without validation arguments",
            ", ".join(sorted(PLACEMENT_RESERVED_ENV)),
        ):
            assert named in message

    def test_ultraserver_mode_is_rejected_even_at_the_value_placement_sets(self, tmp_path) -> None:
        """The request may not set the UltraServer mode at all, not even to the mode the placement of a four-host
        group itself sets: placement owns the variable."""
        placement_mode = TOPOLOGY_MODE_BY_MEMBER_COUNT[4]
        message = _rejected_before_compilation(
            tmp_path, _Request(inference_args={"env_vars": {NEURON_RT_ULTRASERVER_MODE: placement_mode}})
        )

        assert NEURON_RT_ULTRASERVER_MODE in message

    def test_smallest_multi_node_request_is_checked(self, tmp_path) -> None:
        """96 ranks at lnc_config=2 need 192 physical cores, more than one host is selected for, so the request is
        held to the multi-node limits."""
        message = _rejected_before_compilation(
            tmp_path, _Request(collective_ranks=96, inference_args={"profile_all_ranks": True})
        )

        assert message.startswith("Unsupported multi-node request: 96 ranks at lnc_config=2 need 192 physical cores")


class TestSupportedMultiNodeRequest:
    @pytest.mark.parametrize(
        ("supported", "hold_budget_seconds"),
        [
            pytest.param(
                _Request(
                    feature_flags={"skip_core_reset": True},
                    inference_args={
                        "enable_determinism_check": True,
                        "num_runs": 3,
                        "profile_all_runs": True,
                        "env_vars": {"NEURON_RT_LOG_LEVEL": "INFO"},
                        "hold_budget_seconds": 90,
                    },
                ),
                90,
                id="profiled, repeated executions",
            ),
            pytest.param(_Request(hw_profile_enabled=False), _DEFAULT_BUDGET_SECONDS, id="profiling disabled"),
        ],
    )
    def test_supported_request_is_compiled(self, tmp_path, supported, hold_budget_seconds) -> None:
        """A multi-node request using only what multi-node execution supports (a per-rank golden, profiling of
        global rank 0 or none, repeated executions with the determinism check, its own environment variables, the
        core-reset policy) passes the checks and is compiled, its hold budget resolved first."""
        collector = _RecordingCollector()

        _execute_up_to_compilation(supported.orchestrator(tmp_path, collector), supported.kernel())

        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [hold_budget_seconds]

    def test_ucode_library_is_supported(self, tmp_path) -> None:
        """A uCode library the run points the runtime at is supported for a multi-node request: it passes the checks
        and is compiled, its hold budget resolved first."""
        ucode_lib = tmp_path / "libcustom_ucode.so"
        ucode_lib.write_bytes(b"ucode")
        request = _Request(feature_flags={"ucode_lib_path": str(ucode_lib)})
        collector = _RecordingCollector()

        _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [_DEFAULT_BUDGET_SECONDS]


class TestSingleHostRequest:
    @pytest.mark.parametrize(
        ("collective_ranks", "lnc_config", "trace_mode"),
        [
            pytest.param(1, 2, TraceMode.CompileAndInfer, id="one rank"),
            pytest.param(64, 2, TraceMode.CompileAndInfer, id="128 physical cores at lnc_config=2"),
            pytest.param(128, 1, TraceMode.CompileAndInfer, id="128 physical cores at lnc_config=1"),
            pytest.param(64, 2, TraceMode.CompileAndInferAndSeparate, id="separating trace mode"),
            pytest.param(64, 2, TraceMode.Debugger, id="debugger"),
        ],
    )
    def test_settings_multi_node_execution_rejects_are_compiled_on_one_host(
        self, tmp_path, collective_ranks, lnc_config, trace_mode
    ) -> None:
        """A request one host is selected for (up to 128 physical cores) may use every setting multi-node execution
        rejects: it is compiled, and its hold budget, here the default, was resolved first."""
        request = _Request(
            trace_mode=trace_mode,
            perf_analysis_enabled=True,
            collective_ranks=collective_ranks,
            lnc_config=lnc_config,
            separation_pass_mode=SeparationPassMode.DEFAULT,
            enable_device_dump=True,
            validation_args=_validated_by_shared_golden(),
            inference_args={"profile_all_ranks": True, "env_vars": dict(_ALL_PLACEMENT_RESERVED_ENV)},
        )
        collector = _RecordingCollector()

        _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [_DEFAULT_BUDGET_SECONDS]


class _Host:
    """A single host that passes the per-node architecture check, records the queue join's hold budget and the
    inference request, and reports ``artifact_dir`` as the directory it collected the artifacts into."""

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = artifact_dir
        self.queue_join_budgets: list[int] = []
        self.requests: list[InferenceExecutionRequest] = []

    @property
    def hosts(self) -> tuple["_Host", ...]:
        return (self,)

    def get_host_id(self) -> str:
        return "trn2-host"

    def get_neuron_device_info(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(nc_count=8)]

    def soft_join_queue(self, collector: IMetricsCollector, *, hold_budget_seconds: int, **_request: int) -> None:
        self.queue_join_budgets.append(hold_budget_seconds)

    @contextlib.contextmanager
    def prepare_host(self, target_directory: str, collector: IMetricsCollector, **_options: bool) -> Iterator[None]:
        yield

    def execute_inference(
        self,
        request: InferenceExecutionRequest,
        render_member: Callable[[MemberLaunchPlan], str],
        collector: IMetricsCollector,
    ) -> str:
        self.requests.append(request)
        self.artifact_dir.mkdir()
        return str(self.artifact_dir)


class _HostManager:
    """Assigns ``host`` to the one attempt it is asked for."""

    def __init__(self, host: _Host) -> None:
        self._host = host

    def get_host_assignment_with_retry(
        self, **_request: Any
    ) -> Generator[contextlib.AbstractContextManager[_Host], None, None]:
        yield contextlib.nullcontext(self._host)


class TestHoldBudgetResolvedBeforeCompilation:
    @pytest.mark.parametrize(
        "collective_ranks", [pytest.param(1, id="single-host"), pytest.param(256, id="multi-node")]
    )
    def test_budget_above_the_maximum_fails_before_compilation(self, tmp_path, collective_ranks) -> None:
        """A declared budget above the maximum is rejected, not clamped, before the kernel is compiled; the failure
        names both values, and no effective budget is recorded, only the marker of a phase that did not run."""
        request = _Request(
            collective_ranks=collective_ranks, inference_args={"hold_budget_seconds": MAX_HOLD_BUDGET_SECONDS + 1}
        )
        collector = _RecordingCollector()

        with pytest.raises(InferenceException, match=r"3601s exceeds the maximum 3600s") as failure:
            _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        assert isinstance(failure.value.__cause__, HoldBudgetError)
        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [-1.0]

    def test_the_removed_lock_timeout_variable_fails_before_compilation(self, tmp_path, monkeypatch) -> None:
        """A request run on hardware while the removed lock-timeout variable is set fails before its kernel is compiled,
        even one declaring the budget it needs; the failure names the inference argument that declares a budget, and no
        effective budget is recorded. The refusal is part of resolving the hold budget, which every trace mode that
        runs the kernel on hardware does before compiling (see ``TestSingleHostRequest``), and no other mode does (see
        ``TestTraceModesWithoutHardware``)."""
        monkeypatch.setenv(REMOVED_LOCK_TIMEOUT_ENV_VAR, "900")
        request = _Request(
            trace_mode=TraceMode.CompileAndInfer, collective_ranks=1, inference_args={"hold_budget_seconds": 900}
        )
        collector = _RecordingCollector()

        with pytest.raises(InferenceException, match=r"MEGA_LOCK_TIMEOUT='900' is no longer read") as failure:
            _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        assert "InferenceArgs(hold_budget_seconds=N)" in str(failure.value)
        assert isinstance(failure.value.__cause__, HoldBudgetError)
        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [-1.0]

    def test_inference_holds_its_cores_for_the_budget_resolved_before_compilation(self, tmp_path) -> None:
        """The budget resolved before compilation is the one inference queues for and requests: it is recorded once,
        already when compilation starts, and not again by inference."""
        host = _Host(tmp_path / "collected")
        collector = _RecordingCollector()
        # The host stand-in produces no outputs; exercise the hold budget without validation.
        request = _Request(
            collective_ranks=1,
            validation_args=None,
            inference_args={"hold_budget_seconds": 45, "enable_determinism_check": False},
        )
        orchestrator = request.orchestrator(tmp_path, collector, _HostManager(host))
        recorded_at_compilation: list[list[float]] = []

        def at_compilation() -> None:
            recorded_at_compilation.append(collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS))

        with patch.object(KernelBackend, "compiler", side_effect=at_compilation):
            orchestrator.execute(request.kernel())

        assert recorded_at_compilation == [[45]]
        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [45]
        assert host.queue_join_budgets == [45]
        (inference_request,) = host.requests
        assert inference_request.hold_budget == HoldBudget(
            effective_seconds=45, source=HoldBudgetSource.TEST, requested_seconds=45
        )


class TestMultiNodeHoldBudgetMinimum:
    """Before a multi-node capture can launch, inside the lease of its cores, every host it runs on checks a rendezvous
    port and every other host shows it reaches the root there. A multi-node request whose budget cannot fit that is
    rejected before compilation, naming the minimum, rather than failing or being retried until the acquisition
    deadline once it has queued for and locked every host's cores. A single-host request keeps the minimum of the
    shortest capture on one host."""

    @pytest.mark.parametrize("hold_budget_seconds", [15, 24, _GROUP_MINIMUM_SECONDS - 1])
    def test_budget_below_the_multi_node_minimum_fails_before_compilation(self, tmp_path, hold_budget_seconds) -> None:
        request = _Request(inference_args={"hold_budget_seconds": hold_budget_seconds})
        collector = _RecordingCollector()

        with pytest.raises(InferenceException) as failure:
            _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        message = str(failure.value)
        assert f"requested hold budget {hold_budget_seconds}s is below the minimum {_GROUP_MINIMUM_SECONDS}s" in message
        assert "check that every member reaches the rendezvous" in message
        assert isinstance(failure.value.__cause__, HoldBudgetError)
        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [-1.0]

    @pytest.mark.parametrize("hold_budget_seconds", [_GROUP_MINIMUM_SECONDS, 90])
    def test_budget_of_at_least_the_multi_node_minimum_is_compiled(self, tmp_path, hold_budget_seconds) -> None:
        request = _Request(inference_args={"hold_budget_seconds": hold_budget_seconds})
        collector = _RecordingCollector()

        _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [hold_budget_seconds]

    def test_a_single_host_request_may_hold_its_cores_for_less(self, tmp_path) -> None:
        request = _Request(collective_ranks=1, inference_args={"hold_budget_seconds": 15})
        collector = _RecordingCollector()

        _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [15]


class TestTraceModesWithoutHardware:
    @pytest.mark.parametrize("trace_mode", [TraceMode.CompileOnly, TraceMode.Simulator, TraceMode.TraceOnly])
    def test_request_is_compiled_without_the_hardware_checks(self, tmp_path, monkeypatch, trace_mode) -> None:
        """A trace mode that does not run the kernel on hardware compiles a multi-node request using every setting
        multi-node execution rejects, with a budget above the maximum and the removed lock-timeout variable set,
        without resolving any hold budget."""
        monkeypatch.setenv(REMOVED_LOCK_TIMEOUT_ENV_VAR, "900")
        request = _Request(
            trace_mode=trace_mode,
            perf_analysis_enabled=True,
            lnc_config=1,
            separation_pass_mode=SeparationPassMode.DEFAULT,
            enable_device_dump=True,
            validation_args=None,
            inference_args={
                "profile_all_ranks": True,
                "env_vars": dict(_ALL_PLACEMENT_RESERVED_ENV),
                "hold_budget_seconds": MAX_HOLD_BUDGET_SECONDS + 1,
            },
        )
        collector = _RecordingCollector()

        _execute_up_to_compilation(request.orchestrator(tmp_path, collector), request.kernel())

        assert collector.values(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS) == [-1.0]
