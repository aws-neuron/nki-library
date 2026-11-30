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
"""Unit tests for how the fetched-weight store of a test reaches the orchestrator and its kernel backend: the
``test_manager`` fixtures resolve the store the collected test is bound to, the orchestrator keeps its record, the
kernel backend checks the test against the store when ``execute`` admits it, before anything is changed, compiled or
timed, the inputs the backend hands to neuron-explorer name the store's files on the host instead of uploading them,
every host claimed for the test is checked for the store's files before the test joins the core queue, and local cleanup
leaves the generated inputs in place until the separation pass has used them."""

import contextlib
import importlib.util
import logging
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest

from test import conftest as repo_conftest
from test.unit.fake_clock import FakeClock
from test.unit.fetched_weights_fakes import (
    FakeItem,
    datapoints,
    default_store_weights,
    fake_s3_client,
    isolate_session,
    make_binding,
    make_record,
    manifest_dict,
    orchestrator_config,
)
from test.unit.kernel_backend_fakes import RecordingKernelBackendFactory, make_kernel_options, make_test_context
from test.unit.test_orchestrator_inference_request import _ExecutionHost, _plan
from test.utils import fetched_weights, pytest_plugin
from test.utils import metrics_collector as metrics_collector_module
from test.utils import test_orchestrator as orchestrator_module
from test.utils.backend import TestContext
from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    PerRankLazyGoldenGenerator,
    PerRankLazyInputGenerator,
    Platforms,
    TraceMode,
    ValidationArgs,
)
from test.utils.compilation import kernel_output_names
from test.utils.exceptions import FetchedWeightError, FetchedWeightMissing, InferenceException
from test.utils.fetched_weights import (
    FETCHED_WEIGHT_BINDING_KEY,
    BoundStore,
    FetchedWeightContractError,
    FetchedWeightRecord,
    clear_manifest_cache,
)
from test.utils.file_presence import ExpectedFile, FilePresenceReport
from test.utils.hold_budget import HoldBudget, HoldBudgetSource
from test.utils.host_management import Host, HostManager, SshHost, SshHostGroup
from test.utils.kernel_backend import KernelBackend
from test.utils.kernel_inputs import dump_kernel_inputs, format_kernel_input_args
from test.utils.kernel_options import KernelOptions
from test.utils.metrics_collector import IMetricsCollector, MetricName, MetricsCollector
from test.utils.profiler_utils import CaptureTimeout
from test.utils.test_orchestrator import Orchestrator

CONTAINER_SERVICE_ENDPOINT = "https://container-service.example.com"


@pytest.fixture(autouse=True)
def _isolated_resolution(monkeypatch):
    """Start every test with no cached manifest, no container-service backend and no option set by the environment."""
    isolate_session(monkeypatch)
    yield
    clear_manifest_cache()


class _DefaultS3:
    """Stands in for the default S3 client of ``fetched_weights``.

    The client serves the manifest of ``make_record()``. ``clients_created`` counts how often a client was asked for, so
    0 means S3 was not touched, and ``profiles`` lists the profile of each request (``None`` for the default
    credentials).
    """

    def __init__(self) -> None:
        self.clients_created = 0
        self.profiles: list[str | None] = []

    def __call__(self, profile: str | None = None) -> tuple[MagicMock, MagicMock]:
        self.clients_created += 1
        self.profiles.append(profile)
        return fake_s3_client(manifest_dict()), MagicMock(name="session")


@pytest.fixture(autouse=True)
def default_s3(monkeypatch) -> _DefaultS3:
    """Replace the default S3 client in every test, so that no test can reach the real S3."""
    s3 = _DefaultS3()
    monkeypatch.setattr(fetched_weights, "get_s3_client_and_session", s3)
    return s3


def _item(*, bound: bool) -> FakeItem:
    """A collected test that collection did, or did not, bind to the store of ``make_binding()``."""
    item = FakeItem()
    if bound:
        item.stash[FETCHED_WEIGHT_BINDING_KEY] = make_binding()
    return item


def _request(tmp_path: Path, item: FakeItem, **given_options: Any) -> pytest.FixtureRequest:
    """What a ``test_manager`` fixture reads from its request: the options, the test file and the collected test."""
    return cast(
        pytest.FixtureRequest,
        SimpleNamespace(
            config=orchestrator_config(tmp_path, **given_options), path=tmp_path / "test_kernel.py", node=item
        ),
    )


def _plugin_test_manager(request: pytest.FixtureRequest, collector: MetricsCollector) -> Any:
    fixture = pytest_plugin.test_manager._get_wrapped_function()
    return fixture(
        request=request,
        trace_mode=TraceMode.CompileOnly,
        host_manager=MagicMock(),
        collector=collector,
        perf_analysis_enabled=False,
        hw_profile_enabled=True,
    )


def _repo_test_manager(request: pytest.FixtureRequest, collector: MetricsCollector) -> Any:
    fixture = repo_conftest.test_manager._get_wrapped_function()
    return fixture(
        request=request,
        trace_mode=TraceMode.CompileOnly,
        host_manager=MagicMock(),
        collector=collector,
        emitter=MagicMock(),
        perf_analysis_enabled=False,
        hw_profile_enabled=True,
    )


_TEST_MANAGER_FIXTURES = pytest.mark.parametrize(
    "test_manager_fixture",
    [_plugin_test_manager, _repo_test_manager],
    ids=["plugin-fixture", "repo-fixture"],
)


class _BackendMade(Exception):
    """Raised by the stand-in for the container-service backend factory in place of the backend it would make."""


class _StubContainerService:
    """Stands in for the module of the container-service kernel backend, which needs a client library the unit tests
    avoid. Its factory notes the options and the endpoint it is made with, and the context and the kernel arguments of
    each backend it is asked for, and raises ``_BackendMade`` in place of that backend."""

    def __init__(self) -> None:
        self.factories: list[tuple[KernelOptions, str]] = []
        self.backends: list[tuple[TestContext, KernelArgs]] = []

    def dice_kernel_backend_factory(
        self, options: KernelOptions, *, dice_endpoint: str
    ) -> Callable[[TestContext, KernelArgs], Any]:
        self.factories.append((options, dice_endpoint))

        def make(context: TestContext, kernel_args: KernelArgs) -> Any:
            self.backends.append((context, kernel_args))
            raise _BackendMade

        return make


@pytest.fixture
def container_service_backend(monkeypatch) -> _StubContainerService:
    """Select the container-service backend, with its module replaced by a stub."""
    monkeypatch.setenv("DICE_ENDPOINT", CONTAINER_SERVICE_ENDPOINT)
    stub = _StubContainerService()
    module = ModuleType("test.utils.container_service_private")
    # Item assignment, because the type checker rejects attributes that ModuleType does not declare.
    module.__dict__["dice_kernel_backend_factory"] = stub.dice_kernel_backend_factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return stub


class TestStoreResolution:
    @pytest.mark.parametrize("bound", [False, True], ids=["unbound", "bound"])
    def test_a_bound_test_resolves_to_its_stores_record_and_an_unbound_one_to_none(self, bound: bool, default_s3):
        client = fake_s3_client(manifest_dict())
        collector = MetricsCollector()

        record = fetched_weights.resolve_fetched_weight(_item(bound=bound), collector, s3_client=client)

        assert record == (make_record() if bound else None)
        assert client.get_object.call_count == (1 if bound else 0), "only a bound test reads a manifest"
        assert default_s3.clients_created == 0, "the given client is used, and an unbound test needs none"
        assert collector.has_metric(MetricName.FETCHED_WEIGHT_MANIFEST_TIME) is bound
        assert MetricName.FETCHED_WEIGHT_ID not in collector.dimensions, "the orchestrator adds it when the test runs"

    def test_resolving_logs_the_store_and_its_host_directory(self, caplog):
        with caplog.at_level(logging.INFO, logger=fetched_weights.log.name):
            record = fetched_weights.resolve_fetched_weight(
                _item(bound=True), MetricsCollector(), s3_client=fake_s3_client(manifest_dict())
            )

        assert record is not None
        logged = [r.getMessage() for r in caplog.records if r.name == fetched_weights.log.name]
        assert any(record.label in line and record.host_dir in line for line in logged), logged

    @_TEST_MANAGER_FIXTURES
    @pytest.mark.parametrize("bound", [False, True], ids=["unbound", "bound"])
    def test_each_test_manager_fixture_gives_the_orchestrator_the_record_of_its_test(
        self, test_manager_fixture: Callable[..., Any], bound: bool, default_s3, tmp_path
    ):
        collector = MetricsCollector()

        orchestrator = test_manager_fixture(_request(tmp_path, _item(bound=bound)), collector)

        assert orchestrator.fetched_weight == (make_record() if bound else None)
        assert default_s3.clients_created == (1 if bound else 0)
        assert collector.has_metric(MetricName.FETCHED_WEIGHT_MANIFEST_TIME) is bound

    @_TEST_MANAGER_FIXTURES
    def test_each_test_manager_fixture_reads_the_manifest_with_the_aws_profile_of_the_session(
        self, test_manager_fixture: Callable[..., Any], default_s3, tmp_path
    ):
        request = _request(tmp_path, _item(bound=True), aws_profile="example-profile")

        orchestrator = test_manager_fixture(request, MetricsCollector())

        assert orchestrator.fetched_weight == make_record()
        assert default_s3.profiles == ["example-profile"]

    @pytest.mark.usefixtures("container_service_backend")
    def test_container_service_backend_rejects_a_bound_test(self, default_s3, tmp_path):
        request = _request(tmp_path, _item(bound=True))

        with pytest.raises(
            pytest.fail.Exception,
            match="^fetched weights are not supported by the container-service inference backend$",
        ):
            _repo_test_manager(request, MetricsCollector())

        assert default_s3.clients_created == 0

    def test_container_service_backend_still_serves_an_unbound_test(
        self, container_service_backend, default_s3, tmp_path
    ):
        orchestrator = _repo_test_manager(_request(tmp_path, _item(bound=False)), MetricsCollector())
        kernel_args = _kernel_args()

        # The stand-in factory raises in place of the container-service backend it would make for the test.
        with pytest.raises(_BackendMade):
            orchestrator.execute(kernel_args)

        assert type(orchestrator) is Orchestrator
        ((options, endpoint),) = container_service_backend.factories
        assert options == make_kernel_options(), "the options bind the test to no fetched-weight store"
        assert endpoint == CONTAINER_SERVICE_ENDPOINT
        ((_context, made_for),) = container_service_backend.backends
        assert made_for is kernel_args
        assert default_s3.clients_created == 0


# The kernel argument that the stored output of ``make_record()`` binds to.
WEIGHT = "w"


def _outputs() -> dict[str, np.ndarray]:
    """The output of the kernel under test, as a harness describes it to the compiler."""
    return {"out": np.zeros((2, 3), np.float32)}


def _output_spec() -> ValidationArgs:
    """What a harness passes for a test bound to a store: the output shapes and no golden generator."""
    return ValidationArgs(golden_output=LazyGoldenGenerator(output_ndarray=_outputs(), lazy_golden_generator=None))


class _AcceptAll(CustomValidator):
    def validate(self, inference_output: np.ndarray) -> bool:
        return True


# Each case builds a golden that compares the outputs of the kernel with other values.
COMPARING_GOLDENS = [
    pytest.param(
        lambda: LazyGoldenGenerator(output_ndarray=_outputs(), lazy_golden_generator=_outputs),
        id="golden-generator",
    ),
    pytest.param(
        lambda: PerRankLazyGoldenGenerator(generator=lambda *, rank_id: _outputs(), output_keys=["out"]),
        id="per-rank-golden",
    ),
    pytest.param(
        lambda: {"out": CustomValidatorWithOutputTensorData(validator=_AcceptAll, output_ndarray=_outputs()["out"])},
        id="custom-validators",
    ),
]


def _kernel(*args: Any, **kwargs: Any) -> None:
    """The kernel under test, which these tests never run."""


def _kernel_args(
    kernel_input: dict[str, Any] | PerRankLazyInputGenerator | None = None,
    validation_args: ValidationArgs | None = None,
    *,
    collective_ranks: int = 1,
    **compiler_options: Any,
) -> KernelArgs:
    """The arguments of a test that matches the store of ``make_record()``.

    Unless told otherwise the test passes the one weight argument that the store's output binds to, and validates
    nothing. ``compiler_options`` are given to the ``CompilerArgs`` of the test, which targets TRN2.
    """
    return KernelArgs(
        kernel_func=_kernel,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, **compiler_options),
        kernel_input={WEIGHT: default_store_weights()} if kernel_input is None else kernel_input,
        validation_args=validation_args,
        inference_args=InferenceArgs(collective_ranks=collective_ranks),
    )


class _Collector(MetricsCollector):
    """A metrics collector that notes whether the clock of the test was started."""

    clock_started = False

    def start_test(self) -> None:
        self.clock_started = True
        super().start_test()


def _orchestrator(
    tmp_path: Path,
    record: FetchedWeightRecord | None,
    collector: IMetricsCollector | None = None,
    trace_mode: TraceMode = TraceMode.CompileOnly,
    made: list[KernelBackend] | None = None,
) -> Orchestrator[KernelArgs]:
    """A real orchestrator for a test bound to the store of ``record``, or to no store, writing under ``tmp_path``, as
    ``make_test_manager`` binds it: through the kernel options, and for the test's framework. The kernel backends it
    makes are kept in ``made``, when given."""
    return Orchestrator(
        orchestrator_config(tmp_path),
        trace_mode,
        cast(HostManager, MagicMock()),
        _Collector() if collector is None else collector,
        RecordingKernelBackendFactory(make_kernel_options(fetched_weight=record), [] if made is None else made),
        fetched_weight=record,
    )


@pytest.fixture
def compilations(monkeypatch) -> list[list[str] | None]:
    """The output names of each compilation that an orchestrator starts, in order, as the compiler names the outputs of
    the kernel it is given. No compilation really runs."""
    started: list[list[str] | None] = []

    def record_compilation(self: KernelBackend) -> None:
        started.append(kernel_output_names(self.request))

    monkeypatch.setattr(KernelBackend, "compiler", record_compilation)
    return started


def _problems(orchestrator: Orchestrator[KernelArgs], kernel_args: KernelArgs) -> list[str]:
    """Run the test, which must fail with a ``FetchedWeightModeError`` that names its store, and list the problems."""
    with pytest.raises(fetched_weights.FetchedWeightModeError) as raised:
        orchestrator.execute(kernel_args)
    header, *problems = str(raised.value).split("\n  - ")
    record = orchestrator.fetched_weight
    assert record is not None
    assert record.label in header
    return problems


class TestPreflight:
    """The check that the kernel backend makes of a bound test when ``Orchestrator.execute`` admits it, before anything
    is changed, compiled or timed.

    Each test runs a real orchestrator in the compile-only mode, where ``execute`` returns after the compilation, which
    is replaced by a recorder.
    """

    @pytest.mark.parametrize(
        "validation_args, output_names",
        [
            pytest.param(_output_spec(), ["out"], id="output-shapes-without-a-golden"),
            pytest.param(None, None, id="no-validation"),
        ],
    )
    def test_a_matching_test_binds_the_store_and_goes_on_to_compile(
        self, validation_args, output_names, compilations, tmp_path
    ):
        record = make_record()
        made: list[KernelBackend] = []
        orchestrator = _orchestrator(tmp_path, record, made=made)

        orchestrator.execute(_kernel_args(validation_args=validation_args))

        (backend,) = made
        assert backend._bound_store == BoundStore(record, 1)
        assert compilations == [output_names]

    def test_a_test_with_no_store_is_not_checked(self, compilations, tmp_path):
        collector = _Collector()
        made: list[KernelBackend] = []
        orchestrator = _orchestrator(tmp_path, None, collector, made=made)
        # Everything that a store rejects: no argument for it to bind to, birsim dumps, and a golden to compare with.
        golden = LazyGoldenGenerator(output_ndarray=_outputs(), lazy_golden_generator=_outputs)
        kernel_args = _kernel_args({}, ValidationArgs(golden_output=golden), enable_birsim=True)

        orchestrator.execute(kernel_args)

        (backend,) = made
        assert compilations == [["out"]]
        assert backend._bound_store is None
        assert MetricName.FETCHED_WEIGHT_ID not in collector.dimensions

    def test_a_per_rank_input_binds_a_store_with_a_piece_for_each_collective_rank(self, compilations, tmp_path):
        record = make_record(rank_count=4)
        made: list[KernelBackend] = []
        orchestrator = _orchestrator(tmp_path, record, made=made)
        kernel_input = PerRankLazyInputGenerator(generator=lambda *, rank_id: {WEIGHT: default_store_weights()})

        orchestrator.execute(_kernel_args(kernel_input, collective_ranks=4))

        (backend,) = made
        assert backend._bound_store == BoundStore(record, 4)

    def test_a_plain_input_counts_as_one_rank_however_many_collective_ranks_the_test_has(self, compilations, tmp_path):
        record = make_record()
        made: list[KernelBackend] = []
        orchestrator = _orchestrator(tmp_path, record, made=made)

        orchestrator.execute(_kernel_args(collective_ranks=2))

        (backend,) = made
        assert backend._bound_store == BoundStore(record, 1)

    def test_a_contract_mismatch_stops_the_test_before_it_is_timed_or_compiled(self, compilations, tmp_path):
        record = make_record()
        collector = _Collector()
        orchestrator = _orchestrator(tmp_path, record, collector)
        float_weights = {WEIGHT: np.zeros((2, 3), np.float32)}

        with pytest.raises(FetchedWeightContractError, match="float32") as raised:
            orchestrator.execute(_kernel_args(float_weights, _output_spec()))

        assert record.label in str(raised.value)
        assert compilations == []
        assert not collector.clock_started
        assert list(tmp_path.iterdir()) == [], "no output directory"
        assert collector.dimensions[MetricName.FETCHED_WEIGHT_ID] == record.store_id

    @pytest.mark.parametrize("make_golden", COMPARING_GOLDENS)
    def test_a_test_that_compares_outputs_is_rejected(self, make_golden, compilations, tmp_path):
        orchestrator = _orchestrator(tmp_path, make_record())
        kernel_args = _kernel_args(validation_args=ValidationArgs(golden_output=make_golden()))

        problems = _problems(orchestrator, kernel_args)

        assert len(problems) == 1
        assert "validation_args" in problems[0]
        assert compilations == []

    @pytest.mark.parametrize(
        "compiler_options",
        [
            pytest.param({"enable_birsim": True}, id="enable_birsim"),
            pytest.param({"additional_cmd_args": ["--enable-birsim"]}, id="compiler-argument"),
        ],
    )
    def test_birsim_dumps_are_rejected(self, compiler_options, compilations, tmp_path):
        orchestrator = _orchestrator(tmp_path, make_record())

        problems = _problems(orchestrator, _kernel_args(**compiler_options))

        assert len(problems) == 1
        assert "birsim" in problems[0]
        assert compilations == []

    def test_a_compiler_argument_that_turns_birsim_off_is_not_a_birsim_request(self, compilations, tmp_path):
        orchestrator = _orchestrator(tmp_path, make_record())

        orchestrator.execute(_kernel_args(additional_cmd_args=["--enable-birsim=false"]))

        assert compilations == [None]

    @pytest.mark.parametrize("trace_mode", [TraceMode.Simulator, TraceMode.Debugger], ids=lambda mode: mode.value)
    def test_the_simulator_and_debugger_modes_are_rejected(self, trace_mode, compilations, tmp_path, monkeypatch):
        monkeypatch.setenv("PYTHONBREAKPOINT", "unchanged")
        orchestrator = _orchestrator(tmp_path, make_record(), trace_mode=trace_mode)
        kernel_args = _kernel_args(validation_args=_output_spec())

        problems = _problems(orchestrator, kernel_args)

        assert len(problems) == 1
        assert trace_mode.value in problems[0]
        assert compilations == []
        # Only the debugger mode's own setup changes these, and it comes after the check.
        assert os.environ["PYTHONBREAKPOINT"] == "unchanged"
        assert not kernel_args.compiler_input.enable_device_dump

    def test_every_problem_of_the_test_is_reported_together_and_its_arguments_are_not_checked(
        self, compilations, tmp_path
    ):
        orchestrator = _orchestrator(tmp_path, make_record(rank_count=2), trace_mode=TraceMode.Simulator)
        # The arguments match no store output either, and are not checked because the test is rejected for more.
        kernel_input = PerRankLazyInputGenerator(
            generator=lambda *, rank_id: {}, input_artifacts_directory="/earlier/profile"
        )
        golden = PerRankLazyGoldenGenerator(generator=lambda *, rank_id: _outputs(), output_keys=["out"])
        kernel_args = _kernel_args(
            kernel_input, ValidationArgs(golden_output=golden), collective_ranks=2, enable_birsim=True
        )

        problems = _problems(orchestrator, kernel_args)

        assert len(problems) == 4
        for fragment in ("simulation", "birsim", "input_artifacts_directory", "validation_args"):
            assert sum(fragment in problem for problem in problems) == 1, fragment
        assert compilations == []


# The argument that the framework writes and uploads in the tests below, next to the stored ``WEIGHT``.
INPUT = "x"


def _inputs(rank: int = 0) -> dict[str, Any]:
    """The arguments of a test with one input from the framework and one weight from the store of ``make_record()``.

    The input holds the number of its rank, so that the ranks of a collective test differ.
    """
    return {INPUT: np.full((4,), rank, np.float32), WEIGHT: default_store_weights()}


def _store_file(record: FetchedWeightRecord, rank: int = 0) -> str:
    """The path on a host of the file that holds ``WEIGHT`` for ``rank`` in the store of ``make_record()``."""
    return f"{record.host_dir}/rank{rank:03d}/{WEIGHT}.bin"


# The hold budget of a test that declares none.
DEFAULT_HOLD_BUDGET = HoldBudget(effective_seconds=60, source=HoldBudgetSource.DEFAULT, requested_seconds=None)


def _hardware_command(backend: KernelBackend, input_file_paths: dict[str, str], artifacts_dir: str) -> str:
    """The capture command that the kernel test ``backend`` has an inference host run for the inputs
    ``input_file_paths``, from the artifact directory ``artifacts_dir``.

    The test hands the host one inference request, with its hold budget, and a rendering of the capture. The host
    renders the capture for the launch plan of its locked cores, here a plan that fills the default hold budget.
    """
    host = _ExecutionHost(artifact_dir="unused")
    backend._run_profiler_on_host(
        cast(Host, host),
        input_file_paths,
        backend.context.collector,
        artifacts_dir=artifacts_dir,
        hold_budget=DEFAULT_HOLD_BUDGET,
    )
    ((request, render_member),) = host.inferences
    assert request.hold_budget == DEFAULT_HOLD_BUDGET
    return render_member(_plan(CaptureTimeout.within(DEFAULT_HOLD_BUDGET.effective_seconds)))


class TestInputsAndArguments:
    """The inputs that a kernel test gives neuron-explorer when it is bound to a store.

    The arguments that the framework generates are written to the artifact directory, which is uploaded, and the command
    names their files by file name. The arguments that the store supplies are not written: the command names the
    absolute path of the store's file on the host. Each test writes the inputs and formats their arguments as the kernel
    backend does once the checks against the store have passed, then looks at the files written and at what the host is
    asked to run.
    """

    @staticmethod
    def _bound(
        tmp_path: Path, kernel_args: KernelArgs, rank_count: int = 1
    ) -> tuple[KernelBackend, FetchedWeightRecord]:
        """The test of ``kernel_args``, writing to ``tmp_path/test`` and holding the store of
        ``make_record(rank_count=rank_count)`` as ``execute`` leaves it."""
        record = make_record(rank_count=rank_count)
        context = make_test_context(tmp_path / "test")
        backend = KernelBackend(context, kernel_args, make_kernel_options(fetched_weight=record))
        backend._bound_store = BoundStore(record, rank_count)
        return backend, record

    def test_single_core_arguments_mix_host_and_uploaded_paths(self, tmp_path):
        work = tmp_path / "work"
        kernel_args = _kernel_args(_inputs())
        backend, record = self._bound(tmp_path, kernel_args)

        paths = dump_kernel_inputs(str(work), kernel_args, backend._bound_store)
        arguments = format_kernel_input_args(kernel_args, paths)

        assert os.listdir(work) == ["inp-x-000.bin"], "the stand-in for the weight is not written"
        assert paths == {INPUT: str(work / "inp-x-000.bin"), WEIGHT: _store_file(record)}
        assert arguments == f"x inp-x-000.bin w {_store_file(record)}"

    def test_per_rank_file_uses_each_ranks_host_path(self, tmp_path):
        work = tmp_path / "work"
        kernel_input = PerRankLazyInputGenerator(generator=lambda *, rank_id: _inputs(rank_id))
        kernel_args = _kernel_args(kernel_input, collective_ranks=2)
        backend, record = self._bound(tmp_path, kernel_args, rank_count=2)

        paths = dump_kernel_inputs(str(work), kernel_args, backend._bound_store)
        arguments = format_kernel_input_args(kernel_args, paths)

        assert arguments == "--multi-input 2rank_inputs.txt"
        assert sorted(os.listdir(work)) == ["2rank_inputs.txt", "inp-x-rank0.bin", "inp-x-rank1.bin"]
        assert (work / "2rank_inputs.txt").read_text() == (
            f"x inp-x-rank0.bin w {_store_file(record, 0)}\nx inp-x-rank1.bin w {_store_file(record, 1)}\n"
        )

    def test_without_store_dump_and_arguments_are_unchanged(self, tmp_path):
        work = tmp_path / "work"
        kernel_args = _kernel_args(_inputs())

        paths = dump_kernel_inputs(str(work), kernel_args, bound_store=None)

        assert sorted(os.listdir(work)) == ["inp-w-000.bin", "inp-x-000.bin"]
        assert paths == {INPUT: str(work / "inp-x-000.bin"), WEIGHT: str(work / "inp-w-000.bin")}
        arguments = format_kernel_input_args(kernel_args, paths)
        assert arguments == "x inp-x-000.bin w inp-w-000.bin"

    def test_without_store_per_rank_dump_and_file_are_unchanged(self, tmp_path):
        work = tmp_path / "work"
        kernel_input = PerRankLazyInputGenerator(generator=lambda *, rank_id: _inputs(rank_id))

        paths = dump_kernel_inputs(str(work), _kernel_args(kernel_input, collective_ranks=2), bound_store=None)

        assert paths == {"--multi-input": "2rank_inputs.txt"}
        assert sorted(os.listdir(work)) == [
            "2rank_inputs.txt",
            "inp-w-rank0.bin",
            "inp-w-rank1.bin",
            "inp-x-rank0.bin",
            "inp-x-rank1.bin",
        ]
        assert (work / "2rank_inputs.txt").read_text() == (
            "x inp-x-rank0.bin w inp-w-rank0.bin\nx inp-x-rank1.bin w inp-w-rank1.bin\n"
        )

    def test_host_paths_survive_a_changed_artifact_directory(self, tmp_path):
        kernel_args = _kernel_args(_inputs())
        backend, record = self._bound(tmp_path, kernel_args)
        paths = dump_kernel_inputs(str(tmp_path / "test"), kernel_args, backend._bound_store)

        # The single-compile separation pass runs the same inputs on the host again from a sibling directory.
        command = _hardware_command(backend, paths, str(tmp_path / "test_separated"))

        assert f"x inp-x-000.bin w {_store_file(record)}" in command


# The name under which the kernel backend imports the module of the separation pass. The import is relative to the
# package that the backend's module, like the orchestrator's, was loaded as, which is not always ``test.utils``.
SEPARATION_MODULE = importlib.util.resolve_name(".single_compile_separation_private", orchestrator_module.__package__)


@pytest.fixture
def separation_pass(monkeypatch) -> list[list[str]]:
    """Replace the module of the separation pass with one whose pass notes the input files it finds when it is called.

    The list that the fixture returns gets one note per call: the names of the ``*.bin`` files that the test's output
    directory holds at that moment.
    """
    notes: list[list[str]] = []

    def run_pass(backend: KernelBackend, input_file_paths: dict[str, str]) -> None:
        directory = Path(backend.context.output_directory)
        notes.append(sorted(file.name for file in directory.glob("*.bin")))

    module = ModuleType(SEPARATION_MODULE)
    # Item assignment, because the type checker rejects attributes that ModuleType does not declare.
    module.__dict__["run_single_compile_separation_pass"] = run_pass
    monkeypatch.setitem(sys.modules, SEPARATION_MODULE, module)
    return notes


class TestSeparationPassInputs:
    """What ``execute`` leaves of the generated inputs for the separation pass when local cleanup is on.

    The pass copies the inputs into a sibling directory and runs them again from there, so they must still be in the
    artifact directory when it starts. Each test runs a real orchestrator in the compile-and-infer-and-separate mode for
    a test bound to a store, with an inference that does nothing, and looks at the ``*.bin`` files of the artifact
    directory.
    """

    @staticmethod
    def _execute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Run the test with local cleanup on, and return its artifact directory."""
        orchestrator = _orchestrator(tmp_path, make_record(), trace_mode=TraceMode.CompileAndInferAndSeparate)
        orchestrator.fs_config.force_local_cleanup = True
        monkeypatch.setattr(KernelBackend, "infer", lambda self, input_file_paths: None)

        orchestrator.execute(_kernel_args(_inputs()))

        return Path(orchestrator.get_test_artifact_output_path())

    def test_force_local_cleanup_keeps_generated_inputs_until_the_separation_pass_has_run(
        self, separation_pass, compilations, tmp_path, monkeypatch
    ):
        directory = self._execute(tmp_path, monkeypatch)

        assert separation_pass == [["inp-x-000.bin"]], "the weights are not written, the other input is"
        assert list(directory.glob("*.bin")) == [], "the inputs are freed once the pass has run"

    def test_force_local_cleanup_frees_the_inputs_when_there_is_no_separation_pass_to_run(
        self, compilations, tmp_path, monkeypatch
    ):
        # A module that is None in sys.modules fails to import, as one that is not installed does.
        monkeypatch.setitem(sys.modules, SEPARATION_MODULE, None)

        directory = self._execute(tmp_path, monkeypatch)

        assert list(directory.glob("*.bin")) == []


class _StopAtQueueJoin(Exception):
    """Raised by the fake queue join, which ends a run before anything is uploaded."""


def _node(
    alias: str,
    log: list[tuple[Any, ...]],
    files: FilePresenceReport | Exception | None = None,
    on_check: Callable[[], None] | None = None,
) -> SshHost:
    """A 128-core node that notes in ``log`` its architecture check and the files its file check is asked for.

    The file check first calls ``on_check``, if given. It then raises ``files`` when that is an exception and otherwise
    reports it, with no findings when it is ``None``. As an execution target of its own, the node spans only itself.
    """
    node = create_autospec(SshHost, instance=True)
    node.get_host_id.return_value = alias
    # An autospecced property is an empty mock, which a loop over the hosts of the target would find empty.
    node.hosts = (node,)

    def get_neuron_device_info() -> list[SimpleNamespace]:
        log.append(("arch", alias))
        return [SimpleNamespace(nc_count=8) for _ in range(16)]

    def check_files(expected: Sequence[ExpectedFile]) -> FilePresenceReport:
        log.append(("files", alias, tuple(expected)))
        if on_check is not None:
            on_check()
        if isinstance(files, Exception):
            raise files
        return FilePresenceReport() if files is None else files

    node.get_neuron_device_info.side_effect = get_neuron_device_info
    node.check_files.side_effect = check_files
    return node


def _ending_at_queue_join(target: Host, log: list[tuple[Any, ...]]) -> Host:
    """Make the queue join of ``target`` note itself in ``log`` and raise ``_StopAtQueueJoin``, which ends the run."""

    def join(**_kwargs: Any) -> None:
        log.append(("join", target.get_host_id()))
        raise _StopAtQueueJoin

    target.soft_join_queue = MagicMock(side_effect=join)
    return target


@contextlib.contextmanager
def _rotating_on_missing_store(target: Host) -> Iterator[Host]:
    """A claim as the retry loop yields it: a host that lacks the store ends the attempt, and another claim follows."""
    try:
        yield target
    except FetchedWeightMissing:
        pass


def _steps(log: list[tuple[Any, ...]]) -> list[str]:
    """The kinds of the steps in ``log``, in order."""
    return [step[0] for step in log]


def _infer(
    tmp_path: Path,
    attempts: Sequence[AbstractContextManager[Host]],
    store: BoundStore | None,
    collector: IMetricsCollector | None = None,
) -> BaseException | None:
    """Run ``KernelBackend.infer`` for a test bound to ``store``, handing it the host ``attempts`` in order.

    An attempt is what the host manager yields for one claim: a context manager of the claimed host. The run must end
    with an ``InferenceException``, as it does when a fake queue join raises. Returns its cause.
    """
    collector = _Collector() if collector is None else collector

    def assignments(**_kwargs: Any) -> Iterator[AbstractContextManager[Host]]:
        yield from attempts

    host_manager = cast(HostManager, SimpleNamespace(get_host_assignment_with_retry=assignments))
    context = make_test_context(tmp_path / "test", collector=collector, host_manager=host_manager)
    options = make_kernel_options(fetched_weight=None if store is None else store.record)
    backend = KernelBackend(context, _kernel_args(logical_nc_config=1), options)
    backend._bound_store = store

    with pytest.raises(InferenceException) as raised:
        backend.infer({})
    return raised.value.__cause__


class TestPresenceStep:
    """The check, in ``KernelBackend.infer``, that each host the test is given holds the files of its store.

    The hosts are fakes that note their steps in a log. The run ends at the fake queue join, which comes after the
    architecture check. A host that lacks files is reported by a ``FetchedWeightMissing`` that leaves the attempt, as
    the retry loop needs it to, and the host manager then rotates to another host.
    """

    @staticmethod
    def _store() -> BoundStore:
        """The store of ``make_record()``, bound to a test on one rank."""
        return BoundStore(make_record(), 1)

    def test_check_runs_before_arch_and_queue_join(self, tmp_path):
        log: list[tuple[Any, ...]] = []
        store = self._store()
        target = _ending_at_queue_join(SshHostGroup(members=(_node("m0", log), _node("m1", log))), log)

        cause = _infer(tmp_path, [contextlib.nullcontext(target)], store)

        assert isinstance(cause, _StopAtQueueJoin)
        expected = store.expected_files()
        assert log == [
            ("files", "m0", expected),
            ("files", "m1", expected),
            ("arch", "m0"),
            ("arch", "m1"),
            ("join", "m0"),
        ], "every node is checked for the files of the store first, then for its architecture"

    def test_group_member_lacking_the_store_raises_the_signal(self, tmp_path):
        log: list[tuple[Any, ...]] = []
        store = self._store()
        path = _store_file(store.record)
        missing = FilePresenceReport(missing=(path,))
        wrong_size = FilePresenceReport(wrong_size=((path, 1000, 999),))
        nodes = (_node("m0", log), _node("m1", log, missing), _node("m2", log, wrong_size))
        target = _ending_at_queue_join(SshHostGroup(members=nodes), log)

        cause = _infer(tmp_path, [contextlib.nullcontext(target)], store)

        assert isinstance(cause, FetchedWeightMissing)
        assert cause.store_label == store.record.label
        assert cause.reports == {"m1": missing, "m2": wrong_size}, "the node that holds the store is not reported"
        assert "join" not in _steps(log), "a target that lacks the store never joins the core queue"

    def test_transport_error_is_tagged_with_the_member(self, tmp_path):
        log: list[tuple[Any, ...]] = []
        unreachable = ConnectionError("[m1] file-presence check failed")
        target = _ending_at_queue_join(SshHostGroup(members=(_node("m0", log), _node("m1", log, unreachable))), log)

        cause = _infer(tmp_path, [contextlib.nullcontext(target)], self._store())

        assert cause is unreachable
        assert getattr(cause, "failed_host_id", None) == "m1", "the member that failed is blamed, not the primary"
        assert "join" not in _steps(log)

    def test_a_member_that_cannot_be_checked_after_one_that_lacks_the_store_is_blamed_and_the_findings_are_logged(
        self, tmp_path, caplog
    ):
        log: list[tuple[Any, ...]] = []
        store = self._store()
        missing = FilePresenceReport(missing=(_store_file(store.record),))
        unreachable = ConnectionError("[m1] file-presence check failed")
        nodes = (_node("m0", log, missing), _node("m1", log, unreachable), _node("m2", log))
        target = _ending_at_queue_join(SshHostGroup(members=nodes), log)

        with caplog.at_level(logging.WARNING):
            cause = _infer(tmp_path, [contextlib.nullcontext(target)], store)

        assert cause is unreachable
        assert getattr(cause, "failed_host_id", None) == "m1", "the member that failed is blamed"
        assert [step[1] for step in log if step[0] == "files"] == ["m0", "m1"], "the check ends at the failed member"
        # Only the error reaches the retry loop, so the findings of the member that lacks the store are logged.
        findings = [m for m in (r.getMessage() for r in caplog.records) if store.record.label in m]
        assert len(findings) == 1, f"the findings are logged once, not {len(findings)} times"
        assert f"m0: {missing.describe()}" in findings[0]

    def test_a_malformed_answer_ends_the_attempt_with_an_error_naming_the_host(self, tmp_path):
        log: list[tuple[Any, ...]] = []
        # The error that a host raises when its answer is not a report.
        with pytest.raises(FetchedWeightError) as answer:
            FilePresenceReport.from_raw(["not", "a", "report"])
        malformed = answer.value
        target = _ending_at_queue_join(SshHostGroup(members=(_node("m0", log), _node("m1", log, malformed))), log)

        cause = _infer(tmp_path, [contextlib.nullcontext(target)], self._store())

        assert isinstance(cause, FetchedWeightError)
        assert str(cause) == f"[m1] {malformed}", "the answer is told apart from the host that gave it"
        assert getattr(cause, "failed_host_id", None) == "m1"
        assert _steps(log) == ["files", "files"], "the attempt ends at the second member, before any architecture check"

    def test_a_passing_check_logs_the_host_the_file_count_and_the_time(self, tmp_path, monkeypatch, caplog):
        clock = FakeClock()
        monkeypatch.setattr(sys.modules[KernelBackend.__module__], "time", clock)
        log: list[tuple[Any, ...]] = []
        store = BoundStore(make_record(rank_count=3), 3)
        nodes = (
            _node("m0", log, on_check=lambda: clock.advance(1.5)),
            _node("m1", log, on_check=lambda: clock.advance(2.25)),
        )
        target = _ending_at_queue_join(SshHostGroup(members=nodes), log)

        with caplog.at_level(logging.INFO):
            _infer(tmp_path, [contextlib.nullcontext(target)], store)

        files = len(store.expected_files())
        assert files == 4, "the manifest and the file of each rank"
        lines = [m for m in (r.getMessage() for r in caplog.records) if store.record.label in m]
        assert len(lines) == 2, "one line for each host"
        for line, host, seconds in zip(lines, ("m0", "m1"), ("1.50 s", "2.25 s"), strict=True):
            assert host in line and f"{files} files" in line and seconds in line, line

    def test_no_check_without_a_bound_store(self, tmp_path):
        log: list[tuple[Any, ...]] = []
        collector = _Collector()
        # A host that would be found lacking files, if it were asked.
        host = _ending_at_queue_join(_node("h0", log, FilePresenceReport(missing=("/data/weights/other",))), log)

        cause = _infer(tmp_path, [contextlib.nullcontext(host)], None, collector)

        assert isinstance(cause, _StopAtQueueJoin)
        assert _steps(log) == ["arch", "join"]
        assert not collector.has_metric(MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME)

    def test_presence_time_is_summed_and_recorded_once(self, tmp_path, monkeypatch):
        clock = FakeClock()
        monkeypatch.setattr(sys.modules[KernelBackend.__module__], "time", clock)
        monkeypatch.setattr(metrics_collector_module, "time", clock)
        log: list[tuple[Any, ...]] = []
        collector = _Collector()
        store = self._store()
        lacking = _node("h0", log, FilePresenceReport(missing=(_store_file(store.record),)), lambda: clock.advance(2.0))
        holding = _node("h1", log, on_check=lambda: clock.advance(3.0))
        attempts = [
            _rotating_on_missing_store(lacking),
            _rotating_on_missing_store(_ending_at_queue_join(holding, log)),
        ]

        cause = _infer(tmp_path, attempts, store, collector)

        assert isinstance(cause, _StopAtQueueJoin)
        assert _steps(log) == ["files", "files", "arch", "join"], "the first host was rotated away from at once"
        assert datapoints(collector, MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME) == [5.0]

    def test_missing_phase_metrics_include_both_timers(self, tmp_path):
        collector = _Collector()

        _orchestrator(tmp_path, None, collector)._record_missing_phase_metrics(collector)

        assert collector.get_metric(MetricName.FETCHED_WEIGHT_MANIFEST_TIME) == -1.0
        assert collector.get_metric(MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME) == -1.0
