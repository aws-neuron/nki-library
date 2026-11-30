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
"""How a kernel test runs on hardware across the hosts of a multi-node deployment.

A test whose world spans a four-host group runs one capture per host. Once the group is claimed,
``KernelBackend.infer`` splits the test's inputs among its members: member k runs the k-th consecutive run of
global ranks, from a manifest of its own when the test has per-rank inputs, and its host is sent only the files those
ranks need. The group then gets one inference request whose member k runs those ranks as its part of the world. Only
global rank 0, the first worker of member 0, is profiled, so member 0 alone collects a trace and processes it once the
cores are released. Each member's capture is rendered by ``ProfilerCommands`` from the launch plan the group fixes once
that member's cores are committed. Afterwards the outputs in every rank's output directory are renamed to their Python
names for every saved execution, and validation compares every rank against a golden of its own.

The group here is a stand-in that records what the test asks of it. Its members are real ``SshHost``s that
answer only the neuron-ls query of the per-node architecture check, and it renders each member's capture from a launch
plan of its own instead of locking cores. The input dump, manifest slicing, payload selection, ``ProfilerCommands``,
the request model, the output rename and the validator run for real.
"""

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest

import test.unit.test_host_management as thm
from test.unit.kernel_backend_fakes import make_kernel_options, make_test_context
from test.utils.backend import TestContext
from test.utils.bir_neff_cache import CachedCompiledKernel
from test.utils.common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    PerRankLazyGoldenGenerator,
    PerRankLazyInputGenerator,
    Platforms,
    ValidationArgs,
)
from test.utils.compilation import kernel_output_names
from test.utils.core_lock import client as core_lock_client
from test.utils.core_lock.manager import LeaseBudget
from test.utils.exceptions import InferenceException, ValidationException
from test.utils.host_io import UploadSelection
from test.utils.host_management import HostManager, SshHostGroup
from test.utils.host_state import ClaimedDeployment, ClaimedMember
from test.utils.inference_execution import InferenceExecutionRequest, MemberExecutionSpec, MemberLaunchPlan
from test.utils.kernel_backend import KernelBackend
from test.utils.kernel_inputs import dump_kernel_inputs
from test.utils.kernel_options import KernelOptions
from test.utils.metrics_collector import IMetricsCollector, MetricName, MetricsCollector
from test.utils.profiler_utils import (
    NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB,
    NEURON_RT_INSTR_FETCH_ON_H2D,
    NEURON_RT_ULTRASERVER_MODE,
    CaptureTimeout,
)

_ALIASES = ("node-a", "node-b", "node-c", "node-d")
_LNC = 2
# 64 logical cores at LNC2 take all 128 physical cores of a host, so the 256-rank world takes every core of the group.
_MEMBER_RANKS = 64
_WORLD = len(_ALIASES) * _MEMBER_RANKS
# A trn2 host's neuron-ls report: 16 devices of 4 NeuronCores, a core count the per-node architecture check accepts.
_TRN2_REPORT = thm._neuron_ls_stdout(num_devices=16)
# The kernel's second output, `x_out`, is written in place over its input `x`, so the compiled kernel names it `x`.
_OUTPUT_ALIASES = {1: "x"}
# Output names of the compiled kernel, as each rank's output directory holds them.
_NEFF_OUTPUTS = ("out", "x")
_UCODE = "libucode.so"
# Member k's lock expires at host-clock second _LOCK_EXPIRY + k: each member's lock expires at a second of its own.
_LOCK_EXPIRY = 1_700_000_158
# Post-lock processing of member 0's trace of global rank 0, with its output appended to the member's capture log.
_POST_LOCK_COMMAND = (
    "( (echo '===== SHOW-SESSION RUN 0 (profile_rank_0.ntff) =====' && "
    "TIMEFORMAT='NEURON_PROFILE_SHOW_TIME_RUN_0: %R'; time neuron-explorer show-session -s profile_rank_0.ntff "
    "--show-errors -j > show_session_0.json) && "
    "(TIMEFORMAT='PROFILE_PARQUET_GENERATION_TIME_RUN_0: %R'; time neuron-explorer view -n file.neff "
    "-s profile_rank_0.ntff --output-format=parquet --output-file=profiler_db_full --ingest-only"
    " && mkdir -p profiler_db"
    " && find -L profiler_db_full -maxdepth 1 -regextype posix-extended -type f"
    " -regex '.*/Summary(_[0-9]+)?[.]parquet' -exec cp -t profiler_db -- {} +) ) 2>&1 | tee -a log-infer.txt"
)
_EXPECTED = np.arange(4, dtype=np.float32)


@pytest.fixture(autouse=True)
def _environment(monkeypatch) -> None:
    """Every test runs without the runtime settings the kernel backend forwards from its own environment, so the
    rendered captures depend on the test alone."""
    monkeypatch.delenv(NEURON_RT_DBG_SEQ_IRAM_BLOCK_SIZES_KB, raising=False)
    monkeypatch.delenv(NEURON_RT_INSTR_FETCH_ON_H2D, raising=False)


def _ranks_of(member: int) -> range:
    """Global ranks member ``member`` runs."""
    return range(member * _MEMBER_RANKS, (member + 1) * _MEMBER_RANKS)


def _tensor_name(rank: int) -> str:
    """File holding rank ``rank``'s own input ``x``."""
    return f"inp-x-rank{rank}.bin"


def _member_manifest(member: int) -> str:
    """The manifest member ``member`` reads: row j lists the input of its worker j, global rank ``64 * member + j``, by
    the name its file has in the member's working directory."""
    return "".join(f"x {_tensor_name(rank)}\n" for rank in _ranks_of(member))


def _saved_outputs(member: int) -> list[str]:
    """Every output member ``member``'s capture saves, by its path in the member's working directory, in rank order."""
    return [f"output_worker_{rank}/{name}" for rank in _ranks_of(member) for name in _NEFF_OUTPUTS]


def _reported_outputs(member: int) -> str:
    """The outputs member ``member``'s capture reports saving, as the explorer prints them."""
    return "".join(f'saved output "{path.split("/")[1]}" as "{path}"\n' for path in _saved_outputs(member))


def _launch_plan(member: MemberExecutionSpec, host_id: str) -> MemberLaunchPlan:
    """A launch plan for ``member`` on ``host_id``, as the group fixes one once the member's cores are committed: its
    ranks on cores of its own host, rooted at member 0's host, under a 53 s deadline that the member cuts, as its capture
    starts, to the time left before its lock expires at host-clock second ``_LOCK_EXPIRY + member_index``."""
    lock_expiry = _LOCK_EXPIRY + member.member_index
    return MemberLaunchPlan(
        member_index=member.member_index,
        host_id=host_id,
        global_rank_range=member.global_ranks,
        logical_core_ids=tuple(range(member.workers)),
        lnc_config=_LNC,
        root_address="10.0.0.1",
        root_endpoint="10.0.0.1:61234",
        topology_mode="1",
        remote_working_dir=f"/remote/{host_id}/attempt",
        attempt_id="attempt",
        capture_timeout=CaptureTimeout(duration_seconds=53, kill_after_seconds=3, remote_expiry_epoch=lock_expiry),
        lease=LeaseBudget(hold_seconds=60, remote_expiry_epoch=lock_expiry, local_deadline_monotonic=60.0),
        reset_cores=True,
    )


class _RecordingGroup:
    """A claimed four-host deployment, as the real ``SshHostGroup`` ``target``, that records what the orchestrator asks
    of it while ``recording()`` is entered.

    Its members are real ``SshHost``s whose only remote call, the neuron-ls query of the per-node architecture check,
    answers with a trn2 host's report. Nothing else reaches a host: joining the queue joins none, preparing records
    the upload selections it is given, and running the inference records the request, renders each member's capture
    from a launch plan of its own (see ``_launch_plan``) and returns ``artifact_dir``.
    """

    def __init__(self, tmp_path: Path, artifact_dir: str) -> None:
        members = tuple(thm._neuron_ls_host(tmp_path, alias, _TRN2_REPORT) for alias in _ALIASES)
        placement = ClaimedDeployment(
            "dep-1", tuple(ClaimedMember(alias, rank, 128, f"10.0.0.{rank + 1}") for rank, alias in enumerate(_ALIASES))
        )
        self.target = SshHostGroup(members, placement=placement)
        self.artifact_dir = artifact_dir
        self.preparations: list[tuple[UploadSelection | None, ...] | None] = []
        self.requests: list[InferenceExecutionRequest] = []
        self.commands: list[tuple[str, ...]] = []

    @contextlib.contextmanager
    def recording(self) -> Iterator[None]:
        """Stand in for the group's own queue join, preparation and inference."""
        with (
            patch.object(self.target, "soft_join_queue", self._soft_join_queue),
            patch.object(self.target, "prepare_host", self._prepare_host),
            patch.object(self.target, "execute_inference", self._execute_inference),
        ):
            yield

    def _soft_join_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        *,
        hold_budget_seconds: int = core_lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        return None

    @contextlib.contextmanager
    def _prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
        *,
        upload_selections: Sequence[UploadSelection | None] | None = None,
    ) -> Iterator[tuple[str, ...]]:
        self.preparations.append(None if upload_selections is None else tuple(upload_selections))
        yield tuple(f"/remote/{alias}/attempt" for alias in _ALIASES)

    def _execute_inference(
        self,
        request: InferenceExecutionRequest,
        render_member: Callable[[MemberLaunchPlan], str],
        collector: IMetricsCollector,
    ) -> str:
        self.requests.append(request)
        self.commands.append(
            tuple(
                render_member(_launch_plan(member, self.target.hosts[member.member_index].get_host_id()))
                for member in request.members
            )
        )
        return self.artifact_dir


class _PreparationReached(Exception):
    """Raised in place of preparing a host."""


class _HostManager:
    """Assigns ``target`` to the one attempt it is asked for."""

    def __init__(self, target: SshHostGroup) -> None:
        self._target = target

    def get_host_assignment_with_retry(
        self, **_request: Any
    ) -> Iterator[contextlib.AbstractContextManager[SshHostGroup]]:
        yield contextlib.nullcontext(self._target)


def _kernel_function(*args: Any, **kwargs: Any) -> None:
    """Stands in for the kernel function, which inference never calls."""


def _per_rank_inputs(*, rank_id: int) -> dict[str, np.ndarray]:
    """Rank ``rank_id``'s own input ``x``."""
    return {"x": np.full(4, rank_id, dtype=np.float32)}


def _kernel(
    kernel_input: dict[str, Any] | PerRankLazyInputGenerator | None,
    inference_args: InferenceArgs | None = None,
) -> KernelArgs:
    """A kernel of the group's 256-rank world at LNC2 with input ``x`` and outputs ``out`` and ``x_out``, the latter
    written in place over ``x``."""
    tensor = np.zeros(4, dtype=np.float32)
    return KernelArgs(
        kernel_func=_kernel_function,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=_LNC),
        kernel_input=kernel_input,
        validation_args=ValidationArgs(
            golden_output=LazyGoldenGenerator(output_ndarray={"out": tensor, "x_out": tensor})
        ),
        inference_args=inference_args or InferenceArgs(collective_ranks=_WORLD, enable_determinism_check=False),
    )


@dataclass(frozen=True)
class _Session:
    """A compile-and-infer session of kernel tests: the context it lends its test, and its kernel options."""

    context: TestContext
    options: KernelOptions

    def backend(self, kernel: KernelArgs) -> KernelBackend:
        """The test of ``kernel`` in this session."""
        return KernelBackend(self.context, kernel, self.options)


def _session(tmp_path: Path, host_manager: object, collector: IMetricsCollector, **options: Any) -> _Session:
    """A compile-and-infer session with the default options, updated by ``options``, whose hosts ``host_manager``
    offers, and whose test's artifact directory, tmp_path/artifacts, holds the NEFF of the test's kernel."""
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "file.neff").write_bytes(b"compiled kernel")
    context = make_test_context(artifacts, collector=collector, host_manager=cast(HostManager | None, host_manager))
    return _Session(context, make_kernel_options(**options))


def _compiled(session: _Session, kernel: KernelArgs) -> KernelBackend:
    """The test of ``kernel`` in ``session``, past the compile of its kernel into the artifact directory with
    ``_OUTPUT_ALIASES``."""
    backend = session.backend(kernel)
    backend._compiled_kernel = CachedCompiledKernel(
        neff_path=str(Path(session.context.output_directory, "file.neff")),
        input_output_aliases=dict(_OUTPUT_ALIASES),
    )
    return backend


@dataclass
class _Group:
    """A session whose host manager assigns ``group``'s target to the test."""

    session: _Session
    group: _RecordingGroup
    collector: MetricsCollector

    @property
    def artifacts(self) -> Path:
        """The test's local artifact directory."""
        return Path(self.session.context.output_directory)

    @property
    def request(self) -> InferenceExecutionRequest:
        """The one inference request the group was given."""
        (request,) = self.group.requests
        return request

    @property
    def commands(self) -> tuple[str, ...]:
        """Each member's capture as the group rendered it, in rank order."""
        (commands,) = self.group.commands
        return commands

    @property
    def selections(self) -> tuple[UploadSelection, ...]:
        """The upload selection each member was prepared with, in rank order."""
        (selections,) = self.group.preparations
        assert selections is not None, "the group was prepared without upload selections"
        assert all(selection is not None for selection in selections), selections
        return cast(tuple[UploadSelection, ...], selections)

    def infer(self, kernel: KernelArgs) -> str | None:
        """Dump ``kernel``'s inputs into the artifact directory, as a test does once its kernel is compiled, and run its
        inference on the group."""
        input_files = dump_kernel_inputs(str(self.artifacts), kernel, bound_store=None)
        with self.group.recording():
            return _compiled(self.session, kernel).infer(input_files)


def _group(tmp_path: Path, **options: Any) -> _Group:
    """The four-host group, recording what it is asked, of a session with ``options``."""
    group = _RecordingGroup(tmp_path, str(tmp_path / "collected"))
    collector = MetricsCollector()
    return _Group(_session(tmp_path, _HostManager(group.target), collector, **options), group, collector)


def _sent(selection: UploadSelection) -> dict[str, str]:
    """What ``selection`` sends: each file's source, by its path in the member's working directory."""
    return {entry.remote_relative_path: entry.source_path for entry in selection.entries}


def _write_earlier_run(directory: Path) -> None:
    """Write the per-rank inputs of an earlier run of the world into ``directory``: a tensor per rank and the manifest
    listing them, one row per rank, by names relative to ``directory``."""
    directory.mkdir()
    for rank in range(_WORLD):
        _per_rank_inputs(rank_id=rank)["x"].tofile(directory / _tensor_name(rank))
    (directory / f"{_WORLD}rank_inputs.txt").write_text("".join(f"x {_tensor_name(rank)}\n" for rank in range(_WORLD)))


class TestMemberStaging:
    """Each host of the group is sent exactly the files the ranks of its member need; a problem with those files fails
    the test before any host is prepared."""

    @pytest.mark.parametrize("replayed", [False, True], ids=["inputs_of_this_run", "inputs_of_an_earlier_run"])
    def test_each_member_is_sent_only_its_own_ranks_tensors_its_manifest_and_the_shared_files(
        self, tmp_path, replayed: bool
    ) -> None:
        """The test's per-rank inputs are listed one row per rank. Member k runs global ranks 64k..64k+63 from a
        manifest of its own, written into the artifact directory, whose row j is its worker j. Its host is sent exactly
        the tensors of those ranks, that manifest and the files every member needs, the NEFF and the uCode library, each
        from where it is: inputs replayed from an earlier run from that run's directory. No member is sent another
        member's tensor or the world's manifest."""
        tensor_dir = tmp_path / "earlier" if replayed else tmp_path / "artifacts"
        if replayed:
            _write_earlier_run(tensor_dir)
        ucode = tmp_path / _UCODE
        ucode.write_bytes(b"uCode library")
        target = _group(tmp_path, ucode_lib_path=str(ucode))
        inputs = PerRankLazyInputGenerator(
            generator=_per_rank_inputs, input_artifacts_directory=str(tensor_dir) if replayed else None
        )

        target.infer(_kernel(inputs))

        artifacts = target.artifacts
        assert len(target.group.preparations) == 1
        assert [_sent(selection) for selection in target.selections] == [
            {
                **{_tensor_name(rank): str(tensor_dir / _tensor_name(rank)) for rank in _ranks_of(member)},
                "file.neff": str(artifacts / "file.neff"),
                _UCODE: str(artifacts / _UCODE),
                f"member{member}_inputs.txt": str(artifacts / f"member{member}_inputs.txt"),
            }
            for member in range(len(_ALIASES))
        ]
        assert [(artifacts / f"member{member}_inputs.txt").read_text() for member in range(len(_ALIASES))] == [
            _member_manifest(member) for member in range(len(_ALIASES))
        ]
        assert [member.kernel_input_args for member in target.request.members] == [
            f"--multi-input member{member}_inputs.txt" for member in range(len(_ALIASES))
        ]

    def test_inputs_every_rank_shares_are_sent_to_every_member(self, tmp_path) -> None:
        """Inputs every rank shares are sent to every member, with the NEFF, and every member runs with the test's own
        input arguments; no member manifest is written."""
        target = _group(tmp_path)

        target.infer(_kernel({"x": _EXPECTED}))

        artifacts = target.artifacts
        assert [_sent(selection) for selection in target.selections] == [
            {"file.neff": str(artifacts / "file.neff"), "inp-x-000.bin": str(artifacts / "inp-x-000.bin")}
        ] * len(_ALIASES)
        assert [member.kernel_input_args for member in target.request.members] == ["x inp-x-000.bin"] * len(_ALIASES)
        assert list(artifacts.glob("member*_inputs.txt")) == []

    def test_the_tests_extra_artifact_files_are_sent_to_every_member(self, tmp_path) -> None:
        """Files the test stages next to the NEFF, such as a GPSIMD kernel library that its environment names by a ./
        path, are sent to every member with the NEFF."""
        library = tmp_path / "libextra.so"
        library.write_bytes(b"kernel library")
        target = _group(tmp_path)

        target.infer(
            _kernel({"x": _EXPECTED}, InferenceArgs(collective_ranks=_WORLD, extra_artifact_files=[str(library)]))
        )

        artifacts = target.artifacts
        assert [_sent(selection) for selection in target.selections] == [
            {
                "file.neff": str(artifacts / "file.neff"),
                "inp-x-000.bin": str(artifacts / "inp-x-000.bin"),
                "libextra.so": str(artifacts / "libextra.so"),
            }
        ] * len(_ALIASES)
        assert (artifacts / "libextra.so").read_bytes() == b"kernel library"

    def test_a_replayed_tensor_that_no_longer_exists_fails_before_any_host_is_prepared(self, tmp_path) -> None:
        """A tensor an earlier run's manifest lists, here rank 130's, that no longer exists fails the test, naming the
        tensor, before any host is prepared."""
        earlier = tmp_path / "earlier"
        _write_earlier_run(earlier)
        (earlier / _tensor_name(130)).unlink()
        target = _group(tmp_path)
        inputs = PerRankLazyInputGenerator(generator=_per_rank_inputs, input_artifacts_directory=str(earlier))

        with pytest.raises(InferenceException, match=_tensor_name(130)):
            target.infer(_kernel(inputs))

        assert target.group.preparations == []
        assert target.group.requests == []

    def test_inputs_that_cannot_be_read_end_the_request_without_failing_a_host(self, tmp_path) -> None:
        """Through the host manager's retry loop, over two deployments: the inputs are staged on the controller, so
        failing to read them, here because the world's manifest is a directory, ends the request once the first
        deployment is claimed. The error is not taken for a failure of that deployment's hosts, which all stay
        available, and the other deployment is not claimed to stage the same inputs again."""
        rows = [
            *thm.TestSizeBasedHostRouting._deployment_rows("A"),
            *thm.TestSizeBasedHostRouting._deployment_rows("B", depth=1),
        ]
        hosts = [thm._neuron_ls_host(tmp_path, record.resolved.ssh_host, _TRN2_REPORT) for record in rows]
        manager = thm.TestPlainTargetProbe._manager(tmp_path, rows, hosts)
        session = _session(tmp_path, manager, MetricsCollector())
        artifacts = tmp_path / "artifacts"
        kernel = _kernel(PerRankLazyInputGenerator(generator=_per_rank_inputs))
        input_files = dump_kernel_inputs(str(artifacts), kernel, bound_store=None)
        manifest = artifacts / f"{_WORLD}rank_inputs.txt"
        manifest.unlink()
        manifest.mkdir()
        joined: list[str] = []

        def join_queue(group: SshHostGroup, **_request: Any) -> None:
            joined.append(group.get_host_id())

        with (
            patch.object(SshHostGroup, "soft_join_queue", autospec=True, side_effect=join_queue),
            patch.object(SshHostGroup, "prepare_host", autospec=True, side_effect=_PreparationReached),
            pytest.raises(
                InferenceException, match=r"Staging the inputs of the 4 hosts of group a0 failed: .*directory"
            ),
        ):
            _compiled(session, kernel).infer(input_files)

        assert joined == ["a0"]
        assert [record.available for record in thm._store_rows(manager)] == [True] * len(rows)

    def test_a_world_that_does_not_split_evenly_across_the_hosts_fails_before_any_host_is_prepared(
        self, tmp_path
    ) -> None:
        """Every host runs the same number of ranks, so a world of 2 ranks cannot run on the four hosts: the test fails
        naming both counts before any host is prepared."""
        target = _group(tmp_path)

        with pytest.raises(InferenceException, match=r"2 ranks do not split evenly across the 4 hosts"):
            target.infer(_kernel({"x": _EXPECTED}, InferenceArgs(collective_ranks=2)))

        assert target.group.preparations == []
        assert target.group.requests == []


class TestGroupRequest:
    """The group gets one request whose member k runs the ranks staged for it as its part of the world, of which only
    member 0 is profiled."""

    def test_member_k_runs_its_own_ranks_and_only_member_0_profiles_and_processes_its_trace(self, tmp_path) -> None:
        """Member k runs global ranks 64k..64k+63 of the 256-rank world at LNC2, in the test's environment. Member 0
        alone records a profile, of global rank 0, and alone processes it once the cores are released, appending that
        processing's output to its capture's log. The group returns the directory it collected the artifacts into."""
        target = _group(tmp_path)

        artifact_dir = target.infer(
            _kernel(
                {"x": _EXPECTED},
                InferenceArgs(collective_ranks=_WORLD, enable_determinism_check=False, env_vars={"F": "1"}),
            )
        )

        request = target.request
        assert (request.collective_ranks, request.lnc_config) == (_WORLD, _LNC)
        assert request.target_directory == str(target.artifacts)
        assert dict(request.env_vars) == {"F": "1"}
        assert [
            (member.member_index, member.global_ranks, member.profiled, member.post_lock_command)
            for member in request.members
        ] == [(0, _ranks_of(0), True, _POST_LOCK_COMMAND), *((k, _ranks_of(k), False, None) for k in range(1, 4))]
        assert artifact_dir == target.group.artifact_dir

    def test_each_member_collects_its_own_outputs_log_and_debug_output_and_member_0_its_profile(self, tmp_path) -> None:
        """Given the outputs its capture reports saving, each member collects them, its log and its debug output; member
        0 also collects its trace and the summaries processing it derives."""
        target = _group(tmp_path)

        target.infer(_kernel({"x": _EXPECTED}))

        assert [member.files_to_copy(_reported_outputs(k)) for k, member in enumerate(target.request.members)] == [
            [
                *_saved_outputs(0),
                "profile_rank_0.ntff",
                "log-infer.txt",
                "profiler_db",
                "show_session_0.json",
                "debug_output",
            ],
            *([*_saved_outputs(k), "log-infer.txt", "debug_output"] for k in range(1, 4)),
        ]

    @pytest.mark.parametrize("num_runs,expected_runs", [(None, 3), (2, 2), (10, 10)])
    def test_each_member_declares_every_saved_output_of_its_own_ranks_and_member_0_its_trace(
        self, tmp_path, num_runs, expected_runs
    ) -> None:
        """Each member declares every execution's outputs for its ranks, including the default three-run check.
        Member 0 also declares the final execution's trace of global rank 0, but no post-lock derived files.
        """
        target = _group(tmp_path)

        target.infer(_kernel({"x": _EXPECTED}, InferenceArgs(collective_ranks=_WORLD, num_runs=num_runs)))
        suffixes = ["", *(f".{run}" for run in range(2, expected_runs + 1))]

        assert [member.required_capture_artifacts.required for member in target.request.members] == [
            frozenset(
                {
                    f"output_worker_{rank}/{name}{suffix}"
                    for rank in _ranks_of(k)
                    for name in ("out", "x")
                    for suffix in suffixes
                }
                | ({f"profile_rank_0_exec_{expected_runs}.ntff"} if k == 0 else set())
            )
            for k in range(len(_ALIASES))
        ]

    def test_without_hardware_profiling_no_member_profiles(self, tmp_path) -> None:
        """With hardware profiling disabled, no member records a profile: none processes one after the lock, collects or
        is declared to write a trace, and every member's capture runs without profiling."""
        target = _group(tmp_path, hw_profile_enabled=False)

        target.infer(_kernel({"x": _EXPECTED}))

        members = target.request.members
        assert [(member.profiled, member.post_lock_command) for member in members] == [(False, None)] * len(_ALIASES)
        assert all(
            not any(path.endswith(".ntff") for path in member.files_to_copy(_reported_outputs(k)))
            and not any(path.endswith(".ntff") for path in member.required_capture_artifacts.required)
            for k, member in enumerate(members)
        )
        assert all(
            "--disable-profile" in command and "--collectives-profile-id" not in command for command in target.commands
        )


class TestMemberCaptureRendering:
    def test_each_members_capture_is_rendered_as_its_part_of_the_world_under_its_own_plans_deadline(
        self, tmp_path
    ) -> None:
        """Each member's capture is rendered by the same capture builder a single host uses, its environment exported and
        its output written to its log and printed from there once it ends, under the deadline of that member's own
        launch plan. It runs as the member's part of the world: the world's 256 ranks, its 64 workers and the global rank
        of its first one, from its own manifest. Member 0 profiles its first worker, global rank 0; every other member
        runs without profiling."""
        target = _group(tmp_path)

        target.infer(
            _kernel(
                PerRankLazyInputGenerator(generator=_per_rank_inputs),
                InferenceArgs(collective_ranks=_WORLD, enable_determinism_check=False, env_vars={"F": "1"}),
            )
        )

        commands = target.commands
        settings = "--save-output --neff file.neff --num-exec=1 --profile-nth-exec=1 --save-nth-output=1"
        world = "--collectives-worker-count=256 --collectives-workers-per-node=64"
        kill_group_and_exit = (
            '& __pg=$!; wait "$__pg"; __rc=$?; kill -KILL -- "-$__pg" 2>/dev/null; }; '
            'case "$__rc" in 97) __rc=96 ;; 255) __rc=254 ;; esac; exit "$__rc"'
        )
        logged = '> log-infer.txt 2>&1; __rc=$?; cat log-infer.txt; exit "$__rc" )'
        assert commands[0] == (
            '( ( export F=1 && (__now=$(date +%s); [ -n "$__now" ] || exit 97; __D=$(( 1700000158 - __now - 3 - 2 )); '
            '[ "$__D" -ge 5 ] || exit 97; [ "$__D" -le 53 ] || __D=53; '
            "trap '' INT HUP; TIMEFORMAT='NEURON_PROFILE_CAPTURE_TIME: %R'; "
            'time { timeout --kill-after=3 "$__D" neuron-explorer capture '
            f"{settings} {world} --collectives-worker-start-id=0 --collectives-profile-id=0 "
            f"--multi-input member0_inputs.txt {kill_group_and_exit}) ) {logged}"
        )
        assert commands[1] == (
            '( ( export F=1 && (__now=$(date +%s); [ -n "$__now" ] || exit 97; __D=$(( 1700000159 - __now - 3 - 2 )); '
            '[ "$__D" -ge 5 ] || exit 97; [ "$__D" -le 53 ] || __D=53; '
            "trap '' INT HUP; TIMEFORMAT='NEFF_EXECUTION_TIME: %R'; "
            'time { timeout --kill-after=3 "$__D" neuron-explorer capture '
            f"--disable-profile {settings} {world} --collectives-worker-start-id=64 "
            f"--multi-input member1_inputs.txt {kill_group_and_exit}) ) {logged}"
        )
        for k, command in enumerate(commands):
            assert f"__D=$(( {_LOCK_EXPIRY + k} - __now - 3 - 2 ));" in command
            assert f"{world} --collectives-worker-start-id={64 * k}" in command
            assert f"--multi-input member{k}_inputs.txt & " in command
            assert ("--disable-profile" in command) is (k != 0)

    def test_ultraserver_mode_the_test_sets_reaches_the_group_unchanged(self, tmp_path) -> None:
        """A single host forces an UltraServer mode the test sets to single-node mode. On a group the placement of
        every member's capture sets the mode itself and refuses a request that sets it too, so the kernel backend leaves
        the test's value for that refusal to name instead of forcing single-node mode."""
        target = _group(tmp_path)

        target.infer(
            _kernel(
                {"x": _EXPECTED}, InferenceArgs(collective_ranks=_WORLD, env_vars={NEURON_RT_ULTRASERVER_MODE: "1"})
            )
        )

        assert dict(target.request.env_vars) == {NEURON_RT_ULTRASERVER_MODE: "1"}
        assert all(f"export {NEURON_RT_ULTRASERVER_MODE}=1 &&" in command for command in target.commands)


class TestOutputRename:
    """How the outputs a capture saves under the names the compiled kernel gives them get their Python names."""

    def test_outputs_declared_in_each_ranks_output_directory_are_renamed_to_their_python_names(self, tmp_path) -> None:
        """The members are declared to write each rank's outputs into that rank's output directory, under the names the
        compiled kernel gives them, for every execution whose outputs the capture saves: the output written in place
        over ``x`` is saved as ``x``, or as ``x.k`` by execution k > 1. Collected and merged under those names, every
        rank's outputs of every saved execution end up under the Python names validation reads, each file keeping its
        execution's suffix and its content; the trace keeps its name. Here every one of three executions is saved; which
        executions are saved is pinned where the rename is tested on a single host."""
        inference_args = InferenceArgs(collective_ranks=_WORLD, enable_determinism_check=True, num_runs=3)
        target = _group(tmp_path)
        kernel = _kernel({"x": _EXPECTED}, inference_args)
        target.infer(kernel)
        merged = tmp_path / "collected"
        for member in target.request.members:
            for path in member.required_capture_artifacts.required:
                (merged / path).parent.mkdir(parents=True, exist_ok=True)
                (merged / path).write_text(path)

        _compiled(target.session, kernel)._rename_neff_outputs_to_python_names(
            str(merged), ["out", "x_out"], inference_args
        )

        assert {str(path.relative_to(merged)): path.read_text() for path in merged.rglob("*") if path.is_file()} == {
            "profile_rank_0_exec_3.ntff": "profile_rank_0_exec_3.ntff",
            **{
                f"output_worker_{rank}/{python}{suffix}": f"output_worker_{rank}/{saved}{suffix}"
                for rank in range(_WORLD)
                for python, saved in (("out", "out"), ("x_out", "x"))
                for suffix in ("", ".2", ".3")
            },
        }

    def test_an_output_none_of_whose_files_was_collected_is_warned_about_where_the_ranks_save_it(
        self, tmp_path, caplog
    ) -> None:
        """When no file of the output written in place over ``x`` was collected, the one warning names where each
        rank's output directory would hold it and counts every file looked for: in each directory, the top included,
        one per saved execution."""
        inference_args = InferenceArgs(collective_ranks=_WORLD, enable_determinism_check=True, num_runs=3)
        target = _group(tmp_path)
        kernel = _kernel({"x": _EXPECTED}, inference_args)
        target.infer(kernel)
        merged = tmp_path / "collected"
        for rank in range(_WORLD):
            (merged / f"output_worker_{rank}").mkdir(parents=True)
        caplog.clear()

        with caplog.at_level("WARNING"):
            _compiled(target.session, kernel)._rename_neff_outputs_to_python_names(
                str(merged), ["out", "x_out"], inference_args
            )

        looked_for = (1 + _WORLD) * 3
        assert [record.getMessage() for record in caplog.records] == [
            f"Expected output file not found: {merged}/output_worker_*/x and {looked_for - 1} more"
        ]

    @pytest.mark.parametrize(
        ("inference_args", "suffixes"),
        [
            pytest.param(
                InferenceArgs(collective_ranks=2, enable_determinism_check=True, num_runs=3),
                ("", ".2", ".3"),
                id="every one of three executions saved",
            ),
            pytest.param(
                InferenceArgs(collective_ranks=2, enable_determinism_check=False, num_runs=3),
                (".3",),
                id="only the last of three executions saved",
            ),
        ],
    )
    def test_renamed_outputs_of_every_saved_execution_pass_validation(self, tmp_path, inference_args, suffixes) -> None:
        """Every rank's outputs of every saved execution, saved under the names the compiled kernel gives them, are
        renamed before they are checked: the determinism check, when the executions are compared, and validation find
        the output written in place over ``x`` under its Python name in every saved execution, and pass."""
        collector = self._rename_and_validate(tmp_path, inference_args, suffixes)

        assert collector.get_metric(MetricName.ACCURACY_HW) == 0.0

    def test_an_execution_that_saved_a_different_output_fails_the_determinism_check_naming_its_python_name(
        self, tmp_path
    ) -> None:
        """The determinism check compares the renamed files of every saved execution: rank 1's third execution saved a
        different output in place over ``x``, so the check fails on that output, named by its Python name."""
        inference_args = InferenceArgs(collective_ranks=2, enable_determinism_check=True, num_runs=3)

        with pytest.raises(ValidationException, match=r"Tensor: 'x_out'"):
            self._rename_and_validate(tmp_path, inference_args, ("", ".2", ".3"), differs=(1, "x.3"))

    @staticmethod
    def _rename_and_validate(
        tmp_path: Path,
        inference_args: InferenceArgs,
        suffixes: Sequence[str],
        *,
        differs: tuple[int, str] | None = None,
    ) -> MetricsCollector:
        """Save every rank's outputs of each saved execution, ``suffixes`` naming the executions, under the names the
        compiled kernel gives them, each the rank's golden output but the one file ``differs`` names by rank and file
        name; then rename and validate them as a kernel test does, and return the collector validation recorded on.

        Raises:
            ValidationException: Validation, or the determinism check before it, failed.
        """
        collector = MetricsCollector()
        session = _session(tmp_path, None, collector)
        infer_dir = tmp_path / "artifacts" / INF_ARTIFACT_DIR_NAME
        for rank in range(inference_args.collective_ranks):
            rank_dir = infer_dir / f"output_worker_{rank}"
            rank_dir.mkdir(parents=True)
            for name in _NEFF_OUTPUTS:
                for suffix in suffixes:
                    saved = _EXPECTED + rank + (1 if differs == (rank, f"{name}{suffix}") else 0)
                    saved.tofile(rank_dir / f"{name}{suffix}")
        kernel = KernelArgs(
            kernel_func=_kernel_function,
            compiler_input=CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=_LNC),
            kernel_input={"x": _EXPECTED},
            validation_args=ValidationArgs(
                golden_output=PerRankLazyGoldenGenerator(
                    generator=lambda *, rank_id: {"out": _EXPECTED + rank_id, "x_out": _EXPECTED + rank_id},
                    output_keys=["out", "x_out"],
                )
            ),
            inference_args=inference_args,
            collector=collector,
        )

        backend = _compiled(session, kernel)
        backend._rename_neff_outputs_to_python_names(str(infer_dir), kernel_output_names(kernel), kernel.inference_args)
        backend.validate(str(infer_dir))
        return collector


def _validation_kernel(collective_ranks: int, collector: IMetricsCollector, *, golden: bool = True) -> KernelArgs:
    """A kernel of ``collective_ranks`` ranks at LNC2 whose output ``out`` every rank shares one golden for, or, without
    ``golden``, whose golden only describes the output, so there is nothing to validate it against."""
    return KernelArgs(
        kernel_func=_kernel_function,
        compiler_input=CompilerArgs(platform_target=Platforms.TRN2, logical_nc_config=_LNC),
        kernel_input={"x": _EXPECTED},
        validation_args=ValidationArgs(
            golden_output=LazyGoldenGenerator(
                output_ndarray={"out": np.zeros_like(_EXPECTED)},
                lazy_golden_generator=(lambda: {"out": _EXPECTED}) if golden else None,
            )
        ),
        inference_args=InferenceArgs(collective_ranks=collective_ranks, enable_determinism_check=False),
        collector=collector,
    )


def _validate(tmp_path: Path, collective_ranks: int, *, corrupted_rank: int, golden: bool = True) -> MetricsCollector:
    """Validate the outputs of a ``collective_ranks``-rank run, every rank's output matching the golden but that of
    ``corrupted_rank``, and return the collector validation recorded on.

    Raises:
        ValidationException: Validation failed.
    """
    collector = MetricsCollector()
    session = _session(tmp_path, None, collector)
    infer_dir = tmp_path / "artifacts" / INF_ARTIFACT_DIR_NAME
    for rank in range(collective_ranks):
        output = infer_dir / f"output_worker_{rank}" / "out"
        output.parent.mkdir(parents=True)
        (_EXPECTED + (100 if rank == corrupted_rank else 0)).tofile(output)
    session.backend(_validation_kernel(collective_ranks, collector, golden=golden)).validate(str(infer_dir))
    return collector


class TestValidationPolicy:
    """How the kernel backend validates a request's ranks. A multi-node request carries a per-rank golden (any other is
    rejected before compilation, see test_orchestrator_scope_checks.py); its validation of every rank, failing on one
    rank's wrong output, is run end to end in test_group_inference_integration.py."""

    def test_a_single_host_request_validates_a_shared_golden_on_rank_0_only(self, tmp_path) -> None:
        """A request one host runs keeps validating a golden every rank shares against rank 0 only, so the same wrong
        output of another rank passes."""
        collector = _validate(tmp_path, 2, corrupted_rank=1)

        assert collector.get_metric(MetricName.ACCURACY_HW) == 0.0

    def test_a_single_host_request_without_a_golden_skips_validation(self, tmp_path) -> None:
        single_host = _validate(tmp_path, 2, corrupted_rank=-1, golden=False)

        assert single_host.get_metric(MetricName.IS_VALIDATION_SKIPPED) == 1
