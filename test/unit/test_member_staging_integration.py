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
"""A collective world staged across a four-host deployment, from its per-rank input manifest to each member's capture.

A 16-rank world at LNC2 runs on a deployment of four 8-core hosts, four ranks on each, so it takes every core of every
host. The test's artifact directory holds the NEFF, a uCode library and a manifest with one row per rank, in which each
rank names a tensor of its own and a weights tensor that every rank shares. The manifest is sliced into one manifest
per member, whose row j is the member's worker j, and each member is sent only the tensors its rows name, the files
every member needs and its own manifest, into a working directory of its own. Once every member's cores are committed,
the group plans each member's capture: its slice of the world on the cores it locked, in the working directory its
files were sent to, under one deadline that fits in the lease that ends first. Each member's capture is then rendered
from its plan by ``ProfilerCommands``, laid out as that member's part of the world.

Manifest slicing and the payload builder, the group's concurrent preparation of its members with each ``SshHost``'s
paramiko file transfer, the lock helper (on each host's own locks.json), the group's launch planning and
``ProfilerCommands`` run for real. Only the remote side stands in: each host's SSH connection runs commands in a local
shell, so a working directory is a local directory that the transfer's own extraction fills; the lock helper's
rendezvous checks run on a stand-in network on which every port is free and every connection opens; creating a
virtual environment lays down only its activation script; and the clock is fake.
"""

import contextlib
import json
import posixpath
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

import test.unit.test_host_management as thm
from test.unit.test_host_io import _LocalShellTransport, _tree
from test.utils.host_io import UploadSelection
from test.utils.host_management import SshHostGroup
from test.utils.host_state import ClaimedDeployment, ClaimedMember
from test.utils.inference_execution import (
    CaptureArtifactSet,
    InferenceExecutionRequest,
    MemberExecutionSpec,
    MemberLaunchPlan,
)
from test.utils.input_manifest import (
    build_member_payload,
    member_manifest_name,
    member_rows,
    read_manifest,
    write_member_manifest,
)
from test.utils.metrics_collector import NoopMetricsCollector
from test.utils.profiler_utils import (
    CLEANUP_MARGIN_SECONDS,
    KILL_GRACE_SECONDS,
    NEURON_RT_UCODE_LIB_PATH,
    MemberLayout,
    ProfilerCommands,
)
from test.utils.scripts import remote_lock_scripts
from test.utils.test_orchestrator import _logged_capture

# Staging and planning take well under a second; the limit turns a regression that hangs a member into a failure.
pytestmark = pytest.mark.timeout(60)

_ALIASES = ("node-a", "node-b", "node-c", "node-d")
_HOST_CORES = 8
_LNC = 2
# Four logical cores at LNC2 take all eight physical cores of a host, so the world takes every core of the deployment.
_MEMBER_RANKS = 4
_WORLD = len(_ALIASES) * _MEMBER_RANKS
_ARTIFACT_DIR = "out-test_collective"
_EARLIER_ARTIFACT_DIR = "out-test_earlier"
# The manifest the test's per-rank inputs are listed in, one row per rank of the world.
_WORLD_MANIFEST = f"{_WORLD}rank_inputs.txt"
_NEFF = "file.neff"
_UCODE = "libucode.so"
_WEIGHTS = "inp-w-000.bin"
# The files every member needs besides its own tensors, with their content.
_SHARED = {_NEFF: b"compiled kernel", _UCODE: b"uCode library", _WEIGHTS: b"weights every rank shares"}


def _ranks_of(member: int) -> range:
    """Global ranks member ``member`` runs."""
    return range(member * _MEMBER_RANKS, (member + 1) * _MEMBER_RANKS)


def _tensor_name(rank: int) -> str:
    return f"inp-x-rank{rank}.bin"


def _tensor(rank: int) -> bytes:
    """Content of rank ``rank``'s own input tensor, different for every rank."""
    return f"x of rank {rank}".encode()


def _member_manifest(member: int) -> bytes:
    """The manifest member ``member`` reads: row j holds the inputs of its worker j, global rank ``4 * member + j``,
    by the names they have in its working directory."""
    return "".join(f"x {_tensor_name(rank)} w {_WEIGHTS}\n" for rank in _ranks_of(member)).encode()


def _files_member_needs(member: int) -> dict[str, bytes]:
    """What member ``member``'s working directory must hold for its capture, with their content: the tensors of its own
    ranks, the files every member needs and its manifest."""
    return {
        **{_tensor_name(rank): _tensor(rank) for rank in _ranks_of(member)},
        **_SHARED,
        f"member{member}_inputs.txt": _member_manifest(member),
    }


def _write_artifacts(local_dir: Path, *, replayed: bool) -> Path:
    """Write the test's artifact directory under ``local_dir`` and return it.

    It holds the NEFF, the uCode library and the world's manifest. The manifest's tensors are written next to it, or,
    when ``replayed``, kept in an earlier artifact directory that the manifest names them in by absolute path, as for
    inputs replayed from an earlier run.
    """
    artifact_dir = local_dir / _ARTIFACT_DIR
    tensor_dir = local_dir / _EARLIER_ARTIFACT_DIR if replayed else artifact_dir
    files = {
        artifact_dir / _NEFF: _SHARED[_NEFF],
        artifact_dir / _UCODE: _SHARED[_UCODE],
        tensor_dir / _WEIGHTS: _SHARED[_WEIGHTS],
        **{tensor_dir / _tensor_name(rank): _tensor(rank) for rank in range(_WORLD)},
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    prefix = f"{tensor_dir}/" if replayed else ""
    rows = [f"x {prefix}{_tensor_name(rank)} w {prefix}{_WEIGHTS}" for rank in range(_WORLD)]
    (artifact_dir / _WORLD_MANIFEST).write_text("\n".join(rows) + "\n")
    return artifact_dir


class _MemberConnection(thm._PreparationShell):
    """A member host's SSH connection, whose remote shell is a local shell: creating a virtual environment lays down
    only its activation script."""


class _Deployment:
    """The four hosts of one claimed deployment as real ``SshHost``s, grouped in rank order and bound to the claim.

    Each host runs its own lock helper over a locks.json of its own. Every helper call takes a second on ``clock``, so
    the members' cores are committed one after another. Each host is reached over a ``_MemberConnection`` and creates
    its working directories under ``<root>/<alias>/remote``.
    """

    def __init__(self, root: Path) -> None:
        self.clock = thm._FakeClock(start=thm._REALISTIC_EPOCH)
        self._locks_json: list[Path] = []
        self._executors: list[thm._HelperExecutor] = []
        hosts = []
        for alias in _ALIASES:
            host_dir = root / alias
            host_dir.mkdir(parents=True)
            locks_json = host_dir / "locks.json"
            locks_json.write_text(json.dumps({"version": 3, "physical_neuron_cores_lock_timeout": {}}))
            self._locks_json.append(locks_json)
            self._executors.append(
                thm._HelperExecutor(
                    str(remote_lock_scripts.__file__),
                    str(host_dir / "atomic_lock"),
                    str(locks_json),
                    on_call=lambda _calls, _locks_json: self.clock.sleep(1.0),
                )
            )
            host = thm._make_ssh_host(host_dir, total_physical_cores=_HOST_CORES, ssh_alias=alias)
            host._comm = _LocalShellTransport(_MemberConnection(), alias)
            host.remote_base_path = str(host_dir / "remote")
            hosts.append(host)
        placement = ClaimedDeployment(
            "dep-1",
            tuple(ClaimedMember(alias, rank, _HOST_CORES, f"10.0.0.{rank + 1}") for rank, alias in enumerate(_ALIASES)),
        )
        self.group = SshHostGroup(tuple(hosts), placement=placement)

    @contextlib.contextmanager
    def on_fake_time(self) -> Iterator[None]:
        """Route each host's lock calls to its own helper, with the controller and every host reading ``clock``."""
        with contextlib.ExitStack() as stack:
            for host, executor in zip(self.group.hosts, self._executors, strict=True):
                stack.enter_context(patch.object(host, "_get_remote_executor", return_value=executor))
                stack.enter_context(patch.object(host, "get_instance_type", return_value="trn2"))
            stack.enter_context(patch("time.time", self.clock.time))
            stack.enter_context(patch("time.monotonic", self.clock.time))
            stack.enter_context(patch("time.sleep", self.clock.sleep))
            yield

    def lock_expiries(self) -> tuple[int, ...]:
        """The second until which each host's lock helper has locked the host's cores, in rank order."""
        expiries = []
        for locks_json in self._locks_json:
            locked = json.loads(locks_json.read_text())["physical_neuron_cores_lock_timeout"]
            # The member's one commit locked every core of its host.
            assert len(locked) == _HOST_CORES and len(set(locked.values())) == 1, f"{locks_json}: {locked}"
            expiries.append(next(iter(locked.values())))
        return tuple(expiries)


def _request(artifact_dir: Path) -> InferenceExecutionRequest:
    """The world's request: member k runs global ranks ``4k..4k+3`` from its own manifest, only member 0 is profiled,
    and every member's runtime loads the uCode library from its working directory."""
    members = tuple(
        MemberExecutionSpec(
            member_index=member,
            global_rank_offset=_ranks_of(member).start,
            workers=_MEMBER_RANKS,
            profiled=member == 0,
            kernel_input_args=f"--multi-input {member_manifest_name(member)}",
            post_lock_command=None,
            files_to_copy=lambda _stdout: [],
            required_capture_artifacts=CaptureArtifactSet(frozenset()),
        )
        for member in range(len(_ALIASES))
    )
    return InferenceExecutionRequest(
        collective_ranks=_WORLD,
        lnc_config=_LNC,
        hold_budget=thm._HOLD_BUDGET,
        skip_core_reset=False,
        env_vars={NEURON_RT_UCODE_LIB_PATH: f"./{_UCODE}"},
        members=members,
        target_directory=str(artifact_dir),
    )


def _render_member(request: InferenceExecutionRequest) -> Callable[[MemberLaunchPlan], str]:
    """``render_member`` for ``request``, in place of the orchestrator's: a member's capture, rendered by
    ``ProfilerCommands`` as that member's part of the world, under its plan's deadline and with the request's
    environment, and logged as the orchestrator logs it."""

    def render(plan: MemberLaunchPlan) -> str:
        member = request.members[plan.member_index]
        layout = MemberLayout(
            world_size=request.collective_ranks,
            workers_on_member=len(plan.global_rank_range),
            global_rank_offset=plan.global_rank_range.start,
            profile_this_member=member.profiled,
        )
        commands = ProfilerCommands(
            num_runs=1,
            profile_all_runs=False,
            profiler_binary_path="neuron-explorer",
            kernel_input_args=member.kernel_input_args,
            metrics_enabled=False,
            collective_ranks=request.collective_ranks,
            env_vars=dict(request.env_vars),
            capture_timeout=plan.capture_timeout,
            member_layout=layout,
        )
        return _logged_capture(commands.get_hardware_command())

    return render


def _uploaded(working_dir: Path) -> dict[str, bytes]:
    """The files uploaded into ``working_dir``, with their content: every file but the virtual environment that the
    preparation creates after the upload."""
    return {name: content for name, content in _tree(working_dir).items() if not name.startswith(".venv/")}


@dataclass(frozen=True)
class _Staged:
    """The world staged on the deployment, with every member prepared.

    Attributes:
        deployment: The deployment the world is staged on.
        request: The world's inference request.
        collector: The collector the members were prepared with, which their cores are also allocated with.
        payloads: Each member's upload, in rank order.
        working_dirs: Each member's working directory as its preparation created it, in rank order.
        uploaded: The files uploaded into each member's working directory, by name, with their content.
        local_dir: The local directory holding the test's artifact directory and any earlier one.
        local_before: Every file under ``local_dir`` before staging, by its path under it, with its content.
    """

    deployment: _Deployment
    request: InferenceExecutionRequest
    collector: NoopMetricsCollector
    payloads: tuple[UploadSelection, ...]
    working_dirs: tuple[str, ...]
    uploaded: tuple[dict[str, bytes], ...]
    local_dir: Path
    local_before: dict[str, bytes]


@contextlib.contextmanager
def _staged(tmp_path: Path, *, replayed: bool = False) -> Iterator[_Staged]:
    """Stage the world on a deployment and yield while every member is prepared.

    The world's manifest is sliced into one manifest per member, written into the artifact directory, and each member is
    prepared with an upload of exactly its payload: the tensors its rows name, the NEFF and uCode library every member
    needs, and its manifest. With ``replayed`` the world's tensors are kept in an earlier artifact directory.
    """
    local_dir = tmp_path / "local"
    artifact_dir = _write_artifacts(local_dir, replayed=replayed)
    local_before = _tree(local_dir)
    rows = read_manifest(str(artifact_dir / _WORLD_MANIFEST), str(artifact_dir))
    payloads = []
    for member in range(len(_ALIASES)):
        manifest = member_manifest_name(member)
        rows_of_member = member_rows(rows, member, _MEMBER_RANKS, world_size=_WORLD)
        write_member_manifest(rows_of_member, str(artifact_dir / manifest))
        payloads.append(
            build_member_payload(
                member_index=member,
                rows=rows_of_member,
                shared_files=[_NEFF, _UCODE],
                artifact_dir=str(artifact_dir),
                manifest_path=manifest,
            )
        )
    deployment = _Deployment(tmp_path / "hosts")
    collector = NoopMetricsCollector()
    with deployment.group.prepare_host(str(artifact_dir), collector, upload_selections=payloads) as working_dirs:
        yield _Staged(
            deployment=deployment,
            request=_request(artifact_dir),
            collector=collector,
            payloads=tuple(payloads),
            working_dirs=tuple(working_dirs),
            uploaded=tuple(_uploaded(Path(working_dir)) for working_dir in working_dirs),
            local_dir=local_dir,
            local_before=local_before,
        )


@dataclass(frozen=True)
class _Planned:
    """The members' captures, planned and rendered once every member's cores were committed.

    Attributes:
        plans: Each member's launch plan, in rank order.
        commands: Each member's capture, rendered from its plan.
        planned_at: When the captures were planned, on the fake clock that the controller and every host read.
        lease_left: Seconds left then on the lease that ends first.
        lock_expiry: The second until which each member's lock helper had locked its cores.
    """

    plans: tuple[MemberLaunchPlan, ...]
    commands: tuple[str, ...]
    planned_at: float
    lease_left: float
    lock_expiry: tuple[int, ...]


def _plan_and_render(staged: _Staged) -> _Planned:
    """Commit every member's cores through its lock helper, then plan and render each member's capture, as a launch
    of the staged request does once its cores are committed."""
    deployment, request = staged.deployment, staged.request
    render = _render_member(request)
    with deployment.on_fake_time():
        with deployment.group.get_core_allocation(
            staged.collector,
            collective_ranks=request.collective_ranks,
            lnc_config=request.lnc_config,
            timeout_seconds=300,
            hold_budget_seconds=request.hold_budget.effective_seconds,
        ) as allocation:
            planned_at = deployment.clock.time()
            lease_left = allocation.earliest_remaining_seconds(planned_at)
            plans = deployment.group._member_launch_plans(request, allocation, planned_at)
            commands = tuple(render(plan) for plan in plans)
            lock_expiry = deployment.lock_expiries()
    return _Planned(plans, commands, planned_at, lease_left, lock_expiry)


def _capture_args(command: str) -> list[str]:
    """The arguments of the explorer capture in ``command``: up to the statement that follows the capture."""
    match = re.search(r"neuron-explorer capture ([^;)&]*)[;)&]", command)
    assert match is not None, f"no explorer capture in {command}"
    return match.group(1).split()


def _capture_layout(command: str) -> dict[str, object]:
    """How the capture in ``command`` takes part in the world: its collective arguments, how many times it disables
    profiling, and the manifest it reads its inputs from."""
    args = _capture_args(command)
    return {
        "collectives": [arg for arg in args if arg.startswith("--collectives-")],
        "disable_profile": args.count("--disable-profile"),
        "manifest": args[args.index("--multi-input") + 1] if "--multi-input" in args else None,
    }


def _files_the_capture_opens(command: str, working_dir: Mapping[str, bytes]) -> set[str]:
    """The files, relative to its working directory, that the capture in ``command`` opens: its NEFF, its manifest,
    every tensor that manifest names and the uCode library its runtime is pointed at. The manifest is read from
    ``working_dir``, the directory's files by name."""
    args = _capture_args(command)
    manifest = args[args.index("--multi-input") + 1]
    tensors = working_dir.get(manifest, b"").decode().split()[1::2]
    ucode = re.search(rf"\b{NEURON_RT_UCODE_LIB_PATH}=(\S+)", command)
    assert ucode is not None, f"the capture's runtime is not pointed at a uCode library: {command}"
    neff = args[args.index("--neff") + 1]
    return {posixpath.normpath(path) for path in (neff, manifest, *tensors, ucode.group(1))}


class TestMemberStaging:
    """Each member of the deployment is sent exactly the files its part of the world needs, and its capture, planned
    once its cores are committed, runs that part from those files under a deadline that ends inside every member's
    lock."""

    @pytest.mark.parametrize("replayed", [False, True], ids=["inputs_of_this_run", "inputs_of_an_earlier_run"])
    def test_each_member_is_sent_only_its_own_tensors_and_the_files_every_member_needs(
        self, tmp_path, replayed: bool
    ) -> None:
        with _staged(tmp_path, replayed=replayed) as staged:
            uploaded = staged.uploaded

        # Each member received exactly the files of its payload, not the whole artifact directory.
        assert [set(files) for files in uploaded] == [
            {entry.remote_relative_path for entry in payload.entries} for payload in staged.payloads
        ]
        # The payload is its own ranks' tensors, the shared files and its manifest: no other member's tensor and not the
        # world's manifest.
        assert list(uploaded) == [_files_member_needs(member) for member in range(len(_ALIASES))]
        # Nothing was copied or linked locally: the artifact directory gained only the members' manifests.
        assert _tree(staged.local_dir) == {
            **staged.local_before,
            **{
                f"{_ARTIFACT_DIR}/member{member}_inputs.txt": _member_manifest(member)
                for member in range(len(_ALIASES))
            },
        }

    def test_each_members_capture_runs_its_part_of_the_world_from_the_files_it_was_sent(self, tmp_path) -> None:
        with _staged(tmp_path) as staged:
            planned = _plan_and_render(staged)

        # Member k runs global ranks 4k..4k+3 of the 16-rank world from its own manifest. Only member 0 records a
        # profile, of its first worker; every other member runs without one.
        assert [_capture_layout(command) for command in planned.commands] == [
            {
                "collectives": [
                    f"--collectives-worker-count={_WORLD}",
                    f"--collectives-workers-per-node={_MEMBER_RANKS}",
                    f"--collectives-worker-start-id={_ranks_of(member).start}",
                    *(["--collectives-profile-id=0"] if member == 0 else []),
                ],
                "disable_profile": 0 if member == 0 else 1,
                "manifest": f"member{member}_inputs.txt",
            }
            for member in range(len(_ALIASES))
        ]
        # Each capture runs in the working directory its member's preparation filled, and finds every file it opens
        # there.
        assert [plan.remote_working_dir for plan in planned.plans] == list(staged.working_dirs)
        assert [
            _files_the_capture_opens(command, files) - set(files)
            for command, files in zip(planned.commands, staged.uploaded, strict=True)
        ] == [set()] * len(_ALIASES)

    def test_every_capture_shares_one_deadline_that_ends_inside_the_lock_that_expires_first(self, tmp_path) -> None:
        with _staged(tmp_path) as staged:
            planned = _plan_and_render(staged)

        # Every lock helper call takes a second, so each member's lock expires at a second of its own.
        assert len(set(planned.lock_expiry)) == len(_ALIASES)
        # Every member's capture runs under the same deadline: the same TERM deadline and the same kill grace.
        deadlines = {thm._capture_deadline(command) for command in planned.commands}
        assert len(deadlines) == 1, deadlines
        ((grace, duration),) = deadlines
        assert grace == KILL_GRACE_SECONDS
        # The deadline is the longest whole-second capture that, with its kill grace and cleanup margin, fits in what
        # is left of the lease that ends first ...
        reserved = grace + CLEANUP_MARGIN_SECONDS
        assert duration + reserved <= planned.lease_left < duration + 1 + reserved
        # ... so, on the clock every host shares here, each capture ends, margins included, before any lock expires.
        assert planned.planned_at + duration + reserved <= min(planned.lock_expiry)
        # And each member's capture is cut, on its host as it starts, to the time left before its own lock's expiry.
        assert [thm._capture_lock_expiry(command) for command in planned.commands] == list(planned.lock_expiry)
