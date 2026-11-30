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

import contextlib
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, create_autospec, patch

import pytest

import test.unit.test_host_management as thm
from test.utils.common_dataclasses import KernelArgs, Platforms, TraceMode
from test.utils.exceptions import DeploymentIncompatibleError, InferenceException
from test.utils.host_management import Host, SshHost, SshHostGroup
from test.utils.host_state import ClaimedDeployment, ClaimedMember
from test.utils.metrics_collector import IMetricsCollector, MetricName
from test.utils.test_orchestrator import FilesystemArgs, Orchestrator


class _StopAfterArchCheck(Exception):
    pass


def _node(alias: str) -> SshHost:
    """A 128-core node: 16 devices of 8 cores each."""
    member = create_autospec(SshHost, instance=True)
    member.get_host_id.return_value = alias
    member.get_neuron_device_info.return_value = [SimpleNamespace(nc_count=8) for _ in range(16)]
    return member


def test_run_inference_validates_each_node_of_a_multi_node_target(tmp_path):
    """The per-node architecture check runs on every member, so a two-node target whose combined
    core count is not a single-node size still passes and proceeds to the queue join."""
    group = SshHostGroup(members=(_node("m0"), _node("m1")))
    group.soft_join_queue = MagicMock(side_effect=_StopAfterArchCheck())

    def one_attempt(**_kwargs):
        yield contextlib.nullcontext(group)

    orchestrator = object.__new__(Orchestrator)
    orchestrator.trace_mode = TraceMode.CompileAndInfer
    orchestrator.ucode_lib_path = None
    orchestrator.collector = MagicMock()
    orchestrator.fs_config = cast(
        FilesystemArgs,
        SimpleNamespace(
            artifacts_output_directory_path=str(tmp_path),
            host_manager=SimpleNamespace(get_host_assignment_with_retry=one_attempt),
        ),
    )
    kernel_under_test = SimpleNamespace(
        compiler_input=SimpleNamespace(platform_target=Platforms.TRN2, logical_nc_config=1),
        inference_args=SimpleNamespace(collective_ranks=256, hold_budget_seconds=None, extra_artifact_files=None),
    )

    with pytest.raises(InferenceException) as exc:
        orchestrator._run_inference(cast(KernelArgs, kernel_under_test), {})

    assert isinstance(exc.value.__cause__, _StopAfterArchCheck)
    for member in group.hosts:
        cast(MagicMock, member.get_neuron_device_info).assert_called_once_with()


def test_run_inference_tags_arch_check_failure_with_the_failing_node(tmp_path):
    """An arch-check failure on the second node is attributed to that node, not the group's primary."""
    bad = _node("m1")
    cast(MagicMock, bad.get_neuron_device_info).side_effect = OSError("neuron-ls failed")
    group = SshHostGroup(members=(_node("m0"), bad))
    group.soft_join_queue = MagicMock(side_effect=_StopAfterArchCheck())

    def one_attempt(**_kwargs):
        yield contextlib.nullcontext(group)

    orchestrator = object.__new__(Orchestrator)
    orchestrator.trace_mode = TraceMode.CompileAndInfer
    orchestrator.ucode_lib_path = None
    orchestrator.collector = MagicMock()
    orchestrator.fs_config = cast(
        FilesystemArgs,
        SimpleNamespace(
            artifacts_output_directory_path=str(tmp_path),
            host_manager=SimpleNamespace(get_host_assignment_with_retry=one_attempt),
        ),
    )
    kernel_under_test = SimpleNamespace(
        compiler_input=SimpleNamespace(platform_target=Platforms.TRN2, logical_nc_config=1),
        inference_args=SimpleNamespace(collective_ranks=256, hold_budget_seconds=None, extra_artifact_files=None),
    )

    with pytest.raises(InferenceException) as exc:
        orchestrator._run_inference(cast(KernelArgs, kernel_under_test), {})

    cause = exc.value.__cause__
    assert isinstance(cause, OSError)
    assert cause.failed_host_id == "m1"  # ty: ignore[unresolved-attribute]
    group.soft_join_queue.assert_not_called()


# Neuron-ls reports of 16 and of 8 devices of 4 NeuronCores each: 64 is a core count a trn2 host reports, 32 is not.
_TRN2_HOST_REPORT = thm._neuron_ls_stdout(num_devices=16)
_UNEXPECTED_HOST_REPORT = thm._neuron_ls_stdout(num_devices=8)


def _reporting_host(tmp_path, alias: str, report: str = _TRN2_HOST_REPORT) -> SshHost:
    """A real SshHost whose only remote call, the neuron-ls query, answers with ``report``."""
    return thm._neuron_ls_host(tmp_path, alias, report)


def _orchestrator(tmp_path, host_manager: object, collector: IMetricsCollector | None = None) -> Orchestrator:
    orchestrator = object.__new__(Orchestrator)
    orchestrator.trace_mode = TraceMode.CompileAndInfer
    orchestrator.ucode_lib_path = None
    orchestrator.collector = collector or MagicMock()
    orchestrator.fs_config = cast(
        FilesystemArgs,
        SimpleNamespace(artifacts_output_directory_path=str(tmp_path / "artifacts"), host_manager=host_manager),
    )
    return orchestrator


def _kernel(collective_ranks: int, lnc_config: int = 2) -> KernelArgs:
    return cast(
        KernelArgs,
        SimpleNamespace(
            compiler_input=SimpleNamespace(platform_target=Platforms.TRN2, logical_nc_config=lnc_config),
            inference_args=SimpleNamespace(
                collective_ranks=collective_ranks, hold_budget_seconds=None, extra_artifact_files=None
            ),
        ),
    )


def _offering(target: Host) -> SimpleNamespace:
    """A host manager stand-in whose retry loop offers ``target`` once."""

    def one_attempt(**_kwargs):
        yield contextlib.nullcontext(target)

    return SimpleNamespace(get_host_assignment_with_retry=one_attempt)


def test_arch_check_failure_on_a_deployment_host_rules_out_the_deployment_as_claimed(tmp_path):
    """A host of a multi-node target reporting a core count its platform does not have means the claimed deployment
    cannot run the request; that is reported for the deployment as claimed, before the queue join."""
    aliases = ("m0", "m1", "m2", "m3")
    placement = ClaimedDeployment(
        "dep-1", tuple(ClaimedMember(alias, rank, 128, f"10.0.0.{rank}") for rank, alias in enumerate(aliases))
    )
    members = tuple(
        _reporting_host(tmp_path, alias, _UNEXPECTED_HOST_REPORT if alias == "m2" else _TRN2_HOST_REPORT)
        for alias in aliases
    )
    group = SshHostGroup(members, placement=placement)

    with patch.object(group, "soft_join_queue") as soft_join:
        with pytest.raises(DeploymentIncompatibleError) as exc:
            _orchestrator(tmp_path, _offering(group))._run_inference(_kernel(256), {})

    assert (exc.value.unit_id, exc.value.fingerprint) == ("m0", placement.fingerprint)
    assert "host m2 reports 32 NeuronCores" in exc.value.reason
    soft_join.assert_not_called()


def test_arch_check_failure_on_a_single_host_still_fails_the_request_as_that_hosts_failure(tmp_path):
    host = _reporting_host(tmp_path, "h0", _UNEXPECTED_HOST_REPORT)

    with patch.object(host, "soft_join_queue") as soft_join:
        with pytest.raises(InferenceException) as exc:
            _orchestrator(tmp_path, _offering(host))._run_inference(_kernel(16), {})

    assert not isinstance(exc.value, DeploymentIncompatibleError)
    cause = exc.value.__cause__
    assert isinstance(cause, AssertionError)
    assert cause.failed_host_id == "h0"  # ty: ignore[unresolved-attribute]
    soft_join.assert_not_called()


def test_request_moves_on_from_a_deployment_failing_the_arch_check_to_the_next(tmp_path):
    """Through the host manager: deployment A, the first pick, has a host failing the architecture check, so A is ruled
    out for the request, which goes on to join B's queue; A's hosts stay available."""
    rows = [
        *thm.TestSizeBasedHostRouting._deployment_rows("A"),
        *thm.TestSizeBasedHostRouting._deployment_rows("B", depth=1),
    ]
    hosts = [
        _reporting_host(tmp_path, alias, _UNEXPECTED_HOST_REPORT if alias == "a2" else _TRN2_HOST_REPORT)
        for alias in (rec.resolved.ssh_host for rec in rows)
    ]
    manager = thm.TestPlainTargetProbe._manager(tmp_path, rows, hosts)
    collector = thm._RecordingCollector()
    joined: list[str] = []

    def stop_at_the_queue_join(target: SshHostGroup, **_kwargs) -> None:
        joined.append(target.get_host_id())
        raise _StopAfterArchCheck()

    with patch.object(SshHostGroup, "soft_join_queue", autospec=True, side_effect=stop_at_the_queue_join):
        with pytest.raises(InferenceException) as exc:
            _orchestrator(tmp_path, manager, collector)._run_inference(_kernel(256), {})

    assert isinstance(exc.value.__cause__, _StopAfterArchCheck)
    assert joined == ["b0"]
    assert [rec.available for rec in thm._store_rows(manager)] == [True] * len(rows)
    rejections = [metric for metric in collector.metrics if metric[0] == MetricName.DEPLOYMENT_INCOMPATIBLE_COUNT]
    assert rejections == [(MetricName.DEPLOYMENT_INCOMPATIBLE_COUNT, 1, "Count")]
