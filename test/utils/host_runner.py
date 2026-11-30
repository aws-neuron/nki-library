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
"""Running the part of a test that needs a hardware host.

A test describes that part as a ``HostJob``: the hosts it needs, the hardware-hold budget it holds their cores for, and
what it does with a host. ``HostRunner.run`` claims hosts from the session's host manager one attempt at a time; each
attempt has the job check the host, checks the host's architecture, joins the host's core queue, and has the job prepare
the host and run on it. When the host manager absorbs the failure of an attempt, the runner goes on to the next host.
"""

import logging
from contextlib import AbstractContextManager, closing
from typing import Protocol

from .common_dataclasses import NeuronDeviceInfo, Platforms
from .exceptions import DeploymentIncompatibleError, InferenceException
from .hold_budget import MAX_HOLD_BUDGET_SECONDS, HoldBudget
from .host_management import Host, HostManager, SshHostGroup, tag_failed_host
from .metrics_collector import IMetricsCollector, MetricName

# NeuronCore counts, summed over its devices, that a host of a supported platform reports.
_HOST_NEURON_CORE_COUNTS = (4, 8, 16, 32, 64, 128)


class HostJob[Prepared, Result](Protocol):
    """What a test runs on a hardware host, and the hosts it needs, as ``HostRunner.run`` runs it.

    In each attempt on a host the host manager offers, the runner calls ``check_host``, then checks the host's
    architecture and joins its core queue, then calls ``prepare_host`` and, while the host stays prepared,
    ``run_on_host``. What any of them raises fails the attempt: when the host manager absorbs the failure, the runner
    goes on to the next host it offers; otherwise ``HostRunner.run`` raises it, wrapped in an ``InferenceException``
    unless it is one.
    """

    @property
    def platform_target(self) -> Platforms:
        """Platform of the hosts the job may run on."""
        ...

    @property
    def collective_ranks(self) -> int:
        """Number of ranks the job runs, which decides how many cores its host needs."""
        ...

    @property
    def lnc_config(self) -> int:
        """Logical core configuration the job runs at."""
        ...

    @property
    def hold_budget(self) -> HoldBudget:
        """Hardware-hold budget the job holds its cores for, which its queue slot carries."""
        ...

    def check_host(self, host: Host) -> None:
        """Check an offered host, first: before its architecture check, its place in the core queue and any upload, and
        outside the attempt's timers. What it raises fails the attempt."""
        ...

    def prepare_host(self, host: Host) -> AbstractContextManager[Prepared]:
        """Prepare an offered host once it has passed its architecture check and joined its core queue. The host stays
        prepared while the returned context is open, and what the context yields is handed to ``run_on_host``. What the
        context raises, as it is entered or exited, fails the attempt."""
        ...

    def run_on_host(self, host: Host, prepared: Prepared) -> Result:
        """Run on an offered host while it is prepared, given what its preparation yielded, and return the result,
        which ``HostRunner.run`` returns. What it raises fails the attempt."""
        ...


class HostRunner:
    """Runs host jobs on the hosts that ``host_manager`` offers, timing their attempts and joining their hosts' core
    queues with ``collector``."""

    def __init__(self, host_manager: HostManager, collector: IMetricsCollector) -> None:
        self._host_manager = host_manager
        self._collector = collector

    def run[Prepared, Result](self, job: HostJob[Prepared, Result]) -> Result | None:
        """Claim a host, have ``job`` check it, check its architecture, soft-join its queue, and have ``job`` prepare it
        and run on it, retrying as the host manager decides.

        The host manager offers hosts one attempt at a time. An attempt has the job check the host (``check_host``),
        outside the attempt's timers, then checks the host's NeuronCore count against the job's ``platform_target``
        (timed as ``HOST_ARCH_VALIDATION_TIME``), joins the host's core queue for the job's ``hold_budget`` before the
        host is prepared, and has the job prepare the host (``prepare_host``) and run on it (``run_on_host``) while it
        stays prepared; the attempt from its architecture check on is timed as ``INFERENCE_TIME_TOTAL``. When the host
        manager absorbs the failure of an attempt, the loop goes on to the next host it offers.

        Returns:
            What ``run_on_host`` returned in the attempt that ran; None if the host manager ended without offering an
            attempt that ran.

        Raises:
            InferenceException: The host manager could not offer a host, or an attempt failed without the host manager
                absorbing the failure: the exception itself if it is one, otherwise a new one with the failure as its
                cause.
        """
        try:
            with closing(
                self._host_manager.get_host_assignment_with_retry(
                    platform_target=job.platform_target,
                    collector=self._collector,
                    collective_ranks=job.collective_ranks,
                    lnc_config=job.lnc_config,
                )
            ) as host_assignment_generator:
                for host_assignment_attempt in host_assignment_generator:
                    with host_assignment_attempt as execution_host:
                        # The check stays outside the timers below. A timer records even when its block raises, and a
                        # metric reaches the results by its first data point only, so an attempt given up here would
                        # otherwise stand for the whole inference time.
                        job.check_host(execution_host)

                        with self._collector.timer(MetricName.INFERENCE_TIME_TOTAL):
                            with self._collector.timer(MetricName.HOST_ARCH_VALIDATION_TIME):
                                self._confirm_host_arch(execution_host, job.platform_target)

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
                                collector=self._collector,
                                collective_ranks=job.collective_ranks,
                                lnc_config=job.lnc_config,
                                hold_budget_seconds=job.hold_budget.effective_seconds,
                            )

                            with job.prepare_host(execution_host) as prepared:
                                return job.run_on_host(execution_host, prepared)
        except Exception as e:
            if isinstance(e, InferenceException):
                raise e
            raise InferenceException(e) from e
        return None

    def _confirm_host_arch(self, target: Host, platform_target: Platforms) -> None:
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
                mismatch = self._host_arch_mismatch(host, platform_target)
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

    def _host_arch_mismatch(self, host: Host, platform_target: Platforms) -> str | None:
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


def record_hold_budget(collector: IMetricsCollector, hold_budget: HoldBudget) -> None:
    """Record ``hold_budget`` on ``collector`` as the effective hardware-hold budget of the test being executed, and log
    where it came from."""
    collector.record_metric(MetricName.HOLD_BUDGET_EFFECTIVE_SECONDS, hold_budget.effective_seconds, "Seconds")
    logging.info(
        f"Hardware-hold budget {hold_budget.effective_seconds}s "
        f"(source: {hold_budget.source.value}, maximum {MAX_HOLD_BUDGET_SECONDS}s)"
    )
