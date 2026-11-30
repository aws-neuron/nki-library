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
"""Stand-ins for the unit tests of kernel tests: the options of a session, the context the lifecycle lends a test, and
a factory of kernel backends that keeps the backends it makes."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn, cast

import pytest

from test.utils.backend import TestContext
from test.utils.common_dataclasses import KernelArgs, NKICompilationMode, TraceMode
from test.utils.host_management import HostManager
from test.utils.host_runner import HostRunner
from test.utils.kernel_backend import KernelBackend, kernel_backend_factory
from test.utils.kernel_options import KernelOptions
from test.utils.metrics_collector import IMetricsCollector, MetricsCollector


def make_kernel_options(**overrides: Any) -> KernelOptions:
    """The options of a session of kernel tests given no option: the tracer frontend, hardware profiling on, the Neuron
    tools looked up on the PATH, neuronx-cc's jobs left uncapped, no fetched-weight store and every other option off.
    ``overrides`` replace any of them."""
    options: dict[str, Any] = {
        "perf_analysis_enabled": False,
        "hw_profile_enabled": True,
        "profiler_binary_path": "neuron-explorer",
        "explorer_binary_path": "neuron-explorer",
        "enable_kernel_debugging": False,
        "skip_core_reset": False,
        "enable_dge_notifs": False,
        "enable_validation_histograms": False,
        "nki_compilation_mode": NKICompilationMode.tracer,
        "compile_mode": None,
        "fetched_weight": None,
        "debugger_interactive": False,
        "debugger_core_id": 0,
        "neuronx_cc_jobs": None,
        "neuronx_cc_cache_path": None,
        "upload_profile_to_explorer": None,
        "ucode_lib_path": None,
        **overrides,
    }
    return KernelOptions(**options)


class _NoHosts:
    """The hosts of a session that offers none: a test that asks for a host fails, rather than running without one."""

    def get_host_assignment_with_retry(self, **_kwargs: Any) -> NoReturn:
        pytest.fail("the test asked for a host, but its context was made without a host manager")


def make_test_context(
    output_directory: Path | str,
    *,
    collector: IMetricsCollector | None = None,
    host_manager: HostManager | None = None,
    **overrides: Any,
) -> TestContext:
    """The context of a test that writes to ``output_directory``, in a compile-and-infer session whose collector is
    ``collector``, by default a new one, and whose hosts ``host_manager`` offers, by default none, so that a test that
    asks for a host fails: the session's host runner runs on the two, and the test records no junit property and cleans
    up after itself on the hosts and nowhere else. ``overrides`` replace any other field."""
    collector = MetricsCollector() if collector is None else collector
    host_manager = cast(HostManager, _NoHosts()) if host_manager is None else host_manager
    fields: dict[str, Any] = {
        "trace_mode": TraceMode.CompileAndInfer,
        "collector": collector,
        "output_directory": str(output_directory),
        "test_directory_name": os.path.basename(output_directory),
        "record_property": None,
        "hosts": HostRunner(host_manager, collector),
        "host_manager": host_manager,
        "skip_remote_cleanup": False,
        "force_local_cleanup": False,
        **overrides,
    }
    return TestContext(**fields)


@dataclass
class RecordingKernelBackendFactory:
    """Makes the kernel backends of a session with ``options`` as ``kernel_backend_factory`` makes them, and keeps each
    one it makes in ``made``, in order."""

    options: KernelOptions = field(default_factory=make_kernel_options)
    made: list[KernelBackend] = field(default_factory=list)

    def __call__(self, context: TestContext, kernel_args: KernelArgs) -> KernelBackend:
        backend = kernel_backend_factory(self.options)(context, kernel_args)
        self.made.append(backend)
        return backend
