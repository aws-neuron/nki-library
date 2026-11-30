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

import re
from types import SimpleNamespace
from typing import cast

from test.unit.kernel_backend_fakes import make_kernel_options, make_test_context
from test.unit.test_orchestrator_inference_request import _ExecutionHost, _plan
from test.utils.common_dataclasses import (
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    Platforms,
)
from test.utils.hold_budget import HoldBudget, HoldBudgetSource
from test.utils.host_management import Host
from test.utils.kernel_backend import KernelBackend
from test.utils.kernel_inputs import reuse_per_rank_inputs
from test.utils.metrics_collector import IMetricsCollector, NoopMetricsCollector
from test.utils.profiler_utils import CaptureTimeout


def test_env_var_points_at_uploaded_lib(tmp_path):
    """The runtime is pointed at the library by its path in the capture's working directory, where it is uploaded with
    the artifacts: the request the host is given carries the variable, and the capture the host renders exports it."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    ucode_lib = tmp_path / "libcustom_ucode.so"
    ucode_lib.write_bytes(b"ucode")

    context = make_test_context(
        artifacts_dir, collector=cast(IMetricsCollector, SimpleNamespace(metrics_enabled=False))
    )
    options = make_kernel_options(ucode_lib_path=str(ucode_lib))

    kernel_under_test = KernelArgs(
        kernel_func=lambda: None,
        compiler_input=CompilerArgs(
            platform_target=Platforms.TRN3,
            logical_nc_config=1,
        ),
        inference_args=InferenceArgs(),
    )
    execution_host = _ExecutionHost(str(tmp_path / "collected"))

    KernelBackend(context, kernel_under_test, options)._run_profiler_on_host(
        cast(Host, execution_host),
        {},
        NoopMetricsCollector(),
        artifacts_dir=str(artifacts_dir),
        hold_budget=HoldBudget(effective_seconds=60, source=HoldBudgetSource.DEFAULT, requested_seconds=None),
    )

    ((request, render_member),) = execution_host.inferences
    assert request.env_vars["NEURON_RT_UCODE_LIB_PATH"] == f"./{ucode_lib.name}"
    exports = re.search(r"\bexport ([^&]+) && ", render_member(_plan(CaptureTimeout.within(60))))
    assert exports is not None
    assert f"NEURON_RT_UCODE_LIB_PATH=./{ucode_lib.name}" in exports.group(1).split()


def test_reuses_per_rank_input_manifest_with_absolute_paths(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "input-0.bin").write_bytes(b"0")
    (source / "input-1.bin").write_bytes(b"1")
    (source / "2rank_inputs.txt").write_text("x input-0.bin\nx input-1.bin\n")

    result = reuse_per_rank_inputs(
        str(output),
        str(source),
        2,
    )

    assert result == {"--multi-input": "2rank_inputs.txt"}
    assert (output / "2rank_inputs.txt").read_text().splitlines() == [
        f"x {source / 'input-0.bin'}",
        f"x {source / 'input-1.bin'}",
    ]
