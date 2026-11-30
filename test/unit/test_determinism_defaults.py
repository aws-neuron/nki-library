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

"""Exercise default determinism checking through the hardware test orchestration path."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from test.unit.kernel_backend_fakes import make_kernel_options, make_test_context
from test.utils.bir_neff_cache import CachedCompiledKernel
from test.utils.common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    TKG_INFERENCE_ARGS,
    CompilerArgs,
    InferenceArgs,
    KernelArgs,
    LazyGoldenGenerator,
    Platforms,
    TraceMode,
    ValidationArgs,
)
from test.utils.exceptions import ValidationException
from test.utils.hold_budget import resolve_hold_budget
from test.utils.kernel_backend import KernelBackend
from test.utils.profiler_utils import CaptureTimeout


@pytest.fixture
def backend(tmp_path: Path) -> KernelBackend:
    args = KernelArgs(kernel_func=lambda: None, compiler_input=CompilerArgs(platform_target=Platforms.TRN2))
    (tmp_path / INF_ARTIFACT_DIR_NAME).mkdir()
    return KernelBackend(make_test_context(tmp_path), args, make_kernel_options())


@pytest.mark.parametrize("collective_ranks", [1, 2])
@pytest.mark.parametrize(
    "inference_args,num_runs,save_all",
    [
        (InferenceArgs(), 3, True),
        (InferenceArgs(enable_determinism_check=False), 1, False),
        (TKG_INFERENCE_ARGS, 10, True),
    ],
)
def test_hardware_command_uses_defaults(backend: KernelBackend, collective_ranks, inference_args, num_runs, save_all):
    args = backend.request
    args.validation_args = ValidationArgs(
        golden_output=LazyGoldenGenerator(output_ndarray={"out": np.zeros(1, dtype=np.float32)})
    )
    args.inference_args = InferenceArgs(
        enable_determinism_check=inference_args.enable_determinism_check,
        num_runs=inference_args.num_runs,
        collective_ranks=collective_ranks,
    )
    host = MagicMock()
    backend._run_profiler_on_host(
        host,
        {},
        backend.context.collector,
        artifacts_dir=backend.context.output_directory,
        hold_budget=resolve_hold_budget(None),
    )
    request, render_member, _ = host.execute_inference.call_args.args
    command = render_member(SimpleNamespace(capture_timeout=CaptureTimeout.within(60)))
    assert request.collective_ranks == collective_ranks
    expected_outputs = {
        (f"output_worker_{rank}/" if collective_ranks > 1 else "") + ("out" if run == 1 else f"out.{run}")
        for rank in range(collective_ranks)
        for run in (range(1, num_runs + 1) if save_all else [num_runs])
    }
    assert expected_outputs <= request.members[0].required_capture_artifacts.required
    assert f"--num-exec={num_runs}" in command
    assert f"--profile-nth-exec={num_runs}" in command
    if save_all:
        assert "--save-nth-output" not in command
        assert "--write-tensors-per-exec alias" in command
    else:
        assert "--save-nth-output=1" in command
        assert "--write-tensors-per-exec" not in command


@pytest.mark.parametrize("collective_ranks", [1, 2])
@pytest.mark.parametrize("different_run", [None, 2, 3])
def test_default_validation_checks_every_run_and_rank(
    backend: KernelBackend, tmp_path, collective_ranks, different_run
):
    args = backend.request
    if collective_ranks > 1:
        args.inference_args = InferenceArgs(collective_ranks=collective_ranks)
    artifact_dir = tmp_path / INF_ARTIFACT_DIR_NAME
    for rank in range(collective_ranks):
        output_dir = artifact_dir if collective_ranks == 1 else artifact_dir / f"output_worker_{rank}"
        output_dir.mkdir(exist_ok=True)
        for run in range(1, 4):
            name = "out" if run == 1 else f"out.{run}"
            data = b"different" if run == different_run and rank == collective_ranks - 1 else b"reference"
            (output_dir / name).write_bytes(data)

    # Keep the real determinism checker; isolate the unrelated golden-reference comparison.
    with patch("test.utils.kernel_backend.OutputValidator") as validator:
        if different_run is None:
            backend.validate(str(artifact_dir))
            validator.return_value.validate.assert_called_once()
            log = (artifact_dir / "log-validate.txt").read_text()
            assert log.count("Determinism check PASSED (3 runs)") == collective_ranks
        else:
            with pytest.raises(ValidationException, match="Determinism check FAILED"):
                backend.validate(str(artifact_dir))
            validator.assert_not_called()


@pytest.mark.parametrize("collective_ranks", [1, 2])
@pytest.mark.parametrize("different_run", [None, 3])
def test_aliased_outputs_renamed_for_all_runs(backend: KernelBackend, tmp_path, collective_ranks, different_run):
    args = backend.request
    if collective_ranks > 1:
        args.inference_args = InferenceArgs(collective_ranks=collective_ranks)
    backend._compiled_kernel = CachedCompiledKernel(
        neff_path=str(tmp_path / "file.neff"), input_output_aliases={0: "input"}
    )
    artifact_dir = tmp_path / INF_ARTIFACT_DIR_NAME
    for rank in range(collective_ranks):
        output_dir = artifact_dir if collective_ranks == 1 else artifact_dir / f"output_worker_{rank}"
        output_dir.mkdir(exist_ok=True)
        for run in range(1, 4):
            name = "input" if run == 1 else f"input.{run}"
            data = b"different" if run == different_run else b"reference"
            (output_dir / name).write_bytes(data)
        (output_dir / "input.log").write_text("not an output")

    backend._rename_neff_outputs_to_python_names(str(artifact_dir), ["out"], args.inference_args)
    for rank in range(collective_ranks):
        output_dir = artifact_dir if collective_ranks == 1 else artifact_dir / f"output_worker_{rank}"
        assert {path.name for path in output_dir.iterdir()} == {"out", "out.2", "out.3", "input.log"}
    with patch("test.utils.kernel_backend.OutputValidator"):
        if different_run is None:
            backend.validate(str(artifact_dir))
        else:
            with pytest.raises(ValidationException, match="Determinism check FAILED"):
                backend.validate(str(artifact_dir))


@pytest.mark.parametrize("files", [[], ["out"], ["out", "out.2"], ["out", "out.3"], ["out.2", "out.3"]])
@pytest.mark.parametrize("collective_ranks", [1, 2])
def test_missing_run_outputs_cannot_pass(backend: KernelBackend, tmp_path, files, collective_ranks):
    args = backend.request
    args.inference_args = InferenceArgs(collective_ranks=collective_ranks)
    artifact_dir = tmp_path / INF_ARTIFACT_DIR_NAME
    for rank in range(collective_ranks):
        output_dir = artifact_dir if collective_ranks == 1 else artifact_dir / f"output_worker_{rank}"
        output_dir.mkdir(exist_ok=True)
        names = files if rank == collective_ranks - 1 else ["out", "out.2", "out.3"]
        for name in names:
            (output_dir / name).write_bytes(b"reference")
    with patch("test.utils.kernel_backend.OutputValidator") as validator:
        with pytest.raises(ValidationException, match="Determinism check FAILED"):
            backend.validate(str(artifact_dir))
        validator.assert_not_called()


@pytest.mark.parametrize("simulation", [False, True])
def test_opt_out_and_simulation_skip_check(backend: KernelBackend, tmp_path, simulation):
    if simulation:
        backend = KernelBackend(
            make_test_context(tmp_path, trace_mode=TraceMode.Simulator), backend.request, backend.options
        )
    else:
        backend.request.inference_args = InferenceArgs(enable_determinism_check=False)
    with (
        patch("test.utils.kernel_backend.DeterminismChecker") as checker,
        patch("test.utils.kernel_backend.OutputValidator") as validator,
    ):
        backend.validate(str(tmp_path / INF_ARTIFACT_DIR_NAME))
        checker.assert_not_called()
        validator.return_value.validate.assert_called_once()
