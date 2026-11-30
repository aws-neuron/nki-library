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
"""Integration tests for a test bound to a fetched-weight store, from the test harness through the kernel backend's
check to the compile step.

The harness builds the kernel arguments and passes them to a real orchestrator, which holds the store the test is bound
to. Compilation is replaced by a recorder, so a test can tell whether the orchestrator went on to compile, and with
what, or refused the test first.

Two tests run the single-core harness in an inner pytest session, with the testing plugin loaded as in any run and its
real ``test_manager`` fixture, so the store reaches the orchestrator the way a mark brings it there. The other tests
build the orchestrator themselves and call the collective harness.
"""

import copy
import json
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, cast
from unittest.mock import MagicMock

import numpy as np
import pytest

from test.unit.fetched_weights_fakes import (
    BUCKET,
    DESCRIPTION,
    PREFIX,
    REMOTE_ROOT,
    default_store_weights,
    fake_s3_client,
    isolate_session,
    kernel_with_stored_weight,
    make_record,
    manifest_dict,
    orchestrator_config,
    output_dict,
    reference_that_must_not_run,
)
from test.utils import fetched_weights
from test.utils.common_dataclasses import (
    CompilerArgs,
    KernelArgs,
    LazyGoldenGenerator,
    Platforms,
    TraceMode,
)
from test.utils.compilation import kernel_output_names
from test.utils.fetched_weights import (
    FetchedWeightContractError,
    FetchedWeightModeError,
    FetchedWeightRecord,
    clear_manifest_cache,
)
from test.utils.host_management import HostManager
from test.utils.kernel_backend import KernelBackend
from test.utils.metrics_collector import MetricsCollector
from test.utils.pytest_plugin import make_test_manager
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

pytest_plugins = ["pytester"]

# A store id is the first 16 hexadecimal characters of the SHA-256 of "s3://<bucket>/<prefix>/". The literal was
# computed with sha256sum, not with the code under test, and the metadata file below only loads if it is right.
STORE_ID = "4296ff4b9c249785"  # s3://example-bucket/models/alpha/
STORE_LABEL = f"{STORE_ID} ({DESCRIPTION})"

# The outputs of the kernels that the inner sessions test, in the order their output descriptor lists them.
OUTPUT_NAMES = ["y", "stats"]

# The shape of the stored weight and its size in bytes, 512 MiB in bfloat16. A generator builds it as an array with no
# memory behind it, whose strides are all zero, and a copy anywhere along the way would give it real strides.
WEIGHT_SHAPE = (2**14, 2**14)
WEIGHT_BYTES = 2**29

# Where an inner test leaves the error it caught, in the directory of the inner session.
ERROR_FILE = "contract_error.txt"


@pytest.fixture(autouse=True)
def _isolated_session(monkeypatch):
    """Start every test with no cached manifest, and let no option set by the environment reach an orchestrator."""
    isolate_session(monkeypatch)
    yield
    clear_manifest_cache()


class Compilation(NamedTuple):
    """One compilation that an orchestrator started: the arguments of the test and the names its compiler gives the
    outputs."""

    kernel_args: KernelArgs
    output_names: list[str] | None


@pytest.fixture
def compilations(monkeypatch) -> list[Compilation]:
    """The compilations that orchestrators start, in order. No compilation really runs."""
    started: list[Compilation] = []

    def record_compilation(self: KernelBackend) -> None:
        started.append(Compilation(self.request, kernel_output_names(self.request)))

    monkeypatch.setattr(KernelBackend, "compiler", record_compilation)
    return started


# --- Tests that run the single-core harness in an inner pytest session ---

# A store of one rank with two outputs: a large bfloat16 weight ``w`` and a float32 vector ``scale``.
_MANIFEST = manifest_dict(
    [
        output_dict("w", WEIGHT_SHAPE, kernel_dtype="bfloat16"),
        output_dict("scale", (3,), kernel_dtype="float32"),
    ]
)


@pytest.fixture
def serve_store(tmp_path, monkeypatch) -> Callable[[dict[str, Any]], str]:
    """Return a function that makes the store of a manifest available to an inner session and returns the option that
    points the session at a metadata file that lists the store.

    The file and the store's manifest are written under ``tmp_path``, and a fake S3 client serves the manifest.
    """

    def serve(manifest: dict[str, Any]) -> str:
        manifest_file = tmp_path / "manifest.json"
        manifest_file.write_text(json.dumps(manifest))
        client = fake_s3_client(manifest_file.read_bytes())
        monkeypatch.setattr(
            fetched_weights, "get_s3_client_and_session", lambda profile=None: (client, MagicMock(name="session"))
        )
        metadata = tmp_path / "fetched_weights.json"
        entry = {"bucket": BUCKET, "prefix": f"{PREFIX}/", "description": DESCRIPTION}
        metadata.write_text(json.dumps({"remote_root": REMOTE_ROOT, "weights": {STORE_ID: entry}}))
        # One token. In its first pass over the command line pytest does not know the plugin's options yet, and reads
        # the value after an unknown option as a file argument; a file outside the inner session's directory would
        # move the session's rootdir out of it.
        return f"--fetched-weights-file={metadata}"

    return serve


@pytest.fixture
def weights_option(serve_store) -> str:
    """Return the option that points an inner session at a metadata file that lists the store of ``_MANIFEST``."""
    return serve_store(_MANIFEST)


# The start of every inner test module. Its test binds to the store with the mark and runs the single-core harness on
# a kernel whose reference raises, because a test whose weights come from a store has nothing to compare its outputs
# with.
_PRELUDE = f'''\
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from test.utils.common_dataclasses import CompilerArgs, Platforms
from test.utils.fetched_weights import FetchedWeightContractError, fetch_weight
from test.utils.unit_test_framework import UnitTestFramework

STORE_ID = {STORE_ID!r}
OUTPUT_NAMES = {OUTPUT_NAMES!r}
WEIGHT_SHAPE = {WEIGHT_SHAPE!r}


def descriptor(kernel_input):
    return dict((name, np.zeros((2, 4), np.float32)) for name in OUTPUT_NAMES)

'''

# The kernel and the generator of a test that matches the store. The generator passes the weight as an array with no
# memory behind it, as it does for a weight too large to build.
_MATCHING_KERNEL = '''
def kernel(x, w, scale):
    return x, w, scale


def torch_ref(x, w, scale):
    raise AssertionError("the reference must not run when the weights come from a store")


def generator(test_config):
    stand_in = np.broadcast_to(np.zeros((), ml_dtypes.bfloat16), WEIGHT_SHAPE)
    return {"x": np.ones((2, 3), np.float32), "w": stand_in, "scale": np.ones((3,), np.float32)}
'''

_MATCHING_TEST = (
    _MATCHING_KERNEL
    + '''
@fetch_weight(id=STORE_ID)
def test_stored(test_manager):
    framework = UnitTestFramework(test_manager, kernel, generator, torch_ref, descriptor)
    framework.run_test(None, CompilerArgs(platform_target=Platforms.TRN2))
'''
)

# The same kernel and generator, run against a store whose manifest contradicts itself: the test expects the contract
# to fail and leaves the message in the error file.
_CONTRADICTED_TEST = (
    _MATCHING_KERNEL
    + f'''
@fetch_weight(id=STORE_ID)
def test_stored(test_manager):
    framework = UnitTestFramework(test_manager, kernel, generator, torch_ref, descriptor)
    with pytest.raises(FetchedWeightContractError) as raised:
        framework.run_test(None, CompilerArgs(platform_target=Platforms.TRN2))
    Path({ERROR_FILE!r}).write_text(str(raised.value))
'''
)

# The kernel names the store's second weight ``scale_v2``, not ``scale``, and the generator builds the first weight with
# the wrong dtype and shape.
_MISMATCHED_TEST = f'''
def kernel(x, w, scale_v2):
    return x, w, scale_v2


def torch_ref(x, w, scale_v2):
    raise AssertionError("the reference must not run when the weights come from a store")


def generator(test_config):
    return {{
        "x": np.ones((2, 3), np.float32),
        "w": np.zeros((2, 4), np.float32),
        "scale_v2": np.ones((3,), np.float32),
    }}


@fetch_weight(id=STORE_ID)
def test_stored(test_manager):
    framework = UnitTestFramework(test_manager, kernel, generator, torch_ref, descriptor)
    with pytest.raises(FetchedWeightContractError) as raised:
        framework.run_test(None, CompilerArgs(platform_target=Platforms.TRN2))
    Path({ERROR_FILE!r}).write_text(str(raised.value))
'''


def _run_inner_session(pytester: pytest.Pytester, test_body: str, weights_option: str) -> pytest.RunResult:
    """Run the inner test module made of the prelude and ``test_body``, in compile-only mode."""
    pytester.makepyfile(_PRELUDE + textwrap.dedent(test_body))
    return pytester.runpytest_inprocess("-p", "no:cacheprovider", "--test-mode", "compile-only", weights_option)


def test_matching_generator_compiles_without_a_golden(pytester, weights_option, compilations):
    result = _run_inner_session(pytester, _MATCHING_TEST, weights_option)

    result.assert_outcomes(passed=1)
    assert [compilation.output_names for compilation in compilations] == [OUTPUT_NAMES]
    compilation = compilations[0]
    # The compiler is given the output names of the descriptor. The golden holds only the output shapes: with no
    # generator, validation has nothing to compare with, and the reference, which raises if it runs, is not asked.
    validation_args = compilation.kernel_args.validation_args
    assert validation_args is not None
    golden_output = validation_args.golden_output
    assert isinstance(golden_output, LazyGoldenGenerator)
    assert golden_output.lazy_golden_generator is None
    assert golden_output.golden is None
    # The weight reaches the compiler as the generator built it, with no copy made along the way.
    kernel_input = compilation.kernel_args.kernel_input
    assert isinstance(kernel_input, dict)
    assert kernel_input["w"].strides == (0, 0)
    assert kernel_input["w"].shape == WEIGHT_SHAPE


def test_mismatched_generator_fails_before_compile(pytester, weights_option, compilations):
    result = _run_inner_session(pytester, _MISMATCHED_TEST, weights_option)

    result.assert_outcomes(passed=1)
    assert compilations == []
    header, *problems = (pytester.path / ERROR_FILE).read_text().split("\n  - ")
    assert STORE_LABEL in header
    assert len(problems) == 3
    for fragment in ("dtype float32", "shape (2, 4)", "'scale' matches no kernel argument"):
        assert sum(fragment in problem for problem in problems) == 1, fragment


def _manifest_with_a_weight_file_of(size: int) -> dict[str, Any]:
    """Return ``_MANIFEST`` with the file of the weight ``w`` given ``size`` bytes."""
    manifest = copy.deepcopy(_MANIFEST)
    (entry,) = (entry for entry in manifest["files"] if entry["output"] == "w")
    entry["bytes"] = size
    return manifest


def test_a_manifest_whose_file_sizes_contradict_its_kernel_reading_fails_before_compile(
    pytester, serve_store, compilations
):
    # The generator matches the dtype and shape the manifest declares for the weight, but the manifest gives the weight's
    # file half the bytes that reading takes.
    option = serve_store(_manifest_with_a_weight_file_of(WEIGHT_BYTES // 2))

    result = _run_inner_session(pytester, _CONTRADICTED_TEST, option)

    result.assert_outcomes(passed=1)
    assert compilations == []
    header, *problems = (pytester.path / ERROR_FILE).read_text().split("\n  - ")
    assert STORE_LABEL in header
    assert len(problems) == 1
    for fragment in ("argument 'w'", f"{WEIGHT_BYTES} bytes", f"{WEIGHT_BYTES // 2} bytes"):
        assert fragment in problems[0]


# --- Tests that build the orchestrator and call a harness directly ---


def _orchestrator(tmp_path: Path, record: FetchedWeightRecord) -> Orchestrator[KernelArgs]:
    """A real orchestrator in compile-only mode for a test bound to the store of ``record``, writing to ``tmp_path``, made
    as the ``test_manager`` fixture makes it."""
    return make_test_manager(
        orchestrator_config(tmp_path),
        TraceMode.CompileOnly,
        cast(HostManager, MagicMock()),
        MetricsCollector(),
        fetched_weight=record,
    )


def _inputs_of_rank(*, rank_id: int) -> dict[str, Any]:
    return {"x": np.full((2, 3), rank_id, np.float32), "w": default_store_weights()}


def _compiler_args(**options: Any) -> CompilerArgs:
    return CompilerArgs(platform_target=Platforms.TRN2, **options)


def _collective_framework(orchestrator: Orchestrator, collective_ranks: int) -> CollectiveUnitTestFramework:
    return CollectiveUnitTestFramework(
        orchestrator, kernel_with_stored_weight, reference_that_must_not_run, _inputs_of_rank, collective_ranks
    )


def test_collective_rank_mismatch_fails_before_compile(compilations, tmp_path):
    record = make_record(rank_count=4)
    framework = _collective_framework(_orchestrator(tmp_path, record), collective_ranks=2)

    with pytest.raises(FetchedWeightContractError) as raised:
        framework.run_test(None, _compiler_args(), output_keys=["y"])

    message = str(raised.value)
    assert record.label in message
    assert "rank count: the store has 4, the test has 2" in message
    assert compilations == []


def test_reused_input_directory_with_store_fails_before_compile(compilations, tmp_path):
    framework = _collective_framework(_orchestrator(tmp_path, make_record(rank_count=2)), collective_ranks=2)

    with pytest.raises(FetchedWeightModeError, match="input_artifacts_directory"):
        framework.run_test(None, _compiler_args(), output_keys=["y"], input_artifacts_directory="/earlier/profile")

    assert compilations == []
