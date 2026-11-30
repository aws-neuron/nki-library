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
"""The kinds of test the orchestrator runs.

``Orchestrator.execute`` runs every test through the same stages, in the same order, and chooses from the session's
trace mode which of them run. A ``Backend`` is one kind of test: it supplies what each stage does for that kind of test,
from the checks before the test starts, the request it compiles and its compiler, through its inputs, its inference and
the collection and check of its results, to the parse of its artifacts and the end of the test. The session's
``BackendFactory`` makes the backend of each test from the test's request and the ``TestContext`` the session lends the
test.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from .common_dataclasses import JunitProperty, TraceMode
from .compilation import Compiler
from .exceptions import TestStatus
from .host_management import HostManager
from .host_runner import HostRunner
from .metrics_collector import IMetricsCollector


@dataclass(frozen=True)
class TestContext:
    """What the session lends one test, made before the test's output directory is prepared.

    Attributes:
        trace_mode: How far the session takes each test: tracing, compiling, simulating or running on hardware.
        collector: Where the test's metrics and dimensions are recorded.
        output_directory: Absolute path of the test's output directory, which the orchestrator prepares once the
            backend has admitted the test.
        test_directory_name: Name of the test's output directory, made from the name of the running pytest test.
        record_property: Reports a junit property of the test; None when the session records none.
        hosts: Runs the part of the test that needs a hardware host on the hosts of the session.
        host_manager: The session's hosts, which ``hosts`` runs on.
        skip_remote_cleanup: Whether the working directories the test makes on hosts stay there once the test is done
            with them (``--skip-remote-cleanup``).
        force_local_cleanup: Whether the test's local files are removed once they are no longer needed, whatever the
            test's outcome (``--force-local-cleanup``).
    """

    # Named like a test class, which pytest would otherwise try to collect from the test modules that import it.
    __test__ = False

    trace_mode: TraceMode
    collector: IMetricsCollector
    output_directory: str
    test_directory_name: str
    record_property: Callable[[JunitProperty], None] | None
    hosts: HostRunner
    host_manager: HostManager
    skip_remote_cleanup: bool
    force_local_cleanup: bool


class Backend[Request, Artifact, Inputs](Protocol):
    """A kind of test, whose stages ``Orchestrator.execute`` runs: the backend supplies what each stage does for its
    kind of test. The orchestrator passes the arguments of each hook by position.

    The orchestrator calls ``admit``, then prepares the test's output directory, emptied of what an earlier run left in
    it unless the session replays debugger runs (``--debugger-replay``), and starts the test's clock. It then calls
    ``plan`` and ``compiler``, compiles ``request`` under the compilation timer when there is a compiler, and gives
    ``compiled`` what the compile returned, or None when nothing was compiled. A trace-only or compile-only test stops
    there. Any other test dumps its inputs with ``dump_inputs``, under the input-dump timer, then calls ``infer`` with
    them, ``collect`` with the directory the inference collected its results to, and the check of its trace mode:
    ``separate`` with the inputs in the compile-and-infer-and-separate mode, ``debug`` with the results directory in the
    debugger mode and ``validate`` with it in every other mode. Under ``--force-local-cleanup`` the ``.bin`` files of
    the output directory, the dumped inputs, are deleted once ``collect`` and the check have run, however they end; a
    failed inference keeps them.

    In the debugger mode breakpoints are off (PYTHONBREAKPOINT is "0") from ``plan`` through ``collect``, and back as
    the session set them for ``debug``, or as the test ends if it fails before ``debug``. A debugger replay calls none
    of the hooks from ``plan`` to ``collect`` and leaves breakpoints as the session set them: it calls ``debug`` with
    the directory of the results an earlier run collected into the test's output directory, ``infer_result``, and fails
    with an ``InferenceException`` when there is no such directory.

    However the test ends after its start, the orchestrator then records the test's dimensions (``name``,
    ``logical_nc_config`` and its status), calls ``parse_artifacts`` under the artifact-parse timer, records -1 for each
    phase metric the test did not record and calls ``finish`` with the status. ``finish`` is called even when
    ``parse_artifacts`` or the -1 fills raise; an exception from ``parse_artifacts`` skips the fills.

    A ``CompilationException``, ``InferenceException`` or ``ValidationException`` raised by the hooks from ``plan`` to
    the check or by the compile is recorded with its status, or as an expected failure in a negative test, and raised,
    as is the ``InferenceException`` of a debugger replay that finds no results. Any other exception raised there, an
    interrupt included, is recorded as ``TEST_EXECUTION_FAILURE`` and raised; a pytest skip or xfail is raised with a
    successful status. An exception raised by ``parse_artifacts``, the fills or ``finish`` is raised in place of any the
    test raised, and one from ``finish`` in place of one from ``parse_artifacts``. Unless it is a pytest skip or xfail,
    it fails a successful test: the test's dimensions are recorded again with ``TEST_EXECUTION_FAILURE``, which
    ``finish`` is given if it has not run yet.
    """

    @property
    def name(self) -> str:
        """What the test runs, recorded as its ``KernelAPI`` dimension."""
        ...

    @property
    def logical_nc_config(self) -> int:
        """The logical NeuronCore configuration the test runs at, recorded as its ``LNCCores`` dimension."""
        ...

    @property
    def request(self) -> Request:
        """What the compiler compiles."""
        ...

    def admit(self) -> None:
        """Called first, before the test's output directory is prepared or its clock started. A test this rejects
        raises here, so that no status and no phase metric is recorded for it.

        ``parse_artifacts`` and ``finish`` are not called for a test that fails before it starts, here or while its
        output directory is prepared or its clock started, so ``admit`` must not take anything that the end of the test
        has to give back, such as a setting to restore."""
        ...

    def plan(self) -> None:
        """Called once the test has started, before its compiler is made; raises to fail a test that cannot run as
        declared before anything is compiled."""
        ...

    def compiler(self) -> Compiler[Request, Artifact] | None:
        """The compiler of ``request``, made after ``plan``; None when nothing is compiled. Making the compiler is not
        timed, and a failure to make it is raised as it is rather than as a compilation failure."""
        ...

    def compiled(self, artifact: Artifact | None, /) -> None:
        """Called once the compile step is done, with what the compile returned; None when nothing was compiled. Not
        called when the compile fails. A trace-only or compile-only test stops once this returns."""
        ...

    def dump_inputs(self) -> Inputs:
        """The inputs of the request, dumped where ``infer`` reads them; called under the input-dump timer after
        ``compiled``, in a trace mode that runs the request."""
        ...

    def infer(self, inputs: Inputs, /) -> str | None:
        """Called after ``dump_inputs`` with the inputs it returned, to run the request on them: the compiled request,
        or, in the simulator mode, where nothing is compiled, the request itself. Returns the directory the results were
        collected to, ``infer_result`` of the test's output directory, where a debugger replay later finds them; None
        when none were collected."""
        ...

    def collect(self, result_dir: str | None, /) -> None:
        """Called after ``infer`` with the directory it returned, to process the results there before the check: for
        example, to rename them or to derive metrics from them."""
        ...

    def separate(self, inputs: Inputs, /) -> None:
        """The check of the compile-and-infer-and-separate mode, called after ``collect`` with the inputs ``infer`` ran
        on."""
        ...

    def debug(self, result_dir: str | None, /) -> None:
        """The check of the debugger mode, called after ``collect`` with the directory ``infer`` returned, once
        breakpoints are back on. In a debugger replay it is the only hook called between ``admit`` and
        ``parse_artifacts``, with the directory of the results an earlier run collected."""
        ...

    def validate(self, result_dir: str | None, /) -> None:
        """The check of every other trace mode that runs the request, called after ``collect`` with the directory
        ``infer`` returned."""
        ...

    def parse_artifacts(self) -> None:
        """Parse the test's artifacts into its metrics; called under the artifact-parse timer once the test's dimensions
        are recorded, however the test ended after its start, before -1 is recorded for the phases that did not run. An
        exception raised here skips those -1 fills, but not ``finish``."""
        ...

    def finish(self, status: TestStatus, /) -> None:
        """Called last, however the test ended after its start, even when ``parse_artifacts`` or the -1 fills raise,
        with the status recorded for the test: ``TEST_EXECUTION_FAILURE`` for a successful test whose
        ``parse_artifacts`` or fills raised an exception other than a pytest skip or xfail."""
        ...


# Makes the backend that runs one test of a session from the test's context and request, before the test is admitted.
type BackendFactory[Request] = Callable[[TestContext, Request], Backend[Request, Any, Any]]
