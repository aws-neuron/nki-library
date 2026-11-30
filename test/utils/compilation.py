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
"""Compilation of a test's request into an artifact, behind one interface.

A ``Compiler`` handles one kind of request. ``timed_compile`` runs any compiler under the compilation timer and reports
its failure as a ``CompilationException``. ``NkiKernelCompiler`` compiles the kernel under test with the tracer, naming
the kernel's outputs as ``kernel_output_names`` does.

Importing the tracer loads the NKI compiler, so this module does not import it: ``NkiKernelCompiler`` imports it when it
is made.
"""

import logging
import os
import re
import subprocess
import traceback
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .common_dataclasses import (
    CompilerArgs,
    KernelArgs,
    LazyGoldenGenerator,
    NKICompilationMode,
    TraceMode,
    normalize_golden_output,
    normalize_kernel_input,
)
from .exceptions import CompilationException
from .metrics_collector import IMetricsCollector, MetricName
from .tensor_files import dump_tensors

if TYPE_CHECKING:
    from .bir_neff_cache import CompiledKernel


class ModeSupport(Enum):
    """How a compiler handles a test run in a given trace mode."""

    RUN = "run"
    """The compiler compiles the request."""
    SKIP = "skip"
    """The compiler compiles nothing in this mode, and the test's backend decides what that means: a kernel test runs
    uncompiled."""
    REJECT = "reject"
    """The compiler cannot serve this mode: the test's backend fails a test run in it before the test starts (see
    ``ModeRejected``)."""


class ModeRejected(CompilationException):
    """The test's compiler rejects its trace mode (see ``ModeSupport.REJECT``)."""


@dataclass(frozen=True)
class CompileSettings:
    """The session options a kernel compiler is made with (see ``NkiKernelCompiler``).

    Attributes:
        nki_compilation_mode: Frontend the session compiles with, unless a test pins its own.
        compile_mode: Allocator/scheduler flow the session compiles with, unless a test pins its own; None leaves the
            choice to the tracer.
        neuronx_cc_cache_path: S3 location of the NEFF cache; None or empty disables the cache.
    """

    nki_compilation_mode: NKICompilationMode
    compile_mode: str | None
    neuronx_cc_cache_path: str | None


@dataclass(frozen=True)
class CompileContext:
    """What one compilation runs under.

    Attributes:
        trace_mode: Mode the test runs in.
        output_dir: Directory the compilation writes its artifacts to.
        collector: Collector the compilation records its metrics on.
    """

    trace_mode: TraceMode
    output_dir: str
    collector: IMetricsCollector


class Compiler[Request, Artifact](Protocol):
    """Compiles a request into an artifact.

    ``compile`` neither times itself nor wraps its failures: ``timed_compile`` does both.
    """

    @staticmethod
    def supports(mode: TraceMode) -> ModeSupport:
        """How this compiler handles a test run in ``mode``. Static, so that it is answered before a compiler is made,
        which may load the compiler's toolchain."""
        ...

    def compile(self, request: Request, ctx: CompileContext) -> Artifact:
        """The artifact compiled from ``request``. A failure propagates as raised."""
        ...


def compilation_failure_message(e: Exception) -> str:
    """The report of a compilation failure: the exception, the return code and output of a failed subprocess, and the
    traceback."""
    # Print full exception details including stdout, stderr, and stacktrace
    error_msg = f"Compilation failed with exception: {type(e).__name__}: {str(e)}\n"

    # If it's a CalledProcessError, include stdout and stderr
    if isinstance(e, subprocess.CalledProcessError):
        error_msg += f"\nReturn code: {e.returncode}\n"
        error_msg += f"\nStdout:\n{e.stdout}\n" if e.stdout else "\nStdout: (empty)\n"
        error_msg += f"\nStderr:\n{e.stderr}\n" if e.stderr else "\nStderr: (empty)\n"

    # Add full stacktrace
    error_msg += f"\nFull traceback:\n{''.join(traceback.format_tb(e.__traceback__))}"
    return error_msg


def timed_compile[Request, Artifact](
    compiler: Compiler[Request, Artifact], request: Request, ctx: CompileContext
) -> Artifact:
    """Compile ``request`` with ``compiler``, recording the compilation time over the call, also when it fails.

    Raises:
        CompilationException: ``compiler`` raised. Its message reports the failure (see
            ``compilation_failure_message``) and the failure is the exception's cause.
    """
    try:
        with ctx.collector.timer(MetricName.COMPILATION_TIME):
            return compiler.compile(request, ctx)
    except Exception as e:
        error_msg = compilation_failure_message(e)
        logging.error(error_msg)
        raise CompilationException(error_msg) from e


_BIRSIM_BOOL_FLAG_RE = re.compile(
    r"--enable-birsim(?:-after-all|-at-begin|-at-end|-with-kernel-inline|-sync-only)?"
    r"(?:\s*=\s*(\S+))?(?=\s|$)",
    re.IGNORECASE,
)
_BIRSIM_CHECKER_FLAG_RE = re.compile(r"--enable-checker-after(?=[=\s]|$)", re.IGNORECASE)
_BIRSIM_BOOL_TRUE_VALUES = {"true", "1"}
_BIRSIM_BOOL_FALSE_VALUES = {"false", "0"}


def has_user_birsim_flag(additional_cmd_args: list[str]) -> bool:
    """Return True if the user-supplied compiler args contain an affirmative birsim opt-in.

    Recognized forms:
      - --enable-birsim is the master switch; --enable-birsim-{after-all,at-begin,
        at-end,sync-only,with-kernel-inline} are timing variants. All are
        cl::opt<bool>, so LLVM accepts the bare flag (=true) or =true/=1/=false/=0
        (case-insensitive).
      - --enable-checker-after=<passes> is a cl::list<std::string>; with the master
        flag also enabled, the named passes run birsim/birverifier. Treat any presence
        of the flag as opt-in: the compiler asserts if a checker variant is set
        without the master, so a user who passes only --enable-checker-after almost
        certainly intends birsim to run too.
    """
    for arg in additional_cmd_args:
        for match in _BIRSIM_BOOL_FLAG_RE.finditer(arg):
            value = match.group(1)
            if value is None:
                # bare flag, equivalent to =true under cl::opt<bool>
                return True
            value_lower = value.lower()
            if value_lower in _BIRSIM_BOOL_TRUE_VALUES:
                return True
            if value_lower not in _BIRSIM_BOOL_FALSE_VALUES:
                # cl::opt<bool> rejects unrecognized values at parse time, but be
                # conservative here so the dump is created if the compiler accepts.
                return True
        if _BIRSIM_CHECKER_FLAG_RE.search(arg):
            return True
    return False


def requests_birsim(compiler_input: CompilerArgs) -> bool:
    """Return True if the test asks for birsim dumps, through the framework flag or through raw compiler args."""
    return compiler_input.enable_birsim or has_user_birsim_flag(compiler_input.additional_cmd_args or [])


def kernel_output_names(kernel_under_test: KernelArgs) -> list[str] | None:
    """Python names of the kernel's outputs, in output order, as its golden lists them; None without validation."""
    if kernel_under_test.validation_args is None:
        return None
    return list(normalize_golden_output(kernel_under_test.validation_args.golden_output).keys())


class NkiKernelCompiler:
    """Compiles a kernel with the tracer, in every trace mode but the simulator's, which runs the kernel uncompiled, with
    the session options ``settings`` it is made with. The tracer is given the names of the kernel's outputs (see
    ``kernel_output_names``).

    The tracer, whose import loads the NKI compiler, is imported when the compiler is made: a compiler made outside
    ``timed_compile`` keeps that import untimed and its failure apart from the compilation failures.
    """

    def __init__(self, settings: CompileSettings) -> None:
        from .kernel_tracer import trace_kernel

        self._trace = trace_kernel
        self._settings = settings

    @staticmethod
    def supports(mode: TraceMode) -> ModeSupport:
        """SKIP in the simulator mode and RUN in every other. Static, so that it is answered without making a compiler,
        which imports the tracer."""
        return ModeSupport.SKIP if mode is TraceMode.Simulator else ModeSupport.RUN

    def compile(self, request: KernelArgs, ctx: CompileContext) -> "CompiledKernel | None":
        """Trace ``request``, dumping its birsim inputs first when the test opts in. Returns the compiled kernel, or None
        when the trace mode only traces.

        The outputs are named here again (see ``kernel_output_names``). Naming the outputs of a per-rank golden
        generates it, once, so a caller that keeps that generation out of the compilation time names them first.
        """
        compiler_input = request.compiler_input
        # Dump birsim inputs/goldens when the user opts in via the framework flag or
        # via raw compiler args. See has_user_birsim_flag for the set of accepted forms.
        if requests_birsim(compiler_input):
            self._dump_birsim(request, ctx.output_dir)

        # A test may pin the frontend via CompilerArgs.nki_compilation_mode;
        # otherwise fall back to the session/CLI default (--nki-compilation-mode).
        frontend_mode = compiler_input.nki_compilation_mode or self._settings.nki_compilation_mode
        return self._trace(
            kernel_under_test=request,
            mode=ctx.trace_mode,
            output_directory=ctx.output_dir,
            output_names=kernel_output_names(request),
            frontendMode=frontend_mode,
            # A test may pin the flow via CompilerArgs.compile_mode;
            # otherwise use the session/CLI default (--compile-mode).
            compile_mode=(compiler_input.compile_mode or self._settings.compile_mode),
            neuronx_cc_cache_path=self._settings.neuronx_cc_cache_path,
            collector=ctx.collector,
        )

    @staticmethod
    def _dump_birsim(kernel_under_test: KernelArgs, output_dir: str) -> None:
        """Dump kernel inputs and golden outputs in birsim format for debugging, under ``output_dir``/artifacts.

        Each core of the logical NeuronCore gets the inputs of rank 0 and the goldens: those that are arrays, in the
        dtype of the output they check.

        Raises:
            AssertionError: The test validates against something other than a generated golden.
        """
        logical_nc_config = kernel_under_test.compiler_input.logical_nc_config
        artifacts_root = os.path.join(output_dir, "artifacts")
        for nc_idx in range(logical_nc_config):
            nc_dir = f"nc{nc_idx:02d}"
            birsim_dir = os.path.join(artifacts_root, nc_dir, "sg00")
            # Birsim requires naming convention: value_{name}.npy
            if kernel_under_test.kernel_input:
                _ = dump_tensors(
                    birsim_dir,
                    normalize_kernel_input(kernel_under_test.kernel_input),
                    lambda name: f"value_{name}",
                    True,
                )
            if kernel_under_test.validation_args:
                if (
                    isinstance(kernel_under_test.validation_args.golden_output, LazyGoldenGenerator)
                    and kernel_under_test.validation_args.golden_output.golden is not None
                ):
                    output_golden = kernel_under_test.validation_args.golden_output.golden
                    # Drop CustomValidatorWithOutputTensorData entries: birsim has no golden to
                    # compare against, but input dumps still feed sanitizer/race/barrier checks.
                    output_golden = {k: v for k, v in output_golden.items() if isinstance(v, np.ndarray)}
                    if output_golden:
                        # Cast goldens to the kernel's output dtype (torch_ref often returns fp32
                        # but birsim expects the dtype to match the kernel output).
                        output_ndarray = kernel_under_test.validation_args.golden_output.output_ndarray
                        for k in output_golden:
                            if k in output_ndarray and output_golden[k].dtype != output_ndarray[k].dtype:
                                output_golden[k] = output_golden[k].astype(output_ndarray[k].dtype)
                        # birsim is looking for files with specific naming pattern. moreover, they
                        # have to be numpy files, not binary files
                        _ = dump_tensors(birsim_dir, output_golden, lambda name: f"value_{name}", True)
                else:
                    raise AssertionError(
                        "Birsim does not support custom validator as golden output! Please disable bir sim or switch to a different golden generator"
                    )
