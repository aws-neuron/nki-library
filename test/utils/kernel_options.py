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
"""The session options that kernel tests run with (see ``KernelOptions``)."""

import logging
import math
import multiprocessing
import os
from dataclasses import dataclass

from _pytest.config import Config

from . import feature_flag_helper
from .common_dataclasses import NKICompilationMode, UploadProfileMode
from .compilation import CompileSettings
from .fetched_weights import FetchedWeightRecord


def _resolve_neuronx_cc_jobs(config: Config) -> int | None:
    """Return --jobs N to pass to neuronx-cc, or None to leave it unset.

    'auto' divides available CPUs by the number of xdist workers so concurrent
    compilations share cores without thrashing.  '0' disables the flag entirely.
    """
    raw = feature_flag_helper.get_feature_flag(config, "neuronx_cc_jobs", "auto")
    if raw == "0":
        return None
    if raw != "auto":
        return int(raw)
    cpu_count = multiprocessing.cpu_count()
    workerinput = getattr(config, "workerinput", None)
    if workerinput:
        num_workers = workerinput.get("workercount", 1)
    else:
        num_workers = getattr(config.option, "numprocesses", None) or 1
        if num_workers == "auto":
            num_workers = cpu_count
    jobs = max(1, math.ceil(cpu_count / int(num_workers)))
    logging.debug("neuronx-cc jobs: cpu_count=%d num_workers=%s -> --jobs=%d", cpu_count, num_workers, jobs)
    return jobs


@dataclass(frozen=True)
class KernelOptions:
    """The options of a session that every kernel test in it runs with (see ``from_config``).

    Attributes:
        perf_analysis_enabled: Whether a test analyzes the performance of its kernel (``--enable-perf-analysis``).
        hw_profile_enabled: Whether a test captures a hardware profile (``--enable-hw-profile``).
        profiler_binary_path: The neuron-explorer a capture runs.
        explorer_binary_path: The neuron-explorer that writes the detailed profile of a capture.
        enable_kernel_debugging: Whether a kernel compiles with debug output (``--debug-kernels``).
        skip_core_reset: Whether a capture may skip resetting its cores (``--skip-core-reset``).
        enable_dge_notifs: Whether a capture runs with DGE notifications (``--enable-dge-notifs``).
        enable_validation_histograms: Whether validation reports the histograms of the outputs
            (``--validation-histograms``).
        nki_compilation_mode: Frontend a kernel compiles with, unless its test pins its own (``--nki-compilation-mode``).
        compile_mode: Allocator/scheduler flow a kernel compiles with, unless its test pins its own
            (``--compile-mode``); None leaves the choice to the tracer.
        fetched_weight: The fetched-weight store holding the weights of the session's test; None when the test
            generates them.
        debugger_interactive: Whether ``nki.debug`` runs interactively (``--debugger-interactive``).
        debugger_core_id: NeuronCore that ``nki.debug`` debugs (``--debugger-core-id``).
        neuronx_cc_jobs: Cap on the jobs of neuronx-cc (``--neuronx-cc-jobs``); None leaves it to neuronx-cc.
        neuronx_cc_cache_path: S3 location of the NEFF cache (``--s3-neuronx-cc-cache-path``); None or empty disables
            the cache.
        upload_profile_to_explorer: Which tests upload their profile to Neuron Explorer
            (``--upload-profile-to-explorer``); None for none.
        ucode_lib_path: Custom uCode library a capture runs with (``--ucode-lib-path``); None for the runtime's own.
    """

    perf_analysis_enabled: bool
    hw_profile_enabled: bool
    profiler_binary_path: str
    explorer_binary_path: str
    enable_kernel_debugging: bool
    skip_core_reset: bool
    enable_dge_notifs: bool
    enable_validation_histograms: bool
    nki_compilation_mode: NKICompilationMode
    compile_mode: str | None
    fetched_weight: FetchedWeightRecord | None
    debugger_interactive: bool
    debugger_core_id: int
    neuronx_cc_jobs: int | None
    neuronx_cc_cache_path: str | None
    upload_profile_to_explorer: UploadProfileMode | None
    ucode_lib_path: str | None

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        perf_analysis_enabled: bool,
        hw_profile_enabled: bool,
        fetched_weight: FetchedWeightRecord | None,
    ) -> "KernelOptions":
        """The options of the session whose command line is ``config``, given the rest.

        Raises:
            ValueError: Perf analysis or a profile upload is asked for without hardware profiling, or the uCode library
                does not exist. Perf analysis is checked before the command line is read.
        """
        # Perf analysis reads NTFF artifacts, so it requires HW profiling enabled.
        if perf_analysis_enabled and not hw_profile_enabled:
            raise ValueError(
                "--enable-perf-analysis requires --enable-hw-profile=True; perf analysis "
                "reads NTFF artifacts produced by neuron-explorer capture."
            )

        nki_compilation_mode = NKICompilationMode[feature_flag_helper.get_feature_flag(config, "nki_compilation_mode")]
        compile_mode: str | None = feature_flag_helper.get_feature_flag(config, "compile_mode")
        profiler_binary_path = feature_flag_helper.resolve_neuron_binary_path(config, "neuron-explorer")
        explorer_binary_path = feature_flag_helper.resolve_neuron_binary_path(config, "neuron-explorer")
        enable_kernel_debugging: bool = feature_flag_helper.get_feature_flag(config, "debug_kernels", False)
        skip_core_reset: bool = feature_flag_helper.get_feature_flag(config, "skip_core_reset", False)
        enable_dge_notifs: bool = feature_flag_helper.get_feature_flag(config, "enable_dge_notifs", False)
        enable_validation_histograms: bool = feature_flag_helper.get_feature_flag(
            config, "validation_histograms", False
        )
        debugger_interactive: bool = feature_flag_helper.get_feature_flag(config, "debugger_interactive", False)
        debugger_core_id: int = feature_flag_helper.get_feature_flag(config, "debugger_core_id", 0)
        neuronx_cc_jobs = _resolve_neuronx_cc_jobs(config)
        neuronx_cc_cache_path: str | None = feature_flag_helper.get_feature_flag(config, "s3_neuronx_cc_cache_path")
        upload_profile_to_explorer: UploadProfileMode | None = (
            UploadProfileMode.from_str(val)
            if (val := feature_flag_helper.get_feature_flag(config, "upload_profile_to_explorer", None))
            else None
        )
        ucode_lib_path: str | None = feature_flag_helper.get_feature_flag(config, "ucode_lib_path", None)
        if ucode_lib_path and not os.path.isfile(ucode_lib_path):
            raise ValueError(f"--ucode-lib-path does not exist: {ucode_lib_path}")
        if upload_profile_to_explorer and not hw_profile_enabled:
            raise ValueError(
                "--upload-profile-to-explorer requires --enable-hw-profile=True; "
                "explorer upload bundles the NTFF trace from neuron-explorer capture."
            )

        return cls(
            perf_analysis_enabled=perf_analysis_enabled,
            hw_profile_enabled=hw_profile_enabled,
            profiler_binary_path=profiler_binary_path,
            explorer_binary_path=explorer_binary_path,
            enable_kernel_debugging=enable_kernel_debugging,
            skip_core_reset=skip_core_reset,
            enable_dge_notifs=enable_dge_notifs,
            enable_validation_histograms=enable_validation_histograms,
            nki_compilation_mode=nki_compilation_mode,
            compile_mode=compile_mode,
            fetched_weight=fetched_weight,
            debugger_interactive=debugger_interactive,
            debugger_core_id=debugger_core_id,
            neuronx_cc_jobs=neuronx_cc_jobs,
            neuronx_cc_cache_path=neuronx_cc_cache_path,
            upload_profile_to_explorer=upload_profile_to_explorer,
            ucode_lib_path=ucode_lib_path,
        )

    @property
    def compile_settings(self) -> CompileSettings:
        """The options the session's kernels are compiled with."""
        return CompileSettings(
            nki_compilation_mode=self.nki_compilation_mode,
            compile_mode=self.compile_mode,
            neuronx_cc_cache_path=self.neuronx_cc_cache_path,
        )
