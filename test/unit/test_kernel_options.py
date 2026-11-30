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
"""The options every kernel test of a session runs with: how ``KernelOptions.from_config`` reads them from the
session's command line and the arguments it is given beside it, the checks it makes of them, which also fail the making
of a test manager, and the compile settings they give.

Each test reads the options from a stand-in for the command line, on which an option that was not given reads as None,
as in a real run. No option is read from the environment.
"""

import os
import sys
from dataclasses import FrozenInstanceError
from enum import Enum
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from test.unit.fetched_weights_fakes import make_record, orchestrator_config
from test.unit.kernel_backend_fakes import make_kernel_options
from test.utils.common_dataclasses import NKICompilationMode, TraceMode, UploadProfileMode
from test.utils.compilation import CompileSettings
from test.utils.feature_flag_helper import NEURON_NEV_PREFIX
from test.utils.host_management import HostManager
from test.utils.kernel_options import KernelOptions
from test.utils.metrics_collector import MetricsCollector
from test.utils.pytest_plugin import make_test_manager


class _Frontend(Enum):
    """Stand-in for NKICompilationMode: the enum has one member, so only a stand-in tells a frontend given on the command
    line from the default."""

    session = "session"


_PERF_ANALYSIS_NEEDS_PROFILING = (
    "--enable-perf-analysis requires --enable-hw-profile=True; perf analysis "
    "reads NTFF artifacts produced by neuron-explorer capture."
)
_UPLOAD_NEEDS_PROFILING = (
    "--upload-profile-to-explorer requires --enable-hw-profile=True; "
    "explorer upload bundles the NTFF trace from neuron-explorer capture."
)


@pytest.fixture(autouse=True)
def _no_options_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """An option that is not on the command line is read from the environment, where no test here sets one."""
    for name in [name for name in os.environ if name.startswith(NEURON_NEV_PREFIX)]:
        monkeypatch.delenv(name)


@pytest.fixture
def session_frontend(monkeypatch: pytest.MonkeyPatch) -> NKICompilationMode:
    """The frontend the options read from ``session`` on the command line, once they look frontends up among the
    stand-ins."""
    monkeypatch.setattr(sys.modules[KernelOptions.__module__], "NKICompilationMode", _Frontend)
    return cast(NKICompilationMode, _Frontend.session)


def _config(
    *, workerinput: dict[str, Any] | None = None, numprocesses: int | str | None = None, **options: Any
) -> pytest.Config:
    """A command line with ``options``, in a session of ``numprocesses`` workers, or in the worker that ``workerinput``
    describes. Unless given, the frontend is the tracer, the Neuron tools are looked up on the PATH and neuronx-cc's
    jobs are left uncapped."""
    given = {
        "nki_compilation_mode": "tracer",
        "neuron_tools_bin_path": "neuron-tools",
        "neuronx_cc_jobs": "0",
        **options,
    }
    return cast(
        pytest.Config,
        SimpleNamespace(
            getoption=given.get, workerinput=workerinput, option=SimpleNamespace(numprocesses=numprocesses)
        ),
    )


def _options(config: pytest.Config | None = None, **arguments: Any) -> KernelOptions:
    """The options read from ``config``, by default a command line without options, and from ``arguments``, by default
    those of a session that profiles the hardware without analyzing its performance, for a test that generates its
    weights."""
    given: dict[str, Any] = {
        "perf_analysis_enabled": False,
        "hw_profile_enabled": True,
        "fetched_weight": None,
        **arguments,
    }
    return KernelOptions.from_config(_config() if config is None else config, **given)


class TestFromConfig:
    def test_a_session_without_options_has_the_defaults(self):
        assert _options() == make_kernel_options()

    def test_the_compile_options_on_the_command_line_and_the_arguments_beside_it_are_kept(self, session_frontend):
        record = make_record()

        options = _options(
            _config(nki_compilation_mode="session", compile_mode="enable-alloc=linear"),
            perf_analysis_enabled=True,
            hw_profile_enabled=True,
            fetched_weight=record,
        )

        assert options == make_kernel_options(
            nki_compilation_mode=session_frontend,
            compile_mode="enable-alloc=linear",
            perf_analysis_enabled=True,
            fetched_weight=record,
        )

    def test_hardware_profiling_can_be_off(self):
        assert _options(hw_profile_enabled=False) == make_kernel_options(hw_profile_enabled=False)

    @pytest.mark.parametrize(
        ("flag", "option"),
        [
            pytest.param("debug_kernels", "enable_kernel_debugging", id="debug_kernels"),
            pytest.param("skip_core_reset", "skip_core_reset", id="skip_core_reset"),
            pytest.param("enable_dge_notifs", "enable_dge_notifs", id="enable_dge_notifs"),
            pytest.param("validation_histograms", "enable_validation_histograms", id="validation_histograms"),
            pytest.param("debugger_interactive", "debugger_interactive", id="debugger_interactive"),
        ],
    )
    def test_a_switch_on_the_command_line_turns_its_option_on_alone(self, flag, option):
        switched_on: dict[str, Any] = {flag: True}

        assert _options(_config(**switched_on)) == make_kernel_options(**{option: True})

    def test_the_debugger_core_is_the_one_given(self):
        assert _options(_config(debugger_core_id=3)) == make_kernel_options(debugger_core_id=3)

    def test_the_profiler_and_explorer_are_neuron_explorer_in_an_absolute_tools_directory(self):
        # A relative directory leaves them to the PATH, as in the defaults.
        explorer = "/opt/neuron/bin/neuron-explorer"

        options = _options(_config(neuron_tools_bin_path="/opt/neuron/bin"))

        assert options == make_kernel_options(profiler_binary_path=explorer, explorer_binary_path=explorer)

    def test_the_neff_cache_is_the_one_given(self):
        options = _options(_config(s3_neuronx_cc_cache_path="s3://bucket/neff-cache"))

        assert options == make_kernel_options(neuronx_cc_cache_path="s3://bucket/neff-cache")

    @pytest.mark.parametrize(
        ("given", "mode"),
        [
            pytest.param("always", UploadProfileMode.ALWAYS, id="always"),
            pytest.param("on-fail-only", UploadProfileMode.ON_FAIL_ONLY, id="on-fail-only"),
        ],
    )
    def test_the_profile_upload_is_the_mode_given(self, given, mode):
        assert _options(_config(upload_profile_to_explorer=given)) == make_kernel_options(
            upload_profile_to_explorer=mode
        )

    def test_an_existing_ucode_library_is_accepted(self, tmp_path):
        ucode_lib = tmp_path / "libcustom_ucode.so"
        ucode_lib.write_bytes(b"ucode")

        assert _options(_config(ucode_lib_path=str(ucode_lib))) == make_kernel_options(ucode_lib_path=str(ucode_lib))


class TestNeuronxCcJobs:
    @pytest.mark.parametrize(
        ("given", "workerinput", "numprocesses", "jobs"),
        [
            pytest.param("6", None, None, 6, id="a number caps them"),
            pytest.param("0", None, None, None, id="zero leaves them uncapped"),
            pytest.param(None, None, None, 16, id="auto by default: one process has every CPU"),
            pytest.param("auto", {"workercount": 3}, None, 6, id="auto in a worker: its share of the CPUs"),
            pytest.param("auto", None, 4, 4, id="auto with four workers"),
            pytest.param("auto", None, "auto", 1, id="auto with a worker per CPU"),
        ],
    )
    def test_cap(self, monkeypatch, given, workerinput, numprocesses, jobs):
        monkeypatch.setattr(sys.modules[KernelOptions.__module__].multiprocessing, "cpu_count", lambda: 16)

        options = _options(_config(neuronx_cc_jobs=given, workerinput=workerinput, numprocesses=numprocesses))

        assert options.neuronx_cc_jobs == jobs


class TestChecks:
    def test_perf_analysis_needs_hardware_profiling(self):
        with pytest.raises(ValueError) as raised:
            _options(perf_analysis_enabled=True, hw_profile_enabled=False)

        assert str(raised.value) == _PERF_ANALYSIS_NEEDS_PROFILING

    def test_a_profile_upload_needs_hardware_profiling(self):
        with pytest.raises(ValueError) as raised:
            _options(_config(upload_profile_to_explorer="always"), hw_profile_enabled=False)

        assert str(raised.value) == _UPLOAD_NEEDS_PROFILING

    def test_a_missing_ucode_library_fails_the_making_of_the_test_manager(self, tmp_path):
        # The test_manager fixture makes its test manager so: the test fails as the fixture is set up.
        missing = tmp_path / "missing.so"

        with pytest.raises(ValueError) as raised:
            make_test_manager(
                orchestrator_config(tmp_path / "output", ucode_lib_path=str(missing)),
                TraceMode.CompileAndInfer,
                cast(HostManager, MagicMock()),
                MetricsCollector(),
            )

        assert str(raised.value) == f"--ucode-lib-path does not exist: {missing}"

    def test_perf_analysis_is_checked_before_the_command_line_is_read(self):
        def unread(name: str) -> Any:
            raise AssertionError(f"the option {name} was read")

        with pytest.raises(ValueError) as raised:
            _options(
                cast(pytest.Config, SimpleNamespace(getoption=unread)),
                perf_analysis_enabled=True,
                hw_profile_enabled=False,
            )

        assert str(raised.value) == _PERF_ANALYSIS_NEEDS_PROFILING

    def test_the_ucode_library_is_checked_before_the_profile_upload(self, tmp_path):
        missing = tmp_path / "missing.so"
        config = _config(ucode_lib_path=str(missing), upload_profile_to_explorer="always")

        with pytest.raises(ValueError) as raised:
            _options(config, hw_profile_enabled=False)

        assert str(raised.value) == f"--ucode-lib-path does not exist: {missing}"


def test_the_compile_settings_are_the_compile_options_of_the_session(session_frontend):
    options = _options(
        _config(
            nki_compilation_mode="session",
            compile_mode="enable-alloc=legacy",
            s3_neuronx_cc_cache_path="s3://bucket/neff-cache",
        )
    )

    assert options.compile_settings == CompileSettings(
        nki_compilation_mode=session_frontend,
        compile_mode="enable-alloc=legacy",
        neuronx_cc_cache_path="s3://bucket/neff-cache",
    )


def test_the_options_cannot_be_changed():
    options = make_kernel_options()

    with pytest.raises(FrozenInstanceError):
        options.debugger_interactive = True  # ty: ignore[invalid-assignment]
