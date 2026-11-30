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
"""Unit tests for the simulated platform target in simulation_setup.

nki picks the simulated target from NEURON_PLATFORM_TARGET_OVERRIDE. The harness once set
NKI_NC_VERSION instead, which nki does not read, so every trn2 simulation silently ran the
trn3 code paths. These tests run real nki.simulate calls so a change in how nki selects
the target fails here rather than in coverage.
"""

import os
from types import SimpleNamespace

import nki
import nki.debugger
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest

from test.utils.common_dataclasses import Platforms
from test.utils.debugger_setup import run_debugger_inference
from test.utils.simulation_setup import run_simulator_inference, simulate_kernel, simulated_platform_target

_OVERRIDE = "NEURON_PLATFORM_TARGET_OVERRIDE"

# (nc_version, nc_sub_version) of each platform's compile target.
_EXPECTED_NC = {
    Platforms.TRN1: (2, 0),
    Platforms.TRN2: (3, 0),
    Platforms.TRN3_A0: (4, 0),
    Platforms.TRN3_PDS_A0: (4, 0),
    Platforms.TRN3: (4, 1),
    Platforms.TRN3_PDS: (4, 1),
}


@nki.jit
def _nc_version_kernel():
    """Return [nc_version, nc_sub_version] of the simulated target."""
    out = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.shared_hbm)
    versions = nl.ndarray((1, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=versions[:, 0:1], value=float(nisa.get_nc_version().value))
    nisa.memset(dst=versions[:, 1:2], value=float(nisa.get_nc_sub_version()))
    nisa.dma_copy(dst=out, src=versions)
    return out


def _as_nc(output) -> tuple[int, int]:
    nc_version, nc_sub_version = (int(v) for v in np.asarray(output).ravel())
    return nc_version, nc_sub_version


@pytest.fixture(autouse=True)
def _no_exported_override(monkeypatch):
    monkeypatch.delenv(_OVERRIDE, raising=False)


@pytest.mark.parametrize("platform", list(Platforms), ids=str)
def test_simulate_kernel_simulates_platform(platform):
    (output,) = simulate_kernel(_nc_version_kernel, {}, 1, platform_target=platform)

    assert _as_nc(output) == _EXPECTED_NC[platform]
    assert _OVERRIDE not in os.environ


def test_platform_overrides_exported_target_and_restores_it(monkeypatch):
    monkeypatch.setenv(_OVERRIDE, "trn3")

    (output,) = simulate_kernel(_nc_version_kernel, {}, 1, platform_target=Platforms.TRN2)

    assert _as_nc(output) == _EXPECTED_NC[Platforms.TRN2]
    assert os.environ[_OVERRIDE] == "trn3"


@pytest.mark.parametrize("platform", [Platforms.TRN2, Platforms.TRN3_A0], ids=str)
def test_run_simulator_inference_simulates_compiler_input_platform(platform):
    kernel_under_test = SimpleNamespace(
        kernel_func=_nc_version_kernel,
        kernel_input={},
        compiler_input=SimpleNamespace(platform_target=platform, logical_nc_config=1),
        validation_args=SimpleNamespace(golden_output={"out": np.zeros((1, 2), dtype=np.float32)}),
    )

    outputs = run_simulator_inference(kernel_under_test)

    assert _as_nc(outputs["out"]) == _EXPECTED_NC[platform]
    assert _OVERRIDE not in os.environ


def test_override_restored_when_block_raises():
    with pytest.raises(RuntimeError, match="kernel failed"):
        with simulated_platform_target(Platforms.TRN3_A0):
            assert os.environ[_OVERRIDE] == "trn3pre"
            raise RuntimeError("kernel failed")

    assert _OVERRIDE not in os.environ


def test_no_platform_leaves_environment_unchanged(monkeypatch):
    monkeypatch.setenv(_OVERRIDE, "trn2")

    with simulated_platform_target(None):
        assert os.environ[_OVERRIDE] == "trn2"

    assert os.environ[_OVERRIDE] == "trn2"


def test_debugger_mode_uses_compile_target(monkeypatch, tmp_path):
    targets_seen = []
    monkeypatch.setattr(
        nki.debugger, "debug_kernel", lambda *args, **kwargs: targets_seen.append(os.environ.get(_OVERRIDE))
    )

    run_debugger_inference(
        kernel_func=_nc_version_kernel,
        kernel_input={},
        dump_dir=os.path.join(str(tmp_path), "debug_output"),
        platform_target=Platforms.TRN3_A0,
    )

    assert targets_seen == ["trn3pre"]
    assert _OVERRIDE not in os.environ
