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
"""Which copy of the kernel library a session tests, and the checks built on that.

Each test replaces the sys.modules entries of nkilib and nkilib_src.nkilib with stand-ins, so it
observes the decision for one arrangement of the two names.
"""

import sys
import types
from typing import cast

import pytest

from test import conftest
from test.utils import pytest_plugin
from test.utils.kernel_library import (
    FORCE_BUNDLED_ENV_VAR,
    STANDALONE_NAME,
    resolve_kernel_library,
    warn_if_bundled_despite_standalone,
)


class _Config:
    """Records the warnings a check issues, in place of a pytest.Config."""

    def __init__(self):
        self.warnings: list[Warning] = []

    def issue_config_time_warning(self, warning: Warning, stacklevel: int) -> None:
        self.warnings.append(warning)


def _module(name: str, path: str | None) -> types.ModuleType:
    module = types.ModuleType(name)
    if path is not None:
        module.__file__ = path
    return module


@pytest.fixture
def arrange(monkeypatch):
    """Point nkilib and nkilib_src.nkilib at stand-ins: "swapped", "bundled", "alias" or "absent"."""

    def _arrange(state: str, forced: bool = False, path: str | None = "/site-packages/nkilib/__init__.py"):
        if forced:
            monkeypatch.setenv(FORCE_BUNDLED_ENV_VAR, "1")
        else:
            monkeypatch.delenv(FORCE_BUNDLED_ENV_VAR, raising=False)
        if state == "swapped":
            standalone = _module(STANDALONE_NAME, "/checkout/src/nkilib_src/nkilib/__init__.py")
            monkeypatch.setitem(sys.modules, "nkilib", standalone)
            monkeypatch.setitem(sys.modules, STANDALONE_NAME, standalone)
            return
        bundled = _module("nkilib", path)
        monkeypatch.setitem(sys.modules, "nkilib", bundled)
        if state == "bundled":
            monkeypatch.setitem(sys.modules, STANDALONE_NAME, _module(STANDALONE_NAME, "/checkout/src/x.py"))
        elif state == "alias":
            # A downstream alias of nkilib_src.nkilib onto nkilib, with only the compiler installed.
            monkeypatch.setitem(sys.modules, STANDALONE_NAME, bundled)
        else:
            monkeypatch.delitem(sys.modules, STANDALONE_NAME, raising=False)
            # Any attempt to import nkilib_src would now raise.
            monkeypatch.setitem(sys.modules, "nkilib_src", None)

    return _arrange


@pytest.mark.parametrize(
    ("state", "is_standalone", "standalone_available"),
    [("swapped", True, True), ("bundled", False, True), ("alias", False, False), ("absent", False, False)],
)
def test_resolution_tells_the_standalone_package_from_the_bundled_copy(
    arrange, state, is_standalone, standalone_available
):
    arrange(state)
    library = resolve_kernel_library()
    assert (library.is_standalone, library.standalone_available) == (is_standalone, standalone_available)


def test_the_report_header_names_the_resolved_copy(arrange):
    arrange("bundled", forced=True)
    assert pytest_plugin.pytest_report_header(cast(pytest.Config, _Config())) == (
        f"nkilib: /site-packages/nkilib/__init__.py (the copy bundled in neuronx-cc, forced by {FORCE_BUNDLED_ENV_VAR})"
    )


@pytest.mark.parametrize(
    ("state", "forced", "warned"),
    [("bundled", False, True), ("bundled", True, False), ("swapped", False, False), ("alias", False, False)],
)
def test_the_plugin_warns_when_it_runs_the_bundled_copy_although_the_standalone_is_installed(
    arrange, state, forced, warned
):
    arrange(state, forced=forced)
    config = _Config()
    warn_if_bundled_despite_standalone(config, resolve_kernel_library())
    assert bool(config.warnings) == warned


def test_the_guard_passes_for_the_standalone_package(arrange):
    arrange("swapped")
    config = _Config()
    conftest._require_nkilib_to_be_the_standalone_package(config)
    assert config.warnings == []


@pytest.mark.parametrize("state", ["bundled", "alias", "absent"])
def test_the_guard_stops_the_session_for_the_bundled_copy(arrange, state):
    arrange(state)
    with pytest.raises(pytest.UsageError, match="resolved to /site-packages/nkilib/__init__.py instead of"):
        conftest._require_nkilib_to_be_the_standalone_package(_Config())


def test_the_guard_reports_a_copy_without_a_file(arrange):
    arrange("bundled", path=None)
    with pytest.raises(pytest.UsageError, match="resolved to None instead of"):
        conftest._require_nkilib_to_be_the_standalone_package(_Config())


def test_forcing_the_bundled_copy_warns_without_importing_the_standalone_package(arrange):
    arrange("absent", forced=True)
    config = _Config()
    conftest._require_nkilib_to_be_the_standalone_package(config)
    assert [str(warning) for warning in config.warnings] == [
        f"nkilib: /site-packages/nkilib/__init__.py (the copy bundled in neuronx-cc, forced by {FORCE_BUNDLED_ENV_VAR})"
    ]


def test_forcing_the_bundled_copy_after_the_swap_stops_the_session(arrange):
    arrange("swapped", forced=True)
    with pytest.raises(pytest.UsageError, match="already resolved to the standalone package"):
        conftest._require_nkilib_to_be_the_standalone_package(_Config())
