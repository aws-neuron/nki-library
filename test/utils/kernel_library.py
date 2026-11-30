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
"""Which copy of the kernel library the name ``nkilib`` resolves to in this process.

neuronx-cc provides ``nkilib``, a copy of the library bundled with the compiler. When the
standalone package ``nkilib_src.nkilib`` can be imported, from the nki-library wheel or a checkout
of this repository, the compiler's copy replaces itself with it, unless
``NKILIB_FORCE_BUNDLED_LIBRARY`` is set.
"""

import importlib.util
import os
import sys
from dataclasses import dataclass
from typing import Protocol

import pytest

FORCE_BUNDLED_ENV_VAR = "NKILIB_FORCE_BUNDLED_LIBRARY"
STANDALONE_NAME = "nkilib_src.nkilib"
# The values of FORCE_BUNDLED_ENV_VAR that the compiler's copy of nkilib treats as set.
_FORCE_BUNDLED_VALUES = ("1", "true", "yes", "on")


class ConfigWarnings(Protocol):
    """The part of pytest.Config that the checks below use."""

    def issue_config_time_warning(self, warning: Warning, stacklevel: int) -> None: ...


@dataclass(frozen=True)
class KernelLibrary:
    """Where ``nkilib`` resolved to, and whether the standalone package could have replaced it."""

    path: str | None
    is_standalone: bool
    standalone_available: bool
    forced_bundled: bool

    def describe(self) -> str:
        if self.is_standalone:
            source = f"the standalone package {STANDALONE_NAME}"
        elif self.forced_bundled:
            source = f"the copy bundled in neuronx-cc, forced by {FORCE_BUNDLED_ENV_VAR}"
        else:
            source = "the copy bundled in neuronx-cc"
        return f"nkilib: {self.path} ({source})"


def resolve_kernel_library() -> KernelLibrary:
    """Import ``nkilib`` if nothing has yet, and report which copy it is. Never imports ``nkilib_src``."""
    import nkilib

    standalone = sys.modules.get(STANDALONE_NAME)
    is_standalone = (
        standalone is not None and nkilib is standalone and getattr(standalone, "__name__", None) == STANDALONE_NAME
    )
    return KernelLibrary(
        path=getattr(nkilib, "__file__", None),
        is_standalone=is_standalone,
        standalone_available=is_standalone or _standalone_importable(),
        forced_bundled=os.environ.get(FORCE_BUNDLED_ENV_VAR, "").lower() in _FORCE_BUNDLED_VALUES,
    )


def _standalone_importable() -> bool:
    module = sys.modules.get(STANDALONE_NAME)
    if module is not None:
        # An alias can map the standalone name onto the bundled module; that is no standalone package.
        return getattr(module, "__name__", None) == STANDALONE_NAME
    try:
        return importlib.util.find_spec(STANDALONE_NAME) is not None
    except (ImportError, ValueError):
        return False


def warn_if_bundled_despite_standalone(config: ConfigWarnings, library: KernelLibrary) -> None:
    """Warn when the tests run the bundled kernels although the standalone package is installed."""
    if library.standalone_available and not library.is_standalone and not library.forced_bundled:
        config.issue_config_time_warning(
            pytest.PytestConfigWarning(
                f"nkilib resolved to the copy bundled in neuronx-cc at {library.path}, although {STANDALONE_NAME} "
                "is installed: this neuronx-cc does not load the standalone package in place of its copy, "
                "so the tests run the bundled kernels."
            ),
            stacklevel=2,
        )
