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

"""Catch import cycles that the test runner's already-loaded modules can hide."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


@pytest.mark.parametrize("kernel_root", ["", "experimental.kimi_k3.situ_moe_kernel."], ids=["moe", "kimi_k3"])
@pytest.mark.parametrize("namespace", ["nkilib_src.nkilib", "nkilib"], ids=["standalone", "mixed-namespace"])
def test_v2_import_in_fresh_interpreter(kernel_root, namespace):
    """Both v2 copies import first, including after standalone modules are aliased."""
    source_dir = Path(__file__).resolve().parents[2] / "src"
    code = textwrap.dedent(f"""
        import importlib
        import sys

        sys.path.insert(0, {str(source_dir / "nkilib_src")!r})
        sys.path.insert(0, {str(source_dir)!r})
        if {namespace!r} == "nkilib":
            importlib.import_module("nkilib_src.nkilib.{kernel_root}core.moe")
        module = importlib.import_module("{namespace}.{kernel_root}experimental.moe.moe_cte.bwmm_shard_on_block_v2")
        print(module.__file__)
    """)
    env = os.environ.copy()
    env["NKILIB_FORCE_BUNDLED_LIBRARY"] = "0"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve().is_relative_to(source_dir), result.stdout
