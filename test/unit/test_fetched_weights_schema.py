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
"""Unit tests for the module that holds the fetched-weight rules shared with code that runs where only the Python
standard library is installed: what the module imports, that it loads by itself, that the framework modules re-export
its names, and its helper for the S3 key of a store's file. The helper for the directory of a store is tested through
the binding that calls it, in ``test_fetched_weights.py``."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from test.utils import exceptions, fetched_weights, fetched_weights_schema, file_presence

SCHEMA_PATH = Path(fetched_weights_schema.__file__)

# The id of s3://example-bucket/models/alpha/. The literal was computed with sha256sum, not with the code under test.
ALPHA_ID = "4296ff4b9c249785"

# Loads the module by its path, as a program that has copied only that file does, in a Python that has neither the
# site-packages directories nor the environment's search path. It is loaded twice: registered in sys.modules under
# another name, as the import system does, and not registered, which fails for a module whose dataclasses have
# string annotations.
_LOAD_BY_PATH = """
import importlib.util
import sys

path, expected_id = sys.argv[1:3]


def load(name, *, register):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


module = load("fetched_weights_schema_registered", register=True)
load("fetched_weights_schema_unregistered", register=False)

absent = [n for n in ("load_fetched_weights_file", "parse_manifest", "store_id") if not hasattr(module, n)]
assert not absent, f"the module lacks {absent}"
assert module.store_id("example-bucket", "models/alpha") == expected_id, "the store id of a known location"
loaded = {"__main__", "fetched_weights_schema_registered"}
others = sorted(m for m in sys.modules if m.partition(".")[0] not in sys.stdlib_module_names and m not in loaded)
assert not others, f"modules outside the standard library were loaded: {others}"
"""

# Names that the framework module re-exports from the schema module.
_REEXPORTED_BY_FETCHED_WEIGHTS = (
    "load_fetched_weights_file",
    "parse_manifest",
    "store_id",
    "FetchedWeightEntry",
    "FetchedWeightsFile",
    "ManifestFile",
    "ManifestOutput",
    "StoreManifest",
    "MANIFEST_FILE_NAME",
    "MANIFEST_TOOL",
    "MANIFEST_SCHEMA",
)


def _import_problems(node: ast.Import | ast.ImportFrom) -> list[str]:
    """Return what is wrong with an import statement of a module that may import only the standard library."""
    where = f"line {node.lineno}"
    if isinstance(node, ast.Import):
        return [
            f"{where}: import {alias.name}"
            for alias in node.names
            if alias.name.partition(".")[0] not in sys.stdlib_module_names
        ]
    if node.level != 0:
        return [f"{where}: a relative import"]
    problems = []
    if (node.module or "").partition(".")[0] not in sys.stdlib_module_names:
        problems.append(f"{where}: from {node.module} import ...")
    if node.module == "__future__" and any(alias.name == "annotations" for alias in node.names):
        problems.append(f"{where}: from __future__ import annotations")
    return problems


def test_the_module_imports_only_the_standard_library():
    tree = ast.parse(SCHEMA_PATH.read_text(encoding="utf-8"), filename=str(SCHEMA_PATH))
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]

    assert imports, f"found no import statement in {SCHEMA_PATH}"
    assert [problem for node in imports for problem in _import_problems(node)] == []


def test_the_module_loads_without_site_packages():
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", _LOAD_BY_PATH, str(SCHEMA_PATH), ALPHA_ID],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_the_consumer_reexports_the_shared_rules():
    not_shared = [
        name
        for name in _REEXPORTED_BY_FETCHED_WEIGHTS
        if getattr(fetched_weights, name) is not getattr(fetched_weights_schema, name)
    ]

    assert not_shared == []
    assert file_presence.is_int is fetched_weights_schema.is_int
    assert file_presence.FINDINGS_SHOWN is fetched_weights_schema.FINDINGS_SHOWN


def test_the_error_hierarchy_is_unchanged():
    base = fetched_weights_schema.FetchedWeightError

    assert exceptions.FetchedWeightError is base
    assert fetched_weights.FetchedWeightsFileError is fetched_weights_schema.FetchedWeightsFileError
    assert fetched_weights.FetchedWeightManifestError is fetched_weights_schema.FetchedWeightManifestError
    assert base.__bases__ == (Exception,)
    for error in (
        fetched_weights.FetchedWeightsFileError,
        fetched_weights.FetchedWeightManifestError,
        fetched_weights.FetchedWeightContractError,
        fetched_weights.FetchedWeightModeError,
    ):
        assert issubclass(error, exceptions.FetchedWeightError), error


@pytest.mark.parametrize(
    ("prefix", "relative", "expected"),
    [
        pytest.param("a/b/", "manifest.json", "a/b/manifest.json", id="trailing-slash"),
        pytest.param("a/b", "manifest.json", "a/b/manifest.json", id="no-outer-slash"),
        pytest.param("/a/b/", "manifest.json", "a/b/manifest.json", id="leading-and-trailing-slash"),
        pytest.param("///models/alpha///", "manifest.json", "models/alpha/manifest.json", id="many-slashes-around"),
        pytest.param("/a//b/c/", "manifest.json", "a//b/c/manifest.json", id="slashes-inside-are-kept"),
        pytest.param("", "manifest.json", "manifest.json", id="bucket-root"),
        pytest.param("//", "manifest.json", "manifest.json", id="only-slashes-name-the-bucket-root"),
        pytest.param("models/alpha/", "rank000/w_up.bin", "models/alpha/rank000/w_up.bin", id="nested-relative-path"),
        pytest.param("", "rank000/w_up.bin", "rank000/w_up.bin", id="nested-relative-path-at-the-bucket-root"),
    ],
)
def test_object_key_joins_the_stripped_prefix(prefix, relative, expected):
    assert fetched_weights_schema.object_key(prefix, relative) == expected
