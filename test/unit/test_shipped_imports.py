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
"""Shipped code never imports the kernel library by its source-tree name ``nkilib_src``.

neuronx-cc bundles ``src/nkilib_src/nkilib`` as the top-level package ``nkilib``, and
``nkilib_src`` exists only where this package is installed. An import of ``nkilib_src``, or a module
path built on it, fails where only the bundled copy is installed. So:

- the library imports its own modules relatively, or as ``nkilib`` in the tutorial scripts that
  also run on their own;
- ``test/utils`` and ``test/integration/nkilib``, which ship in the testing wheel, name the
  library ``nkilib``.

``nkilib`` resolves to this package when it is installed and to the bundled copy otherwise.
"""

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
LIBRARY_DIR = "src/nkilib_src/nkilib"
# Loads the standalone package in place of the bundled copy, so it names it on purpose.
LIBRARY_SHIM = "src/nkilib_src/nkilib/__init__.py"
SHIPPED_TEST_DIRS = ("test/utils", "test/integration/nkilib")
SOURCE_TREE_IMPORT = "nkilib_src"
SOURCE_TREE_MODULE_PATH = "nkilib_src.nkilib"
# Calls whose first argument is a module name.
IMPORT_CALLS = {"import_module", "__import__", "find_spec"}
# These name the standalone package in strings on purpose, and work without it: the finder maps
# import statements to source files, the torch-ref invalidation and kernel_library look it up in
# sys.modules. Their import statements are still checked.
STRINGS_ALLOWED_IN = {
    "test/utils/kernel_library.py",
    "test/utils/relevant_test_selection/finder.py",
    "test/utils/torch_ref_invalidation.py",
}


def _names_package(name: str, package: str) -> bool:
    return name == package or name.startswith(package + ".")


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _source_tree_references(path: Path, root: Path = PACKAGE_ROOT) -> list[str]:
    """Return each reference to the source-tree package, as ``file:line: name``.

    A reference is an import of ``nkilib_src``, a module-name argument of an import call that names
    ``nkilib_src``, or any string that starts with ``nkilib_src.nkilib``. Strings are skipped in the
    files of STRINGS_ALLOWED_IN.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    relative = path.relative_to(root).as_posix()
    check_strings = relative not in STRINGS_ALLOWED_IN
    references = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module] if _names_package(node.module, SOURCE_TREE_IMPORT) else []
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names if _names_package(alias.name, SOURCE_TREE_IMPORT)]
        elif isinstance(node, ast.Call) and _call_name(node) in IMPORT_CALLS and node.args:
            first = node.args[0]
            is_name = isinstance(first, ast.Constant) and isinstance(first.value, str)
            names = [first.value] if is_name and _names_package(first.value, SOURCE_TREE_IMPORT) else []
        elif check_strings and isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Module paths passed to importlib.import_module or mock.patch, including f-string parts.
            names = [node.value] if _names_package(node.value, SOURCE_TREE_MODULE_PATH) else []
        else:
            continue
        references.extend(f"{relative}:{node.lineno}: {name}" for name in names)
    return references


def _python_files(*directories: str) -> dict[str, Path]:
    """Map the package-relative name of each Python file under ``directories`` to its path."""
    return {
        path.relative_to(PACKAGE_ROOT).as_posix(): path
        for directory in directories
        for path in sorted((PACKAGE_ROOT / directory).rglob("*.py"))
        if "__pycache__" not in path.parts
    }


def test_library_source_never_imports_nkilib_src():
    files = _python_files(LIBRARY_DIR)
    assert len(files) > 100, f"expected the library sources, found {len(files)} files"
    assert LIBRARY_SHIM in files, f"stale entry: {LIBRARY_SHIM}"

    references = sorted(
        {
            reference
            for name, path in files.items()
            if name != LIBRARY_SHIM
            for reference in _source_tree_references(path)
        }
    )
    assert not references, (
        "The kernel library must import its own modules relatively (for example `from ..utils import x`), or as "
        "nkilib in a script that also runs on its own, because neuronx-cc bundles it as nkilib, where nkilib_src "
        "does not exist:\n  " + "\n  ".join(references)
    )


def test_shipped_test_code_names_the_kernel_library_nkilib():
    files = _python_files(*SHIPPED_TEST_DIRS)
    assert len(files) > 100, f"expected the shipped test directories, found {len(files)} files"
    assert STRINGS_ALLOWED_IN <= files.keys(), f"stale entries: {sorted(STRINGS_ALLOWED_IN - files.keys())}"

    references = sorted({reference for path in files.values() for reference in _source_tree_references(path)})
    assert not references, (
        "Shipped test code must name the kernel library nkilib (for example `from nkilib.core.x import y`), "
        "so the testing wheel also runs against the copy bundled in neuronx-cc:\n  " + "\n  ".join(references)
    )


def _found(tmp_path: Path, relative: str, source: str) -> list[str]:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return sorted(reference.split(": ", 1)[1] for reference in _source_tree_references(path, tmp_path))


def test_the_check_finds_each_kind_of_reference(tmp_path):
    """Guard against a check that passes because it can no longer see a reference."""
    source = (
        "import importlib\n"
        "import nkilib_src.nkilib.core.x\n"
        "from nkilib_src.nkilib.core import y\n"
        'MODULE = "nkilib_src.nkilib.core.z"\n'
        'PATTERN = f"nkilib_src.nkilib.models.{1}.w"\n'
        'ROOT = importlib.import_module("nkilib_src")\n'
        'PREFIXES = ("nkilib_src", "nkilib")\n'
        "from nkilib.core import fine\n"
    )
    assert _found(tmp_path, "sample.py", source) == [
        "nkilib_src",
        "nkilib_src.nkilib.core",
        "nkilib_src.nkilib.core.x",
        "nkilib_src.nkilib.core.z",
        "nkilib_src.nkilib.models.",
    ]


def test_an_allowed_file_may_name_the_package_in_strings_but_not_import_it(tmp_path):
    source = 'NAME = "nkilib_src.nkilib"\nimport nkilib_src.nkilib.core.x\n'
    assert _found(tmp_path, "test/utils/kernel_library.py", source) == ["nkilib_src.nkilib.core.x"]
