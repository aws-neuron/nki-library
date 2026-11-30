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
"""Checking that an inference host holds the files a test reads.

An ``ExpectedFile`` names a file a host must have: its absolute path, and its size in bytes or ``None`` when any size
will do. ``stat_expected_files`` runs on the host: it compares the host's files with a list of expected
``[path, bytes]`` pairs, only reads file metadata and permissions, and returns the differences as JSON types. A
``FilePresenceReport`` reads that answer and lists the files that are absent, the files of another size and the files
the host's user cannot read. ``describe_by_host`` describes the findings of several hosts on one line, and
``FINDINGS_SHOWN`` is how many findings an error message lists before it counts the rest. ``is_int`` tells an integer
from a boolean in decoded JSON, which the report reader and the manifest parser both need. Both are defined in
``fetched_weights_schema``, which holds the manifest parser, and re-exported here.

The module imports neither pytest nor numpy, so code that only checks a host's files does not load them.
"""

import reprlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .exceptions import FetchedWeightError

# The manifest parser needs these two too, and lives in a module that imports only the standard library, so they are
# defined there and re-exported here.
from .fetched_weights_schema import FINDINGS_SHOWN as FINDINGS_SHOWN
from .fetched_weights_schema import is_int as is_int


@dataclass(frozen=True)
class ExpectedFile:
    """A file a host must have: its absolute path, and its size in bytes or ``None`` when any size will do."""

    path: str
    bytes: int | None


# Runs on an inference host: a remote executor receives the function as source text and runs it with nothing else
# defined, so it imports what it needs in its body and uses no module-level name, closure or decorator.
def stat_expected_files(expected):
    """Compare the files of this host with ``expected``, a list of ``[path, bytes]`` pairs, and return the differences.

    ``bytes`` is the size a file must have, or ``None`` when any size will do. A path counts as missing when nothing
    can be examined at it (no file, no directory above it, a parent that is not a directory, or no permission to look)
    and when what is there is not a regular file. A regular file of the expected size, or of any size when ``bytes`` is
    ``None``, that the process has no permission to read is reported as unreadable. Nothing is created, changed or
    removed, and a missing path is not an error.

    Returns ``{"missing": [path, ...], "wrong_size": [[path, expected_bytes, actual_bytes], ...], "unreadable":
    [path, ...]}``: JSON types only, each list in the order of ``expected``. A path is listed once, under the first
    problem found: it is missing, else of the wrong size, else unreadable.
    """
    import os
    import stat

    missing = []
    wrong_size = []
    unreadable = []
    for path, size in expected:
        try:
            info = os.stat(path)
        except OSError:
            missing.append(path)
            continue
        if not stat.S_ISREG(info.st_mode):
            missing.append(path)
        elif size is not None and info.st_size != size:
            wrong_size.append([path, size, info.st_size])
        elif not os.access(path, os.R_OK):
            unreadable.append(path)
    return {"missing": missing, "wrong_size": wrong_size, "unreadable": unreadable}


_REPORT_FIELDS = ("missing", "wrong_size", "unreadable")


def _malformed_report(problem: str) -> FetchedWeightError:
    return FetchedWeightError(f"malformed file-presence answer: {problem}")


def _path_list(raw: Mapping[str, Any], field: str) -> tuple[str, ...]:
    """Return the list under ``field`` of an answer as a tuple, if it is a list of path strings."""
    paths = raw[field]
    if not isinstance(paths, list):
        raise _malformed_report(f"'{field}' must be a list of paths, got {reprlib.repr(paths)}")
    for index, path in enumerate(paths):
        if not isinstance(path, str):
            raise _malformed_report(f"{field}[{index}] must be a path string, got {reprlib.repr(path)}")
    return tuple(paths)


def _is_wrong_size_entry(item: Any) -> bool:
    """Whether ``item`` is a ``[path, expected_bytes, actual_bytes]`` list."""
    if not isinstance(item, list) or len(item) != 3:
        return False
    path, expected, actual = item
    return isinstance(path, str) and is_int(expected) and is_int(actual)


@dataclass(frozen=True)
class FilePresenceReport:
    """What the check of a host's files found.

    ``missing`` holds the paths at which no regular file was found. ``wrong_size`` holds a
    ``(path, expected_bytes, actual_bytes)`` triple for each file whose size differs from the expected one.
    ``unreadable`` holds the paths of the files of the expected size that the host's user cannot read. A file is in one
    of the three at most. All keep the order of the expected files.
    """

    missing: tuple[str, ...] = ()
    wrong_size: tuple[tuple[str, int, int], ...] = ()
    unreadable: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether every expected file is present, with its expected size, and readable."""
        return not self.missing and not self.wrong_size and not self.unreadable

    @property
    def problem_count(self) -> int:
        """The number of missing files, files of the wrong size and unreadable files."""
        return len(self.missing) + len(self.wrong_size) + len(self.unreadable)

    @classmethod
    def from_raw(cls, raw: Any) -> "FilePresenceReport":
        """Read the answer of ``stat_expected_files`` as it comes back from a host, decoded from JSON.

        Raises ``FetchedWeightError`` when ``raw`` is not an object with exactly the lists ``missing`` (of paths),
        ``wrong_size`` (of ``[path, expected_bytes, actual_bytes]``) and ``unreadable`` (of paths).
        """
        if not isinstance(raw, dict) or set(raw) != set(_REPORT_FIELDS):
            raise _malformed_report(
                f"expected an object with exactly the fields {list(_REPORT_FIELDS)}, got {reprlib.repr(raw)}"
            )
        missing = _path_list(raw, "missing")
        wrong_size = raw["wrong_size"]
        if not isinstance(wrong_size, list):
            raise _malformed_report(f"'wrong_size' must be a list, got {reprlib.repr(wrong_size)}")
        for index, item in enumerate(wrong_size):
            if not _is_wrong_size_entry(item):
                raise _malformed_report(
                    f"wrong_size[{index}] must be [path, expected_bytes, actual_bytes], got {reprlib.repr(item)}"
                )
        triples = tuple((path, expected, actual) for path, expected, actual in wrong_size)
        return cls(missing=missing, wrong_size=triples, unreadable=_path_list(raw, "unreadable"))

    def describe(self, limit: int = FINDINGS_SHOWN) -> str:
        """Describe the findings on one line: their number, then up to ``limit`` of them, missing files first.

        A missing file reads ``<path> (missing)``, a file of another size ``<path> (<actual> bytes, expected
        <expected>)``, and a file that cannot be read ``<path> (unreadable)``, which comes last. The number is followed
        by the kinds of problem found, ``missing or wrong-size`` or, when a file is unreadable, ``missing, wrong-size or
        unreadable``. When more than ``limit`` files have problems, the line ends with ``and <n> more``. A report
        without findings says so.
        """
        if self.ok:
            return "no missing, wrong-size or unreadable files"
        findings = [f"{path} (missing)" for path in self.missing]
        findings += [f"{path} ({actual} bytes, expected {expected})" for path, expected, actual in self.wrong_size]
        findings += [f"{path} (unreadable)" for path in self.unreadable]
        shown = findings[:limit]
        if len(shown) < len(findings):
            shown.append(f"and {len(findings) - len(shown)} more")
        kinds = "missing, wrong-size or unreadable" if self.unreadable else "missing or wrong-size"
        return f"{len(findings)} {kinds} file(s): {', '.join(shown)}"


def describe_by_host(reports: Mapping[str, FilePresenceReport]) -> str:
    """Describe the findings of several hosts on one line: ``<host>: <findings>`` for each, separated by semicolons."""
    return "; ".join(f"{host}: {report.describe()}" for host, report in reports.items())
