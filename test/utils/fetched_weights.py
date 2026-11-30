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
"""Fetched weights: store ids, the ``fetch_weight`` mark, the metadata file, the binding of marked tests at
collection, store manifests, the argument check and the list of files a host must have.

A kernel test can run against a prebuilt store of per-rank weight files that already sits on the
inference host, instead of generating its weights. A store is named by an id, the first 16
hexadecimal characters of the SHA-256 of its S3 location, so test code carries only the id and the
metadata file maps it back to a bucket and prefix.

The metadata file is a JSON object::

    {
      "remote_root": "/absolute/path/on/every/inference/host",
      "weights": {
        "<store id>": {
          "bucket": "<bucket>",
          "prefix": "<prefix>/",
          "description": "<model, mesh and layout in words>",
          "remote_path": "<optional, relative to remote_root, defaults to the store id>"
        }
      }
    }

A store lives in ``<remote_root>/<remote_path or store id>/`` on every inference host, and no two stores of a file
share that directory.

At collection, ``apply_fetched_weight_marks`` reads the metadata file when a selected test carries the mark (and looks
for the installed file only then), and leaves the ``FetchedWeightBinding`` of the test's store in the test's stash under
``FETCHED_WEIGHT_BINDING_KEY``. A test carries at most one mark and requests the ``test_manager`` fixture, which
resolves the binding with ``resolve_fetched_weight`` and gives the orchestrator the resulting ``FetchedWeightRecord``.
Marked tests are skipped when no metadata file is installed, and in a simulation or debugger session, which need the
weights' values on the controller.

Collection does not raise for a problem with one test (a second mark, an id the file does not list, a missing fixture)
or with a default metadata file. It leaves the message in the test's stash under ``FETCHED_WEIGHT_PROBLEM_KEY``, and the
plugin fails that test when it is set up, so that the other tests still run: under pytest-xdist the workers collect the
tests, and an error raised in a worker ends it instead of being reported. A file named with ``--fetched-weights-file``
is checked once, on the controller, when the session starts (``check_fetched_weights_file``). When a bound test starts,
``delivered_store_problem`` checks that its ``test_manager`` fixture gave the orchestrator the store, because a fixture
that replaces the standard one would otherwise run the test on generated weights.

Each store directory also holds a ``manifest.json`` that lists its files. The process that builds a store writes
it last, so a directory without one is incomplete. The framework reads these fields of it:

* ``tool`` and ``schema``: the format identifier ``weight_store`` and the number ``1``;
* ``build.rank_count``: the number of ranks the store holds;
* ``outputs[]``: ``name`` (the kernel argument the output binds to), ``kernel_dtype`` (the numpy dtype name
  the kernel reads), ``kernel_shape`` (one rank's piece for one slot as the kernel reads it; the
  ``storage_shape`` when null) and ``layers`` (the stacked layers, or null);
* ``files[]``: ``rank``, ``output``, ``path`` (relative to the store directory, made of letters, digits and the
  characters ``. _ / -``, with no component that is empty, ``.`` or ``..``) and ``bytes`` (the size of the file, which
  is also the byte count of the kernel argument that the output binds to).

The manifest is downloaded from S3 the first time a store is used in a process, with the credentials of the
session's ``--aws-profile`` when one is given and the default AWS credentials otherwise, and later tests in that
process reuse it. A request that fails is not repeated, because the SDK client has retried it already. A failure while
the response body streams, which the SDK does not retry, is followed by a new request, up to three attempts in all.

A test's input generator still returns every kernel argument. For each output of the store's manifest it returns an
array with the output's name, dtype and shape, which the framework uses to compile the kernel; the weights themselves
are read from the store's files on the host. ``check_contract`` compares the arguments with the manifest and returns a
``BoundStore``, which gives the path of each stored file on the host and the list of files a host must have before the
test runs on it. The orchestrator makes this check before it compiles or times the test. First it rejects the choices of
the test that need the weights' values on the controller (the simulator and debugger trace modes, birsim dumps, a
reused per-rank input directory, and any comparison of outputs) with one ``FetchedWeightModeError`` that lists them all.

The ``file_presence`` module checks a host against that list: ``stat_expected_files`` runs on the host and only reads
file metadata and permissions, and its answer is read into a ``FilePresenceReport``.
"""

import hashlib
import itertools
import json
import logging
import os
import posixpath
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
import pytest
from botocore.exceptions import (
    IncompleteReadError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from urllib3.exceptions import SSLError as Urllib3SSLError

from .common_dataclasses import TraceMode
from .exceptions import FetchedWeightError
from .file_presence import FINDINGS_SHOWN, ExpectedFile, is_int
from .metrics_collector import IMetricsCollector, MetricName
from .s3_utils import get_s3_client_and_session

log = logging.getLogger(__name__)

FETCH_WEIGHT_MARK = "fetch_weight"

_STORE_ID_LENGTH = 16
_STORE_ID_RE = re.compile(f"[0-9a-f]{{{_STORE_ID_LENGTH}}}")
_STORE_ID_DESCRIPTION = f"{_STORE_ID_LENGTH} lowercase hexadecimal characters"
# Paths from the metadata file and from store manifests reach shell commands and space-separated input lists, so they
# are limited to characters that need no quoting.
_SAFE_PATH_RE = re.compile(r"[A-Za-z0-9._/-]+")
_SAFE_PATH_RULE = "may contain only letters, digits and the characters . _ / -"

_TOP_LEVEL_FIELDS = ("remote_root", "weights")
_REQUIRED_ENTRY_FIELDS = ("bucket", "prefix", "description")
_ENTRY_FIELDS = (*_REQUIRED_ENTRY_FIELDS, "remote_path")

MANIFEST_FILE_NAME = "manifest.json"
MANIFEST_TOOL = "weight_store"
MANIFEST_SCHEMA = 1
# The SDK client retries a failed request itself, so a request that fails is final. The SDK returns once the response
# headers arrive and does not retry a failure while the body streams, so such a failure is followed by a new request, in
# up to this many attempts. The pause after the first failed attempt is the base; each further pause doubles it.
_MANIFEST_DOWNLOAD_ATTEMPTS = 3
_MANIFEST_RETRY_PAUSE_SECONDS = 0.5
# The failures of a response body that another request can get past: a connection that is reset or times out while the
# body streams, a body that is cut short, and a TLS session that breaks while it streams (the SDK passes that error of
# its HTTP library up as it is). Any other failure would happen again, so it is final.
_TRANSIENT_STREAM_ERRORS = (
    OSError,
    IncompleteReadError,
    ReadTimeoutError,
    ResponseStreamingError,
    Urllib3SSLError,
)


class FetchedWeightsFileError(FetchedWeightError):
    """The metadata file cannot be read or is invalid. The message names the file and the field."""


class FetchedWeightManifestError(FetchedWeightError):
    """A store manifest cannot be read, is invalid, or lacks something the framework relies on.

    The message starts with the store's ``<id> (<description>)`` label. When the manifest comes from S3, the message
    also names its ``s3://`` URL.
    """


def _store_uri(bucket: str, prefix: str) -> str:
    prefix = prefix.strip("/")
    return f"s3://{bucket}/{prefix}/" if prefix else f"s3://{bucket}/"


def store_id(bucket: str, prefix: str) -> str:
    """Return the id of the store at ``s3://<bucket>/<prefix>/``.

    The id is the first 16 hexadecimal characters of the SHA-256 of that URI. Leading and trailing
    slashes of the prefix are ignored, and an empty prefix names the bucket root, ``s3://<bucket>/``.
    """
    return hashlib.sha256(_store_uri(bucket, prefix).encode("utf-8")).hexdigest()[:_STORE_ID_LENGTH]


def _require_store_id(value: Any) -> str:
    if not isinstance(value, str) or _STORE_ID_RE.fullmatch(value) is None:
        raise ValueError(f"fetch_weight: id must be {_STORE_ID_DESCRIPTION}, got {value!r}")
    return value


def fetch_weight(*, id: str) -> pytest.MarkDecorator:
    """Return the mark that binds a test to the weight store ``id``.

    Apply it to a test, a class, or one parameter set with ``pytest.param(..., marks=fetch_weight(id=...))``.
    Raises ``ValueError`` for a malformed id, so a typo fails where it is written.
    """
    return getattr(pytest.mark, FETCH_WEIGHT_MARK)(id=_require_store_id(id))


@dataclass(frozen=True)
class FetchedWeightEntry:
    """One store of the metadata file.

    ``remote_path`` is relative to the file's ``remote_root``; ``None`` means the store id.
    """

    store_id: str
    bucket: str
    prefix: str
    description: str
    remote_path: str | None = None


@dataclass(frozen=True)
class FetchedWeightsFile:
    """A validated metadata file: the host root shared by all stores, and the stores by id."""

    path: Path
    remote_root: str
    weights: Mapping[str, FetchedWeightEntry]


@dataclass(frozen=True)
class FetchedWeightBinding:
    """A store entry together with the host root it lives under."""

    entry: FetchedWeightEntry
    remote_root: str

    @property
    def host_dir(self) -> str:
        """The store's directory on an inference host."""
        return posixpath.join(self.remote_root, self.entry.remote_path or self.entry.store_id)


def _error(path: Path, field: str, problem: str) -> FetchedWeightsFileError:
    return FetchedWeightsFileError(f"{path}: {field}: {problem}")


def _check_fields(
    path: Path, field: str, data: Mapping[str, Any], required: tuple[str, ...], allowed: tuple[str, ...]
) -> None:
    unknown = sorted(set(data) - set(allowed))
    missing = [name for name in required if name not in data]
    problems = []
    if unknown:
        problems.append(f"unknown fields {unknown}, the allowed fields are {list(allowed)}")
    if missing:
        problems.append(f"missing fields {missing}")
    if problems:
        raise _error(path, field, "; ".join(problems))


def _require_string(path: Path, field: str, value: Any, *, non_empty: bool = False) -> str:
    kind = "non-empty string" if non_empty else "string"
    if not isinstance(value, str):
        raise _error(path, field, f"must be a {kind}, got {type(value).__name__}")
    if non_empty and not value.strip():
        raise _error(path, field, f"must be a {kind}, got {value!r}")
    return value


def _require_safe_characters(path: Path, field: str, value: str) -> None:
    if _SAFE_PATH_RE.fullmatch(value) is None:
        raise _error(path, field, f"{_SAFE_PATH_RULE}, got {value!r}")


def _relative_path_problem(value: str, *, relative_to: str, empty_message: str = "must not be empty") -> str | None:
    """Return what is wrong with ``value`` as a path relative to ``relative_to``, or ``None`` if it passes.

    A relative path is not empty, does not start with ``/``, has no ``.`` or ``..`` component and no empty component (a
    trailing or repeated ``/``), and contains only safe characters. A path that starts with ``/`` is reported as not
    relative to ``relative_to``, and an empty path with ``empty_message``. Each file then has one spelling: ``a/./b``
    and ``a/b`` would be one file, and ``a/.`` the directory itself.
    """
    if not value:
        return empty_message
    if value.startswith("/"):
        return f"must be relative to {relative_to}, got {value!r}"
    components = value.split("/")
    if ".." in components:
        return f"must not contain a '..' component, got {value!r}"
    if "." in components:
        return f"must not contain a '.' component, got {value!r}"
    if "" in components:
        return f"must not contain an empty component (a trailing or repeated '/'), got {value!r}"
    if _SAFE_PATH_RE.fullmatch(value) is None:
        return f"{_SAFE_PATH_RULE}, got {value!r}"
    return None


def _parse_remote_root(path: Path, value: Any) -> str:
    remote_root = _require_string(path, "remote_root", value)
    if not remote_root.startswith("/"):
        raise _error(path, "remote_root", f"must be an absolute path, got {remote_root!r}")
    _require_safe_characters(path, "remote_root", remote_root)
    return remote_root


def _parse_remote_path(path: Path, field: str, value: Any) -> str:
    remote_path = _require_string(path, field, value)
    problem = _relative_path_problem(
        remote_path, relative_to="remote_root", empty_message="must not be empty; omit the field to use the store id"
    )
    if problem is not None:
        raise _error(path, field, problem)
    return remote_path


def _parse_entry(path: Path, key: str, raw: Any) -> FetchedWeightEntry:
    field = f"weights[{key}]"
    if _STORE_ID_RE.fullmatch(key) is None:
        raise _error(path, field, f"the key is not a store id, expected {_STORE_ID_DESCRIPTION}")
    if not isinstance(raw, dict):
        raise _error(path, field, f"must be an object, got {type(raw).__name__}")
    _check_fields(path, field, raw, _REQUIRED_ENTRY_FIELDS, _ENTRY_FIELDS)
    bucket = _require_string(path, f"{field}.bucket", raw["bucket"], non_empty=True)
    prefix = _require_string(path, f"{field}.prefix", raw["prefix"])
    description = _require_string(path, f"{field}.description", raw["description"], non_empty=True)
    remote_path = _parse_remote_path(path, f"{field}.remote_path", raw["remote_path"]) if "remote_path" in raw else None
    computed = store_id(bucket, prefix)
    if key != computed:
        raise _error(
            path,
            field,
            f"the key {key!r} is not the id computed from bucket and prefix: {_store_uri(bucket, prefix)} gives {computed!r}",
        )
    return FetchedWeightEntry(
        store_id=key, bucket=bucket, prefix=prefix, description=description, remote_path=remote_path
    )


class _DuplicateKey(ValueError):
    """A JSON object names one key twice. The argument of the exception is the key."""


def _object_with_unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object from its key and value pairs, refusing a key that appears twice.

    ``json`` keeps the last value of a repeated key and drops the others without a word, which would lose a store.
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _check_distinct_directories(path: Path, remote_root: str, entries: Mapping[str, FetchedWeightEntry]) -> None:
    """Raise unless every store of ``entries`` has a directory of its own on the hosts.

    The directory of a store is its ``remote_path``, or its id without one, under ``remote_root``. A ``remote_path``
    has one spelling (see ``_relative_path_problem``), so equal directories are equal strings. Stores in one directory
    would serve each other's files, and a test bound to one of them would run on the weights of the other whenever the
    files have the same sizes. The store that comes later in the file is the one reported.
    """
    owner_of: dict[str, str] = {}
    for key, entry in entries.items():
        directory = FetchedWeightBinding(entry, remote_root).host_dir
        owner = owner_of.setdefault(directory, key)
        if owner != key:
            raise _error(
                path,
                f"weights[{key}]",
                f"the host directory {directory} is also the directory of weights[{owner}]; "
                "each store needs a directory of its own",
            )


def load_fetched_weights_file(path: str | Path) -> FetchedWeightsFile:
    """Read and validate a metadata file.

    Raises ``FetchedWeightsFileError`` for a file that cannot be read, is not UTF-8 JSON, names a key twice in one
    object, has a field the format does not define, lacks one it requires, holds an unsafe value, or puts two stores in
    one host directory. The message names the file and the field. A store id must equal the id computed from its bucket
    and prefix.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object_with_unique_keys)
    except OSError as e:
        raise FetchedWeightsFileError(f"{path}: cannot read the file: {e}") from e
    except UnicodeDecodeError as e:
        raise FetchedWeightsFileError(f"{path}: not valid UTF-8 text: {e}") from e
    except _DuplicateKey as e:
        raise FetchedWeightsFileError(
            f"{path}: duplicate key {e.args[0]!r}: a JSON object must name each key once"
        ) from e
    except ValueError as e:
        raise FetchedWeightsFileError(f"{path}: not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise _error(path, "top level", f"must be a JSON object, got {type(data).__name__}")
    _check_fields(path, "top level", data, _TOP_LEVEL_FIELDS, _TOP_LEVEL_FIELDS)
    remote_root = _parse_remote_root(path, data["remote_root"])
    weights = data["weights"]
    if not isinstance(weights, dict):
        raise _error(path, "weights", f"must be an object mapping store ids to entries, got {type(weights).__name__}")
    entries = {key: _parse_entry(path, key, raw) for key, raw in weights.items()}
    _check_distinct_directories(path, remote_root, entries)
    return FetchedWeightsFile(path=path, remote_root=remote_root, weights=MappingProxyType(entries))


# The fixture that hands the bound store to the orchestrator. A marked test that does not request it would run on
# generated weights.
_TEST_MANAGER_FIXTURE = "test_manager"

# Where apply_fetched_weight_marks leaves the binding of the store a collected test is marked with.
FETCHED_WEIGHT_BINDING_KEY: pytest.StashKey[FetchedWeightBinding] = pytest.StashKey()

# Where apply_fetched_weight_marks leaves the message that says why a marked test cannot run, for the plugin to fail
# the test with when it is set up.
FETCHED_WEIGHT_PROBLEM_KEY: pytest.StashKey[str] = pytest.StashKey()

METADATA_NOT_FOUND_REASON = "fetched-weight metadata not found"

# Session modes in which marked tests are skipped, with the reason. Both run the kernel in the simulator on the
# controller, which needs the values of the weights.
_SKIPPED_SESSION_MODES: Mapping[TraceMode, str] = MappingProxyType(
    {
        TraceMode.Simulator: "simulation mode, which needs the input values on the controller",
        TraceMode.Debugger: "debugger mode, which replays the kernel in the simulator on the controller's inputs",
    }
)


class _CollectedTest(Protocol):
    """What the collection rules read from and write to a collected test."""

    @property
    def stash(self) -> pytest.Stash: ...

    def iter_markers(self, name: str | None = None) -> Iterator[pytest.Mark]: ...

    def add_marker(self, marker: pytest.MarkDecorator) -> None: ...


class _MarkProblem(Exception):
    """A test cannot be bound to a store because of its marks or fixtures. The message says what to change."""


def _marked_store_id(item: _CollectedTest) -> str | None:
    """Return the id of the store ``item`` is marked with, or ``None`` when it carries no ``fetch_weight`` mark.

    Raises ``_MarkProblem`` for more than one mark, for a mark that is not ``fetch_weight(id=<store id>)``, and for a
    test that does not request the ``test_manager`` fixture.
    """
    marks = list(item.iter_markers(name=FETCH_WEIGHT_MARK))
    if not marks:
        return None
    if len(marks) > 1:
        ids = [mark.kwargs.get("id") for mark in marks]
        raise _MarkProblem(
            f"{len(marks)} {FETCH_WEIGHT_MARK} marks, with ids {ids}; a test binds at most one weight store"
        )
    mark = marks[0]
    if mark.args or set(mark.kwargs) != {"id"}:
        raise _MarkProblem(
            f"the {FETCH_WEIGHT_MARK} mark takes only the keyword argument id, "
            f"got arguments {mark.args!r} and keywords {dict(mark.kwargs)!r}"
        )
    try:
        store = _require_store_id(mark.kwargs["id"])
    except ValueError as e:
        raise _MarkProblem(str(e)) from e
    if _TEST_MANAGER_FIXTURE not in getattr(item, "fixturenames", ()):
        raise _MarkProblem(
            f"a test marked {FETCH_WEIGHT_MARK} must request the {_TEST_MANAGER_FIXTURE} fixture, which "
            "receives the weight store; without it the test would run on generated weights"
        )
    return store


def _skip_all(marked: list[tuple[_CollectedTest, str]], reason: str) -> None:
    skip = pytest.mark.skip(reason=reason)
    for item, _ in marked:
        item.add_marker(skip)


def _fail_all(marked: list[tuple[_CollectedTest, str]], problem: str) -> None:
    for item, _ in marked:
        item.stash[FETCHED_WEIGHT_PROBLEM_KEY] = problem


def _missing_file_problem(path: Path) -> str:
    return f"--fetched-weights-file {path} does not exist"


def _is_absent(path: Path) -> bool:
    """Tell whether nothing exists at ``path``.

    Only an answer of "not found" counts. A path that cannot be examined for another reason, such as a file behind a
    directory that the user may not search, is not absent: the loader then says that it cannot read the file.
    """
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def apply_fetched_weight_marks(
    items: Iterable[_CollectedTest],
    *,
    session_mode: TraceMode,
    explicit_path: Path | None,
    find_default: Callable[[], Path | None],
) -> None:
    """Bind each selected test that carries the ``fetch_weight`` mark to its store, skip it, or note why it cannot run.

    ``items`` are the collected tests the session is going to run. A test without the mark is left alone, and when no
    test has it the metadata file is not looked at, nor looked for.

    Nothing here raises for a problem with a test or with the file. The message goes to the test's stash, under
    ``FETCHED_WEIGHT_PROBLEM_KEY``, and the plugin fails that test when it is set up, so that the other tests still run.
    Under pytest-xdist the workers collect the tests, and an error raised in a worker ends it instead of being reported.

    The marked tests are handled in this order:

    1. A test with more than one mark, a mark other than ``fetch_weight(id=<store id>)``, or no ``test_manager``
       fixture has a problem, whatever the session mode, and is not handled further.
    2. In a simulation or debugger session (``session_mode``) every other marked test is skipped, without a look at the
       file.
    3. The file to read is ``explicit_path``, the file the user named, or else the installed file that ``find_default``
       returns, which is called only now. ``None``, or a path where nothing exists, means there is no file. If the user
       named the file every marked test has a problem; otherwise the marked tests are skipped with
       ``METADATA_NOT_FOUND_REASON``.
    4. The file is loaded. If it is invalid, the loader's message is the problem of every marked test. Otherwise each
       marked test gets the ``FetchedWeightBinding`` of its store in its stash, under ``FETCHED_WEIGHT_BINDING_KEY``,
       and a test whose id is not in the file has a problem that names the id and the file.
    """
    marked: list[tuple[_CollectedTest, str]] = []
    for item in items:
        try:
            store = _marked_store_id(item)
        except _MarkProblem as e:
            item.stash[FETCHED_WEIGHT_PROBLEM_KEY] = str(e)
            continue
        if store is not None:
            marked.append((item, store))
    if not marked:
        return
    if session_mode in _SKIPPED_SESSION_MODES:
        _skip_all(marked, f"fetched weights cannot run in {_SKIPPED_SESSION_MODES[session_mode]}")
        return
    if explicit_path is not None:
        if _is_absent(explicit_path):
            _fail_all(marked, _missing_file_problem(explicit_path))
            return
        metadata_path = explicit_path
    else:
        found = find_default()
        if found is None or _is_absent(found):
            _skip_all(marked, METADATA_NOT_FOUND_REASON)
            return
        metadata_path = found
    try:
        metadata = load_fetched_weights_file(metadata_path)
    except FetchedWeightsFileError as e:
        _fail_all(marked, str(e))
        return
    for item, store in marked:
        entry = metadata.weights.get(store)
        if entry is None:
            item.stash[FETCHED_WEIGHT_PROBLEM_KEY] = f"fetched-weight id {store!r} is not in {metadata.path}"
            continue
        item.stash[FETCHED_WEIGHT_BINDING_KEY] = FetchedWeightBinding(entry, metadata.remote_root)


def check_fetched_weights_file(path: Path) -> None:
    """Check the file named with ``--fetched-weights-file``.

    Raises ``pytest.UsageError`` when nothing exists at ``path``, and, with the loader's message, when the file cannot
    be read or is invalid. The session start makes this check once, on the controller: the workers of pytest-xdist
    collect the tests, and an error raised in a worker ends it instead of being reported.
    """
    if _is_absent(path):
        raise pytest.UsageError(_missing_file_problem(path))
    try:
        load_fetched_weights_file(path)
    except FetchedWeightsFileError as e:
        raise pytest.UsageError(str(e)) from e


def _store_label(store_id: str, description: str) -> str:
    return f"{store_id} ({description})"


@dataclass(frozen=True)
class ManifestOutput:
    """One stored output of a store: the kernel argument it binds to and how the kernel reads it.

    ``kernel_dtype`` is the numpy dtype name of the argument, or ``None`` when the store was built without declaring
    one. ``kernel_shape`` is one rank's piece for one slot as the kernel reads it. ``layers`` lists the layers of a
    per-layer output, which is stored as one slot per layer, and is ``None`` for any other output.
    """

    name: str
    kernel_dtype: str | None
    kernel_shape: tuple[int, ...]
    layers: tuple[int, ...] | None

    @property
    def argument_shape(self) -> tuple[int, ...]:
        """The shape of the kernel argument: ``kernel_shape``, with the layer count in front for a per-layer output."""
        if self.layers is None:
            return self.kernel_shape
        return (len(self.layers), *self.kernel_shape)


@dataclass(frozen=True)
class ManifestFile:
    """One file of a store: its rank and output, its path relative to the store directory, and its size in bytes."""

    rank: int
    output: str
    path: str
    bytes: int


@dataclass(frozen=True)
class StoreManifest:
    """The parts of a store manifest the framework uses.

    ``files`` holds exactly one entry for every pair of a rank in ``range(rank_count)`` and an output.
    """

    rank_count: int
    outputs: tuple[ManifestOutput, ...]
    files: Mapping[tuple[int, str], ManifestFile]


@dataclass(frozen=True)
class FetchedWeightRecord:
    """A resolved store: its id and description, its directory on the inference hosts, and its manifest."""

    store_id: str
    description: str
    host_dir: str
    manifest: StoreManifest

    @property
    def label(self) -> str:
        """The store as named in log lines and error messages: ``<id> (<description>)``."""
        return _store_label(self.store_id, self.description)


def _manifest_error(label: str, field: str, problem: str) -> FetchedWeightManifestError:
    return FetchedWeightManifestError(f"{label}: {field}: {problem}")


def _parse_rank_count(label: str, build: Any) -> int:
    if not isinstance(build, dict):
        raise _manifest_error(label, "build", f"must be an object, got {type(build).__name__}")
    rank_count = build.get("rank_count")
    if not is_int(rank_count) or rank_count < 1:
        raise _manifest_error(label, "build.rank_count", f"must be an integer >= 1, got {rank_count!r}")
    return rank_count


def _parse_shape(label: str, field: str, value: Any) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(is_int(dim) and dim >= 1 for dim in value):
        raise _manifest_error(label, field, f"must be a list of integers >= 1, got {value!r}")
    return tuple(value)


def _parse_layers(label: str, field: str, item: dict[str, Any]) -> tuple[int, ...] | None:
    if "layers" not in item:
        raise _manifest_error(label, field, "is missing; it must be null or a list of layers")
    value = item["layers"]
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(is_int(layer) and layer >= 0 for layer in value):
        raise _manifest_error(label, field, f"must be null or a non-empty list of integers >= 0, got {value!r}")
    if len(set(value)) != len(value):
        raise _manifest_error(label, field, f"has duplicate layers: {value!r}")
    return tuple(value)


def _parse_outputs(label: str, raw: Any) -> tuple[ManifestOutput, ...]:
    if not isinstance(raw, list):
        raise _manifest_error(label, "outputs", f"must be a non-empty list, got {type(raw).__name__}")
    if not raw:
        raise _manifest_error(label, "outputs", "must be a non-empty list, got an empty list")
    outputs: list[ManifestOutput] = []
    index_of_name: dict[str, int] = {}
    for index, item in enumerate(raw):
        field = f"outputs[{index}]"
        if not isinstance(item, dict):
            raise _manifest_error(label, field, f"must be an object, got {type(item).__name__}")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise _manifest_error(label, f"{field}.name", f"must be a non-empty string, got {name!r}")
        if name in index_of_name:
            raise _manifest_error(
                label,
                f"{field}.name",
                f"duplicate output name {name!r}, already used by outputs[{index_of_name[name]}]",
            )
        index_of_name[name] = index
        storage_shape = _parse_shape(label, f"{field}.storage_shape", item.get("storage_shape"))
        declared_shape = item.get("kernel_shape")
        kernel_shape = (
            storage_shape if declared_shape is None else _parse_shape(label, f"{field}.kernel_shape", declared_shape)
        )
        kernel_dtype = item.get("kernel_dtype")
        if kernel_dtype is not None and (not isinstance(kernel_dtype, str) or not kernel_dtype):
            raise _manifest_error(
                label, f"{field}.kernel_dtype", f"must be a non-empty string or null, got {kernel_dtype!r}"
            )
        layers = _parse_layers(label, f"{field}.layers", item)
        outputs.append(ManifestOutput(name=name, kernel_dtype=kernel_dtype, kernel_shape=kernel_shape, layers=layers))
    return tuple(outputs)


def _parse_store_path(label: str, field: str, value: Any) -> str:
    if not isinstance(value, str):
        raise _manifest_error(label, field, f"must be a string, got {value!r}")
    problem = _relative_path_problem(value, relative_to="the store directory")
    if problem is not None:
        raise _manifest_error(label, field, problem)
    return value


def _parse_files(
    label: str, raw: Any, rank_count: int, outputs: tuple[ManifestOutput, ...]
) -> dict[tuple[int, str], ManifestFile]:
    if not isinstance(raw, list):
        raise _manifest_error(label, "files", f"must be a list, got {type(raw).__name__}")
    output_names = [output.name for output in outputs]
    declared = set(output_names)
    files: dict[tuple[int, str], ManifestFile] = {}
    index_of_key: dict[tuple[int, str], int] = {}
    # The index and size of the first file listed with each path.
    first_with_path: dict[str, tuple[int, int]] = {}
    for index, item in enumerate(raw):
        field = f"files[{index}]"
        if not isinstance(item, dict):
            raise _manifest_error(label, field, f"must be an object, got {type(item).__name__}")
        rank = item.get("rank")
        if not is_int(rank) or not 0 <= rank < rank_count:
            raise _manifest_error(label, f"{field}.rank", f"must be an integer in [0, {rank_count}), got {rank!r}")
        output = item.get("output")
        if not isinstance(output, str):
            raise _manifest_error(label, f"{field}.output", f"must be a string, got {output!r}")
        if output not in declared:
            raise _manifest_error(label, f"{field}.output", f"{output!r} is not one of the outputs {output_names}")
        path = _parse_store_path(label, f"{field}.path", item.get("path"))
        size = item.get("bytes")
        if not is_int(size) or size < 0:
            raise _manifest_error(label, f"{field}.bytes", f"must be an integer >= 0, got {size!r}")
        key = (rank, output)
        if key in index_of_key:
            raise _manifest_error(
                label,
                field,
                f"duplicate entry for rank {rank}, output {output!r}, already listed by files[{index_of_key[key]}]",
            )
        index_of_key[key] = index
        first_index, first_size = first_with_path.setdefault(path, (index, size))
        if first_size != size:
            # One file cannot have two sizes, so no host could hold both entries.
            raise _manifest_error(
                label,
                f"{field}.path",
                f"{path!r} is also the path of files[{first_index}], but that file is {first_size} bytes "
                f"and this one is {size} bytes",
            )
        files[key] = ManifestFile(rank=rank, output=output, path=path, bytes=size)
    total = rank_count * len(output_names)
    if len(files) < total:
        # Every entry above is a distinct valid pair, so the rest are missing. Walk the pairs lazily: a corrupt
        # rank_count must not make the error take as long as the count says.
        expected = ((rank, name) for rank in range(rank_count) for name in output_names)
        absent = (key for key in expected if key not in files)
        listed = ", ".join(f"({rank}, {name!r})" for rank, name in itertools.islice(absent, FINDINGS_SHOWN))
        missing = total - len(files)
        if missing > FINDINGS_SHOWN:
            listed += f", and {missing - FINDINGS_SHOWN} more"
        raise _manifest_error(label, "files", f"has no entry for {missing} of {total} (rank, output) pairs: {listed}")
    return files


def parse_manifest(data: Any, label: str) -> StoreManifest:
    """Validate the decoded JSON of a store manifest and return the fields the framework reads.

    ``label`` starts every error message. Raises ``FetchedWeightManifestError`` when the document is not a manifest of
    the supported format, when ``build.rank_count`` or an output's ``storage_shape``, ``kernel_shape``, ``kernel_dtype``
    or ``layers`` is malformed (a layer listed twice included), when two outputs share a name, when ``files`` does not
    hold exactly one entry, with a relative path of safe characters and a size, for every rank and output, or when two
    entries give one path two sizes.

    A missing ``kernel_dtype`` is not an error here: it leaves ``kernel_dtype`` ``None`` for the caller to report.
    A missing or null ``kernel_shape`` means the output's ``storage_shape``.
    """
    if not isinstance(data, dict):
        raise _manifest_error(label, "manifest", f"must be a JSON object, got {type(data).__name__}")
    if data.get("tool") != MANIFEST_TOOL:
        raise _manifest_error(label, "tool", f"must be {MANIFEST_TOOL!r}, got {data.get('tool')!r}")
    schema = data.get("schema")
    if not is_int(schema) or schema != MANIFEST_SCHEMA:
        raise _manifest_error(label, "schema", f"must be {MANIFEST_SCHEMA}, got {schema!r}")
    rank_count = _parse_rank_count(label, data.get("build"))
    outputs = _parse_outputs(label, data.get("outputs"))
    files = _parse_files(label, data.get("files"), rank_count, outputs)
    return StoreManifest(rank_count=rank_count, outputs=outputs, files=MappingProxyType(files))


# Successful downloads, by (bucket, prefix without surrounding slashes), for the life of the process.
_MANIFEST_CACHE: dict[tuple[str, str], StoreManifest] = {}


def clear_manifest_cache() -> None:
    """Forget every manifest this process has downloaded, so the next resolve reads S3 again."""
    _MANIFEST_CACHE.clear()


def _cannot_read(label: str, url: str, cause: Exception) -> FetchedWeightManifestError:
    return FetchedWeightManifestError(f"{label}: cannot read {url}: {cause}")


def _read_body(body: Any) -> bytes:
    """Return the content of a response body, closing the body in every case."""
    try:
        return body.read()
    finally:
        body.close()


def _download_manifest(client: Any, bucket: str, key: str, label: str, url: str) -> bytes:
    """Return the content of the manifest object.

    A request that fails is final: the SDK client has retried it already, as its configuration says (the framework's
    clients retry a request up to five times), so another request would only multiply those attempts. The SDK does not
    retry a failure while the response body streams, such as a connection that is reset or times out, a body that ends
    early or a TLS session that breaks. Such a failure is logged and followed by a short pause and a new request, in up
    to ``_MANIFEST_DOWNLOAD_ATTEMPTS`` attempts. Any other failure of the body is final. Raises
    ``FetchedWeightManifestError`` when the request fails, the body fails in a way another request would not get past,
    or the last attempt fails.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            body = client.get_object(Bucket=bucket, Key=key)["Body"]
        except Exception as e:
            raise _cannot_read(label, url, e) from e
        try:
            return _read_body(body)
        except Exception as e:
            if not isinstance(e, _TRANSIENT_STREAM_ERRORS) or attempt == _MANIFEST_DOWNLOAD_ATTEMPTS:
                raise _cannot_read(label, url, e) from e
            pause = _MANIFEST_RETRY_PAUSE_SECONDS * 2 ** (attempt - 1)
            log.warning(
                "Fetched weights %s: attempt %d of %d to read %s failed while the body streamed, trying again in %.1f "
                "s: %s",
                label,
                attempt,
                _MANIFEST_DOWNLOAD_ATTEMPTS,
                url,
                pause,
                e,
            )
            time.sleep(pause)


def _load_manifest(entry: FetchedWeightEntry, s3_client: Any, profile: str | None) -> StoreManifest:
    prefix = entry.prefix.strip("/")
    cache_key = (entry.bucket, prefix)
    cached = _MANIFEST_CACHE.get(cache_key)
    if cached is not None:
        return cached
    label = _store_label(entry.store_id, entry.description)
    key = f"{prefix}/{MANIFEST_FILE_NAME}" if prefix else MANIFEST_FILE_NAME
    url = f"s3://{entry.bucket}/{key}"
    try:
        client = get_s3_client_and_session(profile)[0] if s3_client is None else s3_client
    except Exception as e:
        raise _cannot_read(label, url, e) from e
    body = _download_manifest(client, entry.bucket, key, label, url)
    try:
        data = json.loads(body.decode("utf-8"))
    except UnicodeDecodeError as e:
        raise FetchedWeightManifestError(f"{label}: {url}: not valid UTF-8 text: {e}") from e
    except ValueError as e:
        raise FetchedWeightManifestError(f"{label}: {url}: not valid JSON: {e}") from e
    manifest = parse_manifest(data, f"{label}: {url}")
    _MANIFEST_CACHE[cache_key] = manifest
    log.info(
        "Fetched weights %s: read %s (%d ranks, %d outputs)", label, url, manifest.rank_count, len(manifest.outputs)
    )
    return manifest


def resolve_store_record(
    binding: FetchedWeightBinding, collector: IMetricsCollector, s3_client: Any = None, profile: str | None = None
) -> FetchedWeightRecord:
    """Return the record of the store ``binding`` names, with its manifest read from S3.

    The first resolve of a store in a process downloads ``manifest.json`` from the store's bucket and prefix with
    ``s3_client``, or with a client for the AWS profile ``profile`` when none is given (the default AWS credentials
    when ``profile`` is ``None``). A request that fails is not repeated, because the SDK client has retried it already;
    a failure while the response body streams, which the SDK does not retry, is followed by a new request, up to three
    attempts in all. Later resolves of the same bucket and prefix reuse the parsed manifest, whatever slashes the
    prefix has. A failure is not remembered, so the next resolve tries again.

    The time of every call, near zero when the manifest is reused, is recorded as ``FETCHED_WEIGHT_MANIFEST_TIME``
    on ``collector``, also when the call fails.

    Raises ``FetchedWeightManifestError``, naming the store and the manifest's S3 URL, when the manifest cannot be
    read or is not valid.
    """
    entry = binding.entry
    with collector.timer(MetricName.FETCHED_WEIGHT_MANIFEST_TIME):
        manifest = _load_manifest(entry, s3_client, profile)
    return FetchedWeightRecord(
        store_id=entry.store_id, description=entry.description, host_dir=binding.host_dir, manifest=manifest
    )


class _StashHolder(Protocol):
    """What the resolution reads from a collected test: the stash that collection left its binding in."""

    @property
    def stash(self) -> pytest.Stash: ...


def resolve_fetched_weight(
    node: _StashHolder, collector: IMetricsCollector, s3_client: Any = None, profile: str | None = None
) -> FetchedWeightRecord | None:
    """Return the record of the store the collected test ``node`` is bound to, or ``None`` if it is not bound to one.

    A test is bound when collection left a ``FetchedWeightBinding`` in its stash under ``FETCHED_WEIGHT_BINDING_KEY``.
    A test that is not bound is answered without any access to S3, so it needs no AWS credentials. For a bound test the
    store is resolved with ``resolve_store_record``, which takes ``collector``, ``s3_client`` and ``profile`` as
    described there, and is logged with its directory on the inference hosts.

    Raises ``FetchedWeightManifestError`` when the manifest of a bound test's store cannot be read or is not valid.
    """
    binding = node.stash.get(FETCHED_WEIGHT_BINDING_KEY, None)
    if binding is None:
        return None
    record = resolve_store_record(binding, collector, s3_client, profile)
    log.info(
        "Fetched weights %s: the test reads the store from %s on each inference host", record.label, record.host_dir
    )
    return record


class FetchedWeightContractError(FetchedWeightError):
    """The kernel arguments of a test do not match the store the test is bound to.

    The message starts with the store's ``<id> (<description>)`` label and lists every mismatch found.
    """


class FetchedWeightModeError(FetchedWeightError):
    """A test asks for something that cannot run against the store it is bound to.

    The test chooses a trace mode, a dump, an input source or an output comparison that needs the values of the
    weights on the controller, while the store keeps them on the inference hosts. The message starts with the store's
    ``<id> (<description>)`` label and lists every such choice.
    """


class HostPath(str):
    """An absolute path on an inference host.

    A ``HostPath`` is an ordinary string. Its type tells the path of a store file, which already sits on the host and is
    passed on unchanged, from the path of a file that the framework writes locally and uploads to the host.
    """


@dataclass(frozen=True)
class BoundStore:
    """A store bound to a test.

    ``rank_count`` is the number of ranks the test runs on, which equals the store's own. Rank ``r`` of the test reads
    rank ``r`` of the store.
    """

    record: FetchedWeightRecord
    rank_count: int

    @property
    def argument_names(self) -> frozenset[str]:
        """The names of the kernel arguments the store supplies."""
        return frozenset(output.name for output in self.record.manifest.outputs)

    def host_paths(self, rank: int) -> dict[str, HostPath]:
        """Return the host path of each stored argument's file for ``rank``, by argument name.

        A path is the store's directory on the host joined with the path the manifest lists for that file. Raises
        ``ValueError`` for a rank outside the store's ranks.
        """
        record = self.record
        if not 0 <= rank < self.rank_count:
            raise ValueError(f"rank {rank} is outside [0, {self.rank_count}), the ranks of store {record.label}")
        files = record.manifest.files
        return {
            output.name: HostPath(posixpath.join(record.host_dir, files[(rank, output.name)].path))
            for output in record.manifest.outputs
        }

    def expected_files(self) -> tuple[ExpectedFile, ...]:
        """Return the files a host must have for the test: the manifest, then the files of every rank.

        The manifest is expected at any size, and like every other file it must be readable. The other files are
        listed rank by rank, in the order of the manifest's outputs, each with the size the manifest gives.
        """
        record = self.record
        files = record.manifest.files
        expected = [ExpectedFile(posixpath.join(record.host_dir, MANIFEST_FILE_NAME), None)]
        for rank in range(self.rank_count):
            for output in record.manifest.outputs:
                entry = files[(rank, output.name)]
                expected.append(ExpectedFile(posixpath.join(record.host_dir, entry.path), entry.bytes))
        return tuple(expected)


# The suffix that marks a kernel argument the kernel writes into.
_ALIAS_SUFFIX = ".must_alias_input"


def _needed_shape(output: ManifestOutput) -> str:
    """Describe the shape the store needs for ``output``, naming the layer axis of a stacked output."""
    if output.layers is None:
        return f"the store needs {output.argument_shape}"
    count = len(output.layers)
    noun = "layer" if count == 1 else "layers"
    return f"the store holds {count} {noun} of {output.kernel_shape} and needs {output.argument_shape}"


def _file_size_problems(manifest: StoreManifest, output: ManifestOutput, argument_bytes: int) -> list[str]:
    """Return what is wrong with the sizes the manifest gives the files of ``output``: nothing, or one problem.

    The file of each rank holds that rank's piece of the output, which the kernel reads as the argument of
    ``argument_bytes`` bytes, so every file must be that long. The problem names the first rank whose file differs and
    counts the ranks after it whose files differ too.
    """
    entries = (manifest.files[(rank, output.name)] for rank in range(manifest.rank_count))
    differing = [entry for entry in entries if entry.bytes != argument_bytes]
    if not differing:
        return []
    first = differing[0]
    problem = (
        f"argument {output.name!r} has {argument_bytes} bytes, "
        f"but the manifest sizes its file for rank {first.rank} ({first.path}) at {first.bytes} bytes"
    )
    more = len(differing) - 1
    if more:
        problem += f" (the files of {more} more {'rank' if more == 1 else 'ranks'} differ too)"
    return [problem]


def _argument_problems(manifest: StoreManifest, output: ManifestOutput, value: Any) -> list[str]:
    """Return what is wrong with ``value``, the kernel argument that carries the stored ``output``."""
    name = output.name
    if not isinstance(value, np.ndarray):
        return [f"argument {name!r} is a {type(value).__name__}, not a numpy array"]
    if output.kernel_dtype is None:
        # Without the declared reading, the manifest's dtype and shape are those of the storage, not of the kernel.
        return []
    problems = []
    dtype_name = np.dtype(value.dtype).name
    if dtype_name != output.kernel_dtype:
        problems.append(
            f"argument {name!r} has dtype {dtype_name}, but the store's kernel_dtype is {output.kernel_dtype}"
        )
    shape = tuple(value.shape)
    if shape != output.argument_shape:
        problems.append(f"argument {name!r} has shape {shape}, but {_needed_shape(output)}")
    if not problems:
        # With the manifest's dtype and shape, the argument's byte count is the size every rank's file must have.
        problems.extend(_file_size_problems(manifest, output, value.nbytes))
    return problems


def check_contract(record: FetchedWeightRecord, kernel_input: Mapping[str, Any], rank_count: int) -> BoundStore:
    """Check a test's kernel arguments against the manifest of the store it is bound to.

    ``kernel_input`` holds the arguments of the first rank by name; a key ``<name>.must_alias_input`` stands for an
    argument the kernel writes into. ``rank_count`` is the number of ranks the test runs on. Arguments the manifest
    does not mention are not checked.

    The check passes when:

    * the store has ``rank_count`` ranks;
    * every output of the manifest names an argument, so a renamed kernel parameter cannot leave its stored tensor
      unused;
    * that argument is a numpy array whose dtype name equals the output's ``kernel_dtype`` and whose shape equals the
      output's ``argument_shape``;
    * for every rank of the store, not only the first, the size the manifest gives the output's file equals the
      argument's byte count: each rank's file holds a piece of the same dtype and shape, so another size contradicts
      the reading that the manifest declares. An argument whose dtype or shape differs is not compared;
    * the argument is not one the kernel writes into;
    * no output's own name ends in ``.must_alias_input``, because that suffix would make the output bind to such an
      argument. Such an output is reported once, and its argument is not examined further.

    An output that declares no ``kernel_dtype`` is reported with an instruction to rebuild the store, and its dtype,
    shape and file sizes are not compared. Only types, dtypes and shapes are read, never values (the byte count of an
    array follows from its dtype and shape), so a zero-stride stand-in such as
    ``np.broadcast_to(np.zeros((), dtype), shape)`` can take the place of a large array.

    Returns the ``BoundStore`` of the record. Raises one ``FetchedWeightContractError``, which names the store and
    lists every mismatch, if the check fails.
    """
    manifest = record.manifest
    problems: list[str] = []
    if manifest.rank_count != rank_count:
        problems.append(f"rank count: the store has {manifest.rank_count}, the test has {rank_count}")
    for output in manifest.outputs:
        name = output.name
        if name.endswith(_ALIAS_SUFFIX):
            problems.append(
                f"store output {name!r} ends with {_ALIAS_SUFFIX!r}, which marks an argument the kernel writes into; "
                "rebuild the store with a recipe that names the output after the kernel parameter alone"
            )
            continue
        if output.kernel_dtype is None:
            problems.append(
                f"store output {name!r} declares no kernel_dtype; "
                "rebuild the store with a recipe that declares kernel_dtype for it"
            )
        aliased_key = name + _ALIAS_SUFFIX
        if aliased_key in kernel_input:
            problems.append(f"store output {name!r} binds to {aliased_key!r}, an argument the kernel writes into")
        if name in kernel_input:
            problems.extend(_argument_problems(manifest, output, kernel_input[name]))
        elif aliased_key not in kernel_input:
            problems.append(f"store output {name!r} matches no kernel argument; the arguments are {list(kernel_input)}")
    if problems:
        listed = "".join(f"\n  - {problem}" for problem in problems)
        raise FetchedWeightContractError(f"Fetched-weight store {record.label} does not match the test:{listed}")
    return BoundStore(record, rank_count)


def bound_store_record(test_manager: object) -> FetchedWeightRecord | None:
    """Return the store record in the ``fetched_weight`` attribute of ``test_manager``, or ``None`` if it has none.

    Only a ``FetchedWeightRecord`` counts. A test double that answers every attribute with another double is unbound.
    """
    record = getattr(test_manager, "fetched_weight", None)
    return record if isinstance(record, FetchedWeightRecord) else None


class _RunningTest(_StashHolder, Protocol):
    """What the check at the start of a test reads from it: the stash that collection left its binding in, and the
    values of its fixtures."""

    @property
    def funcargs(self) -> Mapping[str, Any]: ...


def delivered_store_problem(test: _RunningTest) -> str | None:
    """Return why the ``test_manager`` fixture of the running test did not receive its store, or ``None`` if it did.

    A test is bound when collection left a ``FetchedWeightBinding`` in its stash under ``FETCHED_WEIGHT_BINDING_KEY``;
    any other test is answered ``None`` whatever its fixture holds. For a bound test the value of its ``test_manager``
    fixture must hold the record of the bound store (see ``bound_store_record``). A fixture that replaces the standard
    one passes collection, because the test requests it by name, and would give the test generated weights if it built
    the orchestrator without the store; this check finds that before the test body runs.
    """
    binding = test.stash.get(FETCHED_WEIGHT_BINDING_KEY, None)
    if binding is None:
        return None
    wanted = binding.entry.store_id
    record = bound_store_record(test.funcargs.get(_TEST_MANAGER_FIXTURE))
    if record is not None and record.store_id == wanted:
        return None
    holds = "no store" if record is None else f"the store {record.label}"
    return (
        f"the test is bound to the fetched-weight store {_store_label(wanted, binding.entry.description)}, but its "
        f"{_TEST_MANAGER_FIXTURE} fixture did not receive it: what the fixture returned holds {holds}. A "
        f"{_TEST_MANAGER_FIXTURE} fixture that replaces the standard one must pass "
        "fetched_weight=resolve_fetched_weight(request.node, collector) to the orchestrator; without the store the "
        "test would run on generated weights"
    )
