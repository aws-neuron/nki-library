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

The rules for the store id, the metadata file, the directory of a store on a host, the S3 key of a store's files and
the store manifest (``manifest.json``, which lists the files of a store) are defined in ``fetched_weights_schema``,
which also describes the formats. That module imports only the standard library, so code that runs where nothing else
is installed can apply the same rules. This module re-exports them.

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

The store manifest is downloaded from S3 the first time a store is used in a process, with the credentials of the
session's ``--aws-profile`` when one is given and the default AWS credentials otherwise, and later tests in that
process reuse it. A request that fails is not repeated, because the SDK client has retried it already. A failure while
the response body streams, which the SDK does not retry, is followed by a new request, up to three attempts in all.

A test's input generator still returns every kernel argument. For each output of the store's manifest it returns an
array with the output's name, dtype and shape, which the framework uses to compile the kernel; the weights themselves
are read from the store's files on the host. ``check_contract`` compares the arguments with the manifest and returns a
``BoundStore``, which gives the path of each stored file on the host and the list of files a host must have before the
test runs on it. The kernel backend makes this check before the test is compiled or timed. First it rejects the choices
of the test that need the weights' values on the controller (the simulator and debugger trace modes, birsim dumps, a
reused per-rank input directory, and any comparison of outputs) with one ``FetchedWeightModeError`` that lists them all.

The ``file_presence`` module checks a host against that list: ``stat_expected_files`` runs on the host and only reads
file metadata and permissions, and its answer is read into a ``FilePresenceReport``.
"""

import json
import logging
import os
import posixpath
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

# The rules for store ids, the metadata file and store manifests are defined in a module that imports only the standard
# library. The names that other modules import from here are re-exported with ``as``.
from .fetched_weights_schema import MANIFEST_FILE_NAME as MANIFEST_FILE_NAME
from .fetched_weights_schema import MANIFEST_SCHEMA as MANIFEST_SCHEMA
from .fetched_weights_schema import MANIFEST_TOOL as MANIFEST_TOOL
from .fetched_weights_schema import STORE_ID_DESCRIPTION, STORE_ID_RE, object_key, store_directory, store_label
from .fetched_weights_schema import FetchedWeightEntry as FetchedWeightEntry
from .fetched_weights_schema import FetchedWeightManifestError as FetchedWeightManifestError
from .fetched_weights_schema import FetchedWeightsFile as FetchedWeightsFile
from .fetched_weights_schema import FetchedWeightsFileError as FetchedWeightsFileError
from .fetched_weights_schema import ManifestFile as ManifestFile
from .fetched_weights_schema import ManifestOutput as ManifestOutput
from .fetched_weights_schema import StoreManifest as StoreManifest
from .fetched_weights_schema import load_fetched_weights_file as load_fetched_weights_file
from .fetched_weights_schema import parse_manifest as parse_manifest
from .fetched_weights_schema import store_id as store_id
from .file_presence import ExpectedFile
from .metrics_collector import IMetricsCollector, MetricName
from .s3_utils import get_s3_client_and_session

log = logging.getLogger(__name__)

FETCH_WEIGHT_MARK = "fetch_weight"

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


def _require_store_id(value: Any) -> str:
    if not isinstance(value, str) or STORE_ID_RE.fullmatch(value) is None:
        raise ValueError(f"fetch_weight: id must be {STORE_ID_DESCRIPTION}, got {value!r}")
    return value


def fetch_weight(*, id: str) -> pytest.MarkDecorator:
    """Return the mark that binds a test to the weight store ``id``.

    Apply it to a test, a class, or one parameter set with ``pytest.param(..., marks=fetch_weight(id=...))``.
    Raises ``ValueError`` for a malformed id, so a typo fails where it is written.
    """
    return getattr(pytest.mark, FETCH_WEIGHT_MARK)(id=_require_store_id(id))


@dataclass(frozen=True)
class FetchedWeightBinding:
    """A store entry together with the host root it lives under."""

    entry: FetchedWeightEntry
    remote_root: str

    @property
    def host_dir(self) -> str:
        """The store's directory on an inference host."""
        return store_directory(self.remote_root, self.entry.store_id, self.entry.remote_path)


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
        return store_label(self.store_id, self.description)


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
    label = store_label(entry.store_id, entry.description)
    key = object_key(entry.prefix, MANIFEST_FILE_NAME)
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
        f"the test is bound to the fetched-weight store {store_label(wanted, binding.entry.description)}, but its "
        f"{_TEST_MANAGER_FIXTURE} fixture did not receive it: what the fixture returned holds {holds}. A "
        f"{_TEST_MANAGER_FIXTURE} fixture that replaces the standard one must pass "
        "fetched_weight=resolve_fetched_weight(request.node, collector) to the orchestrator; without the store the "
        "test would run on generated weights"
    )
