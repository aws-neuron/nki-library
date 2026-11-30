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
"""The rules for fetched-weight stores that every program using a store must apply in the same way: the store id, the
metadata file, the directory of a store on a host, the S3 key of a store's file, and the store manifest.

Code that runs where only the Python standard library is installed imports this module, so it imports nothing else:
no third-party package and no relative import. It does not postpone the evaluation of annotations either, so that a
program that loads this file by its path, without registering it in ``sys.modules``, can define its dataclasses. The
kernel test framework applies the same rules through its ``fetched_weights`` module, which re-exports them.

A store is a set of per-rank weight files under one S3 prefix. It is named by an id, the first 16 hexadecimal
characters of the SHA-256 of its S3 location (``store_id``).

The metadata file (``load_fetched_weights_file``) maps store ids to S3 locations. It is a JSON object::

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

A store lives in ``<remote_root>/<remote_path or store id>/`` on every inference host (``store_directory``). The
``remote_root`` is in normal form, as ``posixpath.normpath`` writes it: no ``.``, ``..`` or empty component (a repeated
or trailing ``/``). A program that normalizes the root before it joins a store directory to it then names the same
directory as one that uses the root as written. No two stores of a file share a directory, and no store's directory is
inside another's. The S3 key of a file of the store joins the store's prefix and the file's path relative to that
directory (``object_key``).

Each store directory also holds a ``manifest.json`` that lists its files. The process that builds a store writes
it last, so a directory without one is incomplete. ``parse_manifest`` reads these fields of it:

* ``tool`` and ``schema``: the format identifier ``weight_store`` and the number ``1``;
* ``build.rank_count``: the number of ranks the store holds;
* ``outputs[]``: ``name`` (the kernel argument the output binds to), ``kernel_dtype`` (the numpy dtype name
  the kernel reads), ``kernel_shape`` (one rank's piece for one slot as the kernel reads it; the
  ``storage_shape`` when null) and ``layers`` (the stacked layers, or null);
* ``files[]``: ``rank``, ``output``, ``path`` (relative to the store directory, made of letters, digits and the
  characters ``. _ / -``, with no component that is empty, ``.`` or ``..``), ``bytes`` (the size of the file, which
  is also the byte count of the kernel argument that the output binds to) and ``sha256`` (the SHA-256 of the file, as
  64 lowercase hexadecimal characters).

The manifest marks the store complete, so a program that fills a store directory writes it after every file. No file
may therefore have the manifest's path, ``manifest.json``: it would go in early and make an unfinished store look
complete. A path cannot be both a file and a directory either, so no file's path is the directory of another file's
path: ``a`` and ``a/b`` are never both listed, although ``a`` and ``ab`` may be.
"""

import hashlib
import itertools
import json
import posixpath
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeGuard

# An error message lists this many findings of a check and counts the rest.
FINDINGS_SHOWN = 10

_STORE_ID_LENGTH = 16
STORE_ID_RE = re.compile(f"[0-9a-f]{{{_STORE_ID_LENGTH}}}")
STORE_ID_DESCRIPTION = f"{_STORE_ID_LENGTH} lowercase hexadecimal characters"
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
# A file's SHA-256 has the one spelling that ``hashlib.sha256(...).hexdigest()`` produces, so equal hashes are equal
# strings.
_SHA256_LENGTH = 64
_SHA256_RE = re.compile(f"[0-9a-f]{{{_SHA256_LENGTH}}}")
_SHA256_DESCRIPTION = f"{_SHA256_LENGTH} lowercase hexadecimal characters"


class FetchedWeightError(Exception):
    """Base class for fetched-weight failures."""


class FetchedWeightsFileError(FetchedWeightError):
    """The metadata file cannot be read or is invalid. The message names the file and the field."""


class FetchedWeightManifestError(FetchedWeightError):
    """A store manifest cannot be read, is invalid, or lacks something the framework relies on.

    The message starts with the store's ``<id> (<description>)`` label. When the manifest comes from S3, the message
    also names its ``s3://`` URL.
    """


def is_int(value: Any) -> TypeGuard[int]:
    """Whether ``value`` is an integer; a boolean is not, although ``bool`` subclasses ``int``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _store_uri(bucket: str, prefix: str) -> str:
    prefix = prefix.strip("/")
    return f"s3://{bucket}/{prefix}/" if prefix else f"s3://{bucket}/"


def store_id(bucket: str, prefix: str) -> str:
    """Return the id of the store at ``s3://<bucket>/<prefix>/``.

    The id is the first 16 hexadecimal characters of the SHA-256 of that URI. Leading and trailing
    slashes of the prefix are ignored, and an empty prefix names the bucket root, ``s3://<bucket>/``.
    """
    return hashlib.sha256(_store_uri(bucket, prefix).encode("utf-8")).hexdigest()[:_STORE_ID_LENGTH]


def store_label(store_id: str, description: str) -> str:
    """Return the store as named in log lines and error messages: ``<id> (<description>)``."""
    return f"{store_id} ({description})"


def store_directory(remote_root: str, store_id: str, remote_path: str | None) -> str:
    """Return the directory of a store on an inference host.

    It is ``remote_path`` under ``remote_root``, or the store id under ``remote_root`` when ``remote_path`` is ``None``
    or empty. ``remote_path`` is relative, as ``load_fetched_weights_file`` checks it.
    """
    return posixpath.join(remote_root, remote_path or store_id)


def object_key(prefix: str, relative: str) -> str:
    """Return the S3 key of a file of the store at ``prefix``, given its path ``relative`` to the store directory.

    The prefix loses its leading and trailing slashes, and an empty prefix names the bucket root, so the key is then
    ``relative`` alone.
    """
    prefix = prefix.strip("/")
    return f"{prefix}/{relative}" if prefix else relative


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
    """A validated metadata file: the host root shared by all stores, in normal form, and the stores by id."""

    path: Path
    remote_root: str
    weights: Mapping[str, FetchedWeightEntry]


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


def _enclosing_directories(path: str) -> Iterator[str]:
    """Yield the directories that enclose ``path``, the nearest first, as strings: ``a/b/c`` gives ``a/b`` and ``a``.

    A path of one component, and the filesystem root, have none. The path is in normal form: a relative path that passed
    ``_relative_path_problem``, or an absolute path under a root that passed ``_parse_remote_root``.
    """
    parent = path.rpartition("/")[0]
    while parent:
        yield parent
        parent = parent.rpartition("/")[0]


def _is_normal_form(absolute_path: str) -> bool:
    """Whether ``absolute_path`` is written the way ``posixpath.normpath`` writes it and has no empty component.

    That rules out a ``.`` or ``..`` component and a repeated or trailing ``/``. ``normpath`` keeps a leading ``//`` as
    it is, but the path then starts with an empty component, so that is ruled out as well.
    """
    return posixpath.normpath(absolute_path) == absolute_path and not absolute_path.startswith("//")


def _parse_remote_root(path: Path, value: Any) -> str:
    remote_root = _require_string(path, "remote_root", value)
    if not remote_root.startswith("/"):
        raise _error(path, "remote_root", f"must be an absolute path, got {remote_root!r}")
    _require_safe_characters(path, "remote_root", remote_root)
    if not _is_normal_form(remote_root):
        raise _error(
            path,
            "remote_root",
            "must be in normal form (no '.' or '..' component and no empty component, such as a repeated or "
            f"trailing '/'), got {remote_root!r}",
        )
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
    if STORE_ID_RE.fullmatch(key) is None:
        raise _error(path, field, f"the key is not a store id, expected {STORE_ID_DESCRIPTION}")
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
    """Raise unless every store of ``entries`` has a directory of its own on the hosts, and none is inside another.

    The directory of a store is its ``remote_path``, or its id without one, under ``remote_root``. The root is in
    normal form (see ``_parse_remote_root``) and a ``remote_path`` has one spelling (see ``_relative_path_problem``), so
    two directories are equal, or one is inside the other, exactly when their strings say so. Stores in one directory
    would serve each other's files, and a test bound to one of them would run on the weights of the other whenever the
    files have the same sizes. A store inside the directory of another would put its files in the other's tree. The
    store that comes later in the file is the one reported.
    """
    nesting_rule = "no store may have a directory inside another store's"
    owner_of: dict[str, str] = {}
    # For each directory that has the directory of a store inside it, the first such store and its directory.
    first_inside: dict[str, tuple[str, str]] = {}
    for key, entry in entries.items():
        directory = store_directory(remote_root, entry.store_id, entry.remote_path)
        owner = owner_of.setdefault(directory, key)
        if owner != key:
            raise _error(
                path,
                f"weights[{key}]",
                f"the host directory {directory} is also the directory of weights[{owner}]; "
                "each store needs a directory of its own",
            )
        if directory in first_inside:
            inner_key, inner_directory = first_inside[directory]
            raise _error(
                path,
                f"weights[{key}]",
                f"the host directory {directory} contains {inner_directory}, the directory of weights[{inner_key}]; "
                f"{nesting_rule}",
            )
        for outer in _enclosing_directories(directory):
            if outer in owner_of:
                raise _error(
                    path,
                    f"weights[{key}]",
                    f"the host directory {directory} is inside {outer}, the directory of weights[{owner_of[outer]}]; "
                    f"{nesting_rule}",
                )
            first_inside.setdefault(outer, (key, directory))


def load_fetched_weights_file(path: str | Path) -> FetchedWeightsFile:
    """Read and validate a metadata file.

    Raises ``FetchedWeightsFileError`` for a file that cannot be read, is not UTF-8 JSON, names a key twice in one
    object, has a field the format does not define, lacks one it requires, holds an unsafe value, has a ``remote_root``
    that is not in normal form, or puts two stores in one host directory or one store's directory inside another's. The
    message names the file and the field. A store id must equal the id computed from its bucket and prefix.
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
    """One file of a store: its rank and output, its path relative to the store directory, and its size in bytes.

    ``sha256`` is the SHA-256 of the file, as 64 lowercase hexadecimal characters.
    """

    rank: int
    output: str
    path: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class StoreManifest:
    """The parts of a store manifest the framework uses.

    ``files`` holds exactly one entry for every pair of a rank in ``range(rank_count)`` and an output.
    """

    rank_count: int
    outputs: tuple[ManifestOutput, ...]
    files: Mapping[tuple[int, str], ManifestFile]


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
    # The index, size and hash of the first file listed with each path.
    first_with_path: dict[str, tuple[int, int, str]] = {}
    # For each directory that has the path of a listed file inside it, the index and path of the first such file.
    first_below: dict[str, tuple[int, str]] = {}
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
        sha256 = item.get("sha256")
        if not isinstance(sha256, str) or _SHA256_RE.fullmatch(sha256) is None:
            raise _manifest_error(label, f"{field}.sha256", f"must be {_SHA256_DESCRIPTION}, got {sha256!r}")
        key = (rank, output)
        if key in index_of_key:
            raise _manifest_error(
                label,
                field,
                f"duplicate entry for rank {rank}, output {output!r}, already listed by files[{index_of_key[key]}]",
            )
        index_of_key[key] = index
        first_index, first_size, first_sha256 = first_with_path.setdefault(path, (index, size, sha256))
        if first_size != size:
            # One file cannot have two sizes, so no host could hold both entries.
            raise _manifest_error(
                label,
                f"{field}.path",
                f"{path!r} is also the path of files[{first_index}], but that file is {first_size} bytes "
                f"and this one is {size} bytes",
            )
        if first_sha256 != sha256:
            # One file cannot have two hashes either.
            raise _manifest_error(
                label,
                f"{field}.path",
                f"{path!r} is also the path of files[{first_index}], but that file's sha256 is {first_sha256} "
                f"and this one's is {sha256}",
            )
        # The rest are rules about where the files sit in the store directory.
        if path == MANIFEST_FILE_NAME:
            # The manifest goes in last and marks the store complete, so a file with its name would go in early.
            raise _manifest_error(
                label, f"{field}.path", f"{path!r} is the path of the store's manifest, which no file may have"
            )
        if path.startswith(f"{MANIFEST_FILE_NAME}/"):
            # A file below it would make the manifest's path a directory, where the manifest cannot go.
            raise _manifest_error(
                label, f"{field}.path", f"{path!r} is below the path of the store's manifest, which must be a file"
            )
        if path in first_below:
            below_index, below_path = first_below[path]
            raise _manifest_error(
                label,
                f"{field}.path",
                f"{path!r} is a directory of {below_path!r}, the path of files[{below_index}]; "
                "a path cannot be both a file and a directory",
            )
        for directory in _enclosing_directories(path):
            if directory in first_with_path:
                raise _manifest_error(
                    label,
                    f"{field}.path",
                    f"{path!r} is inside {directory!r}, the path of files[{first_with_path[directory][0]}]; "
                    "a path cannot be both a file and a directory",
                )
            first_below.setdefault(directory, (index, path))
        files[key] = ManifestFile(rank=rank, output=output, path=path, bytes=size, sha256=sha256)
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
    hold exactly one entry, with a relative path of safe characters, a size and a SHA-256 (64 lowercase hexadecimal
    characters), for every rank and output, when two entries give one path two sizes or two SHA-256 values, or when
    an entry's path is ``manifest.json`` or the directory of another entry's path.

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
