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
"""Per-member input manifests and upload payloads for a collective world that spans several hosts.

A multi-input manifest has one row per rank, in rank order. A row holds alternating input names and
tensor-file paths, and the capture opens each path relative to its working directory, not to the
manifest's directory. When the world is split across hosts, each member host runs a contiguous block
of ranks and reads a manifest of its own, whose first row is its first rank.

A member's files are all uploaded directly into its remote working directory, so a member manifest
names each file by basename, and the member is sent only the tensors its own rows name plus the files
every member shares. Nothing is copied or linked locally: a payload maps each controller-side source,
which may lie outside the artifact directory when inputs are replayed from an earlier run, to its
remote name.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .host_io import UploadEntry, UploadSelection


class ManifestError(ValueError):
    """A manifest is malformed, or a member's files cannot all be uploaded side by side."""


def _remote_name(source_path: str) -> str:
    """Name a file has once uploaded into a member's working directory."""
    return os.path.basename(source_path)


def _is_token(text: str) -> bool:
    """Whether ``text`` reads back from a manifest as exactly one whitespace-separated token."""
    return text.split() == [text]


@dataclass(frozen=True)
class ManifestEntry:
    """One input of one rank: the input's name and the controller-side file holding its tensor.

    A member manifest writes the name and the file's remote name as two tokens; the rest of
    ``source_path`` is never written.

    Raises:
        ManifestError: ``name``, or the file name ending ``source_path``, is empty or contains whitespace.
    """

    name: str
    source_path: str

    def __post_init__(self) -> None:
        if not _is_token(self.name):
            raise ManifestError(f"input name {self.name!r} is empty or contains whitespace")
        if not _is_token(self.remote_name):
            raise ManifestError(
                f"input {self.name!r} reads {self.source_path!r}, whose file name {self.remote_name!r} is empty or "
                "contains whitespace"
            )

    @property
    def remote_name(self) -> str:
        """Name of the file in the member's remote working directory: its basename."""
        return _remote_name(self.source_path)


@dataclass(frozen=True)
class ManifestRow:
    """The inputs of one rank, in manifest order.

    Raises:
        ManifestError: the row has no inputs, or names an input twice. The capture keeps only the last file
            given for a name, so a repeated name would drop the other file silently.
    """

    entries: tuple[ManifestEntry, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", tuple(self.entries))
        if not self.entries:
            raise ManifestError("a manifest row needs at least one input")
        repeated = sorted(name for name, count in Counter(entry.name for entry in self.entries).items() if count > 1)
        if repeated:
            raise ManifestError(f"a manifest row names input {', '.join(map(repr, repeated))} more than once")


def read_manifest(path: str, base_dir: str) -> list[ManifestRow]:
    """The rows of the manifest at ``path``, one per rank in rank order.

    A relative file path is joined to ``base_dir``, the directory the capture runs in, so every returned
    path is absolute. Lines holding only whitespace are not rows.

    Raises:
        ManifestError: a line does not hold alternating input names and file paths, or names an input twice.
        OSError: the manifest cannot be read.
    """
    working_dir = os.path.abspath(base_dir)
    rows: list[ManifestRow] = []
    with open(path, encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            tokens = line.split()
            if not tokens:
                continue
            if len(tokens) % 2:
                raise ManifestError(
                    f"{path}:{line_number}: expected alternating input names and file paths, found {len(tokens)} tokens"
                )
            try:
                entries = tuple(
                    ManifestEntry(name, os.path.join(working_dir, file_path))
                    for name, file_path in zip(tokens[::2], tokens[1::2], strict=True)
                )
                rows.append(ManifestRow(entries))
            except ManifestError as error:
                raise ManifestError(f"{path}:{line_number}: {error}") from None
    return rows


def member_rows(
    rows: Sequence[ManifestRow], member_index: int, ranks_per_member: int, *, world_size: int
) -> list[ManifestRow]:
    """The rows of member ``member_index`` of a ``world_size``-rank world split evenly into members.

    Each member runs ``ranks_per_member`` ranks, and row j of member k's slice is global rank
    ``k * ranks_per_member + j``.

    Raises:
        ValueError: the world does not split into whole members of ``ranks_per_member`` ranks, or it has no
            member ``member_index``.
        ManifestError: ``rows`` does not hold exactly one row per rank of the world.
    """
    if ranks_per_member <= 0 or world_size % ranks_per_member:
        raise ValueError(f"a {world_size}-rank world does not split into members of {ranks_per_member} ranks")
    member_count = world_size // ranks_per_member
    if not 0 <= member_index < member_count:
        raise ValueError(f"member {member_index} is outside a world of {member_count} members")
    if len(rows) != world_size:
        raise ManifestError(
            f"the manifest has {len(rows)} rows but the world has {world_size} ranks; it needs one row per rank"
        )
    first_row = member_index * ranks_per_member
    return list(rows[first_row : first_row + ranks_per_member])


def member_manifest_name(member_index: int) -> str:
    """File name of member ``member_index``'s manifest, both locally and in its remote working directory."""
    return f"member{member_index}_inputs.txt"


def write_member_manifest(rows: Sequence[ManifestRow], path: str) -> None:
    """Write ``rows`` to ``path`` as a member manifest, whose row j is the member's local worker j.

    Each file is named by its remote name. The capture counts every line as a worker, so exactly one
    line is written per row.

    Raises:
        ManifestError: ``rows`` is empty.
    """
    if not rows:
        raise ManifestError("a member manifest needs at least one row")
    with open(path, "w", encoding="utf-8") as manifest:
        for row in rows:
            manifest.write(" ".join(f"{entry.name} {entry.remote_name}" for entry in row.entries) + "\n")


def build_member_payload(
    *,
    member_index: int,
    rows: Sequence[ManifestRow],
    shared_files: Sequence[str],
    artifact_dir: str,
    manifest_path: str | None,
) -> UploadSelection:
    """The files member ``member_index`` needs, each uploaded under its remote name.

    The payload holds the files the member's ``rows`` name, the ``shared_files`` every member needs (such as
    the NEFF, a uCode library, or tensors all ranks share) and the member manifest at ``manifest_path`` that
    lists the rows. A member that runs shared inputs has neither rows nor a manifest. Relative paths are
    taken relative to ``artifact_dir``. A file named more than once, even through different paths, is
    uploaded once.

    Raises:
        ValueError: only one of ``rows`` and ``manifest_path`` is given.
        ManifestError: a file does not exist or is not a regular file, or two different files have the same
            remote name, so one would overwrite the other.
    """
    if bool(rows) != (manifest_path is not None):
        raise ValueError(
            f"member {member_index}: per-rank rows and the member manifest that lists them go together, got "
            f"{len(rows)} rows and manifest {manifest_path!r}"
        )
    base_dir = os.path.abspath(artifact_dir)
    references = [
        (os.path.join(base_dir, entry.source_path), f"local rank {local_rank} input {entry.name!r} file")
        for local_rank, row in enumerate(rows)
        for entry in row.entries
    ]
    references += [(os.path.join(base_dir, path), "shared file") for path in shared_files]
    if manifest_path is not None:
        references.append((os.path.join(base_dir, manifest_path), "manifest"))

    sources: dict[str, str] = {}
    for source, role in references:
        if not os.path.isfile(source):
            raise ManifestError(f"member {member_index} {role} {source} does not exist or is not a file")
        remote_name = _remote_name(source)
        uploaded = sources.setdefault(remote_name, source)
        if uploaded != source and not os.path.samefile(uploaded, source):
            raise ManifestError(
                f"member {member_index} would upload both {uploaded} and {source} as {remote_name!r}; a member's "
                "files share one directory, so one would overwrite the other"
            )
    return UploadSelection(tuple(UploadEntry(source, remote_name) for remote_name, source in sources.items()))
