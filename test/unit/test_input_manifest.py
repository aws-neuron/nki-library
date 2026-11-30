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
"""Per-member input manifests and upload payloads for a collective world that spans hosts.

A global manifest has one row per rank. Member k of a world split into members of n ranks reads
its own manifest, whose row j is global rank k*n + j and names every file by basename, because
the member's files are uploaded directly into its working directory. The member's payload is
the files its own rows reference plus the files every member shares.
"""

import os
from pathlib import Path

import pytest

from test.utils.host_io import UploadSelection
from test.utils.input_manifest import (
    ManifestEntry,
    ManifestError,
    ManifestRow,
    build_member_payload,
    member_manifest_name,
    member_rows,
    read_manifest,
    write_member_manifest,
)

_WORLD_SIZE = 8
_RANKS_PER_MEMBER = 4
_GLOBAL_MANIFEST = "8rank_inputs.txt"


def _write(path: Path | str, content: str | bytes = b"tensor") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if isinstance(content, str):
        with open(path, "w", encoding="utf-8") as text_file:
            text_file.write(content)
    else:
        with open(path, "wb") as binary_file:
            binary_file.write(content)
    return str(path)


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as manifest:
        return manifest.read()


def _uploads(selection: UploadSelection) -> dict[str, str]:
    """Each destination of ``selection`` mapped to the source uploaded there."""
    return {entry.remote_relative_path: entry.source_path for entry in selection.entries}


@pytest.fixture
def artifact_dir(tmp_path) -> str:
    """The capture's working directory: per-rank and shared tensors under ``inputs/``, the NEFF,
    a uCode library and a manifest whose rank r reads ``x`` from its own file and ``w`` from a
    shared one."""
    artifacts = tmp_path / "artifacts"
    for rank in range(_WORLD_SIZE):
        _write(artifacts / "inputs" / f"inp-x-rank{rank}.bin", f"x of rank {rank}".encode())
    _write(artifacts / "inputs" / "inp-w-000.bin", b"shared weights")
    _write(artifacts / "file.neff", b"neff")
    _write(artifacts / "libucode.so", b"ucode")
    _write(
        artifacts / _GLOBAL_MANIFEST,
        "".join(f"x inputs/inp-x-rank{rank}.bin w inputs/inp-w-000.bin\n" for rank in range(_WORLD_SIZE)),
    )
    return str(artifacts)


def _input(artifact_dir: str, file_name: str) -> str:
    return os.path.join(artifact_dir, "inputs", file_name)


def _member_slice(artifact_dir: str, member_index: int, manifest_name: str = _GLOBAL_MANIFEST) -> list[ManifestRow]:
    rows = read_manifest(os.path.join(artifact_dir, manifest_name), artifact_dir)
    return member_rows(rows, member_index, _RANKS_PER_MEMBER, world_size=_WORLD_SIZE)


def _member_payload(
    artifact_dir: str, member_index: int, rows: list[ManifestRow], shared_files: list[str]
) -> UploadSelection:
    """The payload of a member whose manifest has just been written from ``rows``."""
    manifest_path = os.path.join(artifact_dir, member_manifest_name(member_index))
    write_member_manifest(rows, manifest_path)
    return build_member_payload(
        member_index=member_index,
        rows=rows,
        shared_files=shared_files,
        artifact_dir=artifact_dir,
        manifest_path=manifest_path,
    )


class TestReadManifest:
    def test_relative_paths_resolve_against_the_working_directory_not_the_manifest_directory(self, artifact_dir):
        manifest = _write(os.path.join(artifact_dir, "manifests", "inputs.txt"), "x inputs/inp-x-rank0.bin\n")

        assert read_manifest(manifest, artifact_dir) == [
            ManifestRow((ManifestEntry("x", _input(artifact_dir, "inp-x-rank0.bin")),))
        ]

    def test_absolute_paths_are_kept(self, tmp_path, artifact_dir):
        earlier_run_input = _write(tmp_path / "earlier_run" / "inp-x-rank0.bin")
        manifest = _write(os.path.join(artifact_dir, "replayed.txt"), f"x {earlier_run_input}\n")

        assert read_manifest(manifest, artifact_dir) == [ManifestRow((ManifestEntry("x", earlier_run_input),))]

    def test_blank_lines_are_not_rows(self, artifact_dir):
        manifest = _write(
            os.path.join(artifact_dir, "spaced.txt"), "x inputs/inp-x-rank0.bin\n\n   \nx inputs/inp-x-rank1.bin\n"
        )

        assert [row.entries[0].source_path for row in read_manifest(manifest, artifact_dir)] == [
            _input(artifact_dir, "inp-x-rank0.bin"),
            _input(artifact_dir, "inp-x-rank1.bin"),
        ]

    def test_row_with_an_odd_token_count_is_rejected_naming_its_line(self, artifact_dir):
        manifest = _write(
            os.path.join(artifact_dir, "odd.txt"), "x inputs/inp-x-rank0.bin\nx inputs/inp-x-rank1.bin w\n"
        )

        with pytest.raises(ManifestError, match=r"odd\.txt:2: .*3 tokens"):
            read_manifest(manifest, artifact_dir)

    def test_row_naming_an_input_twice_is_rejected_naming_its_line(self, artifact_dir):
        # The capture keeps only the last file given for a name, so the other would be dropped silently.
        manifest = _write(
            os.path.join(artifact_dir, "repeated.txt"),
            "x inputs/inp-x-rank0.bin\nx inputs/inp-x-rank1.bin x inputs/inp-x-rank2.bin\n",
        )

        with pytest.raises(ManifestError, match=r"repeated\.txt:2: .*'x'"):
            read_manifest(manifest, artifact_dir)


class TestManifestTypes:
    def test_remote_name_is_the_source_basename(self):
        # Only the file name is written to a member manifest, so the directory may contain whitespace.
        assert ManifestEntry("x", "/data/run dir/inputs/inp-x-rank0.bin").remote_name == "inp-x-rank0.bin"

    @pytest.mark.parametrize(
        ("name", "source_path"),
        [
            ("", "/data/inp-x.bin"),
            ("x y", "/data/inp-x.bin"),
            ("x", ""),
            ("x", "/data/inputs/"),
            ("x", "/data/inp x.bin"),
        ],
        ids=["empty-name", "name-with-space", "empty-path", "directory-path", "file-name-with-space"],
    )
    def test_entry_must_be_writable_as_two_manifest_tokens(self, name, source_path):
        with pytest.raises(ManifestError):
            ManifestEntry(name, source_path)

    def test_row_needs_an_entry(self):
        with pytest.raises(ManifestError, match="at least one input"):
            ManifestRow(())


class TestMemberRows:
    @pytest.mark.parametrize(("member_index", "first_rank"), [(0, 0), (1, 4)])
    def test_member_manifest_lists_its_ranks_as_local_rows_by_basename(self, artifact_dir, member_index, first_rank):
        manifest_path = os.path.join(artifact_dir, member_manifest_name(member_index))

        write_member_manifest(_member_slice(artifact_dir, member_index), manifest_path)

        # Exactly one line per local worker: the capture counts every line, so a trailing blank line would be a rank.
        assert _read(manifest_path) == "".join(
            f"x inp-x-rank{rank}.bin w inp-w-000.bin\n" for rank in range(first_rank, first_rank + _RANKS_PER_MEMBER)
        )

    @pytest.mark.parametrize("row_count", [_WORLD_SIZE - 1, _WORLD_SIZE + 1])
    def test_manifest_without_exactly_one_row_per_rank_is_rejected(self, row_count):
        rows = [ManifestRow((ManifestEntry("x", f"/data/inp-x-rank{rank}.bin"),)) for rank in range(row_count)]

        with pytest.raises(ManifestError, match=f"{row_count} rows .* {_WORLD_SIZE} ranks"):
            member_rows(rows, 0, _RANKS_PER_MEMBER, world_size=_WORLD_SIZE)

    @pytest.mark.parametrize(
        ("member_index", "ranks_per_member", "world_size", "reason"),
        [(2, 4, 8, "outside"), (-1, 4, 8, "outside"), (0, 3, 8, "split"), (0, 0, 8, "split")],
        ids=["index-past-last-member", "negative-index", "world-not-whole-members", "empty-members"],
    )
    def test_member_outside_an_evenly_split_world_is_rejected(self, member_index, ranks_per_member, world_size, reason):
        rows = [ManifestRow((ManifestEntry("x", f"/data/inp-x-rank{rank}.bin"),)) for rank in range(world_size)]

        with pytest.raises(ValueError, match=reason):
            member_rows(rows, member_index, ranks_per_member, world_size=world_size)

    def test_member_manifest_needs_a_row(self, artifact_dir):
        with pytest.raises(ManifestError, match="at least one row"):
            write_member_manifest([], os.path.join(artifact_dir, member_manifest_name(0)))


class TestMemberPayload:
    def test_member_payload_holds_its_own_tensors_and_each_shared_dependency_once(self, artifact_dir):
        rows = _member_slice(artifact_dir, 1)

        payload = _member_payload(
            artifact_dir, 1, rows, shared_files=["file.neff", os.path.join(artifact_dir, "libucode.so")]
        )

        # Only ranks 4..7 of x; the weight every row names is sent once; nothing of member 0's ranks.
        assert _uploads(payload) == {
            "inp-x-rank4.bin": _input(artifact_dir, "inp-x-rank4.bin"),
            "inp-x-rank5.bin": _input(artifact_dir, "inp-x-rank5.bin"),
            "inp-x-rank6.bin": _input(artifact_dir, "inp-x-rank6.bin"),
            "inp-x-rank7.bin": _input(artifact_dir, "inp-x-rank7.bin"),
            "inp-w-000.bin": _input(artifact_dir, "inp-w-000.bin"),
            "file.neff": os.path.join(artifact_dir, "file.neff"),
            "libucode.so": os.path.join(artifact_dir, "libucode.so"),
            "member1_inputs.txt": os.path.join(artifact_dir, "member1_inputs.txt"),
        }

    def test_replayed_tensors_upload_from_the_earlier_run_under_their_basenames(self, tmp_path, artifact_dir):
        # A replayed manifest names the earlier run's tensors by absolute path.
        earlier_run = tmp_path / "earlier_run"
        for rank in range(_WORLD_SIZE):
            _write(earlier_run / f"inp-x-rank{rank}.bin")
        _write(
            os.path.join(artifact_dir, "replayed.txt"),
            "".join(f"x {earlier_run / f'inp-x-rank{rank}.bin'}\n" for rank in range(_WORLD_SIZE)),
        )
        rows = _member_slice(artifact_dir, 1, manifest_name="replayed.txt")

        payload = _member_payload(artifact_dir, 1, rows, shared_files=["file.neff"])

        assert _uploads(payload) == {
            "inp-x-rank4.bin": str(earlier_run / "inp-x-rank4.bin"),
            "inp-x-rank5.bin": str(earlier_run / "inp-x-rank5.bin"),
            "inp-x-rank6.bin": str(earlier_run / "inp-x-rank6.bin"),
            "inp-x-rank7.bin": str(earlier_run / "inp-x-rank7.bin"),
            "file.neff": os.path.join(artifact_dir, "file.neff"),
            "member1_inputs.txt": os.path.join(artifact_dir, "member1_inputs.txt"),
        }
        assert _read(os.path.join(artifact_dir, "member1_inputs.txt")) == "".join(
            f"x inp-x-rank{rank}.bin\n" for rank in range(4, 8)
        )

    def test_shared_inputs_give_every_member_the_same_payload(self, artifact_dir):
        shared_files = ["file.neff", "libucode.so", "inp-x-000.bin", "inp-w-000.bin"]
        _write(os.path.join(artifact_dir, "inp-x-000.bin"))
        _write(os.path.join(artifact_dir, "inp-w-000.bin"))

        payloads = [
            build_member_payload(
                member_index=member_index,
                rows=[],
                shared_files=shared_files,
                artifact_dir=artifact_dir,
                manifest_path=None,
            )
            for member_index in range(4)
        ]

        assert payloads[1:] == [payloads[0]] * 3
        assert _uploads(payloads[0]) == {name: os.path.join(artifact_dir, name) for name in shared_files}

    @pytest.mark.parametrize("second_reference", ["row", "shared"])
    def test_different_files_with_one_basename_are_rejected(self, tmp_path, artifact_dir, second_reference):
        # The member's files all land in one directory, so the second would overwrite the first.
        earlier_weight = _write(tmp_path / "earlier_run" / "inp-w-000.bin", b"other weights")
        current_weight = _input(artifact_dir, "inp-w-000.bin")
        rows = [ManifestRow((ManifestEntry("w", earlier_weight),))]
        shared_files = ["file.neff"]
        if second_reference == "row":
            rows.append(ManifestRow((ManifestEntry("w", current_weight),)))
        else:
            shared_files.append(current_weight)

        with pytest.raises(ManifestError, match="member 1 .*'inp-w-000.bin'") as raised:
            _member_payload(artifact_dir, 1, rows, shared_files)

        assert earlier_weight in str(raised.value) and current_weight in str(raised.value)

    @pytest.mark.parametrize("second_path", ["respelled", "hard-linked"])
    def test_one_file_reached_through_two_paths_is_uploaded_once(self, tmp_path, artifact_dir, second_path):
        weight = _input(artifact_dir, "inp-w-000.bin")
        if second_path == "respelled":
            same_weight = os.path.join(artifact_dir, "inputs", "..", "inputs", "inp-w-000.bin")
        else:
            # Inputs may be hard links into a cache, so one tensor can have two paths.
            same_weight = str(tmp_path / "cache" / "inp-w-000.bin")
            os.makedirs(os.path.dirname(same_weight))
            os.link(weight, same_weight)
        rows = [ManifestRow((ManifestEntry("w", weight),)), ManifestRow((ManifestEntry("w", same_weight),))]

        payload = _member_payload(artifact_dir, 0, rows, shared_files=[weight])

        assert _uploads(payload) == {
            "inp-w-000.bin": weight,
            "member0_inputs.txt": os.path.join(artifact_dir, "member0_inputs.txt"),
        }

    def test_missing_row_tensor_is_rejected_naming_its_rank_and_input(self, artifact_dir):
        missing = _input(artifact_dir, "inp-x-rank9.bin")
        rows = [
            ManifestRow((ManifestEntry("x", _input(artifact_dir, "inp-x-rank4.bin")),)),
            ManifestRow((ManifestEntry("x", missing),)),
        ]

        with pytest.raises(ManifestError, match="member 1 local rank 1 input 'x'") as raised:
            _member_payload(artifact_dir, 1, rows, shared_files=["file.neff"])

        assert missing in str(raised.value)

    @pytest.mark.parametrize("missing_name", ["libucode-missing.so", "inputs"], ids=["absent", "directory"])
    def test_missing_shared_file_is_rejected(self, artifact_dir, missing_name):
        with pytest.raises(ManifestError, match=f"member 2 shared file .*{missing_name}"):
            build_member_payload(
                member_index=2,
                rows=[],
                shared_files=["file.neff", missing_name],
                artifact_dir=artifact_dir,
                manifest_path=None,
            )

    def test_missing_member_manifest_is_rejected(self, artifact_dir):
        with pytest.raises(ManifestError, match="member 1 manifest .*member1_inputs.txt"):
            build_member_payload(
                member_index=1,
                rows=_member_slice(artifact_dir, 1),
                shared_files=["file.neff"],
                artifact_dir=artifact_dir,
                manifest_path=os.path.join(artifact_dir, member_manifest_name(1)),
            )

    @pytest.mark.parametrize("given", ["rows-only", "manifest-only"])
    def test_rows_and_their_member_manifest_come_together(self, artifact_dir, given):
        manifest_path = _write(os.path.join(artifact_dir, member_manifest_name(0)), "x inputs/inp-x-rank0.bin\n")

        with pytest.raises(ValueError, match="together"):
            build_member_payload(
                member_index=0,
                rows=_member_slice(artifact_dir, 0) if given == "rows-only" else [],
                shared_files=["file.neff"],
                artifact_dir=artifact_dir,
                manifest_path=None if given == "rows-only" else manifest_path,
            )
