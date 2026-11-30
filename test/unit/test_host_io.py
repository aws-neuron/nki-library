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
"""Unit tests for artifact upload / --force-local-cleanup interaction.

Regression coverage for the "neuron-explorer capture ... open inp-*.bin: no such
file or directory" failure: under fleet contention the host-assignment loop can
re-enter ``prepare_host`` (a host rotation) and upload the *same* once-dumped
artifact directory a second time. If ``--force-local-cleanup`` deleted the input
``*.bin`` files right after the first upload's tarball was built, the second
upload ships an archive that is missing the inputs, and ``neuron-explorer`` on the
second host fails to open them.

These tests exercise the mechanism deterministically (no hardware, no fleet
contention) by uploading the same directory twice with cleanup enabled and
asserting the inputs are still present in what gets shipped on the retry.

Selective uploads are covered too: an upload given an ``UploadSelection`` ships
exactly the selected files, each to its destination in the remote directory, on
every transfer backend. Those tests run the real backends against a host whose
shell is a local shell, so the remote directory is a local one that the
backend's own extraction command fills.
"""

import contextlib
import hashlib
import io
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import fabric2
import pytest

from test.unit.test_host_communication import _LocalShellConnection
from test.utils.exceptions import RemoteFileTransferException, ValidationException
from test.utils.host_communication import ParamikoCommunication, SshChannel
from test.utils.host_io import (
    HostDirectory,
    RemoteParamikoIO,
    RemoteS3IO,
    ScpIO,
    UploadEntry,
    UploadSelection,
    _parse_sha256sum_output,
    _sha256_of_file,
)
from test.utils.metrics_collector import IMetricsCollector, MetricName, NoopMetricsCollector


class RecordingTarPipeIO(RemoteParamikoIO):
    """Tar-pipe IO whose network write records shipped tar members instead of sending them.

    ``upload()`` streams a gzipped tar of the local path into ``write()``; this
    override unpacks it and snapshots the member names — exactly the set of
    files shipped this attempt.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.shipped_snapshots: list[set[str]] = []

    def write(self, data: Iterator[bytes], path: str) -> None:
        buf = b"".join(data)
        with tarfile.open(fileobj=io.BytesIO(buf), mode="r:gz") as tf:
            self.shipped_snapshots.append({os.path.normpath(name) for name in tf.getnames()})


@pytest.fixture
def source_dir():
    """A dumped artifact directory: two large input .bin tensors + a scalar arg."""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "inp-q-000.bin"), "wb") as f:
            f.write(b"\0" * 4096)
        with open(os.path.join(tmp, "inp-k_cache-000.bin"), "wb") as f:
            f.write(b"\0" * 4096)
        # Scalar args are pickled without a .bin extension; they are NOT cleaned up.
        with open(os.path.join(tmp, "inp-scale-000"), "wb") as f:
            f.write(b"x")
        # The compiled neff also lives in the dir and is not a .bin.
        with open(os.path.join(tmp, "file.neff"), "wb") as f:
            f.write(b"\0" * 1024)
        yield tmp


def _make_tar_pipe_io():
    """A tar-pipe HostDirectory whose network write snapshots what it ships."""
    remote = RecordingTarPipeIO(MagicMock(), "/tmp/neuronx-cc/tests/out-x_pid1", MagicMock())
    return remote, remote.shipped_snapshots


def test_upload_excluded_paths_are_not_shipped(source_dir):
    """excluded_paths (compiler artifacts/, metrics/) must not reach the host."""
    os.makedirs(os.path.join(source_dir, "artifacts", "nc00"))
    with open(os.path.join(source_dir, "artifacts", "bir.json"), "wb") as f:
        f.write(b"{}" * 2048)
    with open(os.path.join(source_dir, "artifacts", "nc00", "penguin.py"), "wb") as f:
        f.write(b"#" * 1024)
    os.makedirs(os.path.join(source_dir, "metrics"))
    with open(os.path.join(source_dir, "metrics", "test.json"), "wb") as f:
        f.write(b"{}")

    remote, shipped = _make_tar_pipe_io()
    remote.upload(source_dir, excluded_paths=["artifacts", "metrics"])

    assert len(shipped) == 1
    archive = shipped[0]
    excluded_shipped = {name for name in archive if name.split(os.sep)[0] in ("artifacts", "metrics")}
    assert not excluded_shipped, f"excluded paths leaked into the upload archive: {sorted(excluded_shipped)}"
    assert {"inp-q-000.bin", "inp-k_cache-000.bin", "file.neff"} <= archive, (
        f"needed files missing from archive: {sorted(archive)}"
    )


def test_retry_reupload_still_ships_input_bins(source_dir):
    """A rotation re-uploads the same dir; the retry's archive must keep the inputs.

    This is the exact failure path: attempt #1 uploads + (with cleanup) may drop
    the local .bin, then the host-assignment loop rotates and attempt #2 uploads
    the SAME dir. The second archive must still contain inp-*.bin, otherwise
    neuron-explorer on the second host cannot open them.
    """
    remote, shipped = _make_tar_pipe_io()

    # Attempt #1: upload with cleanup enabled (as the pipeline runs it).
    remote.upload(source_dir, force_local_cleanup=True)
    # Attempt #2: a host rotation re-uploads the same once-dumped directory.
    remote.upload(source_dir, force_local_cleanup=True)

    assert len(shipped) == 2, "expected two uploads (initial + rotation retry)"
    retry_archive = shipped[1]
    missing = {"inp-q-000.bin", "inp-k_cache-000.bin"} - retry_archive
    assert not missing, (
        f"retry upload shipped an archive missing input tensors {missing}; "
        f"neuron-explorer would fail with 'open <file>: no such file or directory'. "
        f"Archive contained: {sorted(retry_archive)}"
    )


class TestScpIO:
    """Native-ssh tar-pipe IO: transfer failures surface, no silent overwrites."""

    def _make_scp_io(self) -> ScpIO:
        return ScpIO("/tmp/fake_ssh_config", "fake-host", "/tmp/neuronx-cc/tests/out-x", MagicMock())

    def test_upload_failure_raises_remote_file_transfer_exception(self, source_dir) -> None:
        scp = self._make_scp_io()
        failed_proc = MagicMock()
        failed_proc.returncode = 255
        with patch("test.utils.host_io.subprocess.Popen", return_value=failed_proc):
            with pytest.raises(RemoteFileTransferException):
                scp.upload(source_dir)

    def test_download_refuses_to_overwrite_existing_destination(self, source_dir) -> None:
        scp = self._make_scp_io()
        with pytest.raises(AssertionError):
            scp.download(source_dir)  # destination already exists, no force_clean_destination


class TestTransferChecksumHelpers:
    """The sha256 helpers underpinning the transfer-integrity check."""

    def test_sha256_of_file_matches_hashlib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "blob")
            payload = os.urandom(200000)  # > _STREAM_BUFFER_SIZE to exercise chunked read
            with open(path, "wb") as f:
                f.write(payload)
            assert _sha256_of_file(path) == hashlib.sha256(payload).hexdigest()

    def test_parse_sha256sum_output_extracts_digest(self) -> None:
        digest = "a" * 64
        assert _parse_sha256sum_output(f"{digest}  /tmp/archive.tar.gz\n") == digest  # sha256sum: "<hex>  <path>"

    @pytest.mark.parametrize("bad", ["", "not-a-hash  file", "abc  file", "z" * 64 + "  file"])
    def test_parse_sha256sum_output_rejects_garbage(self, bad) -> None:
        assert _parse_sha256sum_output(bad) is None


class TestRemoteS3IODownloadIntegrity:
    """End-to-end sha256 verification on RemoteS3IO.download.

    We compute the archive's sha256 on the host, then compare after download. A
    mismatch (truncation/corruption in transit) re-downloads the same S3 object in
    place; a mismatch that persists across all attempts raises a RETRYABLE
    RemoteFileTransferException -- not a ValidationException, which --rerun-except
    excludes from the pipeline's auto-reruns.
    """

    def _make_collector(self):
        collector = MagicMock()
        timer_cm = MagicMock()
        timer_cm.__enter__.return_value = MagicMock(duration=1.0)
        collector.timer.return_value = timer_cm
        return collector

    def _make_s3_io(self, remote_stdout: str):
        """RemoteS3IO whose remote sha256sum returns ``remote_stdout``; other runs succeed."""
        client = MagicMock()

        def run(command, *args, **kwargs):
            stdout = remote_stdout if command.startswith("sha256sum") else ""
            return MagicMock(failed=False, stdout=stdout, stderr="")

        client.run.side_effect = run
        s3_config = MagicMock()
        s3_config.bucket = "bucket"
        s3_config.profile = None
        return RemoteS3IO(client, "/tmp/neuronx-cc/tests/out-x", s3_config, self._make_collector())

    def _run_download(self, remote_stdout: str, local_payload: bytes, dest: str):
        """Run download() where every S3->local attempt writes the same ``local_payload``."""
        return self._run_download_seq(remote_stdout, [local_payload], dest)

    def _run_download_seq(self, remote_stdout: str, payloads_per_attempt: list[bytes], dest: str):
        """Run download() writing one payload per S3->local attempt (last payload repeats if
        attempts exceed the list). Returns the mock S3 client so callers can assert call count."""
        io_obj = self._make_s3_io(remote_stdout)
        s3_client = MagicMock()
        attempts = {"n": 0}

        def fake_download_file(bucket, key, local_path):
            i = min(attempts["n"], len(payloads_per_attempt) - 1)
            attempts["n"] += 1
            with open(local_path, "wb") as f:
                f.write(payloads_per_attempt[i])

        s3_client.download_file.side_effect = fake_download_file
        with (
            patch("test.utils.host_io.get_s3_client_and_session", return_value=(s3_client, MagicMock())),
            patch("test.utils.host_io.build_remote_s3_cli_command", return_value="aws s3 cp ..."),
            patch("test.utils.host_io.generate_s3_key", return_value="out/archive.tar.gz"),
            patch("test.utils.host_io.subprocess.run", return_value=MagicMock(returncode=0)),
            patch("test.utils.host_io.__cleanup_local_paths__"),
            patch("test.utils.host_io.__cleanup_remote_paths__"),
        ):
            io_obj.download(dest, force_clean_destination=True)
        return s3_client

    @staticmethod
    def _sha_line(payload: bytes) -> str:
        return f"{hashlib.sha256(payload).hexdigest()}  archive.tar.gz\n"

    def test_mismatch_raises_retryable_not_validation(self) -> None:
        full = b"the-full-original-archive-bytes"
        truncated = full[: len(full) // 2]  # what actually lands after a truncated transfer
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(RemoteFileTransferException) as excinfo:
                self._run_download(self._sha_line(full), truncated, os.path.join(tmp, "dl"))
            assert not isinstance(excinfo.value, ValidationException)
            assert "checksum mismatch" in str(excinfo.value).lower()

    def test_transient_truncation_recovers_on_redownload(self) -> None:
        """A first-attempt truncation is fixed by re-downloading the same object, no rerun."""
        full = b"the-full-original-archive-bytes"
        truncated = full[: len(full) // 2]
        with tempfile.TemporaryDirectory() as tmp:
            # attempt 1 lands truncated, attempt 2 lands whole -> download() succeeds
            s3_client = self._run_download_seq(self._sha_line(full), [truncated, full], os.path.join(tmp, "dl"))
            assert s3_client.download_file.call_count == 2  # re-downloaded once, no test-level rerun

    def test_persistent_truncation_exhausts_attempts_then_raises(self) -> None:
        """Every attempt truncated -> retryable error after exhausting the local attempts."""
        full = b"the-full-original-archive-bytes"
        truncated = full[: len(full) // 2]
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(RemoteFileTransferException) as excinfo:
                self._run_download_seq(self._sha_line(full), [truncated], os.path.join(tmp, "dl"))
            assert not isinstance(excinfo.value, ValidationException)
            assert "checksum mismatch" in str(excinfo.value).lower()

    def test_matching_checksum_passes(self) -> None:
        payload = b"the-full-original-archive-bytes"
        with tempfile.TemporaryDirectory() as tmp:
            self._run_download(self._sha_line(payload), payload, os.path.join(tmp, "dl"))  # no exception

    def test_unavailable_remote_checksum_skips_check(self) -> None:
        """If sha256sum is unavailable/unparseable, skip integrity (best-effort), don't fail."""
        with tempfile.TemporaryDirectory() as tmp:
            self._run_download("sha256sum: command not found\n", b"whatever", os.path.join(tmp, "dl"))


class TestRemoteS3IOConcurrentUpload:
    """Members of a multi-node group upload the same local directory concurrently."""

    def test_concurrent_uploads_of_one_directory_use_separate_archives(self, source_dir) -> None:
        """Each upload tars to its own local archive, so one upload finishing (and deleting its
        archive) or another re-tarring cannot change what a concurrent upload sends."""
        barrier = threading.Barrier(2, timeout=10)
        uploaded: list[tuple[str, set[str]]] = []
        lock = threading.Lock()

        def upload_file(local_path, bucket, key):
            # Both uploads hold their archive at once; a shared path would make them read the same file.
            barrier.wait()
            with tarfile.open(local_path) as tf:
                names = {os.path.normpath(name) for name in tf.getnames()}
            with lock:
                uploaded.append((local_path, names))

        s3_client = MagicMock()
        s3_client.upload_file.side_effect = upload_file
        client = MagicMock()
        client.run.return_value = MagicMock(failed=False, stdout="", stderr="")
        s3_config = MagicMock(bucket="bucket", profile=None, region="us-east-1")
        collector = MagicMock()
        collector.timer.return_value.__enter__.return_value = MagicMock(duration=1.0)
        uploads = [RemoteS3IO(client, f"/tmp/neuronx-cc/tests/out-{index}", s3_config, collector) for index in range(2)]
        errors: list[BaseException] = []

        def run(io_obj: RemoteS3IO) -> None:
            try:
                io_obj.upload(source_dir)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        with (
            patch("test.utils.host_io.get_s3_client_and_session", return_value=(s3_client, MagicMock())),
            patch("test.utils.host_io.build_remote_s3_cli_command", return_value="aws s3 cp ..."),
        ):
            threads = [threading.Thread(target=run, args=(io_obj,)) for io_obj in uploads]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

        assert errors == []
        assert len({path for path, _ in uploaded}) == 2
        expected = {"inp-q-000.bin", "inp-k_cache-000.bin", "inp-scale-000", "file.neff"}
        assert all(expected <= names for _, names in uploaded)
        assert not any(os.path.exists(path) for path, _ in uploaded)


# =============================================================================
# Selective upload
# =============================================================================

# Captured before any test patches subprocess.Popen, so stand-ins for the remote shell can still start one.
_REAL_POPEN = subprocess.Popen


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root``, by its path relative to ``root``, with its content."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


class _LocalShellChannel(SshChannel):
    """An exec channel whose remote command runs in a local shell, so it acts on local files.

    What is sent is the command's input, ending the write side ends that input, and the exit status is the command's.
    It carries uploads: the command's output is not read back.
    """

    def __init__(self, command: str) -> None:
        self._process = _REAL_POPEN(["bash", "-c", command], stdin=subprocess.PIPE)
        stdin = self._process.stdin
        assert stdin is not None, "stdin=PIPE was requested"
        self._stdin = stdin

    def recv(self, n: int) -> bytes:
        return b""

    def settimeout(self, seconds: float | None) -> None:
        pass

    def send(self, data: bytes | memoryview) -> int:
        return self._stdin.write(data)

    def sendall(self, data: bytes) -> None:
        self._stdin.write(data)

    def shutdown_write(self) -> None:
        self._stdin.close()

    def recv_exit_status(self) -> int:
        return self._process.wait()

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self._stdin.close()
        self._process.wait()


class _LocalShellTransport(ParamikoCommunication):
    """The paramiko transport to a host whose shell is a local shell, so its remote directories are local ones.

    Commands run over ``connection``; every exec channel runs its command in a local shell as well.
    """

    def __init__(self, connection: _LocalShellConnection | None = None, alias: str = "fake-host") -> None:
        super().__init__("/tmp/fake_ssh_config", alias)
        self._connection = cast(fabric2.Connection, connection if connection is not None else _LocalShellConnection())

    def open_channel(self, command: str, *, timeout: float | None = None) -> SshChannel:  # noqa: ARG002
        return _LocalShellChannel(command)


def _ssh_in_local_shell(argv: list[str], **kwargs: Any) -> subprocess.Popen:
    """Start what the local ``ssh`` client would run on the host, its last argument, in a local shell instead."""
    assert argv[0] == "ssh", f"a selective native-ssh upload starts only the ssh client, not {argv}"
    return _REAL_POPEN(["bash", "-c", argv[-1]], **kwargs)


class _FakeS3:
    """S3 as a transfer reaches it: an uploaded object is kept as a local file under ``root``, and the host's copy command
    for an object copies that file. The local file each upload was read from is recorded."""

    KEY = "uploads/out-test_member.tar"

    def __init__(self, root: Path) -> None:
        self._root = root
        root.mkdir()
        self.uploaded_from: list[str] = []
        self.client = MagicMock()
        self.client.upload_file.side_effect = self._upload_file

    def _upload_file(self, local_path: str, bucket: str, key: str) -> None:
        self.uploaded_from.append(local_path)
        shutil.copyfile(local_path, self._root / os.path.basename(key))

    def _host_copy_command(self, bucket, key, remote_path, creds, direction, region) -> str:  # noqa: ARG002
        return f"cp {shlex.quote(str(self._root / os.path.basename(key)))} {shlex.quote(remote_path)}"

    @contextlib.contextmanager
    def patched(self) -> Iterator[None]:
        with (
            patch("test.utils.host_io.get_s3_client_and_session", return_value=(self.client, MagicMock())),
            patch("test.utils.host_io.generate_s3_key", return_value=self.KEY),
            patch("test.utils.host_io.build_remote_s3_cli_command", side_effect=self._host_copy_command),
        ):
            yield


_BACKENDS = ["paramiko", "native_ssh", "s3"]


@contextlib.contextmanager
def _upload_backend(
    backend: str, remote_dir: Path, collector: IMetricsCollector, s3: _FakeS3
) -> Iterator[HostDirectory]:
    """The named transfer backend's ``HostDirectory`` for ``remote_dir`` on a host whose shell is a local shell, with
    ``s3`` standing in for S3."""
    if backend == "paramiko":
        yield RemoteParamikoIO(_LocalShellTransport(), str(remote_dir), collector)
    elif backend == "native_ssh":
        with patch("test.utils.host_io.subprocess.Popen", side_effect=_ssh_in_local_shell):
            yield ScpIO("/tmp/fake_ssh_config", "fake-host", str(remote_dir), collector)
    else:
        s3_config = MagicMock(bucket="bucket", profile=None, region="us-east-1")
        with s3.patched():
            yield RemoteS3IO(_LocalShellTransport(), str(remote_dir), s3_config, collector)


@dataclass(frozen=True)
class _MemberPayload:
    """One member's upload, under ``local``: files of its artifact directory, one renamed into a subdirectory, and an
    input replayed from an earlier artifact directory outside it, each selected to its destination. The artifact
    directory also holds another member's input, which is not selected."""

    artifact_dir: Path
    selection: UploadSelection
    # Each destination with the content that must arrive there.
    expected: dict[str, bytes]

    @classmethod
    def under(cls, local: Path) -> "_MemberPayload":
        artifact_dir = local / "out-test_member"
        earlier_run = local / "out-test_earlier"
        sources = {
            "file.neff": (artifact_dir / "file.neff", b"neff" * 300),
            # Spans several reads and does not fill its last tar block.
            "inputs/inp-q-rank1.bin": (artifact_dir / "inp-q-001.bin", bytes(range(256)) * 800 + b"tail"),
            "member1_inputs.txt": (artifact_dir / "member1_inputs.txt", b"q inputs/inp-q-rank1.bin\n"),
            "empty.bin": (artifact_dir / "empty.bin", b""),
            # A destination too long for a plain tar header.
            "inputs/" + "w" * 120 + ".bin": (earlier_run / "inp-w-000.bin", b"replayed weights"),
        }
        for source, content in sources.values():
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(content)
        (artifact_dir / "inp-q-000.bin").write_bytes(b"another member's input")
        selection = UploadSelection(
            tuple(UploadEntry(str(source), destination) for destination, (source, _) in sources.items())
        )
        return cls(artifact_dir, selection, {destination: content for destination, (_, content) in sources.items()})

    @property
    def selected_bytes(self) -> int:
        return sum(len(content) for content in self.expected.values())


class _RecordingCollector(NoopMetricsCollector):
    """Keeps every recorded metric value, in order, by metric name."""

    def __init__(self) -> None:
        self.metrics: dict[str, list[float]] = {}

    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        self.metrics.setdefault(name, []).append(value)


class TestUploadSelection:
    """A selection only names files that land inside the remote directory, each at its own destination."""

    @pytest.mark.parametrize("destination", ["/tmp/inp-x.bin", "../inp-x.bin", "inputs/../../inp-x.bin", "a/../b"])
    def test_rejects_a_destination_that_is_absolute_or_climbs_with_dot_dot(self, destination) -> None:
        with pytest.raises(ValueError, match=re.escape(repr(destination))):
            UploadEntry("/local/inp-x.bin", destination)

    @pytest.mark.parametrize("destination", ["", ".", "./"])
    def test_rejects_a_destination_that_names_the_remote_directory_itself(self, destination) -> None:
        with pytest.raises(ValueError, match="remote directory itself"):
            UploadEntry("/local/inp-x.bin", destination)

    def test_stores_the_destination_normalized(self) -> None:
        assert UploadEntry("/local/x.bin", "inputs/./x.bin").remote_relative_path == "inputs/x.bin"
        assert UploadEntry("/local/x.bin", "./inputs//x.bin").remote_relative_path == "inputs/x.bin"

    def test_rejects_an_empty_source(self) -> None:
        with pytest.raises(ValueError, match="source"):
            UploadEntry("", "x.bin")

    @pytest.mark.parametrize(
        "second", [("/a/inp-x.bin", "inp-x.bin"), ("/b/inp-x.bin", "inp-x.bin"), ("/b/inp-x.bin", "./inp-x.bin")]
    )
    def test_rejects_two_entries_with_one_destination(self, second) -> None:
        with pytest.raises(ValueError, match="'inp-x.bin'"):
            UploadSelection((UploadEntry("/a/inp-x.bin", "inp-x.bin"), UploadEntry(*second)))

    def test_rejects_a_destination_that_is_also_the_directory_of_another(self) -> None:
        with pytest.raises(ValueError, match="'inputs'"):
            UploadSelection((UploadEntry("/a/x.bin", "inputs/x.bin"), UploadEntry("/a/inputs", "inputs")))

    def test_rejects_an_empty_selection(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            UploadSelection(())


class TestSelectiveUpload:
    """An upload given a selection ships exactly the selected files, each to its destination, on every backend."""

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_ships_exactly_the_selected_files_to_their_destinations(self, tmp_path, backend) -> None:
        payload = _MemberPayload.under(tmp_path / "local")
        local_before = _tree(tmp_path / "local")
        remote = tmp_path / "remote" / "out-test_member_0123456789abcdef"

        with _upload_backend(backend, remote, NoopMetricsCollector(), _FakeS3(tmp_path / "s3")) as directory:
            directory.upload(str(payload.artifact_dir), selection=payload.selection)

        assert _tree(remote) == payload.expected
        # No copy, link or archive of the selected files is left inside or next to the artifact directory.
        assert _tree(tmp_path / "local") == local_before

    @pytest.mark.parametrize("backend", ["paramiko", "native_ssh"])
    def test_records_the_bytes_of_the_selected_files(self, tmp_path, backend) -> None:
        payload = _MemberPayload.under(tmp_path / "local")
        collector = _RecordingCollector()

        with _upload_backend(backend, tmp_path / "remote" / "out", collector, _FakeS3(tmp_path / "s3")) as directory:
            directory.upload(str(payload.artifact_dir), selection=payload.selection)

        assert collector.metrics[MetricName.FILE_TRANSFER_BYTES_UNCOMPRESSED] == [payload.selected_bytes]

    def test_s3_stages_the_archive_next_to_the_artifact_directory_and_removes_it(self, tmp_path) -> None:
        payload = _MemberPayload.under(tmp_path / "local")
        s3 = _FakeS3(tmp_path / "s3")

        with _upload_backend("s3", tmp_path / "remote" / "out", NoopMetricsCollector(), s3) as directory:
            directory.upload(str(payload.artifact_dir), selection=payload.selection)

        [archive] = s3.uploaded_from
        assert Path(archive).parent == payload.artifact_dir.parent
        assert not Path(archive).exists()

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_a_selected_file_that_does_not_exist_fails_before_anything_is_sent(self, tmp_path, backend) -> None:
        payload = _MemberPayload.under(tmp_path / "local")
        missing = str(tmp_path / "local" / "out-test_earlier" / "inp-v-000.bin")
        selection = UploadSelection((*payload.selection.entries, UploadEntry(missing, "inp-v-000.bin")))
        remote = tmp_path / "remote" / "out"
        s3 = _FakeS3(tmp_path / "s3")

        with _upload_backend(backend, remote, NoopMetricsCollector(), s3) as directory:
            with pytest.raises(ValueError, match=re.escape(missing)):
                directory.upload(str(payload.artifact_dir), selection=selection)

        assert not remote.exists()
        assert s3.uploaded_from == []

    @pytest.mark.parametrize("backend", _BACKENDS)
    def test_excluded_paths_cannot_filter_a_selection(self, tmp_path, backend) -> None:
        payload = _MemberPayload.under(tmp_path / "local")
        remote = tmp_path / "remote" / "out"

        with _upload_backend(backend, remote, NoopMetricsCollector(), _FakeS3(tmp_path / "s3")) as directory:
            with pytest.raises(ValueError, match="excluded_paths"):
                directory.upload(str(payload.artifact_dir), excluded_paths=["artifacts"], selection=payload.selection)

        assert not remote.exists()

    def test_native_ssh_failure_raises_remote_file_transfer_exception(self, tmp_path) -> None:
        payload = _MemberPayload.under(tmp_path / "local")
        scp = ScpIO("/tmp/fake_ssh_config", "fake-host", str(tmp_path / "remote" / "out"), NoopMetricsCollector())

        def unreachable(argv: list[str], **kwargs: Any) -> subprocess.Popen:  # noqa: ARG001
            # ssh cannot reach the host: it exits 255 without reading the archive.
            return _REAL_POPEN(["bash", "-c", "exit 255"], **kwargs)

        with patch("test.utils.host_io.subprocess.Popen", side_effect=unreachable):
            with pytest.raises(RemoteFileTransferException, match="ssh exit 255"):
                scp.upload(str(payload.artifact_dir), selection=payload.selection)


class _RemoteExtraction(SshChannel):
    """An upload channel as the remote extraction sees it: the extraction reports its exit status only once its input
    has ended, by the write side shutting down or the channel closing."""

    def __init__(self) -> None:
        self.received = b""
        self.input_ended = False
        self.closed = False

    def recv(self, n: int) -> bytes:
        return b""

    def settimeout(self, seconds: float | None) -> None:
        pass

    def send(self, data: bytes | memoryview) -> int:
        self.received += data
        return len(data)

    def sendall(self, data: bytes) -> None:
        self.received += data

    def shutdown_write(self) -> None:
        self.input_ended = True

    def recv_exit_status(self) -> int:
        if not (self.input_ended or self.closed):
            raise AssertionError("the remote extraction is still reading its input, so its exit status never arrives")
        return 0 if self.input_ended else -1

    def close(self) -> None:
        self.closed = True


class TestRemoteParamikoIOWrite:
    """Streaming an archive into a paramiko channel."""

    def test_an_archive_that_fails_midway_ends_the_remote_extraction_and_raises_its_error(self) -> None:
        channel = _RemoteExtraction()
        client = MagicMock()
        client.open_channel.return_value = channel
        remote = RemoteParamikoIO(client, "/tmp/neuronx-cc/tests/out-x", NoopMetricsCollector())
        error = OSError("inp-q-001.bin could not be read")

        def archive() -> Iterator[bytes]:
            yield b"first chunk"
            raise error

        with pytest.raises(OSError) as excinfo:
            remote.write(archive(), remote.target_path)

        assert excinfo.value is error
        assert channel.received == b"first chunk"
        assert channel.closed
