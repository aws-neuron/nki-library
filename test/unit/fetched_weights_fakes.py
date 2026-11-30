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
"""Stand-ins for the fetched-weights unit tests: store manifests, an S3 client, store bindings and store records, a test
manager bound to a store, a collected test, a channel to a remote executor whose code runs in this process, an
inference host of a fake fleet together with the files of a store as such a host holds them, and a fleet of such hosts
behind a real host manager with the orchestrator that runs a test bound to a store on it. It also holds the helpers
that several of these test modules need: the kernel arguments a test-manager double was asked to execute, arrays with
no memory behind them, the options of an orchestrator, the data points of a metric, a kernel and a reference to run a
test of a stored weight with, the isolation of a test from the manifest cache and the environment, and a record of the
metadata files that get loaded.

This file has no ``test_`` prefix, so pytest imports it only when a test module asks for it.
"""

import contextlib
import copy
import json
import math
import os
import time
import traceback
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import ml_dtypes
import numpy as np
import pytest
from botocore.exceptions import ClientError

from test.utils import fetched_weights
from test.utils.common_dataclasses import (
    INF_ARTIFACT_DIR_NAME,
    KernelArgs,
    NeuronDeviceInfo,
    Platforms,
    ResolvedHost,
    TraceMode,
)
from test.utils.core_lock.client import DEFAULT_LOCK_TIMEOUT_SECONDS, POLL_PERIOD
from test.utils.core_lock.manager import CoreAllocation, LeaseBudget
from test.utils.exceptions import QueuePatienceRotation
from test.utils.feature_flag_helper import NEURON_NEV_PREFIX
from test.utils.fetched_weights import (
    MANIFEST_FILE_NAME,
    FetchedWeightBinding,
    FetchedWeightEntry,
    FetchedWeightRecord,
    FetchedWeightsFile,
    clear_manifest_cache,
    parse_manifest,
    resolve_store_record,
    store_id,
)
from test.utils.file_presence import ExpectedFile, FilePresenceReport, stat_expected_files
from test.utils.host_management import FILE_CHECK_TIMEOUT_SECONDS, Host, HostManager, _reported_capture_outcome
from test.utils.host_state import HostStateStore, OwnerHostStateStore
from test.utils.inference_execution import InferenceExecutionRequest, MemberCaptureOutcome, MemberLaunchPlan
from test.utils.metrics_collector import IMetricsCollector, MetricsCollector

BUCKET = "example-bucket"
PREFIX = "models/alpha"
DESCRIPTION = "Alpha model, tp=8"
REMOTE_ROOT = "/data/weights"


def output_dict(
    name: str,
    storage_shape: Sequence[int] = (2, 3),
    *,
    kernel_dtype: str | None = "bfloat16",
    kernel_shape: Sequence[int] | None = None,
    layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Return one ``outputs`` record of a store manifest.

    ``kernel_dtype=None`` and ``kernel_shape=None`` are written as nulls, which is how a manifest records a
    reading that was not declared. ``layers`` makes the output a stack of one piece per listed layer.
    """
    return {
        "name": name,
        "logical_dtype": "bf16",
        "logical_shape": list(storage_shape),
        "storage_dtype": "u16",
        "numpy_dtype": "<u2",
        "storage_shape": list(storage_shape),
        "kernel_dtype": kernel_dtype,
        "kernel_shape": None if kernel_shape is None else list(kernel_shape),
        "layers": None if layers is None else list(layers),
        "fills": None if layers is None else list(layers),
        "filled_slots": None if layers is None else list(range(len(layers))),
        "replicated": False,
        "replica_classes": 1,
    }


def _default_path(rank: int, output: str) -> str:
    return f"rank{rank:03d}/{output}.bin"


def _default_sha256(rank: int, output: str) -> str:
    return "0" * 64


# The size in bytes of one item of a packed kernel dtype, which holds four values. numpy has no name for these dtypes.
_PACKED_ITEM_BYTES = {"float8_e4m3fn_x4": 4, "float8_e5m2_x4": 4, "float4_e2m1fn_x4": 2}


def _reading_bytes(record: Mapping[str, Any]) -> int | None:
    """Return the size in bytes of the kernel's reading of an output record, or ``None`` if it declares no dtype.

    The reading is the elements of ``kernel_shape`` (``storage_shape`` when that is null) in the item size of
    ``kernel_dtype``, once for each layer of a stacked output. It is the size of a file of the output.
    """
    kernel_dtype = record.get("kernel_dtype")
    if kernel_dtype is None:
        return None
    shape = record.get("kernel_shape")
    if shape is None:
        shape = record["storage_shape"]
    layers = record.get("layers")
    item_bytes = _PACKED_ITEM_BYTES.get(kernel_dtype)
    if item_bytes is None:
        item_bytes = np.dtype(kernel_dtype).itemsize
    return (1 if layers is None else len(layers)) * math.prod(shape) * item_bytes


def manifest_dict(
    outputs: Sequence[Mapping[str, Any]] | None = None,
    *,
    rank_count: int = 1,
    path: Callable[[int, str], str] | None = None,
    file_bytes: Callable[[int, str], int] | None = None,
    sha256: Callable[[int, str], str] | None = None,
) -> dict[str, Any]:
    """Return a valid store manifest with one file for every rank and output.

    ``outputs`` defaults to a single output named ``w``; the records are copied, so a caller can edit the
    result freely. Files are listed rank by rank, in output order. By default the path of a file is
    ``rank<NNN>/<output>.bin``. Its size is the size in bytes of the kernel's reading of the output, which is what a
    real store holds and what ``check_contract`` demands, and which is the same for every rank. An output that declares
    no ``kernel_dtype`` has no such reading: each of its files is ``1000 * (output position + 1) + rank`` bytes, a
    different size for every (rank, output) pair. By default every file has the SHA-256 ``"0" * 64``. ``path``,
    ``file_bytes`` and ``sha256`` replace these defaults.
    """
    records = [output_dict("w")] if outputs is None else [copy.deepcopy(dict(record)) for record in outputs]
    path_of = _default_path if path is None else path
    sha256_of = _default_sha256 if sha256 is None else sha256
    files = []
    for rank in range(rank_count):
        for position, record in enumerate(records):
            name = record["name"]
            reading = _reading_bytes(record)
            if file_bytes is not None:
                size = file_bytes(rank, name)
            elif reading is not None:
                size = reading
            else:
                size = 1000 * (position + 1) + rank
            files.append(
                {
                    "rank": rank,
                    "output": name,
                    "path": path_of(rank, name),
                    "bytes": size,
                    "sha256": sha256_of(rank, name),
                }
            )
    return {
        "tool": "weight_store",
        "schema": 1,
        "created_utc": "2026-01-02T03:04:05Z",
        "source": {"kind": "local", "path": "/checkpoint", "shards": []},
        "build": {
            "mesh": [{"name": "tp", "size": rank_count}] if rank_count > 1 else [],
            "mesh_text": f"tp={rank_count}" if rank_count > 1 else "",
            "rank_count": rank_count,
            "layers": None,
            "workers": 1,
        },
        "code": {"repo_commit": None, "dirty": None, "module_hashes": {}},
        "environment": {"python": "3.12.0", "packages": {}},
        "outputs": records,
        "files": files,
        "verification": {"status": "skipped", "threshold_overrides": {}, "groups": []},
    }


def _object_bytes(body: bytes | str | Mapping[str, Any]) -> bytes:
    """Return the bytes of an object holding ``body``; a mapping is stored as JSON."""
    if isinstance(body, Mapping):
        return json.dumps(body).encode("utf-8")
    if isinstance(body, str):
        return body.encode("utf-8")
    return body


def s3_object(body: bytes | str | Mapping[str, Any]) -> dict[str, Any]:
    """Return what ``get_object`` returns for an object holding ``body``; a mapping is stored as JSON."""
    data = _object_bytes(body)
    return {"Body": MagicMock(read=lambda: data)}


def s3_error(code: str = "AccessDenied", message: str = "Access Denied") -> ClientError:
    """Return the error botocore raises when S3 answers a request with an error response."""
    return ClientError({"Error": {"Code": code, "Message": message}}, "GetObject")


class FakeBody:
    """The ``Body`` of an S3 response: ``read`` returns the object's bytes, or raises ``error``, and ``closed`` tells
    whether the reader closed it."""

    def __init__(self, data: bytes = b"", error: BaseException | None = None) -> None:
        self._data = data
        self._error = error
        self.closed = False

    def read(self, amt: int | None = None) -> bytes:
        if self._error is not None:
            raise self._error
        return self._data

    def close(self) -> None:
        self.closed = True


def streaming_s3_client(*outcomes: bytes | str | Mapping[str, Any] | BaseException) -> MagicMock:
    """Return an S3 client whose n-th ``get_object`` succeeds and hands out a body that serves the n-th outcome.

    An outcome that is an exception is raised when the body is read, as by a connection that fails while the body
    streams; any other outcome is the object's content, as in ``s3_object``. Requests beyond the outcomes repeat the
    last one. ``client.bodies`` lists the bodies handed out, in order.
    """
    client = MagicMock()
    bodies: list[FakeBody] = []

    def get_object(**request: Any) -> dict[str, Any]:
        outcome = outcomes[min(len(bodies), len(outcomes) - 1)]
        body = FakeBody(error=outcome) if isinstance(outcome, BaseException) else FakeBody(_object_bytes(outcome))
        bodies.append(body)
        return {"Body": body}

    client.get_object.side_effect = get_object
    client.bodies = bodies
    return client


def fake_s3_client(body: bytes | str | Mapping[str, Any] | BaseException) -> MagicMock:
    """Return an S3 client whose ``get_object`` serves ``body``, or raises it when it is an exception."""
    client = MagicMock()
    if isinstance(body, BaseException):
        client.get_object.side_effect = body
    else:
        client.get_object.return_value = s3_object(body)
    return client


def make_binding(
    *,
    bucket: str = BUCKET,
    prefix: str = PREFIX,
    description: str = DESCRIPTION,
    remote_root: str = REMOTE_ROOT,
    remote_path: str | None = None,
) -> FetchedWeightBinding:
    """Return the binding of the store at ``s3://<bucket>/<prefix>/``, with its real id."""
    entry = FetchedWeightEntry(
        store_id=store_id(bucket, prefix),
        bucket=bucket,
        prefix=prefix,
        description=description,
        remote_path=remote_path,
    )
    return FetchedWeightBinding(entry, remote_root)


def make_record(
    outputs: Sequence[Mapping[str, Any]] | None = None,
    *,
    rank_count: int = 1,
    path: Callable[[int, str], str] | None = None,
    file_bytes: Callable[[int, str], int] | None = None,
    binding: FetchedWeightBinding | None = None,
) -> FetchedWeightRecord:
    """Return the record ``resolve_store_record`` would build for a store, without S3 or the manifest cache.

    ``outputs``, ``rank_count``, ``path`` and ``file_bytes`` describe the manifest as in ``manifest_dict``.
    ``binding`` names the store and its host directory and defaults to ``make_binding()``.
    """
    binding = make_binding() if binding is None else binding
    entry = binding.entry
    label = f"{entry.store_id} ({entry.description})"
    data = manifest_dict(outputs, rank_count=rank_count, path=path, file_bytes=file_bytes)
    return FetchedWeightRecord(
        store_id=entry.store_id,
        description=entry.description,
        host_dir=binding.host_dir,
        manifest=parse_manifest(data, label),
    )


def make_bound_test_manager(record: FetchedWeightRecord | None = None) -> MagicMock:
    """Return a test-manager double whose ``fetched_weight`` is ``record``, by default ``make_record()``.

    Every other attribute is an automatic mock, as on the bare ``MagicMock()`` managers of the harness tests, which are
    bound to no store.
    """
    manager = MagicMock()
    manager.fetched_weight = make_record() if record is None else record
    return manager


def executed_kernel_args(manager: MagicMock) -> Any:
    """Return the kernel arguments that the test-manager double ``manager`` was asked to execute, once. They are typed as
    a mock's call arguments are, so that a test reads the fields it checks without narrowing them."""
    manager.execute.assert_called_once()
    (kernel_args,) = manager.execute.call_args.args
    # A double answers any attribute, so a test of anything else would pass whatever it checked.
    assert isinstance(kernel_args, KernelArgs), f"execute was given {kernel_args!r}, not kernel arguments"
    return kernel_args


def stand_in(dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Return what a test generator gives for a large stored argument: an array of ``shape`` with no memory behind it.

    Every stride of it is zero, so a copy made anywhere along the way shows as real strides.
    """
    return np.broadcast_to(np.zeros((), dtype=dtype), shape)


def default_store_weights() -> np.ndarray:
    """Return the argument that matches the output ``w`` of ``manifest_dict()``: bfloat16 with shape (2, 3)."""
    return np.zeros((2, 3), ml_dtypes.bfloat16)


def kernel_with_stored_weight(x, w):
    """A kernel with an input of its own, ``x``, and a weight from a store, ``w``. The tests that use it never run it."""
    return x, w


def reference_that_must_not_run(x, w):
    """The reference of ``kernel_with_stored_weight``, which raises: a test whose weights come from a store compares
    no outputs, so nothing asks for a golden."""
    raise AssertionError("the reference must not run when the weights come from a store")


def datapoints(collector: MetricsCollector, name: str) -> list[float]:
    """Return every value recorded for the metric ``name``, oldest first; none when the metric was not recorded."""
    context = collector.get_finalized_metrics_context()
    assert context is not None
    metric = context.metrics.get(name)
    return [] if metric is None else list(metric.values)


def orchestrator_config(output_directory: Path | str, **given_options: Any) -> pytest.Config:
    """Return the command-line options an orchestrator needs, with the tool binaries looked up on the PATH.

    ``given_options`` are further options of the session, such as ``aws_profile``. An option that was not given reads
    as ``None``, as in a real run.
    """
    options = {
        "output_directory": str(output_directory),
        "neuron_tools_bin_path": "neuron-tools",
        "neuronx_cc_jobs": "0",
        "nki_compilation_mode": "tracer",
        **given_options,
    }
    return cast(pytest.Config, SimpleNamespace(getoption=options.get))


def isolate_session(monkeypatch: pytest.MonkeyPatch, *, compile_nothing: bool = False) -> None:
    """Start a test with no cached manifest, no container-service endpoint and no option set by the environment.

    With ``compile_nothing`` no orchestrator starts a compilation. The process-wide manifest cache holds what the test
    resolved when it ends, so the fixture that calls this clears it again at the end of the test.
    """
    clear_manifest_cache()
    monkeypatch.delenv("DICE_ENDPOINT", raising=False)
    for name in [name for name in os.environ if name.startswith(NEURON_NEV_PREFIX)]:
        monkeypatch.delenv(name)
    if compile_nothing:
        # The kernel backend pulls in the compiler, which most users of this module do not need.
        from test.utils.kernel_backend import KernelBackend

        monkeypatch.setattr(KernelBackend, "compiler", lambda self: None)


def record_file_loads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Return a list that receives the path of every metadata file that ``load_fetched_weights_file`` is asked to load.

    The load itself goes ahead, so a test sees what it would see without the record. A test that expects the file not to
    be read asserts that the list is empty.
    """
    loaded: list[Path] = []
    load = fetched_weights.load_fetched_weights_file

    def recording_load(path: str | Path) -> FetchedWeightsFile:
        loaded.append(Path(path))
        return load(path)

    monkeypatch.setattr(fetched_weights, "load_fetched_weights_file", recording_load)
    return loaded


class FakeItem:
    """A collected test as the collection rules see it, and as the checks at its start see it.

    ``marks`` are the marks it carries (mark decorators or marks). It requests the fixtures in ``fixturenames``, by
    default only ``test_manager``. It has a stash, like a collected test, and ``funcargs``, the values of its fixtures
    once it is set up. A marker the code under test adds is kept in ``added``, and ``skip_reasons`` lists the reasons
    of the skip markers among them.
    """

    def __init__(
        self,
        nodeid: str = "test/kernels/test_example.py::test_kernel",
        *marks: Any,
        fixturenames: Sequence[str] = ("test_manager",),
        funcargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.nodeid = nodeid
        self.fixturenames = list(fixturenames)
        self.funcargs: dict[str, Any] = dict(funcargs or {})
        self.stash = pytest.Stash()
        self.added: list[pytest.Mark] = []
        self._marks: list[pytest.Mark] = [getattr(mark, "mark", mark) for mark in marks]

    def iter_markers(self, name: str | None = None) -> Iterator[pytest.Mark]:
        return (mark for mark in (*self._marks, *self.added) if name is None or mark.name == name)

    def add_marker(self, marker: Any, append: bool = True) -> None:
        self.added.append(getattr(marker, "mark", marker))

    @property
    def skip_reasons(self) -> list[str]:
        return [mark.kwargs["reason"] for mark in self.added if mark.name == "skip"]


class LocalExecChannel:
    """A channel to a remote executor server whose requests run in this process.

    It answers the executor's line-delimited JSON protocol the way the real server does: ``ping`` and ``shutdown``
    answer ``ok``, and ``exec_python`` runs the code in a fresh, empty namespace and returns its ``result``, or the
    traceback as an error. ``requests`` keeps every decoded request, in order, and ``timeouts`` every value passed to
    ``settimeout``.

    With ``stalls=True`` the server never answers an ``exec_python`` request, as a server blocked on a file system that
    has stopped responding. With ``silent=True`` it answers nothing, not even the ping that checks a new server, as a
    remote Python that does not start. A ``recv`` that finds nothing to read then acts as on a real channel: it raises
    ``TimeoutError`` once a timeout is set (at once, instead of after the timeout), and otherwise ``AssertionError``,
    since the caller would wait forever. A request may arrive in several pieces, through ``send`` or ``sendall``, which
    take all the data they are given; the server answers it when its line is complete.
    """

    def __init__(self, *, stalls: bool = False, silent: bool = False) -> None:
        self.requests: list[dict[str, Any]] = []
        self.timeouts: list[float | None] = []
        self._stalls = stalls
        self._silent = silent
        self._unfinished_line = b""
        self._outbox = b""

    def settimeout(self, timeout: float | None) -> None:
        self.timeouts.append(timeout)

    def send(self, data: bytes) -> int:
        self._unfinished_line += data
        while b"\n" in self._unfinished_line:
            line, self._unfinished_line = self._unfinished_line.split(b"\n", 1)
            self._serve(json.loads(line))
        return len(data)

    def sendall(self, data: bytes) -> None:
        self.send(data)

    def _serve(self, request: dict[str, Any]) -> None:
        self.requests.append(request)
        if self._silent or (self._stalls and request["method"] == "exec_python"):
            return
        self._outbox += (json.dumps(self._answer(request)) + "\n").encode()

    def recv(self, bufsize: int) -> bytes:
        if (self._stalls or self._silent) and not self._outbox:
            if not self.timeouts or self.timeouts[-1] is None:
                raise AssertionError("recv would wait forever: no timeout is set")
            raise TimeoutError("timed out")
        chunk, self._outbox = self._outbox[:bufsize], self._outbox[bufsize:]
        return chunk

    def close(self) -> None:
        pass

    @staticmethod
    def _answer(request: Mapping[str, Any]) -> dict[str, Any]:
        request_id, method = request["id"], request["method"]
        if method in ("ping", "shutdown"):
            return {"id": request_id, "result": "ok"}
        if method == "exec_python":
            namespace: dict[str, Any] = {}
            try:
                exec(request["params"]["code"], namespace)
            except Exception:
                return {"id": request_id, "error": traceback.format_exc()}
            return {"id": request_id, "result": namespace.get("result")}
        return {"id": request_id, "error": f"unknown method: {method}"}


def write_store(root: Path, host_dir: str, manifest: Mapping[str, Any]) -> Path:
    """Write a store as an inference host holds it, and return its directory.

    ``host_dir`` is the absolute path of the store on the host, and ``root`` is the directory that stands for the host's
    file system (see ``FakeFleetHost``), so the store goes to ``root`` followed by ``host_dir``. It receives the
    manifest as ``manifest.json`` and every file that the manifest lists, filled with zero bytes up to the size the
    manifest gives.
    """
    directory = root / host_dir.lstrip("/")
    directory.mkdir(parents=True)
    (directory / MANIFEST_FILE_NAME).write_text(json.dumps(manifest))
    for entry in manifest["files"]:
        file = directory / entry["path"]
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(bytes(entry["bytes"]))
    return directory


# A fake fleet host has 128 cores: 16 devices of 8 cores each.
_DEVICES = 16
_CORES_PER_DEVICE = 8


class FakeFleetHost(Host):
    """An inference host of a fake fleet: 128 cores, a file tree of its own, and a record of what it was asked to do.

    ``root`` is the directory that holds the host's file tree, so the host's file ``/data/w.bin`` is ``root/data/w.bin``
    here. It is created if it is absent. A host that was never synced keeps it empty, and ``write_store`` syncs a store
    into it. ``check_files`` runs the real ``stat_expected_files`` on that tree, and reports the paths as the host knows
    them.

    The first ``busy_joins`` joins of the host's queue find it longer than the test is willing to wait and raise
    ``QueuePatienceRotation``; later joins succeed. The file check of an ``unreachable`` host raises the
    ``ConnectionError`` that a check raises when it cannot reach its host or runs out of time. Preparing the host does
    nothing.

    An inference request runs as on any host, through ``Host.execute_inference``: the cores are locked for the request's
    hold budget, the launch plan of the locked cores fixes the deadline of the capture, ``render_member`` renders the
    capture under it, and the artifacts are collected. Only the hardware is missing. The cores are free and locked at
    once, as on a host whose locks never expire, and ``run_capture`` runs nothing: it reports success, unless a test
    replaces it to make the capture fail. The command that ``render_member`` rendered for the capture is kept in
    ``commands``, and the artifacts collected are the empty ``infer_result`` directory that the host creates in the
    test's work directory.

    Every file check, queue join, preparation and inference is added to ``journal`` as the pair of the host id and the
    name of the method. Hosts given the same list write to the same journal. ``checks`` keeps the files that each file
    check was asked about, in the order of the checks, and ``requests`` the inference requests, in order.
    ``join_budgets`` and ``lock_budgets`` keep the hold budget in seconds of each queue join and of each lock on the
    cores.
    """

    def __init__(
        self,
        host_id: str,
        root: Path,
        *,
        busy_joins: int = 0,
        unreachable: bool = False,
        journal: list[tuple[str, str]] | None = None,
    ) -> None:
        self._host_id = host_id
        self._busy_joins = busy_joins
        self._unreachable = unreachable
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal: list[tuple[str, str]] = [] if journal is None else journal
        self.commands: list[str] = []
        self.checks: list[list[ExpectedFile]] = []
        self.requests: list[InferenceExecutionRequest] = []
        self.join_budgets: list[int] = []
        self.lock_budgets: list[int] = []

    def _note(self, action: str) -> None:
        self.journal.append((self._host_id, action))

    def get_host_id(self) -> str:
        return self._host_id

    def get_total_physical_cores(self) -> int:
        return _DEVICES * _CORES_PER_DEVICE

    def get_neuron_device_info(self) -> list[NeuronDeviceInfo]:
        return [
            NeuronDeviceInfo(
                neuron_device=device,
                bdf=f"{device:02x}:00.0",
                cpu_affinity="",
                numa_node="0",
                connected_to=None,
                nc_count=_CORES_PER_DEVICE,
                memory_size=96 * 2**30,
                neuroncore_ids=list(range(device * _CORES_PER_DEVICE, (device + 1) * _CORES_PER_DEVICE)),
                neuron_processes=[],
            )
            for device in range(_DEVICES)
        ]

    def check_files(self, expected: Sequence[ExpectedFile]) -> FilePresenceReport:
        self._note("check_files")
        self.checks.append(list(expected))
        if self._unreachable:
            raise ConnectionError(
                f"[{self._host_id}] file-presence check did not finish within {FILE_CHECK_TIMEOUT_SECONDS:g} s"
            )
        # The files are looked up below this host's root, and reported by the paths the host knows them by.
        tree = str(self.root)
        found = stat_expected_files([[tree + file.path, file.bytes] for file in expected])
        return FilePresenceReport.from_raw(
            {
                "missing": [path.removeprefix(tree) for path in found["missing"]],
                "wrong_size": [[path.removeprefix(tree), want, got] for path, want, got in found["wrong_size"]],
                "unreadable": [path.removeprefix(tree) for path in found["unreadable"]],
            }
        )

    def soft_join_queue(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        *,
        hold_budget_seconds: int = DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> None:
        self._note("soft_join_queue")
        self.join_budgets.append(hold_budget_seconds)
        if self._busy_joins > 0:
            self._busy_joins -= 1
            raise QueuePatienceRotation(f"queue ETA exceeds patience on {self._host_id}")

    @contextlib.contextmanager
    def prepare_host(
        self,
        target_directory: str,
        collector: IMetricsCollector,
        skip_remote_cleanup: bool = False,
        force_local_cleanup: bool = False,
    ) -> Iterator[None]:
        self._note("prepare_host")
        yield

    def execute_inference(
        self,
        request: InferenceExecutionRequest,
        render_member: Callable[[MemberLaunchPlan], str],
        collector: IMetricsCollector,
    ) -> str:
        self._note("execute_inference")
        self.requests.append(request)
        return super().execute_inference(request, render_member, collector)

    @contextlib.contextmanager
    def get_core_allocation(
        self,
        collector: IMetricsCollector,
        collective_ranks: int = 1,
        lnc_config: int = 2,
        timeout_seconds: int = 9000,
        poll_period_seconds: int = POLL_PERIOD,
        *,
        hold_budget_seconds: int = DEFAULT_LOCK_TIMEOUT_SECONDS,
    ) -> Iterator[CoreAllocation]:
        """Lock one logical core for each rank at once, for ``hold_budget_seconds``, with a lock that never expires."""
        self.lock_budgets.append(hold_budget_seconds)
        lease = LeaseBudget(
            hold_seconds=hold_budget_seconds,
            remote_expiry_epoch=None,
            local_deadline_monotonic=time.monotonic() + hold_budget_seconds,
        )
        yield CoreAllocation(
            host_id=self._host_id, logical_core_ids=list(range(collective_ranks)), lnc_config=lnc_config, lease=lease
        )

    def run_capture(self, command: str, target_directory: str) -> tuple[int, str]:
        """Run a capture's ``command`` in ``target_directory``, the directory that the test's files were uploaded as.

        Nothing is uploaded: the test's own directory stands for the uploaded one. Nothing runs either: the capture
        exits with status 0 and prints nothing. Returns the exit status and the output.
        """
        return 0, ""

    def _capture_working_dir(self, target_directory: str) -> str:
        return target_directory

    def _launch_members(
        self,
        plans: Sequence[MemberLaunchPlan],
        commands: Sequence[str],
        request: InferenceExecutionRequest,
        collector: IMetricsCollector,
    ) -> tuple[MemberCaptureOutcome, ...]:
        """Keep the command of the host's one capture, run it with ``run_capture`` and report how it ended."""
        (plan,) = plans
        (command,) = commands
        self.commands.append(command)
        started = time.monotonic()
        exit_status, output = self.run_capture(command, request.target_directory)
        return (_reported_capture_outcome(plan, exit_status, output, "", started),)

    def _run_post_lock_command(self, command: str, target_directory: str, collector: IMetricsCollector) -> str:
        """Process the capture's profile, of which there is none."""
        return ""

    def _collect_artifacts(
        self,
        target_directory: str,
        stdout: str,
        get_list_of_files_to_copy: Callable[[str], list[str]] | None,
        collector: IMetricsCollector,
    ) -> str:
        results = Path(target_directory) / INF_ARTIFACT_DIR_NAME
        results.mkdir(parents=True, exist_ok=True)
        return str(results)

    # The rest of the abstract interface is reached only by running a single command, which an inference does not.
    def _get_debug_output_dir(self, target_directory: str) -> str:
        raise NotImplementedError

    def _run_command(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError


class FakeFleet:
    """Fake inference hosts behind a real host manager, and the orchestrator that runs a test bound to a store on them.

    The store is the one that ``make_binding()`` names and ``manifest`` describes. ``record`` is its record, resolved
    from a fake S3 client, so the process-wide manifest cache must not hold the store already (see
    ``clear_manifest_cache``). The hosts are ``FakeFleetHost``s with the ids ``host_ids``, and their file trees are
    empty until ``sync`` puts the store on one. The first ``busy_joins[host_id]`` times that the test joins the queue
    of a host, the queue is too long for the test to wait (see ``FakeFleetHost``). The file check of the hosts in
    ``unreachable`` raises a connection error. The manager keeps its host-state file under ``tmp_path`` as the
    controller does, which a test arranges with the ``controller_environment`` fixture, and claims the hosts in the
    order of ``host_ids`` while they are all idle. The orchestrator, made as the ``test_manager`` fixture makes it, runs
    in the compile-and-infer mode with a real metrics collector. It would compile the kernel with the real compiler, so
    a test that does not want that replaces ``KernelBackend.compiler`` (see ``isolate_session``). ``journal`` lists,
    for all the hosts, what each was asked to do.
    """

    def __init__(
        self,
        tmp_path: Path,
        host_ids: Sequence[str],
        manifest: Mapping[str, Any],
        *,
        busy_joins: Mapping[str, int] | None = None,
        unreachable: Collection[str] = (),
    ) -> None:
        # The orchestrator's kernel backend pulls in the compiler, which most users of this module do not need.
        from test.utils.pytest_plugin import make_test_manager

        self.manifest = manifest
        self.journal: list[tuple[str, str]] = []
        self.hosts = {
            host_id: FakeFleetHost(
                host_id,
                tmp_path / "hosts" / host_id,
                busy_joins=(busy_joins or {}).get(host_id, 0),
                unreachable=host_id in unreachable,
                journal=self.journal,
            )
            for host_id in host_ids
        }

        state_directory = str(tmp_path / "host_state")
        OwnerHostStateStore(state_directory).apply_resolved(
            [
                ResolvedHost(host_id, Platforms.TRN2, num_physical_cores=host.get_total_physical_cores())
                for host_id, host in self.hosts.items()
            ]
        )
        self.manager = HostManager(
            state_store=HostStateStore(state_directory),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=False,
        )
        self.manager.target_hosts = dict(self.hosts)

        self.collector = MetricsCollector()
        self.record = resolve_store_record(make_binding(), self.collector, s3_client=fake_s3_client(manifest))
        self.orchestrator = make_test_manager(
            orchestrator_config(tmp_path / "output"),
            TraceMode.CompileAndInfer,
            self.manager,
            self.collector,
            fetched_weight=self.record,
        )

    def sync(self, host_id: str) -> Path:
        """Put the store on the host, as a sync process would, and return its directory in the host's file tree."""
        return write_store(self.hosts[host_id].root, self.record.host_dir, self.manifest)

    @property
    def work_directory(self) -> Path:
        """The directory that the orchestrator writes the test's files to."""
        directory = self.orchestrator.fs_config.artifacts_output_directory_path
        assert directory is not None, "the test has not run"
        return Path(directory)

    def rows(self) -> dict[str, tuple[bool, int]]:
        """For each host in the host-state file, whether it is available and how many cores are reserved on it."""
        state = self.manager.state_store.read()
        assert state is not None
        return {rec.resolved.ssh_host: (rec.available, rec.work_queue_depth) for rec in state.hosts}
