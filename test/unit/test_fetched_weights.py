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
"""Unit tests for fetched-weight store ids, the fetch_weight mark, the metadata file, store manifests and the
check of a test's kernel arguments against a store."""

import dataclasses
import hashlib
import inspect
import json
import os
import socket
from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import ml_dtypes
import numpy as np
import pytest
from botocore.exceptions import (
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    IncompleteReadError,
    NoCredentialsError,
    ParamValidationError,
    ProxyConnectionError,
    ReadTimeoutError,
    ResponseStreamingError,
)
from botocore.exceptions import SSLError as BotocoreSSLError
from urllib3.exceptions import SSLError as Urllib3SSLError

from test.unit.fetched_weights_fakes import (
    FakeItem,
    fake_s3_client,
    make_binding,
    make_bound_test_manager,
    make_record,
    manifest_dict,
    output_dict,
    record_file_loads,
    s3_error,
    s3_object,
    stand_in,
    streaming_s3_client,
)
from test.utils import fetched_weights, metadata_loader, metrics_collector
from test.utils.common_dataclasses import TraceMode
from test.utils.exceptions import FetchedWeightError, TimeoutException
from test.utils.fetched_weights import (
    FETCHED_WEIGHT_BINDING_KEY,
    FETCHED_WEIGHT_PROBLEM_KEY,
    BoundStore,
    FetchedWeightBinding,
    FetchedWeightContractError,
    FetchedWeightEntry,
    FetchedWeightManifestError,
    FetchedWeightRecord,
    FetchedWeightsFile,
    FetchedWeightsFileError,
    HostPath,
    ManifestFile,
    ManifestOutput,
    StoreManifest,
    apply_fetched_weight_marks,
    bound_store_record,
    check_contract,
    check_fetched_weights_file,
    clear_manifest_cache,
    delivered_store_problem,
    fetch_weight,
    load_fetched_weights_file,
    parse_manifest,
    resolve_store_record,
    store_id,
)
from test.utils.file_presence import ExpectedFile, FilePresenceReport, stat_expected_files
from test.utils.metrics_collector import MetricName, NoopMetricsCollector

# Store ids are the first 16 hex characters of the SHA-256 of "s3://<bucket>/<prefix>/". The literals in this
# file were computed with sha256sum, not with the code under test.
ALPHA_ID = "4296ff4b9c249785"  # s3://example-bucket/models/alpha/
BETA_ID = "0dec5c45efd835c3"  # s3://example-bucket/models/beta/
GAMMA_ID = "8329c5fe100bc2af"  # s3://example-bucket/models/gamma/


def _valid_data() -> dict[str, Any]:
    """A fresh, valid metadata document with one entry that sets remote_path and one that does not."""
    return {
        "remote_root": "/data/weights",
        "weights": {
            ALPHA_ID: {
                "bucket": "example-bucket",
                "prefix": "models/alpha/",
                "description": "Alpha model, tp=8",
                "remote_path": "alpha/v1",
            },
            BETA_ID: {
                "bucket": "example-bucket",
                "prefix": "models/beta",
                "description": "Beta model, tp=4",
            },
        },
    }


@pytest.fixture(autouse=True)
def _clear_manifest_cache():
    """Give every test an empty process-wide manifest cache."""
    clear_manifest_cache()
    yield
    clear_manifest_cache()


@pytest.fixture(autouse=True)
def _no_default_s3_client(monkeypatch):
    """Fail a test that creates the default S3 client by mistake, even if the code under test swallows the error.

    A test that wants the default client patches the name itself, after this fixture has run.
    """
    attempts: list[str] = []

    def refuse(*args: Any, **kwargs: Any):
        attempts.append("get_s3_client_and_session")
        raise RuntimeError("unit tests must pass a fake s3_client")

    monkeypatch.setattr(fetched_weights, "get_s3_client_and_session", refuse)
    yield
    assert attempts == [], "the test created the default S3 client"


@pytest.fixture(autouse=True)
def sleeps(monkeypatch) -> list[float]:
    """Record the pauses between download attempts instead of waiting for them."""
    paused: list[float] = []
    monkeypatch.setattr(fetched_weights, "time", SimpleNamespace(sleep=paused.append))
    return paused


def _write(directory: Path, data: Any, name: str = "fetched_weights.json") -> Path:
    path = directory / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def _load_error(directory: Path, data: Any) -> str:
    """Load a document that must be rejected; return the part of the message after the file path."""
    path = _write(directory, data)
    with pytest.raises(FetchedWeightsFileError) as excinfo:
        load_fetched_weights_file(path)
    message = str(excinfo.value)
    assert message.startswith(f"{path}: ")
    return message.removeprefix(f"{path}: ")


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    return path.resolve()


Mutation = Callable[[dict[str, Any]], None]


def _top(**changes: Any) -> Mutation:
    """Set top-level fields of the document."""

    def mutate(data: dict[str, Any]) -> None:
        data.update(changes)

    return mutate


def _without_top(name: str) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        del data[name]

    return mutate


def _entry(**changes: Any) -> Mutation:
    """Set fields of the alpha entry."""

    def mutate(data: dict[str, Any]) -> None:
        data["weights"][ALPHA_ID].update(changes)

    return mutate


def _without_entry(name: str) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        del data["weights"][ALPHA_ID][name]

    return mutate


def _with_remote_paths(alpha: str | None, beta: str | None) -> dict[str, Any]:
    """Return the valid document with these remote paths for the alpha and beta stores.

    ``None`` leaves the field out, so the store's directory is named by its id.
    """
    data = _valid_data()
    for store, remote_path in ((ALPHA_ID, alpha), (BETA_ID, beta)):
        data["weights"][store].pop("remote_path", None)
        if remote_path is not None:
            data["weights"][store]["remote_path"] = remote_path
    return data


# Characters outside [A-Za-z0-9._/-]: whitespace, shell metacharacters and non-ASCII. The paths of a store manifest reach
# shell commands and space-separated input lists, and are rejected for each of them. The paths of the metadata file
# follow the same rule, and two of the characters show that they do.
UNSAFE_FRAGMENTS = [
    "a b",
    "a\tb",
    "a\nb",
    "a;b",
    "a$b",
    "a`b",
    "a'b",
    'a"b',
    "a*b",
    "a&b",
    "a|b",
    "a\\b",
    "a:b",
    "a~b",
    "ä",
]
UNSAFE_SAMPLE = ["a b", "a;b"]

# (mutation of a valid document, fragments the message must contain)
REJECTED_DOCUMENTS = [
    pytest.param(_top(colour="red"), ["unknown", "'colour'"], id="unknown-top-level-field"),
    pytest.param(_without_top("remote_root"), ["missing", "'remote_root'"], id="missing-remote-root"),
    pytest.param(_without_top("weights"), ["missing", "'weights'"], id="missing-weights"),
    pytest.param(_top(remote_root=5), ["remote_root", "string"], id="remote-root-not-a-string"),
    pytest.param(_top(remote_root=""), ["remote_root", "absolute"], id="remote-root-empty"),
    pytest.param(
        _top(remote_root="data/weights"), ["remote_root", "absolute", "'data/weights'"], id="remote-root-relative"
    ),
    *[
        pytest.param(
            _top(remote_root="/data/" + fragment),
            ["remote_root", repr("/data/" + fragment)],
            id=f"remote-root-unsafe-{index}",
        )
        for index, fragment in enumerate(UNSAFE_SAMPLE)
    ],
    # A program that normalizes the root before it joins a store directory to it and a program that uses the string as
    # it is would name different directories, so the root must already be in normal form. One row for each way a root
    # can differ from its normal form: posixpath.normpath treats a '.' or '..' at the end like one in the middle.
    *[
        pytest.param(
            _top(remote_root=value), ["remote_root", "normal form", repr(value)], id=f"remote-root-not-normal-{kind}"
        )
        for kind, value in [
            ("dotdot-component", "/tmp/neuronx-cc/x/../weights"),
            ("dot-component", "/tmp/neuronx-cc/./weights"),
            ("repeated-slash", "/tmp/neuronx-cc//weights"),
            ("trailing-slash", "/tmp/neuronx-cc/weights/"),
            # posixpath.normpath leaves exactly two leading slashes alone, but the first component is then empty.
            ("two-leading-slashes", "//tmp/neuronx-cc/weights"),
        ]
    ],
    pytest.param(_top(weights=[]), ["weights", "object"], id="weights-not-an-object"),
    pytest.param(_top(weights="none"), ["weights", "object"], id="weights-a-string"),
    pytest.param(_entry(colour="red"), [f"weights[{ALPHA_ID}]", "unknown", "'colour'"], id="unknown-entry-field"),
    pytest.param(_without_entry("bucket"), [f"weights[{ALPHA_ID}]", "missing", "'bucket'"], id="missing-bucket"),
    pytest.param(_without_entry("prefix"), [f"weights[{ALPHA_ID}]", "missing", "'prefix'"], id="missing-prefix"),
    pytest.param(
        _without_entry("description"), [f"weights[{ALPHA_ID}]", "missing", "'description'"], id="missing-description"
    ),
    pytest.param(_entry(bucket=""), [f"weights[{ALPHA_ID}].bucket", "non-empty"], id="bucket-empty"),
    pytest.param(_entry(bucket=7), [f"weights[{ALPHA_ID}].bucket", "string"], id="bucket-not-a-string"),
    pytest.param(_entry(prefix=None), [f"weights[{ALPHA_ID}].prefix", "string"], id="prefix-not-a-string"),
    pytest.param(_entry(description=""), [f"weights[{ALPHA_ID}].description", "non-empty"], id="description-empty"),
    pytest.param(_entry(description="   "), [f"weights[{ALPHA_ID}].description", "non-empty"], id="description-blank"),
    pytest.param(_entry(description=3), [f"weights[{ALPHA_ID}].description", "string"], id="description-not-a-string"),
    pytest.param(
        _entry(remote_path="/abs/alpha"),
        [f"weights[{ALPHA_ID}].remote_path", "relative", "'/abs/alpha'"],
        id="remote-path-absolute",
    ),
    pytest.param(
        _entry(remote_path="../alpha"),
        [f"weights[{ALPHA_ID}].remote_path", "'..'", "'../alpha'"],
        id="remote-path-dotdot",
    ),
    *[
        pytest.param(
            _entry(remote_path=value),
            [f"weights[{ALPHA_ID}].remote_path", "'.'", repr(value)],
            id=f"remote-path-dot-component-{index}",
        )
        for index, value in enumerate(["alpha/./v1", "."])
    ],
    pytest.param(
        _entry(remote_path="a//alpha"),
        [f"weights[{ALPHA_ID}].remote_path", "empty component"],
        id="remote-path-double-slash",
    ),
    pytest.param(
        _entry(remote_path=""), [f"weights[{ALPHA_ID}].remote_path", "must not be empty"], id="remote-path-empty"
    ),
    pytest.param(_entry(remote_path=None), [f"weights[{ALPHA_ID}].remote_path", "string"], id="remote-path-null"),
    pytest.param(_entry(remote_path=3), [f"weights[{ALPHA_ID}].remote_path", "string"], id="remote-path-not-a-string"),
    *[
        pytest.param(
            _entry(remote_path=fragment),
            [f"weights[{ALPHA_ID}].remote_path", repr(fragment)],
            id=f"remote-path-unsafe-{index}",
        )
        for index, fragment in enumerate(UNSAFE_SAMPLE)
    ],
]


class TestFetchedWeightError:
    def test_a_fetched_weight_error_is_not_taken_for_a_connection_failure(self):
        # The host-assignment retry loop treats these types as a host that failed, and a fetched-weight error raised
        # while a host is checked must not be one of them.
        assert not issubclass(FetchedWeightError, (OSError, TimeoutError, TimeoutException))


class TestStoreId:
    # (uri, bucket, prefix, id): the id is sha256(uri)[:16], computed independently of the code under test
    VECTORS = [
        pytest.param("s3://example-bucket/models/alpha/", "example-bucket", "models/alpha", ALPHA_ID, id="alpha"),
        pytest.param("s3://example-bucket/models/beta/", "example-bucket", "models/beta", BETA_ID, id="beta"),
        pytest.param("s3://example-bucket/", "example-bucket", "", "787aa8a1fad7d600", id="bucket-root"),
        pytest.param("s3://b/p/", "b", "p", "80e615d5a9500fb4", id="short-names"),
        pytest.param("s3://b/", "b", "", "8d1df299c42d7bf1", id="short-bucket-root"),
        pytest.param("s3://example-bucket/a/b/c/", "example-bucket", "a/b/c", "2b76b0f3e0fd1367", id="nested"),
        pytest.param(
            "s3://example-bucket/a//b/", "example-bucket", "a//b", "56a090cced457a9c", id="inner-double-slash"
        ),
        pytest.param(
            "s3://example-bucket/modèle/", "example-bucket", "modèle", "b7b87b0c109659dc", id="non-ascii-utf8"
        ),
    ]

    @pytest.mark.parametrize("uri, bucket, prefix, expected", VECTORS)
    def test_matches_the_independently_computed_hash(self, uri, bucket, prefix, expected):
        assert hashlib.sha256(uri.encode("utf-8")).hexdigest()[:16] == expected
        assert store_id(bucket, prefix) == expected

    @pytest.mark.parametrize("prefix", ["models/alpha/", "/models/alpha", "///models/alpha///"])
    def test_slashes_around_the_prefix_do_not_change_the_id(self, prefix):
        assert store_id("example-bucket", prefix) == ALPHA_ID

    @pytest.mark.parametrize("prefix", ["", "/", "//"])
    def test_an_empty_prefix_names_the_bucket_root(self, prefix):
        assert store_id("example-bucket", prefix) == hashlib.sha256(b"s3://example-bucket/").hexdigest()[:16]
        assert store_id("example-bucket", prefix) != store_id("example-bucket", "x")


class TestFetchWeightMark:
    def test_returns_the_fetch_weight_mark_carrying_the_id(self):
        mark = fetch_weight(id=ALPHA_ID)
        assert isinstance(mark, pytest.MarkDecorator)
        assert mark.name == "fetch_weight"
        assert mark.args == ()
        assert mark.kwargs == {"id": ALPHA_ID}

    @pytest.mark.parametrize(
        "bad_id",
        [
            pytest.param("4296FF4B9C249785", id="uppercase"),
            pytest.param("4296ff4b9c24978", id="15-characters"),
            pytest.param("4296ff4b9c2497851", id="17-characters"),
            pytest.param("4296ff4b9c24978g", id="non-hex"),
            pytest.param("4296ff4b9c249785\n", id="trailing-newline"),
            pytest.param(" 4296ff4b9c249785", id="leading-space"),
            pytest.param("", id="empty"),
            pytest.param(0x4296FF4B9C249785, id="integer"),
            pytest.param(1234567890123456, id="integer-whose-digits-look-like-an-id"),
            pytest.param(None, id="none"),
            pytest.param(b"4296ff4b9c249785", id="bytes"),
        ],
    )
    def test_rejects_a_malformed_id_when_called(self, bad_id):
        with pytest.raises(ValueError, match="16 lowercase hexadecimal characters") as excinfo:
            fetch_weight(id=bad_id)
        assert repr(bad_id) in str(excinfo.value)

    def test_the_id_is_keyword_only(self):
        positional = cast(Any, fetch_weight)
        with pytest.raises(TypeError):
            positional(ALPHA_ID)


class TestLoadFetchedWeightsFile:
    def test_a_valid_file_round_trips(self, tmp_path):
        path = _write(tmp_path, _valid_data())

        loaded = load_fetched_weights_file(path)

        assert isinstance(loaded, FetchedWeightsFile)
        assert loaded.path == path
        assert loaded.remote_root == "/data/weights"
        assert dict(loaded.weights) == {
            ALPHA_ID: FetchedWeightEntry(
                store_id=ALPHA_ID,
                bucket="example-bucket",
                prefix="models/alpha/",
                description="Alpha model, tp=8",
                remote_path="alpha/v1",
            ),
            BETA_ID: FetchedWeightEntry(
                store_id=BETA_ID,
                bucket="example-bucket",
                prefix="models/beta",
                description="Beta model, tp=4",
                remote_path=None,
            ),
        }
        assert list(loaded.weights) == [ALPHA_ID, BETA_ID]

    @pytest.mark.parametrize("as_text", [False, True], ids=["path", "str"])
    def test_accepts_a_path_or_a_string(self, tmp_path, as_text):
        path = _write(tmp_path, _valid_data())
        loaded = load_fetched_weights_file(str(path) if as_text else path)
        assert loaded.path == path
        assert set(loaded.weights) == {ALPHA_ID, BETA_ID}

    def test_an_empty_weights_object_is_valid(self, tmp_path):
        loaded = load_fetched_weights_file(_write(tmp_path, {"remote_root": "/data/weights", "weights": {}}))
        assert loaded.remote_root == "/data/weights"
        assert dict(loaded.weights) == {}

    @pytest.mark.parametrize("prefix", ["", "/", "//"])
    def test_an_entry_may_name_the_bucket_root(self, tmp_path, prefix):
        root_id = store_id("example-bucket", "")
        data = {
            "remote_root": "/data/weights",
            "weights": {root_id: {"bucket": "example-bucket", "prefix": prefix, "description": "Whole bucket"}},
        }
        entry = load_fetched_weights_file(_write(tmp_path, data)).weights[root_id]
        assert entry.prefix == prefix

    def test_every_documented_path_character_is_accepted(self, tmp_path):
        data = _valid_data()
        data["remote_root"] = "/Data_1/weights-v2.0"
        data["weights"][ALPHA_ID]["remote_path"] = "Model_A-1/v2.0/.hidden"
        loaded = load_fetched_weights_file(_write(tmp_path, data))
        assert loaded.remote_root == "/Data_1/weights-v2.0"
        assert loaded.weights[ALPHA_ID].remote_path == "Model_A-1/v2.0/.hidden"

    @pytest.mark.parametrize(
        "remote_root",
        [
            pytest.param("/", id="filesystem-root"),
            # Dots inside a name do not make a '.' or '..' component.
            pytest.param("/data/..hidden/a..b/.c/weights-1.0", id="dots-inside-names"),
        ],
    )
    def test_a_remote_root_in_normal_form_is_accepted_as_written(self, tmp_path, remote_root):
        data = _valid_data()
        data["remote_root"] = remote_root

        loaded = load_fetched_weights_file(_write(tmp_path, data))

        assert loaded.remote_root == remote_root
        # What the rule is for: a program that normalizes the directory of a store finds it unchanged.
        for entry in loaded.weights.values():
            directory = FetchedWeightBinding(entry, loaded.remote_root).host_dir
            assert os.path.normpath(directory) == directory

    @pytest.mark.parametrize(
        ("remote_root", "fragment"),
        [
            pytest.param("data/../weights", "absolute", id="relative"),
            pytest.param("/data/a b/../weights", "letters, digits", id="unsafe-character"),
        ],
    )
    def test_a_remote_root_is_checked_for_its_form_after_every_other_rule(self, tmp_path, remote_root, fragment):
        # A root that was rejected before the form was checked keeps its message.
        data = _valid_data()
        data["remote_root"] = remote_root

        message = _load_error(tmp_path, data)

        assert fragment in message
        assert "normal form" not in message

    @pytest.mark.parametrize("mutation, fragments", REJECTED_DOCUMENTS)
    def test_rejects_an_invalid_document_naming_the_file_and_the_field(self, tmp_path, mutation, fragments):
        data = _valid_data()
        mutation(data)

        message = _load_error(tmp_path, data)

        for fragment in fragments:
            assert fragment in message

    def test_an_id_that_is_not_the_hash_of_bucket_and_prefix_names_both_ids(self, tmp_path):
        data = _valid_data()
        data["weights"] = {BETA_ID: data["weights"][ALPHA_ID]}  # alpha's location filed under beta's id

        message = _load_error(tmp_path, data)

        assert f"weights[{BETA_ID}]" in message
        assert BETA_ID in message, "the id in the file"
        assert ALPHA_ID in message, "the id computed from bucket and prefix"
        assert "example-bucket" in message and "models/alpha/" in message, "the location that was hashed"

    @pytest.mark.parametrize(
        ("entry", "changes", "directory"),
        [
            pytest.param(BETA_ID, {"remote_path": "alpha/v1"}, "/data/weights/alpha/v1", id="same-remote-path"),
            # The beta store takes its id as its directory, which is where the alpha store is asked to live.
            pytest.param(ALPHA_ID, {"remote_path": BETA_ID}, f"/data/weights/{BETA_ID}", id="remote-path-is-the-id"),
        ],
    )
    def test_two_stores_in_one_host_directory_are_rejected_naming_both(self, tmp_path, entry, changes, directory):
        # Stores in one directory serve each other's files, so a test bound to one would run on the weights of the
        # other whenever the files have the same sizes.
        data = _valid_data()
        data["weights"][entry].update(changes)

        message = _load_error(tmp_path, data)

        assert f"weights[{BETA_ID}]" in message, "the store that comes second in the file is the one reported"
        assert ALPHA_ID in message, "the store whose directory it takes"
        assert directory in message

    @pytest.mark.parametrize(
        ("alpha", "beta", "sentence"),
        [
            # The stores are three levels apart, so the nesting is not found by looking at the parent directory alone.
            pytest.param(
                "a",
                "a/b/c/d",
                "/data/weights/a/b/c/d is inside /data/weights/a, the directory of",
                id="later-store-several-levels-inside",
            ),
            pytest.param(
                "a/b/c/d",
                "a",
                "/data/weights/a contains /data/weights/a/b/c/d, the directory of",
                id="later-store-several-levels-around",
            ),
            # A store without a remote_path lives in the directory named by its id.
            pytest.param(
                None,
                f"{ALPHA_ID}/x",
                f"/data/weights/{ALPHA_ID}/x is inside /data/weights/{ALPHA_ID}, the directory of",
                id="later-store-inside-the-directory-named-by-an-id",
            ),
        ],
    )
    def test_a_store_directory_inside_another_is_rejected_naming_both(self, tmp_path, alpha, beta, sentence):
        # The files of a store inside the directory of another would appear in the other's tree. The store that comes
        # second in the file is the one reported.
        message = _load_error(tmp_path, _with_remote_paths(alpha, beta))

        assert message.startswith(f"weights[{BETA_ID}]: ")
        assert f"{sentence} weights[{ALPHA_ID}]" in message

    @pytest.mark.parametrize("order", [(ALPHA_ID, GAMMA_ID, BETA_ID), (BETA_ID, GAMMA_ID, ALPHA_ID)])
    def test_a_store_between_two_nested_stores_does_not_hide_the_nesting(self, tmp_path, order):
        first, middle, last = order
        data = _valid_data()
        data["weights"][GAMMA_ID] = {"bucket": "example-bucket", "prefix": "models/gamma", "description": "Gamma"}
        remote_paths = {ALPHA_ID: "a", BETA_ID: "a/b", GAMMA_ID: "z"}
        data["weights"] = {key: {**data["weights"][key], "remote_path": remote_paths[key]} for key in order}

        message = _load_error(tmp_path, data)

        assert message.startswith(f"weights[{last}]: ")
        assert f"weights[{first}]" in message
        assert f"weights[{middle}]" not in message

    @pytest.mark.parametrize(
        ("alpha", "beta"),
        [
            # The later directory extends the name of the earlier one, which is not its parent.
            pytest.param("a/b", "a/bc", id="siblings-whose-names-start-alike"),
            # The earlier directory extends the name of the later one, which is named by its id.
            pytest.param(f"{BETA_ID}x", None, id="remote-path-starts-with-the-id-of-another-store"),
        ],
    )
    def test_directories_that_only_share_the_start_of_a_name_are_accepted(self, tmp_path, alpha, beta):
        loaded = load_fetched_weights_file(_write(tmp_path, _with_remote_paths(alpha, beta)))

        assert (loaded.weights[ALPHA_ID].remote_path, loaded.weights[BETA_ID].remote_path) == (alpha, beta)

    @pytest.mark.parametrize(
        "bad_key",
        [
            pytest.param("4296FF4B9C249785", id="uppercase"),
            pytest.param("4296ff4b9c24978", id="15-characters"),
            pytest.param("4296ff4b9c2497851", id="17-characters"),
            pytest.param("zzzzzzzzzzzzzzzz", id="non-hex"),
            pytest.param("", id="empty"),
        ],
    )
    def test_rejects_a_key_that_is_not_a_store_id(self, tmp_path, bad_key):
        data = _valid_data()
        data["weights"] = {bad_key: data["weights"][ALPHA_ID]}

        message = _load_error(tmp_path, data)

        assert f"weights[{bad_key}]" in message
        assert "16 lowercase hexadecimal characters" in message

    def test_a_misspelled_field_is_reported_as_unknown_and_as_missing(self, tmp_path):
        data = _valid_data()
        entry = data["weights"][ALPHA_ID]
        entry["bukcet"] = entry.pop("bucket")

        message = _load_error(tmp_path, data)

        assert f"weights[{ALPHA_ID}]" in message
        assert "unknown fields ['bukcet']" in message
        assert "missing fields ['bucket']" in message

    @pytest.mark.parametrize("entry", ["oops", 5, None, ["bucket"]], ids=["string", "integer", "null", "list"])
    def test_rejects_an_entry_that_is_not_an_object(self, tmp_path, entry):
        data = _valid_data()
        data["weights"][ALPHA_ID] = entry

        message = _load_error(tmp_path, data)

        assert f"weights[{ALPHA_ID}]" in message
        assert "object" in message

    def test_a_field_problem_is_reported_before_an_id_mismatch(self, tmp_path):
        # The id is computed from bucket and prefix, so those fields are checked first.
        data = _valid_data()
        data["weights"][ALPHA_ID]["bucket"] = ""

        message = _load_error(tmp_path, data)

        assert f"weights[{ALPHA_ID}].bucket" in message
        assert "computed" not in message

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty-file"),
            pytest.param("{", id="truncated"),
            pytest.param('{"remote_root": "/data", "weights": {},}', id="trailing-comma"),
            pytest.param("remote_root: /data", id="not-json"),
        ],
    )
    def test_rejects_text_that_is_not_json(self, tmp_path, text):
        assert "JSON" in _load_error(tmp_path, text)

    def test_a_key_given_twice_is_rejected_naming_it(self, tmp_path):
        # json keeps the last of two equal keys, so the first store listed under this id would vanish without a word.
        def entry(description: str) -> str:
            return json.dumps({"bucket": "example-bucket", "prefix": "models/alpha/", "description": description})

        text = (
            '{"remote_root": "/data/weights", "weights": '
            f'{{"{ALPHA_ID}": {entry("Alpha, first")}, "{ALPHA_ID}": {entry("Alpha, again")}}}}}'
        )

        message = _load_error(tmp_path, text)

        assert "duplicate" in message
        assert repr(ALPHA_ID) in message

    def test_rejects_bytes_that_are_not_utf8(self, tmp_path):
        path = tmp_path / "fetched_weights.json"
        path.write_bytes(b'{"remote_root": "/d\xff", "weights": {}}')
        with pytest.raises(FetchedWeightsFileError) as excinfo:
            load_fetched_weights_file(path)
        assert str(path) in str(excinfo.value)
        assert "UTF-8" in str(excinfo.value)

    @pytest.mark.parametrize("document", [[], "text", 5, None], ids=["list", "string", "integer", "null"])
    def test_rejects_a_document_that_is_not_an_object(self, tmp_path, document):
        message = _load_error(tmp_path, json.dumps(document))
        assert "top level" in message
        assert "object" in message

    def test_a_missing_file_is_an_error_naming_it(self, tmp_path):
        path = tmp_path / "absent.json"
        with pytest.raises(FetchedWeightsFileError) as excinfo:
            load_fetched_weights_file(path)
        assert str(path) in str(excinfo.value)
        assert "cannot read" in str(excinfo.value)

    def test_a_directory_is_an_error_naming_it(self, tmp_path):
        path = tmp_path / "a_directory.json"
        path.mkdir()
        with pytest.raises(FetchedWeightsFileError) as excinfo:
            load_fetched_weights_file(path)
        assert str(path) in str(excinfo.value)
        assert "cannot read" in str(excinfo.value)

    def test_host_dir_defaults_to_the_store_id(self, tmp_path):
        loaded = load_fetched_weights_file(_write(tmp_path, _valid_data()))

        binding = FetchedWeightBinding(loaded.weights[BETA_ID], loaded.remote_root)

        assert binding.host_dir == f"/data/weights/{BETA_ID}"

    def test_host_dir_uses_remote_path_when_it_is_set(self, tmp_path):
        loaded = load_fetched_weights_file(_write(tmp_path, _valid_data()))

        binding = FetchedWeightBinding(loaded.weights[ALPHA_ID], loaded.remote_root)

        assert binding.host_dir == "/data/weights/alpha/v1"

    @pytest.mark.parametrize(
        ("remote_root", "remote_path", "expected"),
        [
            pytest.param("/data/weights", None, f"/data/weights/{ALPHA_ID}", id="root-without-a-slash"),
            pytest.param("/data/weights/", None, f"/data/weights/{ALPHA_ID}", id="root-with-a-trailing-slash"),
            pytest.param("/", None, f"/{ALPHA_ID}", id="filesystem-root"),
            pytest.param("/data/weights/", "alpha/v1", "/data/weights/alpha/v1", id="trailing-slash-and-remote-path"),
        ],
    )
    def test_host_dir_never_doubles_the_separator(self, remote_root, remote_path, expected):
        entry = FetchedWeightEntry(
            store_id=ALPHA_ID,
            bucket="example-bucket",
            prefix="models/alpha",
            description="Alpha",
            remote_path=remote_path,
        )

        host_dir = FetchedWeightBinding(entry, remote_root).host_dir

        assert host_dir == expected
        assert "//" not in host_dir


class TestFindConfigurationFile:
    NAME = "lookup_example_settings.json"

    @staticmethod
    def _module_path(root: Path) -> Path:
        # The path need not exist: only its ancestors are searched.
        return root / "test" / "utils" / "module.py"

    def test_finds_the_file_in_an_ancestor_configuration_directory(self, tmp_path):
        expected = _touch(tmp_path / "repo" / "configuration" / self.NAME)

        found = metadata_loader.find_configuration_file(self.NAME, start=self._module_path(tmp_path / "repo"))

        assert found == expected
        assert found is not None and found.is_file()

    def test_the_nearest_ancestor_wins(self, tmp_path):
        _touch(tmp_path / "repo" / "configuration" / self.NAME)
        inner = _touch(tmp_path / "repo" / "test" / "configuration" / self.NAME)

        found = metadata_loader.find_configuration_file(self.NAME, start=self._module_path(tmp_path / "repo"))

        assert found == inner

    def test_stops_at_the_nearest_configuration_directory_even_when_it_lacks_the_file(self, tmp_path):
        # A checkout nested in another tree must not pick up that tree's file.
        _touch(tmp_path / "outer" / "configuration" / self.NAME)
        _touch(tmp_path / "outer" / "checkout" / "configuration" / "other.json")

        found = metadata_loader.find_configuration_file(
            self.NAME, start=self._module_path(tmp_path / "outer" / "checkout")
        )

        assert found is None

    def test_a_start_directory_is_searched_too(self, tmp_path):
        expected = _touch(tmp_path / "repo" / "configuration" / self.NAME)

        assert metadata_loader.find_configuration_file(self.NAME, start=tmp_path / "repo") == expected

    def test_a_file_outside_a_configuration_directory_does_not_count(self, tmp_path):
        _touch(tmp_path / "repo" / self.NAME)
        _touch(tmp_path / "repo" / "settings" / self.NAME)

        assert metadata_loader.find_configuration_file(self.NAME, start=self._module_path(tmp_path / "repo")) is None

    def test_returns_none_when_the_name_is_a_directory(self, tmp_path):
        (tmp_path / "repo" / "configuration" / self.NAME).mkdir(parents=True)

        assert metadata_loader.find_configuration_file(self.NAME, start=self._module_path(tmp_path / "repo")) is None

    def test_a_checkout_without_a_configuration_directory_does_not_read_the_enclosing_trees_file(self, tmp_path):
        # A checkout may have no configuration directory at all. Nested in another tree, it must not read that tree's
        # file.
        _touch(tmp_path / "outer" / "configuration" / self.NAME)
        checkout = tmp_path / "outer" / "checkout"
        _touch(checkout / "pyproject.toml")

        assert metadata_loader.find_configuration_file(self.NAME, start=self._module_path(checkout)) is None

    @pytest.mark.skipif(os.geteuid() == 0, reason="the superuser searches every directory")
    def test_an_unsearchable_configuration_directory_is_no_file(self, tmp_path):
        configuration = _touch(tmp_path / "repo" / "configuration" / self.NAME).parent
        configuration.chmod(0o000)
        try:
            found = metadata_loader.find_configuration_file(self.NAME, start=self._module_path(tmp_path / "repo"))
        finally:
            configuration.chmod(0o700)

        assert found is None

    @pytest.mark.parametrize("layout", ["source", "installed"])
    def test_the_default_file_and_the_test_vector_metadata_are_found_in_one_configuration_directory(
        self, tmp_path, monkeypatch, layout
    ):
        # The two lookups walk up from the same module, so they must end in the same configuration directory in the
        # source tree, whose root holds pyproject.toml, and in an installed layout, which has none.
        if layout == "source":
            prefix = tmp_path / "checkout"
            _touch(prefix / "pyproject.toml")
            module = self._module_path(prefix)
        else:
            prefix = tmp_path / "venv"
            module = prefix / "lib" / "python3.12" / "site-packages" / "nkilib_testing" / "module.py"
        (prefix / "configuration" / "test_vector_metadata").mkdir(parents=True)
        expected = _touch(prefix / "configuration" / metadata_loader.FETCHED_WEIGHTS_FILE_NAME)
        monkeypatch.setattr(metadata_loader, "__file__", str(module))

        assert metadata_loader.default_fetched_weights_file() == expected
        assert metadata_loader.default_metadata_dir() == expected.parent / "test_vector_metadata"

    def test_the_default_metadata_file_name(self):
        """Contract pin: the packaging that installs the metadata file and this lookup must agree on its name."""
        assert metadata_loader.FETCHED_WEIGHTS_FILE_NAME == "fetched_weights_private.json"

    def test_the_default_fetched_weights_file_is_found_in_the_configuration_directory(self, tmp_path, monkeypatch):
        expected = _touch(tmp_path / "repo" / "configuration" / metadata_loader.FETCHED_WEIGHTS_FILE_NAME)
        monkeypatch.setattr(metadata_loader, "__file__", str(self._module_path(tmp_path / "repo")))

        assert metadata_loader.default_fetched_weights_file() == expected

    def test_the_default_fetched_weights_file_is_none_when_it_is_not_installed(self, tmp_path, monkeypatch):
        (tmp_path / "repo" / "configuration").mkdir(parents=True)
        monkeypatch.setattr(metadata_loader, "__file__", str(self._module_path(tmp_path / "repo")))

        assert metadata_loader.default_fetched_weights_file() is None


class TestApplyFetchedWeightMarks:
    """Collection binds each selected test that carries the fetch_weight mark to its store, skips it, or leaves the
    reason it cannot run in its stash. It never raises: a reason fails only its own test, when that test is set up."""

    NODEID = "test/kernels/test_example.py::test_kernel[stored]"

    @staticmethod
    def _apply(items, path, *, mode=TraceMode.CompileAndInfer, explicit=True):
        apply_fetched_weight_marks(
            items,
            session_mode=mode,
            explicit_path=path if explicit else None,
            find_default=lambda: path,
        )

    def test_a_marked_test_is_bound_to_the_store_of_its_mark(self, tmp_path):
        path = _write(tmp_path, _valid_data())
        alpha = FakeItem("test/t.py::test_alpha", fetch_weight(id=ALPHA_ID))
        beta = FakeItem("test/t.py::test_beta", fetch_weight(id=BETA_ID))
        plain = FakeItem("test/t.py::test_plain")

        self._apply([alpha, beta, plain], path)

        bound_alpha = alpha.stash[FETCHED_WEIGHT_BINDING_KEY]
        assert bound_alpha == make_binding(
            prefix="models/alpha/", description="Alpha model, tp=8", remote_root="/data/weights", remote_path="alpha/v1"
        )
        assert bound_alpha.host_dir == "/data/weights/alpha/v1"
        assert beta.stash[FETCHED_WEIGHT_BINDING_KEY] == make_binding(
            prefix="models/beta", description="Beta model, tp=4", remote_root="/data/weights"
        )
        assert FETCHED_WEIGHT_BINDING_KEY not in plain.stash
        assert all(FETCHED_WEIGHT_PROBLEM_KEY not in item.stash for item in (alpha, beta, plain))
        assert [item.added for item in (alpha, beta, plain)] == [[], [], []]

    @pytest.mark.parametrize("marked", [False, True], ids=["no-marked-test", "a-marked-test"])
    def test_the_file_is_read_when_a_selected_test_carries_the_mark_and_not_otherwise(
        self, tmp_path, monkeypatch, marked
    ):
        path = _write(tmp_path, _valid_data())
        loaded = record_file_loads(monkeypatch)
        item = FakeItem("test/t.py::test_alpha", fetch_weight(id=ALPHA_ID)) if marked else FakeItem()

        self._apply([item], path)

        assert loaded == ([path] if marked else [])

    def test_a_second_mark_is_a_problem_even_for_the_same_store(self, tmp_path):
        path = _write(tmp_path, _valid_data())
        item = FakeItem(self.NODEID, fetch_weight(id=ALPHA_ID), fetch_weight(id=ALPHA_ID))

        self._apply([item], path)

        message = item.stash[FETCHED_WEIGHT_PROBLEM_KEY]
        assert "2 fetch_weight marks" in message
        assert "at most one weight store" in message
        assert FETCHED_WEIGHT_BINDING_KEY not in item.stash

    @pytest.mark.parametrize(
        ("mark", "fragment"),
        [
            pytest.param(pytest.mark.fetch_weight(ALPHA_ID), "takes only the keyword argument id", id="positional-id"),
            pytest.param(pytest.mark.fetch_weight, "takes only the keyword argument id", id="no-id"),
            pytest.param(
                pytest.mark.fetch_weight(id=ALPHA_ID, version=2),
                "takes only the keyword argument id",
                id="unknown-keyword",
            ),
            pytest.param(pytest.mark.fetch_weight(id="4296FF4B9C249785"), "'4296FF4B9C249785'", id="malformed-id"),
        ],
    )
    def test_a_malformed_mark_is_a_problem(self, tmp_path, mark, fragment):
        path = _write(tmp_path, _valid_data())
        item = FakeItem(self.NODEID, mark)

        self._apply([item], path)

        assert fragment in item.stash[FETCHED_WEIGHT_PROBLEM_KEY]
        assert FETCHED_WEIGHT_BINDING_KEY not in item.stash

    def test_a_marked_test_that_does_not_request_test_manager_is_a_problem(self, tmp_path):
        path = _write(tmp_path, _valid_data())
        item = FakeItem(self.NODEID, fetch_weight(id=ALPHA_ID), fixturenames=["request", "tmp_path"])

        self._apply([item], path)

        assert "test_manager" in item.stash[FETCHED_WEIGHT_PROBLEM_KEY]
        assert FETCHED_WEIGHT_BINDING_KEY not in item.stash

    def test_a_problem_is_not_hidden_by_a_skip_of_the_session(self, tmp_path):
        item = FakeItem(self.NODEID, fetch_weight(id=ALPHA_ID), fetch_weight(id=BETA_ID))

        self._apply([item], tmp_path / "absent.json", mode=TraceMode.Simulator)

        assert "at most one weight store" in item.stash[FETCHED_WEIGHT_PROBLEM_KEY]
        assert item.added == []

    @pytest.mark.parametrize(
        ("mode", "fragment"),
        [
            pytest.param(TraceMode.Simulator, "simulation mode", id="simulation"),
            pytest.param(TraceMode.Debugger, "debugger mode", id="debugger"),
        ],
    )
    def test_a_simulation_or_debugger_session_skips_marked_tests_without_reading_the_file(
        self, tmp_path, mode, fragment
    ):
        marked = FakeItem(self.NODEID, fetch_weight(id=ALPHA_ID))
        plain = FakeItem()

        # The path does not exist: any look at the file would be a problem of the marked test.
        self._apply([marked, plain], tmp_path / "absent.json", mode=mode)

        [reason] = marked.skip_reasons
        assert reason.startswith("fetched weights cannot run in ")
        assert fragment in reason
        assert FETCHED_WEIGHT_BINDING_KEY not in marked.stash
        assert FETCHED_WEIGHT_PROBLEM_KEY not in marked.stash
        assert plain.added == []

    def test_an_explicit_file_that_does_not_exist_is_a_problem_of_every_marked_test(self, tmp_path):
        absent = tmp_path / "absent.json"
        marked = [
            FakeItem("test/t.py::test_a", fetch_weight(id=ALPHA_ID)),
            FakeItem("test/t.py::test_b", fetch_weight(id=BETA_ID)),
        ]
        plain = FakeItem()

        self._apply([*marked, plain], absent, explicit=True)

        for item in marked:
            message = item.stash[FETCHED_WEIGHT_PROBLEM_KEY]
            assert "--fetched-weights-file" in message
            assert str(absent) in message
            assert "does not exist" in message
            assert item.added == []  # a file the user named is never a reason to skip
        assert FETCHED_WEIGHT_PROBLEM_KEY not in plain.stash

    def test_an_absent_default_file_skips_the_marked_tests(self):
        marked = [
            FakeItem("test/t.py::test_a", fetch_weight(id=ALPHA_ID)),
            FakeItem("test/t.py::test_b", fetch_weight(id=BETA_ID)),
        ]
        plain = FakeItem()

        self._apply([*marked, plain], None, explicit=False)

        assert [item.skip_reasons for item in marked] == [["fetched-weight metadata not found"]] * 2
        assert all(FETCHED_WEIGHT_BINDING_KEY not in item.stash for item in marked)
        assert all(FETCHED_WEIGHT_PROBLEM_KEY not in item.stash for item in marked)
        assert plain.added == []

    def test_an_invalid_file_is_a_problem_of_every_marked_test_with_the_loaders_message(self, tmp_path):
        data = _valid_data()
        data["colour"] = "red"
        path = _write(tmp_path, data)
        with pytest.raises(FetchedWeightsFileError) as loader_error:
            load_fetched_weights_file(path)
        marked = [
            FakeItem("test/t.py::test_a", fetch_weight(id=ALPHA_ID)),
            FakeItem("test/t.py::test_b", fetch_weight(id=BETA_ID)),
        ]

        self._apply(marked, path, explicit=False)

        assert [item.stash[FETCHED_WEIGHT_PROBLEM_KEY] for item in marked] == [str(loader_error.value)] * 2
        assert "'colour'" in str(loader_error.value)
        assert all(FETCHED_WEIGHT_BINDING_KEY not in item.stash for item in marked)

    def test_an_unknown_id_is_a_problem_naming_the_id_and_the_file(self, tmp_path):
        unknown = "0123456789abcdef"
        path = _write(tmp_path, _valid_data())
        item = FakeItem(self.NODEID, fetch_weight(id=unknown))

        self._apply([item], path)

        message = item.stash[FETCHED_WEIGHT_PROBLEM_KEY]
        assert unknown in message
        assert str(path) in message
        assert FETCHED_WEIGHT_BINDING_KEY not in item.stash

    def test_a_problem_with_one_test_leaves_the_others_bound(self, tmp_path):
        path = _write(tmp_path, _valid_data())
        two_marks = FakeItem("test/t.py::test_two", fetch_weight(id=ALPHA_ID), fetch_weight(id=BETA_ID))
        unknown = FakeItem("test/t.py::test_unknown", fetch_weight(id="0123456789abcdef"))
        good = FakeItem("test/t.py::test_good", fetch_weight(id=BETA_ID))

        self._apply([two_marks, unknown, good], path)

        assert FETCHED_WEIGHT_PROBLEM_KEY in two_marks.stash
        assert FETCHED_WEIGHT_PROBLEM_KEY in unknown.stash
        assert good.stash[FETCHED_WEIGHT_BINDING_KEY].entry.store_id == BETA_ID
        assert FETCHED_WEIGHT_PROBLEM_KEY not in good.stash


class TestCheckFetchedWeightsFile:
    """The check of the file named with --fetched-weights-file, made once when the session starts."""

    def test_a_valid_file_is_accepted(self, tmp_path):
        check_fetched_weights_file(_write(tmp_path, _valid_data()))

    def test_an_invalid_file_is_a_usage_error_with_the_loaders_message(self, tmp_path):
        data = _valid_data()
        data["colour"] = "red"
        path = _write(tmp_path, data)
        with pytest.raises(FetchedWeightsFileError) as loader_error:
            load_fetched_weights_file(path)

        with pytest.raises(pytest.UsageError) as excinfo:
            check_fetched_weights_file(path)

        assert str(excinfo.value) == str(loader_error.value)

    @pytest.mark.skipif(os.geteuid() == 0, reason="the superuser searches every directory")
    def test_a_file_behind_a_directory_that_cannot_be_searched_is_reported_as_unreadable(self, tmp_path):
        locked = tmp_path / "locked"
        locked.mkdir()
        path = _write(locked, _valid_data())
        locked.chmod(0o000)
        try:
            with pytest.raises(pytest.UsageError) as excinfo:
                check_fetched_weights_file(path)
        finally:
            locked.chmod(0o700)

        message = str(excinfo.value)
        assert message.startswith(f"{path}: cannot read the file: ")
        assert "Permission denied" in message
        assert "does not exist" not in message


LABEL = f"{ALPHA_ID} (Alpha model, tp=8)"
MANIFEST_URL = "s3://example-bucket/models/alpha/manifest.json"


def _valid_manifest() -> dict[str, Any]:
    """Two ranks and two outputs, the first stacked over three layers.

    The files are, in order: rank 0 of w_up, rank 0 of w_scale, rank 1 of w_up, rank 1 of w_scale.
    """
    return manifest_dict(
        [output_dict("w_up", (4, 8), layers=[0, 1, 2]), output_dict("w_scale", (4,), kernel_dtype="float8_e8m0fnu")],
        rank_count=2,
    )


def _manifest_error(data: Any) -> str:
    """Parse a document that must be rejected; return the part of the message after the label."""
    with pytest.raises(FetchedWeightManifestError) as excinfo:
        parse_manifest(data, LABEL)
    message = str(excinfo.value)
    assert message.startswith(f"{LABEL}: "), message
    return message.removeprefix(f"{LABEL}: ")


def _set_top(**changes: Any) -> Mutation:
    """Set top-level fields of the manifest."""

    def mutate(data: dict[str, Any]) -> None:
        data.update(changes)

    return mutate


def _unset_top(name: str) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        del data[name]

    return mutate


def _set_build(**changes: Any) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        data["build"].update(changes)

    return mutate


def _unset_build(name: str) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        del data["build"][name]

    return mutate


def _set_output(index: int, **changes: Any) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        data["outputs"][index].update(changes)

    return mutate


def _unset_output(index: int, name: str) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        del data["outputs"][index][name]

    return mutate


def _replace_output(index: int, value: Any) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        data["outputs"][index] = value

    return mutate


def _set_file(index: int, **changes: Any) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        data["files"][index].update(changes)

    return mutate


def _unset_file(index: int, name: str) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        del data["files"][index][name]

    return mutate


def _replace_file(index: int, value: Any) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        data["files"][index] = value

    return mutate


def _drop_file(index: int) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        del data["files"][index]

    return mutate


def _set_paths(*paths: str) -> Mutation:
    """Give the first files, in order, these paths. The other files keep theirs."""

    def mutate(data: dict[str, Any]) -> None:
        for item, path in zip(data["files"], paths, strict=False):
            item["path"] = path

    return mutate


# (mutation of _valid_manifest(), fragments the message must contain)
REJECTED_MANIFESTS = [
    # tool and schema
    pytest.param(_set_top(tool="other_tool"), ["tool", "'weight_store'", "'other_tool'"], id="wrong-tool"),
    pytest.param(_unset_top("tool"), ["tool", "'weight_store'", "None"], id="missing-tool"),
    pytest.param(_set_top(schema=2), ["schema", "must be 1", "got 2"], id="other-schema"),
    pytest.param(_set_top(schema=0), ["schema", "got 0"], id="schema-zero"),
    pytest.param(_set_top(schema="1"), ["schema", "got '1'"], id="schema-a-string"),
    pytest.param(_set_top(schema=True), ["schema", "got True"], id="schema-a-boolean"),
    pytest.param(_set_top(schema=1.0), ["schema", "got 1.0"], id="schema-a-float"),
    pytest.param(_unset_top("schema"), ["schema", "got None"], id="missing-schema"),
    # build.rank_count
    pytest.param(_unset_top("build"), ["build", "object", "NoneType"], id="missing-build"),
    pytest.param(_set_top(build=[]), ["build", "object", "list"], id="build-not-an-object"),
    pytest.param(_unset_build("rank_count"), ["build.rank_count", "integer >= 1", "None"], id="missing-rank-count"),
    *[
        pytest.param(
            _set_build(rank_count=value), ["build.rank_count", "integer >= 1", repr(value)], id=f"rank-count-{kind}"
        )
        for kind, value in [
            ("zero", 0),
            ("negative", -1),
            ("string", "2"),
            ("float", 2.0),
            ("boolean", True),
            ("null", None),
        ]
    ],
    # outputs
    pytest.param(_unset_top("outputs"), ["outputs", "non-empty list", "NoneType"], id="missing-outputs"),
    pytest.param(_set_top(outputs={}), ["outputs", "non-empty list", "dict"], id="outputs-not-a-list"),
    pytest.param(_set_top(outputs=[]), ["outputs", "non-empty list", "empty"], id="no-outputs"),
    pytest.param(_replace_output(0, "w_up"), ["outputs[0]", "object", "str"], id="output-not-an-object"),
    pytest.param(_unset_output(0, "name"), ["outputs[0].name", "non-empty string", "None"], id="output-name-missing"),
    *[
        pytest.param(
            _set_output(0, name=value), ["outputs[0].name", "non-empty string", repr(value)], id=f"output-name-{kind}"
        )
        for kind, value in [("empty", ""), ("integer", 5), ("null", None), ("list", ["w_up"])]
    ],
    pytest.param(
        _set_output(1, name="w_up"),
        ["outputs[1].name", "duplicate", "'w_up'", "outputs[0]"],
        id="duplicate-output-name",
    ),
    pytest.param(
        _unset_output(0, "storage_shape"),
        ["outputs[0].storage_shape", "list of integers >= 1", "None"],
        id="storage-shape-missing",
    ),
    *[
        pytest.param(
            _set_output(0, storage_shape=value),
            ["outputs[0].storage_shape", "list of integers >= 1", repr(value)],
            id=f"storage-shape-{kind}",
        )
        for kind, value in [
            ("string", "4x8"),
            ("integer", 4),
            ("object", {"rows": 4}),
            ("null", None),
            ("zero-dimension", [0, 8]),
            ("negative-dimension", [4, -8]),
            ("float-dimension", [4.0, 8]),
            ("boolean-dimension", [True, 8]),
            ("string-dimension", ["4", 8]),
        ]
    ],
    *[
        pytest.param(
            _set_output(0, kernel_shape=value),
            ["outputs[0].kernel_shape", "list of integers >= 1", repr(value)],
            id=f"kernel-shape-{kind}",
        )
        for kind, value in [("string", "4x8"), ("zero-dimension", [0])]
    ],
    *[
        pytest.param(
            _set_output(0, kernel_dtype=value),
            ["outputs[0].kernel_dtype", "non-empty string or null", repr(value)],
            id=f"kernel-dtype-{kind}",
        )
        for kind, value in [("integer", 5), ("empty", ""), ("list", ["bfloat16"])]
    ],
    pytest.param(_unset_output(0, "layers"), ["outputs[0].layers", "missing"], id="layers-missing"),
    pytest.param(
        _set_output(0, layers=[0, 1, 1]), ["outputs[0].layers", "duplicate layers", "[0, 1, 1]"], id="layers-duplicate"
    ),
    *[
        pytest.param(
            _set_output(0, layers=value),
            ["outputs[0].layers", "null or a non-empty list of integers >= 0", repr(value)],
            id=f"layers-{kind}",
        )
        for kind, value in [
            ("string", "abc"),
            ("integer", 3),
            ("empty-list", []),
            ("negative-layer", [0, -1]),
            ("boolean-layer", [True]),
            ("float-layer", [1.5]),
            ("string-layer", ["0"]),
        ]
    ],
    # files
    pytest.param(_unset_top("files"), ["files", "list", "NoneType"], id="missing-files"),
    pytest.param(_set_top(files="none"), ["files", "list", "str"], id="files-not-a-list"),
    pytest.param(_replace_file(0, "w_up"), ["files[0]", "object", "str"], id="file-not-an-object"),
    pytest.param(_unset_file(0, "rank"), ["files[0].rank", "integer in [0, 2)", "None"], id="file-rank-missing"),
    *[
        pytest.param(
            _set_file(0, rank=value), ["files[0].rank", "integer in [0, 2)", repr(value)], id=f"file-rank-{kind}"
        )
        for kind, value in [
            ("negative", -1),
            ("past-the-last-rank", 2),
            ("string", "0"),
            ("float", 0.0),
            ("boolean", False),
            ("null", None),
        ]
    ],
    pytest.param(_unset_file(0, "output"), ["files[0].output", "must be a string", "None"], id="file-output-missing"),
    *[
        pytest.param(
            _set_file(0, output=value), ["files[0].output", "must be a string", repr(value)], id=f"file-output-{kind}"
        )
        for kind, value in [("integer", 5), ("null", None), ("list", ["w_up"])]
    ],
    pytest.param(
        _set_file(0, output="w_other"),
        ["files[0].output", "'w_other'", "not one of the outputs", "'w_up'", "'w_scale'"],
        id="file-of-an-unknown-output",
    ),
    pytest.param(_unset_file(0, "path"), ["files[0].path", "must be a string", "None"], id="file-path-missing"),
    *[
        pytest.param(
            _set_file(0, path=value), ["files[0].path", "must be a string", repr(value)], id=f"file-path-{kind}"
        )
        for kind, value in [("integer", 5), ("null", None), ("list", ["rank000/w_up.bin"])]
    ],
    pytest.param(_set_file(0, path=""), ["files[0].path", "must not be empty"], id="file-path-empty"),
    *[
        pytest.param(
            _set_file(0, path=value),
            ["files[0].path", "relative to the store directory", repr(value)],
            id=f"file-path-absolute-{index}",
        )
        for index, value in enumerate(["/abs/w_up.bin", "/", "/rank000/w_up.bin"])
    ],
    *[
        pytest.param(_set_file(0, path=value), ["files[0].path", "'..'", repr(value)], id=f"file-path-dotdot-{index}")
        for index, value in enumerate(["../w_up.bin", "rank000/../../w_up.bin", "rank000/..", ".."])
    ],
    *[
        pytest.param(
            _set_file(0, path=value),
            ["files[0].path", "'.'", repr(value)],
            id=f"file-path-dot-component-{index}",
        )
        for index, value in enumerate(["rank000/./w_up.bin", "."])
    ],
    *[
        pytest.param(
            _set_file(0, path=value),
            ["files[0].path", "empty component", repr(value)],
            id=f"file-path-empty-component-{index}",
        )
        for index, value in enumerate(["rank000//w_up.bin", "rank000/"])
    ],
    *[
        pytest.param(
            _set_file(0, path="rank000/" + fragment),
            ["files[0].path", "letters, digits", repr("rank000/" + fragment)],
            id=f"file-path-unsafe-{index}",
        )
        for index, fragment in enumerate(UNSAFE_FRAGMENTS)
    ],
    pytest.param(_unset_file(0, "bytes"), ["files[0].bytes", "integer >= 0", "None"], id="file-bytes-missing"),
    *[
        pytest.param(
            _set_file(0, bytes=value), ["files[0].bytes", "integer >= 0", repr(value)], id=f"file-bytes-{kind}"
        )
        for kind, value in [
            ("negative", -1),
            ("string", "10"),
            ("float", 1.5),
            ("whole-float", 10.0),
            ("boolean", True),
            ("null", None),
        ]
    ],
    pytest.param(
        _unset_file(0, "sha256"), ["files[0].sha256", "64 lowercase hexadecimal", "None"], id="file-sha256-missing"
    ),
    *[
        pytest.param(
            _set_file(0, sha256=value),
            ["files[0].sha256", "64 lowercase hexadecimal", repr(value)],
            id=f"file-sha256-{kind}",
        )
        for kind, value in [
            ("too-short", "0" * 63),
            ("too-long", "0" * 65),
            ("not-hexadecimal", "g" * 64),
            ("uppercase", "A" * 64),
            ("trailing-newline", "0" * 64 + "\n"),
            ("integer", 5),
        ]
    ],
    # Within one file, the size is checked before the hash, and the hash before the check for a duplicate entry.
    pytest.param(
        _set_file(0, bytes=-1, sha256="not a hash"),
        ["files[0].bytes", "integer >= 0", "-1"],
        id="file-bytes-are-checked-before-sha256",
    ),
    pytest.param(
        _set_file(1, rank=0, output="w_up", sha256="not a hash"),
        ["files[1].sha256", "64 lowercase hexadecimal", "'not a hash'"],
        id="file-sha256-is-checked-before-duplicates",
    ),
    pytest.param(
        _set_file(1, rank=0, output="w_up"),
        ["files[1]", "duplicate", "rank 0", "'w_up'", "files[0]"],
        id="duplicate-file",
    ),
    pytest.param(
        _set_file(3, rank=0, output="w_scale"),
        ["files[3]", "duplicate", "rank 0", "'w_scale'", "files[1]"],
        id="duplicate-file-of-another-rank",
    ),
    # Files 0 and 1 are rank 0 of w_up (192 bytes) and of w_scale (4 bytes).
    pytest.param(
        _set_file(1, path="rank000/w_up.bin"),
        ["files[1].path", "'rank000/w_up.bin'", "files[0]", "192 bytes", "4 bytes"],
        id="duplicate-path-other-size",
    ),
    # Both files are 192 bytes here; file 0 has the hash of zeros and file 1 the hash of ones.
    pytest.param(
        _set_file(1, path="rank000/w_up.bin", bytes=192, sha256="1" * 64),
        ["files[1].path", "'rank000/w_up.bin'", "files[0]", f"sha256 is {'0' * 64}", f"this one's is {'1' * 64}"],
        id="duplicate-path-other-sha256",
    ),
    # The sizes differ as well as the hashes: the size is the problem reported.
    pytest.param(
        _set_file(1, path="rank000/w_up.bin", sha256="1" * 64),
        ["files[1].path", "'rank000/w_up.bin'", "files[0]", "192 bytes", "4 bytes"],
        id="duplicate-path-other-size-and-other-sha256",
    ),
    # The manifest is the file of the store directory that marks the store complete, so no listed file may be it.
    pytest.param(
        _set_file(0, path="manifest.json"),
        ["files[0].path", "'manifest.json'", "the path of the store's manifest"],
        id="file-path-is-the-manifest",
    ),
    pytest.param(
        _set_file(0, path="manifest.json/w_up.bin"),
        ["files[0].path", "'manifest.json/w_up.bin'", "below the path of the store's manifest"],
        id="file-path-is-below-the-manifest",
    ),
    # The rules about where files sit in the store directory come after the checks of the fields of the entry.
    pytest.param(
        _set_file(0, path="manifest.json", sha256="not a hash"),
        ["files[0].sha256", "64 lowercase hexadecimal", "'not a hash'"],
        id="file-sha256-is-checked-before-the-manifest-path",
    ),
    pytest.param(
        _set_file(1, rank=0, output="w_up", path="manifest.json"),
        ["files[1]", "duplicate", "rank 0", "'w_up'", "files[0]"],
        id="duplicate-file-is-checked-before-the-manifest-path",
    ),
    # A path cannot be both a file and a directory, so no listed path is the directory of another.
    pytest.param(
        _set_paths("rank000", "rank000/w.bin"),
        ["files[1].path", "'rank000/w.bin'", "inside 'rank000'", "files[0]", "both a file and a directory"],
        id="file-path-inside-the-path-of-an-earlier-file",
    ),
    pytest.param(
        _set_paths("rank000/w.bin", "rank000"),
        ["files[1].path", "'rank000'", "a directory of 'rank000/w.bin'", "files[0]", "both a file and a directory"],
        id="file-path-is-a-directory-of-the-path-of-an-earlier-file",
    ),
    pytest.param(
        _set_paths("a", "x/y", "a/b/c/d"),
        ["files[2].path", "'a/b/c/d'", "inside 'a'", "files[0]"],
        id="file-path-several-levels-inside-the-path-of-an-earlier-file",
    ),
    pytest.param(
        _set_paths("a/b/c/d", "x/y", "a"),
        ["files[2].path", "'a'", "a directory of 'a/b/c/d'", "files[0]"],
        id="file-path-is-several-levels-above-the-path-of-an-earlier-file",
    ),
    pytest.param(_drop_file(3), ["files", "no entry for 1 of 4", "(1, 'w_scale')"], id="missing-file"),
    pytest.param(_drop_file(0), ["files", "no entry for 1 of 4", "(0, 'w_up')"], id="missing-first-file"),
    pytest.param(
        _set_top(files=[]),
        ["files", "no entry for 4 of 4", "(0, 'w_up')", "(0, 'w_scale')", "(1, 'w_up')", "(1, 'w_scale')"],
        id="no-files",
    ),
]


class TestParseManifest:
    def test_a_single_rank_store(self):
        data = manifest_dict(
            [output_dict("w_gate", (4, 8)), output_dict("w_up", (4, 8), kernel_dtype="float32")],
            file_bytes=lambda rank, name: {"w_gate": 1000, "w_up": 2000}[name],
        )

        manifest = parse_manifest(data, LABEL)

        assert isinstance(manifest, StoreManifest)
        assert manifest.rank_count == 1
        assert manifest.outputs == (
            ManifestOutput(name="w_gate", kernel_dtype="bfloat16", kernel_shape=(4, 8), layers=None),
            ManifestOutput(name="w_up", kernel_dtype="float32", kernel_shape=(4, 8), layers=None),
        )
        assert [output.argument_shape for output in manifest.outputs] == [(4, 8), (4, 8)]
        assert dict(manifest.files) == {
            (0, "w_gate"): ManifestFile(
                rank=0, output="w_gate", path="rank000/w_gate.bin", bytes=1000, sha256="0" * 64
            ),
            (0, "w_up"): ManifestFile(rank=0, output="w_up", path="rank000/w_up.bin", bytes=2000, sha256="0" * 64),
        }

    def test_a_stacked_output_has_the_layer_count_in_front_of_its_shape(self):
        data = manifest_dict([output_dict("w_up", (4, 8), layers=[0, 1, 6])])

        (output,) = parse_manifest(data, LABEL).outputs

        assert output.layers == (0, 1, 6)
        assert output.kernel_shape == (4, 8)
        assert output.argument_shape == (3, 4, 8)

    def test_a_scalar_output_has_an_empty_shape(self):
        data = manifest_dict([output_dict("s", (), kernel_dtype="float32"), output_dict("t", (), layers=[0, 1])])

        scalar, stacked = parse_manifest(data, LABEL).outputs

        assert scalar.argument_shape == ()
        assert stacked.argument_shape == (2,)

    def test_the_kernel_shape_defaults_to_the_storage_shape(self):
        omitted = output_dict("w_omitted", (4, 8))
        del omitted["kernel_shape"]
        null = output_dict("w_null", (2, 6), kernel_shape=None)
        stacked = output_dict("w_stacked", (3,), layers=[0, 1])

        outputs = parse_manifest(manifest_dict([omitted, null, stacked]), LABEL).outputs

        assert [output.kernel_shape for output in outputs] == [(4, 8), (2, 6), (3,)]
        assert [output.argument_shape for output in outputs] == [(4, 8), (2, 6), (2, 3)]

    def test_a_declared_kernel_shape_replaces_the_storage_shape(self):
        # The kernel reads each group of 4 stored 1-byte codes as one 4-byte element, so the last axis shrinks from
        # 16 to 4.
        packed = output_dict("w_codes", (4, 16), kernel_dtype="float8_e4m3fn_x4", kernel_shape=(4, 4))
        stacked = output_dict("w_more", (4, 16), kernel_dtype="float8_e4m3fn_x4", kernel_shape=(4, 4), layers=[0, 1])

        codes, more = parse_manifest(manifest_dict([packed, stacked]), LABEL).outputs

        assert codes == ManifestOutput("w_codes", "float8_e4m3fn_x4", (4, 4), None)
        assert codes.argument_shape == (4, 4)
        assert more.argument_shape == (2, 4, 4)

    @pytest.mark.parametrize(
        "dropped_keys",
        [(), ("kernel_dtype",), ("kernel_dtype", "kernel_shape")],
        ids=["null", "no-kernel_dtype-key", "no-kernel-reading-keys"],
    )
    def test_a_missing_kernel_dtype_is_accepted_as_none(self, dropped_keys):
        record = output_dict("w", (2, 3), kernel_dtype=None)
        for key in dropped_keys:
            del record[key]

        (output,) = parse_manifest(manifest_dict([record]), LABEL).outputs

        assert output == ManifestOutput(name="w", kernel_dtype=None, kernel_shape=(2, 3), layers=None)

    def test_files_are_keyed_by_rank_and_output(self):
        data = manifest_dict(
            [output_dict("w_a"), output_dict("w_b")],
            rank_count=3,
            # Every (rank, output) pair has a size of its own, so an entry listed under the wrong key shows.
            file_bytes=lambda rank, name: (1000 if name == "w_a" else 2000) + rank,
        )

        manifest = parse_manifest(data, LABEL)

        assert manifest.rank_count == 3
        assert set(manifest.files) == {(rank, name) for rank in range(3) for name in ("w_a", "w_b")}
        for (rank, name), entry in manifest.files.items():
            assert (entry.rank, entry.output) == (rank, name)
        assert manifest.files[(2, "w_b")] == ManifestFile(
            rank=2, output="w_b", path="rank002/w_b.bin", bytes=2002, sha256="0" * 64
        )
        assert manifest.files[(1, "w_a")].bytes == 1001

    def test_each_file_carries_its_sha256(self):
        def sha256_of(rank: int, name: str) -> str:
            return hashlib.sha256(f"{rank}/{name}".encode()).hexdigest()

        # Every (rank, output) pair has a hash of its own, so a hash taken from the wrong entry shows.
        data = manifest_dict([output_dict("w_a"), output_dict("w_b")], rank_count=3, sha256=sha256_of)

        manifest = parse_manifest(data, LABEL)

        assert {key: entry.sha256 for key, entry in manifest.files.items()} == {
            (rank, name): sha256_of(rank, name) for rank in range(3) for name in ("w_a", "w_b")
        }

    def test_paths_come_from_the_manifest_and_are_not_derived_from_names(self):
        data = manifest_dict([output_dict("w")], rank_count=2, path=lambda rank, name: f"r{rank}/{name}-file.bin")

        manifest = parse_manifest(data, LABEL)

        assert manifest.files[(0, "w")].path == "r0/w-file.bin"
        assert manifest.files[(1, "w")].path == "r1/w-file.bin"

    def test_every_documented_path_character_is_accepted(self):
        data = manifest_dict([output_dict("w")], path=lambda rank, name: "Rank_0-a/W.up-1_v2/.hidden.bin")

        assert parse_manifest(data, LABEL).files[(0, "w")].path == "Rank_0-a/W.up-1_v2/.hidden.bin"

    def test_a_path_listed_twice_with_one_size_and_one_hash_is_accepted(self):
        data = manifest_dict(
            [output_dict("w_a"), output_dict("w_b")],
            path=lambda rank, name: "shared.bin",
            file_bytes=lambda rank, name: 100,
            sha256=lambda rank, name: "ab" * 32,
        )

        files = parse_manifest(data, LABEL).files

        assert set(files) == {(0, "w_a"), (0, "w_b")}
        for entry in files.values():
            assert (entry.path, entry.bytes, entry.sha256) == ("shared.bin", 100, "ab" * 32)

    @pytest.mark.parametrize("path", ["rank000/manifest.json", "manifest.json.bak", "xmanifest.json"])
    def test_a_path_that_only_resembles_the_name_of_the_manifest_is_accepted(self, path):
        data = manifest_dict([output_dict("w")], path=lambda rank, name: path)

        assert parse_manifest(data, LABEL).files[(0, "w")].path == path

    @pytest.mark.parametrize("reverse", [False, True], ids=["in-order", "reversed"])
    def test_paths_that_only_share_the_start_of_a_name_are_accepted(self, reverse):
        # In one order the later path extends the name of the earlier one (a/b, a/bc), in the other the earlier extends
        # the later one's. Neither is a directory of the other.
        paths = ("a/b", "a/bc", "a/c/d")
        ordered = paths[::-1] if reverse else paths
        data = _valid_manifest()
        _set_paths(*ordered)(data)

        listed = [entry.path for entry in parse_manifest(data, LABEL).files.values()]

        assert listed[: len(ordered)] == list(ordered)

    @pytest.mark.timeout(30)
    def test_a_manifest_of_fifty_thousand_files_is_parsed_in_good_time(self):
        # A store of a hundred ranks and hundreds of outputs lists tens of thousands of files. The rules about where the
        # files sit in the store directory must not compare every pair of them.
        outputs = [output_dict(f"w{index}") for index in range(500)]
        data = manifest_dict(outputs, rank_count=100, file_bytes=lambda rank, name: 12)

        assert len(parse_manifest(data, LABEL).files) == 50_000

    def test_a_zero_byte_file_is_valid(self):
        data = manifest_dict([output_dict("w")], file_bytes=lambda rank, name: 0)
        assert parse_manifest(data, LABEL).files[(0, "w")].bytes == 0

    def test_the_order_of_the_files_does_not_matter(self):
        shuffled = _valid_manifest()
        shuffled["files"].reverse()

        assert parse_manifest(shuffled, LABEL) == parse_manifest(_valid_manifest(), LABEL)

    def test_fields_the_framework_does_not_read_are_ignored(self):
        data = _valid_manifest()
        data["extra"] = {"anything": [1, 2]}
        data["build"]["new_field"] = "x"
        data["outputs"][0]["new_field"] = "x"
        data["files"][0]["modified"] = 5

        assert parse_manifest(data, LABEL) == parse_manifest(_valid_manifest(), LABEL)

    def test_the_rejection_table_starts_from_a_valid_manifest(self):
        manifest = parse_manifest(_valid_manifest(), LABEL)
        assert manifest.rank_count == 2
        assert [output.argument_shape for output in manifest.outputs] == [(3, 4, 8), (4,)]
        assert len(manifest.files) == 4

    def test_the_parsed_manifest_is_immutable(self):
        manifest: Any = parse_manifest(_valid_manifest(), LABEL)
        with pytest.raises(dataclasses.FrozenInstanceError):
            manifest.rank_count = 4
        with pytest.raises(dataclasses.FrozenInstanceError):
            manifest.outputs[0].kernel_dtype = "float32"
        with pytest.raises(dataclasses.FrozenInstanceError):
            manifest.files[(0, "w_up")].path = "elsewhere"
        with pytest.raises(TypeError):
            manifest.files[(0, "w_other")] = manifest.files[(0, "w_up")]
        assert isinstance(manifest.outputs, tuple)

    def test_the_parsed_manifest_does_not_share_state_with_the_document(self):
        data = _valid_manifest()
        manifest = parse_manifest(data, LABEL)

        data["outputs"][0]["layers"].append(9)
        data["outputs"][0]["storage_shape"].append(9)
        data["files"][0]["path"] = "changed"

        assert manifest == parse_manifest(_valid_manifest(), LABEL)

    @pytest.mark.parametrize("document", [[], "text", 5, None], ids=["list", "string", "integer", "null"])
    def test_rejects_a_document_that_is_not_an_object(self, document):
        message = _manifest_error(document)

        assert "manifest" in message
        assert "JSON object" in message
        assert type(document).__name__ in message

    @pytest.mark.parametrize("mutation, fragments", REJECTED_MANIFESTS)
    def test_rejects_an_invalid_manifest_naming_the_label_and_the_field(self, mutation, fragments):
        data = _valid_manifest()
        mutation(data)

        message = _manifest_error(data)

        for fragment in fragments:
            assert fragment in message

    def test_every_message_starts_with_the_label_it_was_given(self):
        with pytest.raises(FetchedWeightManifestError) as excinfo:
            parse_manifest({}, "custom label")
        assert str(excinfo.value).startswith("custom label: ")

    def test_many_missing_files_are_counted_and_only_the_first_ten_are_listed(self):
        data = manifest_dict([output_dict("w0"), output_dict("w1"), output_dict("w2")], rank_count=8)
        data["files"] = []

        message = _manifest_error(data)

        assert "no entry for 24 of 24" in message
        # The pairs are listed rank by rank; the tenth is the first output of rank 3.
        assert "(0, 'w0')" in message
        assert "(3, 'w0')" in message
        assert "(3, 'w1')" not in message
        assert "14 more" in message

    @pytest.mark.timeout(30)
    def test_a_huge_rank_count_is_reported_without_walking_every_rank(self):
        data = manifest_dict([output_dict("w")])
        data["build"]["rank_count"] = 10**15

        message = _manifest_error(data)

        assert f"no entry for {10**15 - 1} of {10**15}" in message
        assert "(1, 'w')" in message

    def test_a_problem_with_an_output_is_reported_before_a_problem_with_a_file(self):
        data = _valid_manifest()
        _set_output(0, storage_shape=[0])(data)
        _set_file(0, bytes=-1)(data)

        assert "outputs[0].storage_shape" in _manifest_error(data)


class _RecordingCollector(NoopMetricsCollector):
    """Keeps the timers it is given."""

    def __init__(self) -> None:
        self.timers: list[tuple[str, float]] = []

    def record_timer(self, name: str, duration_seconds: float) -> None:
        self.timers.append((name, duration_seconds))


class _FakeClock:
    """Stands in for the ``time`` module of the metrics collector; a test moves it by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def time(self) -> float:
        return self.now


class TestResolveStoreRecord:
    @staticmethod
    def _resolve(client, binding=None, collector=None) -> FetchedWeightRecord:
        return resolve_store_record(
            binding if binding is not None else make_binding(),
            collector if collector is not None else _RecordingCollector(),
            client,
        )

    @pytest.mark.parametrize(
        ("prefix", "key"),
        [
            pytest.param("models/alpha", "models/alpha/manifest.json", id="plain"),
            pytest.param("models/alpha/", "models/alpha/manifest.json", id="trailing-slash"),
            pytest.param("/models/alpha", "models/alpha/manifest.json", id="leading-slash"),
            pytest.param("///models/alpha///", "models/alpha/manifest.json", id="many-slashes-around"),
            pytest.param("/a//b/c/", "a//b/c/manifest.json", id="slashes-inside-are-kept"),
            pytest.param("", "manifest.json", id="bucket-root"),
            pytest.param("//", "manifest.json", id="only-slashes-name-the-bucket-root"),
        ],
    )
    def test_the_manifest_is_read_at_the_key_below_the_prefix_without_its_outer_slashes(self, prefix, key):
        client = fake_s3_client(manifest_dict())

        self._resolve(client, make_binding(prefix=prefix))

        client.get_object.assert_called_once_with(Bucket="example-bucket", Key=key)

    def test_the_record_names_the_store_and_carries_the_parsed_manifest(self):
        data = manifest_dict([output_dict("w_up", (4, 8), layers=[0, 1])], rank_count=2)

        record = self._resolve(fake_s3_client(data), make_binding(remote_root="/mnt/store/", remote_path="alpha/v1"))

        assert isinstance(record, FetchedWeightRecord)
        assert record.store_id == ALPHA_ID
        assert record.description == "Alpha model, tp=8"
        assert record.label == LABEL
        assert record.host_dir == "/mnt/store/alpha/v1", "the directory of the binding, built from its root and path"
        assert record.manifest == parse_manifest(data, LABEL)
        assert record.manifest.rank_count == 2

    def test_a_later_resolve_of_the_store_reuses_the_manifest_whatever_slashes_the_prefix_has(self):
        client = fake_s3_client(manifest_dict())
        first = self._resolve(client)

        for prefix in ["models/alpha", "models/alpha/", "/models/alpha/"]:
            # No client is given: a new request would need the default one, which the autouse fixture refuses to create.
            again = resolve_store_record(make_binding(prefix=prefix), _RecordingCollector())

            assert again == first
            assert again.manifest is first.manifest
        assert client.get_object.call_count == 1

    def test_different_stores_are_cached_separately(self):
        alpha_client = fake_s3_client(manifest_dict([output_dict("w_alpha")]))
        beta_client = fake_s3_client(manifest_dict([output_dict("w_beta")]))
        alpha = make_binding(prefix="models/alpha")
        beta = make_binding(prefix="models/beta", description="Beta model, tp=4")

        first_alpha = self._resolve(alpha_client, alpha)
        first_beta = self._resolve(beta_client, beta)
        again_alpha = self._resolve(alpha_client, alpha)
        again_beta = self._resolve(beta_client, beta)

        assert alpha_client.get_object.call_args.kwargs == {
            "Bucket": "example-bucket",
            "Key": "models/alpha/manifest.json",
        }
        assert beta_client.get_object.call_args.kwargs == {
            "Bucket": "example-bucket",
            "Key": "models/beta/manifest.json",
        }
        assert alpha_client.get_object.call_count == 1
        assert beta_client.get_object.call_count == 1
        assert [o.name for o in first_alpha.manifest.outputs] == ["w_alpha"]
        assert [o.name for o in first_beta.manifest.outputs] == ["w_beta"]
        assert again_alpha == first_alpha
        assert again_beta == first_beta
        assert first_beta.store_id == BETA_ID

    def test_the_same_prefix_in_another_bucket_is_another_store(self):
        one = fake_s3_client(manifest_dict([output_dict("w_one")]))
        two = fake_s3_client(manifest_dict([output_dict("w_two")]))

        record_one = self._resolve(one, make_binding(bucket="bucket-one"))
        record_two = self._resolve(two, make_binding(bucket="bucket-two"))

        assert one.get_object.call_args.kwargs["Bucket"] == "bucket-one"
        assert two.get_object.call_args.kwargs["Bucket"] == "bucket-two"
        assert record_one.store_id != record_two.store_id
        assert [o.name for o in record_one.manifest.outputs] == ["w_one"]
        assert [o.name for o in record_two.manifest.outputs] == ["w_two"]

    def test_clearing_the_cache_forces_a_new_download_whose_manifest_replaces_the_old_one(self):
        client = MagicMock()
        client.get_object.side_effect = [
            s3_object(manifest_dict([output_dict("w_old")])),
            s3_object(manifest_dict([output_dict("w_new")])),
        ]

        before = self._resolve(client)
        assert self._resolve(client) == before, "served from the cache"
        clear_manifest_cache()
        after = self._resolve(client)

        assert [o.name for o in before.manifest.outputs] == ["w_old"]
        assert [o.name for o in after.manifest.outputs] == ["w_new"]
        assert client.get_object.call_count == 2

    @staticmethod
    def _serve_from_default_client(monkeypatch, client) -> list[str | None]:
        """Make ``client`` the default S3 client; return the list that receives the profile of each request for it.

        A request for the default credentials names no profile, which the list records as ``None``.
        """
        profiles: list[str | None] = []

        def default_client(profile: str | None = None):
            profiles.append(profile)
            return client, MagicMock(name="session")

        monkeypatch.setattr(fetched_weights, "get_s3_client_and_session", default_client)
        return profiles

    def test_the_default_client_comes_from_get_s3_client_and_session(self, monkeypatch):
        client = fake_s3_client(manifest_dict())
        profiles = self._serve_from_default_client(monkeypatch, client)

        record = resolve_store_record(make_binding(), _RecordingCollector())

        assert profiles == [None], "the default credentials, with no profile"
        client.get_object.assert_called_once_with(Bucket="example-bucket", Key="models/alpha/manifest.json")
        assert record.store_id == ALPHA_ID

    def test_the_manifest_is_read_with_the_aws_profile_of_the_session(self, monkeypatch):
        client = fake_s3_client(manifest_dict())
        profiles = self._serve_from_default_client(monkeypatch, client)

        record = resolve_store_record(make_binding(), _RecordingCollector(), profile="example-profile")

        assert profiles == ["example-profile"]
        client.get_object.assert_called_once_with(Bucket="example-bucket", Key="models/alpha/manifest.json")
        assert record.store_id == ALPHA_ID

    def test_the_manifest_timer_covers_the_download_and_is_recorded_on_every_call(self, monkeypatch):
        clock = _FakeClock()
        monkeypatch.setattr(metrics_collector, "time", clock)

        def get_object(**kwargs: Any):
            clock.now += 2.5
            return s3_object(manifest_dict())

        client = MagicMock()
        client.get_object.side_effect = get_object
        collector = _RecordingCollector()

        self._resolve(client, collector=collector)  # downloads
        self._resolve(client, collector=collector)  # served from the cache

        assert client.get_object.call_count == 1
        assert collector.timers == [
            (MetricName.FETCHED_WEIGHT_MANIFEST_TIME, 2.5),
            (MetricName.FETCHED_WEIGHT_MANIFEST_TIME, 0.0),
        ]

    def test_a_failed_resolve_still_records_the_manifest_timer(self):
        collector = _RecordingCollector()

        with pytest.raises(FetchedWeightManifestError):
            self._resolve(fake_s3_client(Exception("NoSuchKey")), collector=collector)

        assert [name for name, _ in collector.timers] == [MetricName.FETCHED_WEIGHT_MANIFEST_TIME]

    def test_an_s3_error_names_the_store_and_the_manifest_url(self):
        original = Exception("NoSuchKey: The specified key does not exist")

        with pytest.raises(FetchedWeightManifestError) as excinfo:
            self._resolve(fake_s3_client(original))

        message = str(excinfo.value)
        assert message == f"{LABEL}: cannot read {MANIFEST_URL}: {original}"
        assert excinfo.value.__cause__ is original

    def test_the_url_in_an_error_has_no_prefix_for_a_bucket_root_store(self):
        with pytest.raises(FetchedWeightManifestError) as excinfo:
            self._resolve(fake_s3_client(Exception("denied")), make_binding(prefix=""))

        assert "cannot read s3://example-bucket/manifest.json: denied" in str(excinfo.value)

    def test_a_failure_to_create_the_default_client_is_reported_like_an_s3_error(self, monkeypatch):
        def no_credentials(*args: Any, **kwargs: Any):
            raise RuntimeError("Unable to locate credentials")

        monkeypatch.setattr(fetched_weights, "get_s3_client_and_session", no_credentials)

        with pytest.raises(FetchedWeightManifestError) as excinfo:
            resolve_store_record(make_binding(), _RecordingCollector())

        assert str(excinfo.value).startswith(f"{LABEL}: cannot read {MANIFEST_URL}: ")
        assert "Unable to locate credentials" in str(excinfo.value)

    def test_an_interrupt_is_not_turned_into_a_manifest_error(self):
        with pytest.raises(KeyboardInterrupt):
            self._resolve(fake_s3_client(KeyboardInterrupt()))

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(ResponseStreamingError(error="Connection broken"), id="body-cut-by-the-connection"),
            pytest.param(IncompleteReadError(actual_bytes=10, expected_bytes=100), id="body-cut-short"),
            pytest.param(Urllib3SSLError("bad record MAC"), id="tls-session-broken-while-the-body-streams"),
            pytest.param(ReadTimeoutError(endpoint_url=MANIFEST_URL), id="body-stops-arriving"),
            pytest.param(ConnectionResetError("Connection reset by peer"), id="connection-reset"),
        ],
    )
    def test_a_failure_while_the_body_streams_is_requested_again(self, sleeps, error):
        # The SDK returns once the response headers arrive, so it does not retry a failure while the body streams.
        client = streaming_s3_client(error, manifest_dict())

        record = self._resolve(client)

        assert record.manifest.rank_count == 1
        assert client.get_object.call_count == 2, "a new request, not a second read of the first response"
        assert [body.closed for body in client.bodies] == [True, True]
        assert len(sleeps) == 1 and 0 < sleeps[0] <= 2, f"one short pause between the attempts, got {sleeps}"

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                BotocoreSSLError(endpoint_url=MANIFEST_URL, error="handshake failure"), id="tls-handshake-fails"
            ),
            pytest.param(ProxyConnectionError(proxy_url="http://proxy.example:3128"), id="proxy-unreachable"),
            pytest.param(EndpointConnectionError(endpoint_url=MANIFEST_URL), id="endpoint-unreachable"),
            pytest.param(ConnectTimeoutError(endpoint_url=MANIFEST_URL), id="connection-times-out"),
            pytest.param(ReadTimeoutError(endpoint_url=MANIFEST_URL), id="response-never-starts"),
            pytest.param(ConnectionClosedError(endpoint_url=MANIFEST_URL), id="connection-closed-before-the-response"),
        ],
    )
    def test_a_failed_request_is_final_because_the_sdk_has_retried_it(self, sleeps, error):
        # The SDK client retries these errors itself, so a further request would only multiply its attempts.
        client = fake_s3_client(error)

        with pytest.raises(FetchedWeightManifestError) as excinfo:
            self._resolve(client)

        assert str(excinfo.value) == f"{LABEL}: cannot read {MANIFEST_URL}: {error}"
        assert excinfo.value.__cause__ is error
        assert client.get_object.call_count == 1
        assert sleeps == []

    def test_a_download_that_keeps_failing_is_given_up_after_three_attempts(self, sleeps):
        timeout = ReadTimeoutError(endpoint_url=MANIFEST_URL)
        client = streaming_s3_client(timeout)

        with pytest.raises(FetchedWeightManifestError) as excinfo:
            self._resolve(client)

        assert str(excinfo.value) == f"{LABEL}: cannot read {MANIFEST_URL}: {timeout}"
        assert excinfo.value.__cause__ is timeout
        assert client.get_object.call_count == 3
        assert all(body.closed for body in client.bodies)
        assert len(sleeps) == 2 and all(0 < pause <= 2 for pause in sleeps), f"short pauses between attempts: {sleeps}"

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(NoCredentialsError(), id="no-credentials"),
            pytest.param(ParamValidationError(report="Invalid bucket name"), id="request-the-sdk-rejects"),
            pytest.param(TypeError("a bug in the caller"), id="programming-error"),
        ],
    )
    def test_a_failure_that_another_request_would_repeat_is_not_retried(self, sleeps, error):
        client = fake_s3_client(error)

        with pytest.raises(FetchedWeightManifestError) as excinfo:
            self._resolve(client)

        assert str(excinfo.value) == f"{LABEL}: cannot read {MANIFEST_URL}: {error}"
        assert excinfo.value.__cause__ is error
        assert client.get_object.call_count == 1
        assert sleeps == []

    def test_an_error_response_from_s3_is_not_retried(self, sleeps):
        denied = s3_error("AccessDenied", "Access Denied")
        client = fake_s3_client(denied)

        with pytest.raises(FetchedWeightManifestError) as excinfo:
            self._resolve(client)

        assert str(excinfo.value) == f"{LABEL}: cannot read {MANIFEST_URL}: {denied}"
        assert excinfo.value.__cause__ is denied
        assert client.get_object.call_count == 1
        assert sleeps == []

    def test_an_s3_failure_is_not_cached(self):
        client = fake_s3_client(s3_error("SlowDown", "Please reduce your request rate"))
        with pytest.raises(FetchedWeightManifestError):
            self._resolve(client)

        client.get_object.side_effect = None
        client.get_object.return_value = s3_object(manifest_dict())
        record = self._resolve(client)

        assert client.get_object.call_count == 2
        assert record.manifest.rank_count == 1
        self._resolve(client)
        assert client.get_object.call_count == 2, "the success is cached"

    @pytest.mark.parametrize(
        "body, fragment",
        [
            pytest.param(b"{", "not valid JSON", id="truncated"),
            pytest.param(b"\xff\xfe\x00", "not valid UTF-8", id="not-utf8"),
            pytest.param(json.dumps({**manifest_dict(), "tool": "other_tool"}).encode(), "tool", id="foreign-tool"),
        ],
    )
    def test_an_invalid_manifest_names_the_store_and_the_url_and_is_not_cached(self, body, fragment):
        client = fake_s3_client(body)

        with pytest.raises(FetchedWeightManifestError) as excinfo:
            self._resolve(client)

        message = str(excinfo.value)
        assert message.startswith(f"{LABEL}: {MANIFEST_URL}: ")
        assert fragment in message

        client.get_object.return_value = s3_object(manifest_dict())
        self._resolve(client)
        assert client.get_object.call_count == 2, "the failure was not cached"


class TestFetchedWeightMetricNames:
    @pytest.mark.parametrize(
        "constant, value",
        [
            pytest.param("FETCHED_WEIGHT_MANIFEST_TIME", "FetchedWeightManifestTime", id="manifest-time"),
            pytest.param("FETCHED_WEIGHT_PRESENCE_CHECK_TIME", "FetchedWeightPresenceCheckTime", id="presence-time"),
            pytest.param("FETCHED_WEIGHT_HOST_ROTATION_COUNT", "FetchedWeightHostRotationCount", id="rotation-count"),
            pytest.param("FETCHED_WEIGHT_ID", "FetchedWeightId", id="store-id"),
        ],
    )
    def test_the_metric_has_its_documented_name(self, constant, value):
        assert getattr(MetricName, constant) == value

    def test_no_other_metric_uses_one_of_these_names(self):
        names = [value for key, value in vars(MetricName).items() if key.isupper() and isinstance(value, str)]
        for constant in (
            "FETCHED_WEIGHT_MANIFEST_TIME",
            "FETCHED_WEIGHT_PRESENCE_CHECK_TIME",
            "FETCHED_WEIGHT_HOST_ROTATION_COUNT",
            "FETCHED_WEIGHT_ID",
        ):
            assert names.count(getattr(MetricName, constant)) == 1


def _bf16(*shape: int) -> np.ndarray:
    return stand_in(ml_dtypes.bfloat16, shape)


def _contract_error(record: FetchedWeightRecord, kernel_input: Any, rank_count: int = 1) -> str:
    with pytest.raises(FetchedWeightContractError) as excinfo:
        check_contract(record, kernel_input, rank_count)
    return str(excinfo.value)


def _split_contract_error(message: str) -> tuple[str, list[str]]:
    """Split a contract error into its first line and the problems listed under it."""
    header, *problems = message.split("\n  - ")
    return header, problems


# Each case is one violation: (manifest outputs, kernel input, test rank count, sizes of the store's files,
# fragments of the one problem). The stores have one rank, except where the rank count is the violation. A size of
# None leaves the files the size the fake manifest gives them, which is the size of the kernel's reading.
VIOLATIONS = [
    pytest.param(
        [output_dict("w", (4, 8))],
        {"w": np.zeros((4, 8), np.float32)},
        1,
        None,
        ["argument 'w'", "dtype float32", "kernel_dtype is bfloat16"],
        id="dtype",
    ),
    pytest.param(
        [output_dict("w", (4, 8))],
        {"w": _bf16(4, 9)},
        1,
        None,
        ["argument 'w'", "shape (4, 9)", "store needs (4, 8)"],
        id="shape",
    ),
    pytest.param(
        [output_dict("w", (4, 8))],
        {"w": _bf16(4, 8, 1)},
        1,
        None,
        ["argument 'w'", "shape (4, 8, 1)", "store needs (4, 8)"],
        id="extra-dimension",
    ),
    pytest.param(
        [output_dict("w", (4, 8), layers=[0, 1, 2])],
        {"w": _bf16(4, 8)},
        1,
        None,
        ["argument 'w'", "shape (4, 8)", "3 layers of (4, 8)", "needs (3, 4, 8)"],
        id="stack-without-the-layer-axis",
    ),
    pytest.param(
        [output_dict("w", (4, 8), layers=[0, 1, 2])],
        {"w": _bf16(2, 4, 8)},
        1,
        None,
        ["argument 'w'", "shape (2, 4, 8)", "3 layers of (4, 8)", "needs (3, 4, 8)"],
        id="stack-with-the-wrong-layer-count",
    ),
    pytest.param(
        [output_dict("w", (4, 8))],
        {"w": [[0.0] * 8] * 4},
        1,
        None,
        ["argument 'w'", "is a list", "not a numpy array"],
        id="not-an-array",
    ),
    pytest.param(
        [output_dict("w")],
        {"w.must_alias_input": _bf16(2, 3)},
        1,
        None,
        ["store output 'w'", "'w.must_alias_input'", "kernel writes into"],
        id="aliased",
    ),
    pytest.param(
        [output_dict("w_up")],
        {"x": _bf16(2, 3), "w_up_proj": _bf16(2, 3)},
        1,
        None,
        ["store output 'w_up'", "matches no kernel argument", "['x', 'w_up_proj']"],
        id="unmatched-output",
    ),
    pytest.param(
        [output_dict("w", kernel_dtype=None)],
        {"w": _bf16(2, 3)},
        1,
        None,
        ["store output 'w'", "declares no kernel_dtype", "rebuild the store with a recipe that declares kernel_dtype"],
        id="missing-kernel-dtype",
    ),
    pytest.param(
        [output_dict("w")],
        {"w": _bf16(2, 3)},
        2,
        None,
        ["rank count", "store has 1", "test has 2"],
        id="rank-count-too-small",
    ),
    pytest.param(
        [output_dict("w", (4, 8))],
        {"w": _bf16(4, 8)},
        1,
        lambda rank, name: 63,
        ["argument 'w'", "64 bytes", "rank 0", "rank000/w.bin", "63 bytes"],
        id="file-bytes",
    ),
]


class TestCheckContract:
    @pytest.mark.parametrize(
        "dtype_name, dtype",
        [
            pytest.param("bfloat16", ml_dtypes.bfloat16, id="bfloat16"),
            pytest.param("float32", np.float32, id="float32"),
            pytest.param("float16", np.float16, id="float16"),
            pytest.param("int8", np.int8, id="int8"),
            pytest.param("uint8", np.uint8, id="uint8"),
            pytest.param("int32", np.int32, id="int32"),
            pytest.param("bool", np.bool_, id="bool"),
            pytest.param("float8_e4m3fn", ml_dtypes.float8_e4m3fn, id="float8_e4m3fn"),
            pytest.param("float8_e5m2", ml_dtypes.float8_e5m2, id="float8_e5m2"),
            pytest.param("float8_e8m0fnu", ml_dtypes.float8_e8m0fnu, id="float8_e8m0fnu"),
        ],
    )
    def test_a_real_array_and_a_zero_stride_stand_in_both_bind(self, dtype_name, dtype):
        record = make_record([output_dict("w", (4, 8), kernel_dtype=dtype_name)])
        zero_stride = stand_in(dtype, (4, 8))
        assert zero_stride.strides == (0, 0), "the stand-in has no memory behind it"

        for argument in (zero_stride, np.zeros((4, 8), dtype)):
            assert check_contract(record, {"w": argument}, 1) == BoundStore(record, 1)

    @pytest.mark.parametrize("name", ["float8_e4m3fn_x4", "float8_e5m2_x4", "float4_e2m1fn_x4"])
    def test_a_packed_dtype_binds_under_its_own_name(self, name):
        neuron_dtypes = pytest.importorskip("neuron_dtypes")
        dtype = getattr(neuron_dtypes, name)
        record = make_record([output_dict("w_codes", (4, 16), kernel_dtype=name, kernel_shape=(4, 4))])

        assert check_contract(record, {"w_codes": stand_in(dtype, (4, 4))}, 1) == BoundStore(record, 1)

    def test_a_stacked_stand_in_binds_with_the_layer_axis_in_front(self):
        record = make_record([output_dict("w_up", (4, 8), layers=[0, 1, 6])])

        assert check_contract(record, {"w_up": _bf16(3, 4, 8)}, 1) == BoundStore(record, 1)

    def test_a_stack_of_one_layer_needs_the_layer_axis(self):
        record = make_record([output_dict("w", (5,), kernel_dtype="float32", layers=[7])])

        assert check_contract(record, {"w": stand_in(np.float32, (1, 5))}, 1) == BoundStore(record, 1)
        message = _contract_error(record, {"w": stand_in(np.float32, (5,))})
        assert "shape (5,)" in message
        assert "holds 1 layer of (5,)" in message
        assert "needs (1, 5)" in message

    def test_a_scalar_output_binds_a_zero_dimensional_array(self):
        record = make_record([output_dict("s", (), kernel_dtype="float32")])

        assert check_contract(record, {"s": np.zeros((), np.float32)}, 1) == BoundStore(record, 1)
        assert "needs ()" in _contract_error(record, {"s": np.zeros((1,), np.float32)}), "an empty shape is a shape"

    def test_a_declared_kernel_shape_is_the_shape_that_binds(self):
        record = make_record([output_dict("w_codes", (4, 16), kernel_dtype="uint8", kernel_shape=(2, 32))])

        assert check_contract(record, {"w_codes": stand_in(np.uint8, (2, 32))}, 1) == BoundStore(record, 1)
        assert "needs (2, 32)" in _contract_error(record, {"w_codes": stand_in(np.uint8, (4, 16))})

    def test_the_storage_layout_of_a_packed_reading_is_rejected_in_both_dtype_and_shape(self):
        record = make_record([output_dict("w_codes", (4, 16), kernel_dtype="float8_e4m3fn_x4", kernel_shape=(4, 4))])

        _, problems = _split_contract_error(_contract_error(record, {"w_codes": stand_in(np.uint8, (4, 16))}))

        assert len(problems) == 2
        assert "dtype uint8" in problems[0] and "float8_e4m3fn_x4" in problems[0]
        assert "shape (4, 16)" in problems[1] and "needs (4, 4)" in problems[1]

    @pytest.mark.timeout(30)
    def test_a_stand_in_is_never_materialized(self):
        # 4 TiB if anything copied it.
        shape = (2**20, 2**20)
        record = make_record([output_dict("w", shape, kernel_dtype="float32")])

        assert check_contract(record, {"w": stand_in(np.float32, shape)}, 1) == BoundStore(record, 1)

    def test_a_multi_rank_store_binds_when_the_rank_counts_match(self):
        record = make_record([output_dict("w_a", (4, 8)), output_dict("w_b", (8,))], rank_count=4)

        assert check_contract(record, {"w_a": _bf16(4, 8), "w_b": _bf16(8)}, 4) == BoundStore(record, 4)

    def test_arguments_the_store_does_not_mention_are_ignored(self):
        record = make_record([output_dict("w", (4, 8))])
        kernel_input = {
            "x": np.zeros((2, 4), np.float32),
            "bias": [1, 2, 3],
            "w": _bf16(4, 8),
            "out.must_alias_input": np.zeros((2, 8), np.float32),
            "flag": None,
        }

        bound = check_contract(record, kernel_input, 1)

        assert bound.argument_names == {"w"}

    def test_any_mapping_is_accepted(self):
        record = make_record([output_dict("w", (4, 8))])

        bound = check_contract(record, MappingProxyType({"w": _bf16(4, 8)}), 1)

        assert bound == BoundStore(record, 1)

    def test_the_inputs_are_left_alone(self):
        record = make_record([output_dict("w", (2, 3), kernel_dtype="float32")])
        argument = np.arange(6, dtype=np.float32).reshape(2, 3)
        kernel_input = {"w": argument, "x": 5}

        check_contract(record, kernel_input, 1)

        assert list(kernel_input) == ["w", "x"]
        assert kernel_input["w"] is argument
        np.testing.assert_array_equal(argument, np.arange(6, dtype=np.float32).reshape(2, 3))

    @pytest.mark.parametrize("outputs, kernel_input, rank_count, file_bytes, fragments", VIOLATIONS)
    def test_each_violation_is_one_problem_under_the_store_name(
        self, outputs, kernel_input, rank_count, file_bytes, fragments
    ):
        record = make_record(outputs, file_bytes=file_bytes)

        message = _contract_error(record, kernel_input, rank_count)

        header, problems = _split_contract_error(message)
        assert header == f"Fetched-weight store {record.store_id} ({record.description}) does not match the test:"
        assert len(problems) == 1, message
        for fragment in fragments:
            assert fragment in problems[0]

    @pytest.mark.parametrize("argument", ["W", "w_", "ww", "w.must_alias_inputs", "x.w", " w"])
    def test_an_argument_matches_only_by_its_exact_name(self, argument):
        record = make_record([output_dict("w")])

        _, problems = _split_contract_error(_contract_error(record, {argument: _bf16(2, 3)}))

        assert len(problems) == 1
        assert "matches no kernel argument" in problems[0]

    def test_an_unmatched_output_lists_every_argument_the_generator_returned_in_order(self):
        record = make_record([output_dict("w_up")])
        kernel_input = {"x": 1, "out.must_alias_input": 2, "w_up_proj": 3, "a": 4}

        _, problems = _split_contract_error(_contract_error(record, kernel_input))

        assert problems[0].endswith("the arguments are ['x', 'out.must_alias_input', 'w_up_proj', 'a']")

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(None, id="none"),
            pytest.param(1.5, id="float"),
            pytest.param([1.0, 2.0], id="list"),
            pytest.param((1.0, 2.0), id="tuple"),
            pytest.param("weights", id="string"),
            pytest.param(np.float32(1.0), id="numpy-scalar"),
            pytest.param(SimpleNamespace(dtype=np.dtype("float32"), shape=(2, 3)), id="array-like-object"),
        ],
    )
    def test_a_value_that_is_not_a_numpy_array_is_one_problem_naming_its_type(self, value):
        record = make_record([output_dict("w", (2, 3), kernel_dtype="float32")])

        _, problems = _split_contract_error(_contract_error(record, {"w": value}))

        assert problems == [f"argument 'w' is a {type(value).__name__}, not a numpy array"]

    def test_an_aliased_argument_is_reported_by_its_full_key(self):
        record = make_record([output_dict("w_up"), output_dict("w_down")])
        kernel_input = {"w_up": _bf16(2, 3), "w_down.must_alias_input": _bf16(2, 3)}

        _, problems = _split_contract_error(_contract_error(record, kernel_input))

        assert problems == [
            "store output 'w_down' binds to 'w_down.must_alias_input', an argument the kernel writes into"
        ]

    def test_an_output_named_like_a_writable_argument_is_rejected(self):
        # A generator names an argument the kernel writes into "<parameter>.must_alias_input", so an output of that name
        # would bind straight to one.
        record = make_record([output_dict("w.must_alias_input")])

        _, problems = _split_contract_error(_contract_error(record, {"w.must_alias_input": _bf16(2, 3)}))

        assert len(problems) == 1
        assert "store output 'w.must_alias_input'" in problems[0]
        assert "'.must_alias_input'" in problems[0] and "kernel writes into" in problems[0]

    def test_a_plain_argument_beside_an_aliased_one_is_checked_too(self):
        record = make_record([output_dict("w")])
        both = {"w": _bf16(2, 3), "w.must_alias_input": _bf16(2, 3)}
        wrong = {"w": np.zeros((2, 3), np.float32), "w.must_alias_input": _bf16(2, 3)}

        assert len(_split_contract_error(_contract_error(record, both))[1]) == 1
        _, problems = _split_contract_error(_contract_error(record, wrong))
        assert len(problems) == 2
        assert "writes into" in problems[0]
        assert "dtype float32" in problems[1]

    def test_a_missing_kernel_dtype_asks_for_a_rebuild_and_compares_nothing_else(self):
        # Without the declared reading the manifest's shape is the storage layout, not the kernel's.
        record = make_record([output_dict("w", (4, 16), kernel_dtype=None)])

        _, problems = _split_contract_error(_contract_error(record, {"w": np.zeros((9, 9), np.int8)}))

        assert len(problems) == 1
        assert "rebuild the store with a recipe that declares kernel_dtype" in problems[0]

    @pytest.mark.parametrize(
        ("kernel_input", "other_problem"),
        [
            pytest.param(
                {"w_b": _bf16(2, 3), "w_a_typo": _bf16(2, 3)}, "matches no kernel argument", id="unmatched-name"
            ),
            pytest.param({"w_a": [1, 2, 3], "w_b": _bf16(2, 3)}, "not a numpy array", id="not-an-array"),
        ],
    )
    def test_a_missing_kernel_dtype_is_reported_beside_the_other_problem_of_its_output(
        self, kernel_input, other_problem
    ):
        record = make_record([output_dict("w_a", kernel_dtype=None), output_dict("w_b")])

        _, problems = _split_contract_error(_contract_error(record, kernel_input))

        assert len(problems) == 2
        assert "'w_a'" in problems[0] and "kernel_dtype" in problems[0]
        assert "'w_a'" in problems[1] and other_problem in problems[1]

    def test_a_file_whose_size_is_not_the_arguments_byte_count_is_a_problem_naming_both(self):
        # 4 * 8 bfloat16 values are 64 bytes.
        record = make_record([output_dict("w", (4, 8))], file_bytes=lambda rank, name: 63)

        _, problems = _split_contract_error(_contract_error(record, {"w": _bf16(4, 8)}))

        assert problems == [
            "argument 'w' has 64 bytes, but the manifest sizes its file for rank 0 (rank000/w.bin) at 63 bytes"
        ]

    def test_every_rank_file_must_hold_the_arguments_byte_count(self):
        # The test builds the arguments of rank 0, and every rank reads a piece of the same size. Ranks 0 and 1 are
        # right. Rank 2 is a byte short and rank 3 a byte long, and together they are one problem of the output.
        sizes = {0: 64, 1: 64, 2: 63, 3: 65}
        record = make_record([output_dict("w", (4, 8))], rank_count=4, file_bytes=lambda rank, name: sizes[rank])

        _, problems = _split_contract_error(_contract_error(record, {"w": _bf16(4, 8)}, 4))

        assert problems == [
            "argument 'w' has 64 bytes, but the manifest sizes its file for rank 2 (rank002/w.bin) at 63 bytes "
            "(the files of 1 more rank differ too)"
        ]

    def test_the_file_of_a_stacked_output_holds_every_layer_and_a_scalar_file_one_element(self):
        outputs = [output_dict("w_up", (4, 8), layers=[0, 1, 6]), output_dict("s", (), kernel_dtype="float32")]
        arguments = {"w_up": _bf16(3, 4, 8), "s": np.zeros((), np.float32)}

        # The file of the stack holds its 3 layers of 64 bytes, and the file of the scalar its 4 bytes.
        right = make_record(outputs, file_bytes=lambda rank, name: {"w_up": 3 * 64, "s": 4}[name])
        assert check_contract(right, arguments, 1) == BoundStore(right, 1)

        # A file with one layer of the stack, and an empty file for the scalar.
        wrong = make_record(outputs, file_bytes=lambda rank, name: {"w_up": 64, "s": 0}[name])
        _, problems = _split_contract_error(_contract_error(wrong, arguments))
        assert len(problems) == 2
        assert "argument 'w_up' has 192 bytes" in problems[0] and "at 64 bytes" in problems[0]
        assert "argument 's' has 4 bytes" in problems[1] and "at 0 bytes" in problems[1]

    def test_every_violation_lands_in_one_error_in_a_stable_order(self):
        record = make_record(
            [
                output_dict("w_a", (4, 8)),
                output_dict("w_b", (4, 8)),
                output_dict("w_c", (4, 8)),
                output_dict("w_d", (4, 8), kernel_dtype=None),
                output_dict("w_e", (4, 8)),
                output_dict("w_f", (4, 8)),
                output_dict("w_g", (4, 8)),
            ],
            rank_count=2,
        )
        # The generator lists the arguments in the opposite order to the manifest.
        kernel_input = {
            "w_g": [1, 2],
            "w_f": _bf16(4, 8),
            "w_e.must_alias_input": _bf16(4, 8),
            "w_d": _bf16(4, 8),
            "w_b": _bf16(4, 9),
            "w_a": np.zeros((4, 8), np.float32),
            "x": 1,
        }

        header, problems = _split_contract_error(_contract_error(record, kernel_input, 1))

        assert header.startswith(f"Fetched-weight store {record.label} ")
        expected = [
            ["rank count"],
            ["argument 'w_a'", "dtype float32"],
            ["argument 'w_b'", "shape (4, 9)"],
            ["store output 'w_c'", "matches no kernel argument", str(list(kernel_input))],
            ["store output 'w_d'", "declares no kernel_dtype"],
            ["store output 'w_e'", "kernel writes into"],
            ["argument 'w_g'", "is a list"],
        ]
        assert len(problems) == len(expected)
        for problem, fragments in zip(problems, expected, strict=True):
            for fragment in fragments:
                assert fragment in problem

    def test_the_message_names_the_store_by_id_and_description(self):
        binding = make_binding(prefix="models/beta", description="Beta model, tp=4")
        record = make_record([output_dict("w")], binding=binding)

        message = _contract_error(record, {})

        assert message.startswith(f"Fetched-weight store {BETA_ID} (Beta model, tp=4) does not match the test:\n")


class TestBoundStore:
    SIZES = {(0, "w_up"): 4096, (0, "w_down"): 0, (1, "w_up"): 4100, (1, "w_down"): 64}

    def _store(self) -> BoundStore:
        record = make_record(
            [output_dict("w_up", (4, 8)), output_dict("w_down", (8,))],
            rank_count=2,
            # Neither the directory nor the file name follows the rank<NNN>/<output>.bin layout.
            path=lambda rank, name: f"shard-{rank}/{name}-file.dat",
            file_bytes=lambda rank, name: self.SIZES[(rank, name)],
        )
        return BoundStore(record, 2)

    def test_check_contract_returns_a_store_that_serves_the_paths(self):
        record = make_record([output_dict("w", (2, 3), kernel_dtype="float32")], rank_count=2)

        bound = check_contract(record, {"w": stand_in(np.float32, (2, 3))}, 2)

        assert bound == BoundStore(record, 2)
        assert bound.host_paths(1) == {"w": f"/data/weights/{ALPHA_ID}/rank001/w.bin"}

    def test_the_argument_names_are_the_output_names(self):
        names = self._store().argument_names

        assert isinstance(names, frozenset)
        assert names == {"w_up", "w_down"}

    def test_host_paths_join_the_host_directory_and_the_manifest_path(self):
        bound = self._store()

        assert bound.host_paths(0) == {
            "w_up": f"/data/weights/{ALPHA_ID}/shard-0/w_up-file.dat",
            "w_down": f"/data/weights/{ALPHA_ID}/shard-0/w_down-file.dat",
        }
        assert bound.host_paths(1) == {
            "w_up": f"/data/weights/{ALPHA_ID}/shard-1/w_up-file.dat",
            "w_down": f"/data/weights/{ALPHA_ID}/shard-1/w_down-file.dat",
        }

    def test_host_paths_are_marked_absolute_host_paths(self):
        bound = self._store()

        for rank in range(2):
            paths = bound.host_paths(rank)
            assert list(paths) == ["w_up", "w_down"], "in manifest order, one per stored argument"
            for path in paths.values():
                assert isinstance(path, HostPath)
                assert path.startswith("/")

    @pytest.mark.parametrize("rank", [-1, 2, 7])
    def test_host_paths_of_a_rank_the_store_does_not_hold_are_an_error(self, rank):
        with pytest.raises(ValueError, match=rf"rank {rank}.*\[0, 2\)"):
            self._store().host_paths(rank)

    def test_the_expected_files_list_every_rank_and_output_rank_by_rank_with_the_manifest_sizes(self):
        expected = self._store().expected_files()

        assert expected == (
            ExpectedFile(f"/data/weights/{ALPHA_ID}/manifest.json", None),
            ExpectedFile(f"/data/weights/{ALPHA_ID}/shard-0/w_up-file.dat", 4096),
            ExpectedFile(f"/data/weights/{ALPHA_ID}/shard-0/w_down-file.dat", 0),
            ExpectedFile(f"/data/weights/{ALPHA_ID}/shard-1/w_up-file.dat", 4100),
            ExpectedFile(f"/data/weights/{ALPHA_ID}/shard-1/w_down-file.dat", 64),
        )

    def test_the_expected_files_agree_with_the_host_paths(self):
        bound = self._store()
        sizes_by_path = {file.path: file.bytes for file in bound.expected_files()}

        for rank in range(2):
            for name, path in bound.host_paths(rank).items():
                assert sizes_by_path[path] == self.SIZES[(rank, name)]


class TestBoundStoreRecord:
    def test_a_mock_manager_has_no_bound_store(self):
        # Harness tests use a MagicMock manager, whose attributes are all truthy mocks.
        manager = MagicMock()

        assert bound_store_record(manager) is None

    def test_a_record_on_the_manager_is_returned(self):
        record = make_record()

        assert bound_store_record(SimpleNamespace(fetched_weight=record)) is record
        assert bound_store_record(make_bound_test_manager(record)) is record

    @pytest.mark.parametrize(
        "manager",
        [
            pytest.param(object(), id="no-attribute"),
            pytest.param(SimpleNamespace(fetched_weight=None), id="none"),
            pytest.param(SimpleNamespace(fetched_weight=make_binding()), id="binding-instead-of-record"),
        ],
    )
    def test_a_manager_without_a_record_has_no_bound_store(self, manager):
        assert bound_store_record(manager) is None


class TestDeliveredStoreProblem:
    """The check, when a test starts, that its test_manager fixture gave the orchestrator the store the test is bound to."""

    @staticmethod
    def _bound_test(manager: object) -> FakeItem:
        """A test collection bound to the store of ``make_binding()``, whose ``test_manager`` fixture is ``manager``."""
        item = FakeItem(funcargs={"test_manager": manager})
        item.stash[FETCHED_WEIGHT_BINDING_KEY] = make_binding()
        return item

    def test_a_manager_holding_the_bound_store_is_accepted(self):
        assert delivered_store_problem(self._bound_test(make_bound_test_manager())) is None

    @pytest.mark.parametrize(
        ("manager", "holds"),
        [
            pytest.param(SimpleNamespace(fetched_weight=None), "holds no store", id="no-store"),
            pytest.param(
                make_bound_test_manager(make_record(binding=make_binding(prefix="models/beta", description="Beta"))),
                "holds the store ",
                id="another-store",
            ),
        ],
    )
    def test_a_manager_that_does_not_hold_the_bound_store_is_a_problem_that_names_the_remedy(self, manager, holds):
        message = delivered_store_problem(self._bound_test(manager))

        assert message is not None
        assert make_binding().entry.store_id in message
        assert "test_manager" in message
        assert holds in message
        assert "fetched_weight=" in message

    def test_a_test_that_is_not_bound_is_not_checked(self):
        item = FakeItem(funcargs={"test_manager": MagicMock()})

        assert delivered_store_problem(item) is None


def _file_of(path: Path, size: int) -> str:
    """Create a file of ``size`` bytes at ``path`` and return the path as a string."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"w" * size)
    return str(path)


class TestStatExpectedFiles:
    """The function a host runs to compare the files it holds with the expected ``[path, bytes]`` pairs."""

    def test_a_size_of_none_accepts_any_size_of_a_file_that_is_there(self, tmp_path):
        empty = _file_of(tmp_path / "manifest.json", 0)
        larger = _file_of(tmp_path / "larger.json", 7)
        absent = str(tmp_path / "other.json")

        assert stat_expected_files([[empty, None], [larger, None], [absent, None]]) == {
            "missing": [absent],
            "wrong_size": [],
            "unreadable": [],
        }

    def test_a_directory_at_the_path_is_missing_whatever_size_is_expected(self, tmp_path):
        directory = tmp_path / "w.bin"
        directory.mkdir()
        own_size = directory.stat().st_size

        assert stat_expected_files([[str(directory), None], [str(directory), own_size]]) == {
            "missing": [str(directory), str(directory)],
            "wrong_size": [],
            "unreadable": [],
        }

    def test_a_symlink_is_followed_and_a_dangling_or_looping_one_is_missing(self, tmp_path):
        target = _file_of(tmp_path / "store" / "target.bin", 8)
        followed = tmp_path / "store" / "followed.bin"
        followed.symlink_to(target)
        dangling = tmp_path / "store" / "dangling.bin"
        dangling.symlink_to(tmp_path / "store" / "removed.bin")
        looping = tmp_path / "store" / "looping.bin"
        looping.symlink_to(looping)  # a link that points at itself

        result = stat_expected_files([[str(followed), 8], [str(followed), 5], [str(dangling), None], [str(looping), 8]])

        # A link is read as the file it points at, so a size is judged on that file.
        assert result == {
            "missing": [str(dangling), str(looping)],
            "wrong_size": [[str(followed), 5, 8]],
            "unreadable": [],
        }

    @pytest.mark.timeout(5)
    def test_a_fifo_or_a_socket_at_the_path_is_missing_and_is_not_opened(self, tmp_path, monkeypatch):
        fifo = tmp_path / "fifo.bin"
        os.mkfifo(fifo)
        # The path of a socket is limited to about 100 bytes, which a temporary directory can exceed, so the socket is
        # bound by a name relative to the working directory.
        monkeypatch.chdir(tmp_path)
        socket_path = str(tmp_path / "socket.bin")

        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind("socket.bin")
            # Opening a FIFO that no process writes to waits for ever, so this returns only if neither path is opened.
            result = stat_expected_files([[str(fifo), None], [socket_path, 0]])

        assert result == {"missing": [str(fifo), socket_path], "wrong_size": [], "unreadable": []}

    @pytest.mark.parametrize("parent", ["absent-directory", "regular-file"])
    def test_a_path_below_something_that_is_not_a_directory_is_missing(self, tmp_path, parent):
        if parent == "regular-file":
            _file_of(tmp_path / parent, 1)
        path = str(tmp_path / parent / "w.bin")

        assert stat_expected_files([[path, 1]]) == {"missing": [path], "wrong_size": [], "unreadable": []}

    def test_a_file_the_process_cannot_read_is_reported_unreadable_once(self, tmp_path, monkeypatch):
        readable = _file_of(tmp_path / "readable.bin", 8)
        locked = _file_of(tmp_path / "locked.bin", 8)
        locked_manifest = _file_of(tmp_path / "manifest.json", 2)
        locked_and_cut = _file_of(tmp_path / "locked-and-cut.bin", 3)
        cannot_read = {locked, locked_manifest, locked_and_cut}
        real_access = os.access

        def access(path, mode, **kwargs):
            # The permission test is replaced, because the superuser can read every file.
            return False if path in cannot_read and mode == os.R_OK else real_access(path, mode, **kwargs)

        monkeypatch.setattr(os, "access", access)

        result = stat_expected_files([[readable, 8], [locked, 8], [locked_manifest, None], [locked_and_cut, 8]])

        # A file of the wrong size is reported by its size only, so that no file is counted twice.
        assert result == {
            "missing": [],
            "wrong_size": [[locked_and_cut, 8, 3]],
            "unreadable": [locked, locked_manifest],
        }

    def test_a_mixed_list_is_split_by_kind_in_input_order_and_survives_json(self, tmp_path):
        first_missing = str(tmp_path / "x" / "first.bin")
        first_wrong = _file_of(tmp_path / "wrong-1.bin", 3)
        present = _file_of(tmp_path / "present.bin", 8)
        second_missing = str(tmp_path / "second.bin")
        second_wrong = _file_of(tmp_path / "wrong-2.bin", 9)
        not_empty = _file_of(tmp_path / "not-empty.bin", 5)  # expected empty: 0 is a size, not "any size"

        result = stat_expected_files(
            [
                [first_missing, 1],
                [first_wrong, 4],
                [present, 8],
                [second_missing, None],
                [second_wrong, 2],
                [not_empty, 0],
            ]
        )

        assert result == {
            "missing": [first_missing, second_missing],
            "wrong_size": [[first_wrong, 4, 3], [second_wrong, 2, 9], [not_empty, 0, 5]],
            "unreadable": [],
        }
        assert json.loads(json.dumps(result)) == result

    def test_the_files_and_directories_it_looks_at_are_left_unchanged(self, tmp_path):
        def snapshot() -> dict[str, tuple[bool, int, int]]:
            return {
                str(path.relative_to(tmp_path)): (path.is_dir(), path.stat().st_size, path.stat().st_mtime_ns)
                for path in sorted(tmp_path.rglob("*"))
            }

        present = _file_of(tmp_path / "store" / "w.bin", 8)
        wrong = _file_of(tmp_path / "store" / "v.bin", 3)
        (tmp_path / "store" / "dir").mkdir()
        before = snapshot()

        stat_expected_files(
            [
                [present, 8],
                [wrong, 4],
                [str(tmp_path / "store" / "dir"), None],
                [str(tmp_path / "store" / "absent.bin"), 1],
                [str(tmp_path / "no-such-directory" / "deeper" / "w.bin"), 1],
            ]
        )

        assert snapshot() == before

    def test_source_is_self_contained(self, tmp_path):
        # A remote executor gets the function as source text and runs it with nothing else defined.
        namespace: dict[str, Any] = {}
        exec(inspect.getsource(stat_expected_files), namespace)
        present = _file_of(tmp_path / "w.bin", 3)
        absent = str(tmp_path / "absent.bin")

        result = namespace["stat_expected_files"]([[present, 3], [absent, 1], [present, 5]])

        assert result == {"missing": [absent], "wrong_size": [[present, 5, 3]], "unreadable": []}


class TestFilePresenceReport:
    @pytest.mark.parametrize(
        ("report", "ok", "problem_count"),
        [
            pytest.param(FilePresenceReport(), True, 0, id="nothing-found"),
            pytest.param(FilePresenceReport(missing=("/r/a",)), False, 1, id="only-missing"),
            pytest.param(FilePresenceReport(wrong_size=(("/r/a", 16, 12),)), False, 1, id="only-wrong-size"),
            pytest.param(FilePresenceReport(unreadable=("/r/a",)), False, 1, id="only-unreadable"),
            pytest.param(
                FilePresenceReport(missing=("/r/a", "/r/b"), wrong_size=(("/r/c", 16, 12),)), False, 3, id="both"
            ),
        ],
    )
    def test_the_report_is_ok_only_without_findings_and_counts_them(self, report, ok, problem_count):
        assert report.ok is ok
        assert report.problem_count == problem_count

    def test_from_raw_reads_the_answer_of_stat_expected_files_after_json(self, tmp_path):
        present = _file_of(tmp_path / "present.bin", 8)
        wrong = _file_of(tmp_path / "wrong.bin", 3)
        absent = str(tmp_path / "absent.bin")
        answer = json.loads(json.dumps(stat_expected_files([[present, 8], [wrong, 4], [absent, None]])))

        report = FilePresenceReport.from_raw(answer)

        assert report == FilePresenceReport(missing=(absent,), wrong_size=((wrong, 4, 3),))
        assert not report.ok

    def test_from_raw_reads_the_unreadable_paths(self):
        report = FilePresenceReport.from_raw({"missing": [], "wrong_size": [], "unreadable": ["/r/a", "/r/b"]})

        assert report == FilePresenceReport(unreadable=("/r/a", "/r/b"))
        assert not report.ok

    @pytest.mark.parametrize(
        ("raw", "fragment"),
        [
            pytest.param(None, r"exactly the fields .*, got None", id="not-an-object"),
            pytest.param({"missing": []}, r"exactly the fields .*, got \{'missing': \[\]\}", id="field-absent"),
            pytest.param(
                {"missing": ["/r/a", 7], "wrong_size": [], "unreadable": []},
                r"missing\[1\] must be a path",
                id="path-not-a-string",
            ),
            pytest.param(
                {"missing": [], "wrong_size": [["/r/a", 16]], "unreadable": []},
                r"wrong_size\[0\] must be",
                id="entry-too-short",
            ),
            pytest.param(
                {"missing": [], "wrong_size": [["/r/a", "16", 12]], "unreadable": []},
                r"wrong_size\[0\] must be",
                id="size-a-string",
            ),
            pytest.param(
                {"missing": [], "wrong_size": [], "unreadable": [None]},
                r"unreadable\[0\] must be a path",
                id="unreadable-path-not-a-string",
            ),
        ],
    )
    def test_from_raw_rejects_an_answer_that_is_not_a_report(self, raw, fragment):
        with pytest.raises(FetchedWeightError, match=fragment):
            FilePresenceReport.from_raw(raw)

    def test_describe_names_each_finding_missing_files_first(self):
        report = FilePresenceReport(missing=("/r/a", "/r/c"), wrong_size=(("/r/b", 16, 12),))

        assert report.describe() == (
            "3 missing or wrong-size file(s): /r/a (missing), /r/c (missing), /r/b (12 bytes, expected 16)"
        )

    def test_describe_names_an_unreadable_file_after_the_others(self):
        report = FilePresenceReport(missing=("/r/a",), wrong_size=(("/r/b", 16, 12),), unreadable=("/r/c",))

        assert report.describe() == (
            "3 missing, wrong-size or unreadable file(s): "
            "/r/a (missing), /r/b (12 bytes, expected 16), /r/c (unreadable)"
        )

    def test_describe_lists_at_most_ten_findings_and_counts_the_rest(self):
        report = FilePresenceReport(
            missing=tuple(f"/r/m{index}" for index in range(8)),
            wrong_size=tuple((f"/r/w{index}", 10, index + 2) for index in range(5)),
        )

        text = report.describe()

        assert text.startswith("13 missing or wrong-size file(s): /r/m0 (missing), ")
        assert text.endswith("/r/m7 (missing), /r/w0 (2 bytes, expected 10), /r/w1 (3 bytes, expected 10), and 3 more")
        assert "/r/w2" not in text

    def test_describe_takes_the_limit_as_an_argument(self):
        report = FilePresenceReport(missing=("/r/a", "/r/b", "/r/c"))

        assert report.describe(limit=2) == "3 missing or wrong-size file(s): /r/a (missing), /r/b (missing), and 1 more"
        assert (
            report.describe(limit=3)
            == "3 missing or wrong-size file(s): /r/a (missing), /r/b (missing), /r/c (missing)"
        )

    def test_describe_of_a_report_without_findings_says_so(self):
        assert FilePresenceReport().describe() == "no missing, wrong-size or unreadable files"
