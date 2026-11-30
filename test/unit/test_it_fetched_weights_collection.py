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
"""Integration tests for how a ``fetch_weight`` mark reaches the orchestrator in a pytest session.

Each test runs an inner pytest session in this process, with the testing plugin loaded as in any run and its real
``test_manager`` fixture, in a mode that needs no hardware. The inner session reads a metadata file written for the
test and downloads store manifests from a fake S3 client. Together the tests follow a mark on a test, a parameter set
or a class through collection to the store record held by the orchestrator of the test, and cover the sessions in which
a marked test is skipped, fails when it is set up or when it starts, or the session refuses to start. One test runs its
inner session in a separate process with pytest-xdist workers, which collect the tests where the marks are applied.
"""

import json
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call
from xml.etree import ElementTree

import pytest
from botocore.exceptions import NoCredentialsError

from test.unit.fetched_weights_fakes import BUCKET, REMOTE_ROOT, isolate_session, manifest_dict, output_dict, s3_object
from test.utils import fetched_weights, metadata_loader
from test.utils.fetched_weights import clear_manifest_cache

pytest_plugins = ["pytester"]

# Store ids are the first 16 hexadecimal characters of the SHA-256 of "s3://<bucket>/<prefix>/". The literals were
# computed with sha256sum, not with the code under test.
ALPHA_ID = "4296ff4b9c249785"  # s3://example-bucket/models/alpha/
BETA_ID = "0dec5c45efd835c3"  # s3://example-bucket/models/beta/
UNKNOWN_ID = "0123456789abcdef"  # a valid id that no metadata file lists

ALPHA_DESCRIPTION = "Alpha model, tp=1"
BETA_DESCRIPTION = "Beta model, tp=1"
ALPHA_REMOTE_PATH = "alpha/v1"
# The store directory on an inference host: the root and the entry's remote_path, or the store id without one.
ALPHA_HOST_DIR = f"{REMOTE_ROOT}/{ALPHA_REMOTE_PATH}"
BETA_HOST_DIR = f"{REMOTE_ROOT}/{BETA_ID}"
ALPHA_MANIFEST_KEY = "models/alpha/manifest.json"
BETA_MANIFEST_KEY = "models/beta/manifest.json"

# Each store's manifest names its own output, so a record shows which manifest it was built from.
MANIFESTS = {
    (BUCKET, ALPHA_MANIFEST_KEY): manifest_dict([output_dict("alpha_w")]),
    (BUCKET, BETA_MANIFEST_KEY): manifest_dict([output_dict("beta_w")]),
}


@pytest.fixture(autouse=True)
def _isolated_session(monkeypatch):
    """Start every test with no cached manifest, and let no option set by the environment reach the inner session."""
    isolate_session(monkeypatch)
    yield
    clear_manifest_cache()


@pytest.fixture(autouse=True)
def s3(monkeypatch) -> MagicMock:
    """Replace the default S3 client in every test with one that serves the manifest of each store; return it."""
    client = MagicMock()

    def get_object(**request: str) -> dict[str, Any]:
        return s3_object(MANIFESTS[(request["Bucket"], request["Key"])])

    client.get_object.side_effect = get_object
    monkeypatch.setattr(
        fetched_weights, "get_s3_client_and_session", lambda profile=None: (client, MagicMock(name="session"))
    )
    return client


def _metadata_document() -> dict[str, Any]:
    """A valid metadata document: the alpha store sets its remote_path, the beta store takes the default."""
    return {
        "remote_root": REMOTE_ROOT,
        "weights": {
            ALPHA_ID: {
                "bucket": BUCKET,
                "prefix": "models/alpha/",
                "description": ALPHA_DESCRIPTION,
                "remote_path": ALPHA_REMOTE_PATH,
            },
            BETA_ID: {"bucket": BUCKET, "prefix": "models/beta", "description": BETA_DESCRIPTION},
        },
    }


def _write_metadata(directory: Path, document: Mapping[str, Any] | None = None) -> Path:
    path = directory / "fetched_weights.json"
    path.write_text(json.dumps(_metadata_document() if document is None else document))
    return path


# The start of every inner test module. It imports the mark from the installed name of the testing package, which also
# resolves in a separate process. ALPHA and BETA state what a test bound to each store must see: the store id, its
# description, its directory on the host and the names of the outputs in its manifest. ``seen`` returns what the
# orchestrator of a test holds in the same form, or None when it holds no store.
_PRELUDE = f'''\
import pytest

from nkilib_testing.fetched_weights import fetch_weight

ALPHA_ID = {ALPHA_ID!r}
BETA_ID = {BETA_ID!r}
UNKNOWN_ID = {UNKNOWN_ID!r}

ALPHA = ({ALPHA_ID!r}, {ALPHA_DESCRIPTION!r}, {ALPHA_HOST_DIR!r}, ["alpha_w"])
BETA = ({BETA_ID!r}, {BETA_DESCRIPTION!r}, {BETA_HOST_DIR!r}, ["beta_w"])


def seen(test_manager):
    record = test_manager.fetched_weight
    if record is None:
        return None
    return record.store_id, record.description, record.host_dir, [output.name for output in record.manifest.outputs]

'''


# A marked test that a session skips, and an unmarked test beside it. The marked test fails if it runs.
_SKIPPED_TEST = '''
@fetch_weight(id=ALPHA_ID)
def test_stored(test_manager):
    raise AssertionError("a skipped test must not run")
'''
# A marked test that must receive the record of the alpha store.
_BOUND_TEST = '''
@fetch_weight(id=ALPHA_ID)
def test_stored(test_manager):
    assert seen(test_manager) == ALPHA
'''
_PLAIN_TEST = '''
def test_plain(test_manager):
    assert seen(test_manager) is None
'''


# A conftest whose test_manager fixture replaces the standard one and builds the orchestrator without the store.
_CONFTEST_DROPPING_THE_STORE = textwrap.dedent(
    """
    import pytest

    from nkilib_testing.pytest_plugin import make_test_manager


    @pytest.fixture
    def test_manager(request, trace_mode, host_manager, collector):
        return make_test_manager(request.config, trace_mode, host_manager, collector)
    """
)


def _inner_module(pytester: pytest.Pytester, body: str) -> Path:
    """Write the inner test module made of the prelude and ``body``; return its path."""
    return pytester.makepyfile(_PRELUDE + textwrap.dedent(body))


def _run(pytester: pytest.Pytester, *args: str, mode: str = "compile-only") -> pytest.RunResult:
    """Run the inner session over the files of ``pytester``, in the given ``--test-mode``."""
    return pytester.runpytest_inprocess("-p", "no:cacheprovider", "--test-mode", mode, *args)


def _weights_file(path: Path) -> str:
    # One token. In its first pass over the command line pytest does not know the plugin's options yet, and reads the
    # value after an unknown option as a file argument; a file outside the inner session's directory would move the
    # session's rootdir out of it.
    return f"--fetched-weights-file={path}"


def _assert_usage_error(result: pytest.RunResult, message: str) -> None:
    """Check that the session refused to start with ``message``, so that not even an unmarked test ran."""
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert message in result.stderr.str()
    assert "test session starts" not in result.stdout.str()


def _assert_alone_in_error(result: pytest.RunResult, message: str) -> None:
    """Check that one test errored when it was set up, with ``message``, and the other test of the module passed."""
    result.assert_outcomes(passed=1, errors=1)
    assert message in result.stdout.str()


def test_marked_test_and_param_and_class_receive_the_record(pytester, tmp_path):
    _inner_module(
        pytester,
        """
        @fetch_weight(id=ALPHA_ID)
        def test_marked_test(test_manager):
            assert seen(test_manager) == ALPHA


        @pytest.mark.parametrize(
            "expected",
            [pytest.param(BETA, marks=fetch_weight(id=BETA_ID), id="stored"), pytest.param(None, id="generated")],
        )
        def test_marked_param(expected, test_manager):
            assert seen(test_manager) == expected


        @fetch_weight(id=ALPHA_ID)
        class TestMarkedClass:
            def test_method(self, test_manager):
                assert seen(test_manager) == ALPHA


        def test_unmarked(test_manager):
            assert seen(test_manager) is None
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    result.assert_outcomes(passed=5)


def test_a_test_that_receives_test_manager_through_another_fixture_is_bound(pytester, tmp_path):
    # The test never names test_manager; it is part of the test's fixtures because another fixture depends on it.
    _inner_module(
        pytester,
        """
        @pytest.fixture
        def kernel_orchestrator(test_manager):
            return test_manager


        @fetch_weight(id=ALPHA_ID)
        def test_stored(kernel_orchestrator):
            assert seen(kernel_orchestrator) == ALPHA
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    result.assert_outcomes(passed=1)


def test_manifest_is_downloaded_once_per_process(pytester, tmp_path, s3):
    _inner_module(
        pytester,
        """
        @fetch_weight(id=ALPHA_ID)
        def test_first(test_manager):
            assert seen(test_manager) == ALPHA


        @fetch_weight(id=ALPHA_ID)
        def test_second(test_manager):
            assert seen(test_manager) == ALPHA
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    result.assert_outcomes(passed=2)
    assert s3.get_object.call_args_list == [call(Bucket=BUCKET, Key=ALPHA_MANIFEST_KEY)]


def test_unknown_id_fails_its_test_when_it_is_set_up(pytester, tmp_path):
    _inner_module(
        pytester,
        """
        @fetch_weight(id=UNKNOWN_ID)
        def test_stored(test_manager):
            raise AssertionError("a test with a problem must not run")


        def test_plain(test_manager):
            assert seen(test_manager) is None
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    _assert_alone_in_error(result, f"fetched-weight id '{UNKNOWN_ID}' is not in {metadata}")


def test_two_marks_fail_their_test_when_it_is_set_up(pytester, tmp_path):
    _inner_module(
        pytester,
        """
        @fetch_weight(id=ALPHA_ID)
        class TestStored:
            @fetch_weight(id=BETA_ID)
            def test_kernel(self, test_manager):
                raise AssertionError("a test with a problem must not run")


        def test_plain(test_manager):
            assert seen(test_manager) is None
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    _assert_alone_in_error(result, "2 fetch_weight marks")
    assert "a test binds at most one weight store" in result.stdout.str()


def test_a_problem_is_reported_for_a_test_that_is_also_marked_skip(pytester, tmp_path):
    # pytest's own handling of the skip mark runs when the test is set up too; the problem must come first.
    _inner_module(
        pytester,
        """
        @pytest.mark.skip(reason="not now")
        @fetch_weight(id=UNKNOWN_ID)
        def test_stored(test_manager):
            raise AssertionError("a test with a problem must not run")


        def test_plain(test_manager):
            assert seen(test_manager) is None
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    _assert_alone_in_error(result, f"fetched-weight id '{UNKNOWN_ID}' is not in {metadata}")


def test_a_store_whose_manifest_cannot_be_read_fails_only_its_test(pytester, tmp_path, s3):
    # A session on a machine with no AWS credentials, as a compile-only run may be: the manifest cannot be downloaded.
    s3.get_object.side_effect = NoCredentialsError()
    _inner_module(
        pytester,
        """
        @fetch_weight(id=ALPHA_ID)
        def test_stored(test_manager):
            raise AssertionError("a test whose store cannot be read must not run")


        def test_plain(test_manager):
            assert seen(test_manager) is None
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    manifest_url = f"s3://{BUCKET}/{ALPHA_MANIFEST_KEY}"
    _assert_alone_in_error(
        result, f"{ALPHA_ID} ({ALPHA_DESCRIPTION}): cannot read {manifest_url}: Unable to locate credentials"
    )
    assert "INTERNALERROR" not in result.stdout.str() + result.stderr.str()


@pytest.mark.parametrize(
    ("installed", "body", "outcomes"),
    [
        pytest.param(True, _BOUND_TEST + _PLAIN_TEST, {"passed": 2}, id="installed"),
        pytest.param(False, _SKIPPED_TEST + _PLAIN_TEST, {"passed": 1, "skipped": 1}, id="absent"),
    ],
)
def test_the_default_file_binds_marked_tests_when_it_is_installed_and_skips_them_when_it_is_not(
    pytester, tmp_path, monkeypatch, installed, body, outcomes
):
    # No file is named on the command line: the lookup of the installed file is the only thing that differs.
    default = _write_metadata(tmp_path) if installed else None
    monkeypatch.setattr(metadata_loader, "default_fetched_weights_file", lambda: default)
    _inner_module(pytester, body)

    result = _run(pytester, "-rs")

    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(**outcomes)
    if not installed:
        result.stdout.fnmatch_lines(["SKIPPED*: fetched-weight metadata not found"])


@pytest.mark.parametrize("unusable", ["absent", "invalid"])
def test_an_unusable_explicit_file_stops_the_session_whatever_the_tests_are(pytester, tmp_path, unusable):
    # No test of the module is marked: the file the user named is checked whatever the tests are.
    _inner_module(pytester, _PLAIN_TEST)
    if unusable == "absent":
        metadata = tmp_path / "absent.json"
        message = f"--fetched-weights-file {metadata} does not exist"
    else:
        document = _metadata_document()
        document["weights"][ALPHA_ID]["bucket"] = ""
        metadata = _write_metadata(tmp_path, document)
        message = f"{metadata}: weights[{ALPHA_ID}].bucket: "

    result = _run(pytester, _weights_file(metadata))

    _assert_usage_error(result, message)


def test_an_unusable_explicit_file_stops_the_session_before_the_repository_configures_it(pytester, tmp_path):
    # A conftest may start work when it configures itself, such as setting up remote hosts. A session that is refused
    # must not have begun it.
    configured = pytester.path / "configured.marker"
    pytester.makeconftest(
        f"from pathlib import Path\n\n\ndef pytest_configure(config):\n    Path({str(configured)!r}).touch()\n"
    )
    _inner_module(pytester, _PLAIN_TEST)

    result = _run(pytester, _weights_file(tmp_path / "absent.json"))

    _assert_usage_error(result, "does not exist")
    assert not configured.exists()


def test_a_problem_fails_its_test_under_xdist(pytester, tmp_path):
    # A worker collects the tests and applies the marks. An error raised there would end the worker, and the
    # controller would report the lost worker instead of the problem.
    _inner_module(
        pytester,
        """
        @fetch_weight(id=UNKNOWN_ID)
        def test_stored(test_manager):
            raise AssertionError("a test with a problem must not run")


        def test_plain(test_manager):
            assert seen(test_manager) is None
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "--test-mode", "compile-only", _weights_file(metadata), "-n", "2"
    )

    _assert_alone_in_error(result, f"fetched-weight id '{UNKNOWN_ID}' is not in {metadata}")
    assert "INTERNALERROR" not in result.stdout.str() + result.stderr.str()


def test_a_test_manager_fixture_that_drops_the_store_fails_the_test_before_its_body(pytester, tmp_path):
    pytester.makeconftest(_CONFTEST_DROPPING_THE_STORE)
    _inner_module(
        pytester,
        """
        @fetch_weight(id=ALPHA_ID)
        def test_stored(test_manager):
            raise AssertionError("the body ran on generated weights")
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata))

    result.assert_outcomes(failed=1)
    output = result.stdout.str()
    assert f"store {ALPHA_ID} ({ALPHA_DESCRIPTION})" in output
    assert "test_manager fixture did not receive it" in output
    assert "fetched_weight=" in output
    assert "the body ran on generated weights" not in output


def test_an_expected_failure_mark_does_not_hide_a_test_manager_that_drops_the_store(pytester, tmp_path):
    # pytest reports any failure of a test marked xfail as an expected failure, but this test never ran on its store.
    pytester.makeconftest(_CONFTEST_DROPPING_THE_STORE)
    _inner_module(
        pytester,
        """
        @pytest.mark.xfail(reason="known problem")
        @fetch_weight(id=ALPHA_ID)
        def test_stored(test_manager):
            raise AssertionError("the body ran on generated weights")
        """,
    )
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, _weights_file(metadata), "--junitxml=report.xml")

    result.assert_outcomes(failed=1)
    output = result.stdout.str()
    assert "test_manager fixture did not receive it" in output
    assert "the body ran on generated weights" not in output
    # The junit report, which CI reads, shows an expected failure as a skipped test.
    cases = ElementTree.parse(pytester.path / "report.xml").getroot().findall("testsuite/testcase")
    assert [[child.tag for child in case] for case in cases] == [["failure"]]


@pytest.mark.parametrize(
    ("mode", "body", "passed", "reason"),
    [
        pytest.param(
            "simulation",
            _SKIPPED_TEST + _PLAIN_TEST,
            1,
            "fetched weights cannot run in simulation mode*",
            id="simulation",
        ),
        # Debugger mode refuses a session of more than one test, so the marked test is alone.
        pytest.param("debugger", _SKIPPED_TEST, 0, "fetched weights cannot run in debugger mode*", id="debugger"),
    ],
)
def test_simulation_and_debugger_sessions_skip_marked_tests(pytester, tmp_path, mode, body, passed, reason):
    _inner_module(pytester, body)
    metadata = _write_metadata(tmp_path)

    result = _run(pytester, "-rs", _weights_file(metadata), mode=mode)

    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(passed=passed, skipped=1)
    result.stdout.fnmatch_lines([f"SKIPPED*: {reason}"])
