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
"""``RemoteSetup``: the working directory a host is prepared in and what its virtual environment holds.

Each host's SSH connection is a local shell, so a working directory is a real directory that the transfer's own
extraction fills. Creating a virtual environment lays down only its activation script, and installing wheels into it is
recorded rather than run. While a setup's wheels install, the host goes on refreshing the queue slot its attempt
soft-joined.

A host manager names the directory a test's host will work in before any host is prepared. It is checked against a host
with the default base path, which lies outside the test's temporary directory, so that host's connection is a stand-in
that makes nothing.
"""

import os
import re
import shlex
import string
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import fabric2
import pytest

import test.unit.test_host_management as thm
from test.unit.test_host_communication import _LocalShellConnection, _paramiko_comm_on, _write_files
from test.unit.test_host_io import _tree
from test.utils.common_dataclasses import Platforms
from test.utils.core_lock.client import STALE_THRESHOLD
from test.utils.exceptions import RemoteExecutionException
from test.utils.host_management import (
    REMOTE_TESTS_BASE_PATH,
    UPLOAD_HEARTBEAT_PERIOD,
    WHEEL_INSTALL_TIMEOUT_SECONDS,
    HostManager,
    LocalHost,
    RemoteSetup,
    SshHost,
    SshHostGroup,
    unique_remote_dir_name,
)
from test.utils.metrics_collector import MetricName, NoopMetricsCollector

_WHEELS = ("wheels/alpha-1.0-py3-none-any.whl", "wheels/beta-2.0-py3-none-any.whl")
_WHEEL_FILES = {wheel: f"the contents of {wheel}".encode() for wheel in _WHEELS}
# What an upload of the artifact directory leaves in the working directory: the files of any test, and the wheels.
_UPLOADED = {**thm._UPLOADED, **_WHEEL_FILES}
_INSTALL_ERROR = "ERROR: Could not install packages due to an OSError: No space left on device"
# What an earlier run with the same working directory name left behind.
_LEFTOVER = {"stale.txt": b"stale", "file.neff": b"the neff of an earlier run", "model/stale.bin": b"stale"}


class _SetupShell(thm._PreparationShell):
    """A host's SSH connection that also accepts a virtual environment made with the interpreter's own packages and the
    installation of wheels into it.

    ``sent`` holds every command as it was sent, and ``timeouts`` each of them with the wait it was given. An
    installation is not run: its words, as the remote shell splits them, and what the working directory held when it
    ran are added to ``installs``. With ``install_error`` it fails printing that.
    """

    def __init__(self, *, install_error: str | None = None, **failures: Any) -> None:
        super().__init__(**failures)
        self._install_error = install_error
        self.sent: list[str] = []
        self.timeouts: list[tuple[str, float]] = []
        self.installs: list[tuple[list[str], dict[str, bytes]]] = []

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        self.sent.append(command)
        self.timeouts.append((command, timeout))
        if (venv := re.fullmatch(r"python3 -m venv --system-site-packages (\S+/\.venv)", command)) is not None:
            command = f"python3 -m venv {venv.group(1)}"
        elif (install := re.match(r"PYTHONNOUSERSITE=1 (\S+)/\.venv/bin/python -m pip install ", command)) is not None:
            self.installs.append((shlex.split(command), _tree(Path(install.group(1)))))
            command = "true" if self._install_error is None else f"echo {shlex.quote(self._install_error)} >&2; exit 1"
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


def _artifact_dir(tmp_path: Path, wheel_files: Mapping[str, bytes] = _WHEEL_FILES) -> Path:
    """A test's artifact directory, holding the wheels a setup installs."""
    artifact_dir = thm._artifact_dir(tmp_path)
    _write_files(artifact_dir, dict(wheel_files))
    return artifact_dir


# An interpreter that records how it was started: the user-site setting, the path it was started from and its arguments,
# one line each. Run as `-m venv DIR` it leaves a copy of itself in DIR, as the interpreter of a virtual environment.
_RECORDING_PYTHON = """\
#!/bin/bash
{ printf '%s\\t%s\\t' "${PYTHONNOUSERSITE-unset}" "$0"; printf '%q ' "$@"; printf '\\n'; } >> "$RECORDED_STARTS"
if [ "$1" = -m ] && [ "$2" = venv ]; then
  mkdir -p "${@: -1}/bin" && cp "$0" "${@: -1}/bin/python"
fi
"""


def _takes_name(name: str) -> bool:
    """Whether a setup takes ``name`` as its working directory."""
    try:
        RemoteSetup(working_dir_name=name)
    except ValueError:
        return False
    return True


def _venv_command(working_dir: str, *, system_site_packages: bool = False) -> str:
    flag = " --system-site-packages" if system_site_packages else ""
    return f"python3 -m venv{flag} {working_dir}/.venv"


def _install_command(working_dir: str) -> str:
    """The command that installs ``_WHEELS`` into the virtual environment of ``working_dir``."""
    return (
        f"PYTHONNOUSERSITE=1 {working_dir}/.venv/bin/python -m pip install --no-deps --no-index "
        f"--ignore-installed --disable-pip-version-check {working_dir}/wheels/alpha-1.0-py3-none-any.whl "
        f"{working_dir}/wheels/beta-2.0-py3-none-any.whl"
    )


class TestRemoteSetup:
    """A setup names a working directory that is one path component, and wheels that lie inside the uploaded
    directory."""

    def test_the_defaults_ask_for_nothing(self) -> None:
        setup = RemoteSetup()

        assert (setup.working_dir_name, setup.system_site_packages, setup.wheels, setup.package_dirs) == (
            None,
            False,
            (),
            (),
        )

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("run_7", id="plain"),
            pytest.param("run.7+b-c", id="dot_plus_and_hyphen_inside"),
            pytest.param("_7", id="leading_underscore"),
            pytest.param("7", id="leading_digit"),
            pytest.param("n" * 255, id="255_bytes"),
        ],
    )
    def test_accepts_one_shell_safe_path_component(self, name: str) -> None:
        assert RemoteSetup(working_dir_name=name).working_dir_name == name

    @pytest.mark.parametrize(
        "test_directory",
        [
            "out-test_kernel_trn2_bf16_batch1_seq128",
            "out-test_model_trn2_TIER0_small_tp2_bs4",
            "out-test_model_trn2_GENERALITY_medium_tp2_chunk128",
        ],
    )
    def test_accepts_the_names_the_harness_draws_for_a_test(self, test_directory: str) -> None:
        for _ in range(8):
            name = unique_remote_dir_name(test_directory)

            assert re.fullmatch(rf"{re.escape(test_directory)}_[0-9a-f]{{16}}", name)
            assert RemoteSetup(working_dir_name=name).working_dir_name == name

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("", id="empty"),
            pytest.param(".", id="dot"),
            pytest.param("..", id="dot_dot"),
            pytest.param("a/b", id="nested"),
            pytest.param("/run_7", id="absolute"),
            pytest.param("run_7/", id="trailing_slash"),
            pytest.param("n" * 256, id="256_bytes"),
            pytest.param("é" * 128, id="128_two_byte_characters"),
        ],
    )
    def test_rejects_a_name_that_is_not_one_path_component(self, name: str) -> None:
        with pytest.raises(ValueError, match="working_dir_name must be one path component"):
            RemoteSetup(working_dir_name=name)

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("*", id="glob_star"),
            pytest.param("run_*", id="glob_star_after_a_prefix"),
            pytest.param("run_?", id="glob_question_mark"),
            pytest.param("run_[78]", id="glob_bracket"),
            pytest.param("{run_7,run_8}", id="brace_expansion"),
            pytest.param("a b", id="space"),
            pytest.param("run_7 run_8", id="two_words"),
            pytest.param("a\tb", id="tab"),
            pytest.param("a\nb", id="newline"),
            pytest.param("run_7\n", id="trailing_newline"),
            pytest.param("$(x)", id="command_substitution"),
            pytest.param("$HOME", id="parameter_expansion"),
            pytest.param("`x`", id="backticks"),
            pytest.param("a;b", id="semicolon"),
            pytest.param("a&b", id="ampersand"),
            pytest.param("a|b", id="pipe"),
            pytest.param("a>b", id="redirection"),
            pytest.param("it's", id="single_quote"),
            pytest.param('say"hi"', id="double_quote"),
            pytest.param("a\\b", id="backslash"),
            pytest.param("~", id="tilde"),
            pytest.param("-rf", id="leading_hyphen_that_an_option_could_be"),
            pytest.param(".hidden", id="leading_dot"),
            pytest.param("...", id="three_dots"),
            pytest.param("é", id="non_ascii_letter"),
            pytest.param("é" * 127 + "x", id="255_bytes_with_non_ascii_letters"),
        ],
    )
    def test_rejects_a_name_a_shell_would_not_take_as_one_plain_word(self, name: str) -> None:
        with pytest.raises(ValueError, match="working_dir_name must be one path component"):
            RemoteSetup(working_dir_name=name)

    def test_the_refusal_of_a_name_says_which_characters_are_allowed(self) -> None:
        with pytest.raises(ValueError, match=r"ASCII letters, digits, '_', '\.', '\+' and '-'") as refused:
            RemoteSetup(working_dir_name="*")

        assert "'*'" in str(refused.value)

    def test_a_name_may_hold_only_ascii_letters_digits_and_four_punctuation_marks(self) -> None:
        taken = {char for char in map(chr, range(128)) if _takes_name(f"a{char}b")}

        assert taken == set(string.ascii_letters + string.digits + "_.+-")
        # Whatever the setup takes is a plain word to a shell: nothing in it needs quoting.
        assert all(shlex.quote(f"a{char}b") == f"a{char}b" for char in taken)

    def test_a_name_may_start_only_with_an_ascii_letter_digit_or_underscore(self) -> None:
        taken = {char for char in map(chr, range(128)) if _takes_name(f"{char}ab")}

        assert taken == set(string.ascii_letters + string.digits + "_")

    @pytest.mark.parametrize("wheel", ["a.whl", "wheels/a.whl", "./a.whl", "wheels/a..b.whl"])
    def test_accepts_a_wheel_inside_the_uploaded_directory(self, wheel: str) -> None:
        assert RemoteSetup(wheels=(wheel,)).wheels == (wheel,)

    @pytest.mark.parametrize(
        "wheel",
        [
            pytest.param("", id="empty"),
            pytest.param(".", id="the_directory_itself"),
            pytest.param("/tmp/a.whl", id="absolute"),
            pytest.param("../a.whl", id="above_the_directory"),
            pytest.param("wheels/../a.whl", id="dot_dot_inside"),
            pytest.param("wheels/..", id="ending_in_dot_dot"),
        ],
    )
    def test_rejects_a_wheel_that_is_not_a_file_inside_the_uploaded_directory(self, wheel: str) -> None:
        with pytest.raises(ValueError, match="wheels must be paths inside the uploaded directory"):
            RemoteSetup(wheels=("wheels/fine.whl", wheel))

    def test_wheels_given_as_a_list_are_kept_as_a_tuple(self) -> None:
        listed: Any = ["wheels/a.whl", "wheels/b.whl"]

        setup = RemoteSetup(wheels=listed)

        assert setup.wheels == ("wheels/a.whl", "wheels/b.whl")
        assert setup == RemoteSetup(wheels=("wheels/a.whl", "wheels/b.whl"))
        assert hash(setup) == hash(RemoteSetup(wheels=("wheels/a.whl", "wheels/b.whl")))

    @pytest.mark.parametrize("directory", ["/opt/packages/site", "/", "/opt/a..b/site", "/opt/odd name's/site"])
    def test_accepts_an_absolute_package_directory(self, directory: str) -> None:
        assert RemoteSetup(package_dirs=(directory,)).package_dirs == (directory,)

    @pytest.mark.parametrize(
        "directory",
        [
            pytest.param("", id="empty"),
            pytest.param("site", id="relative"),
            pytest.param("./site", id="relative_to_the_working_directory"),
            pytest.param("/opt/../site", id="dot_dot_inside"),
            pytest.param("/opt/site/..", id="ending_in_dot_dot"),
            pytest.param("/opt/a\nb", id="newline"),
            pytest.param("/opt/site\n", id="trailing_newline"),
            pytest.param("/opt/a\rb", id="carriage_return"),
        ],
    )
    def test_rejects_a_package_directory_that_is_not_absolute_has_a_dot_dot_component_or_a_line_break(
        self, directory: str
    ) -> None:
        with pytest.raises(ValueError, match="package_dirs must be absolute paths") as refused:
            RemoteSetup(package_dirs=("/opt/fine", directory))

        assert repr(directory) in str(refused.value)

    def test_package_directories_given_as_a_list_are_kept_as_a_tuple_in_their_order(self) -> None:
        listed: Any = ["/opt/b", "/opt/a"]

        setup = RemoteSetup(package_dirs=listed)

        assert setup.package_dirs == ("/opt/b", "/opt/a")
        assert setup == RemoteSetup(package_dirs=("/opt/b", "/opt/a"))
        assert hash(setup) == hash(RemoteSetup(package_dirs=("/opt/b", "/opt/a")))


class TestSshHostRemoteSetup:
    """``SshHost.prepare_host`` works in the working directory a setup names, after removing what an earlier run left
    there, makes its virtual environment as the setup asks and installs the setup's wheels into it, all before the body
    runs. The install, which can take longer than a control command is allowed, is given a longer wait. Without a setup
    it works in a new directory of its own, makes a plain virtual environment and installs nothing."""

    @pytest.mark.parametrize(
        "options",
        [pytest.param({}, id="no_setup"), pytest.param({"remote_setup": RemoteSetup()}, id="default_setup")],
    )
    def test_without_options_the_host_works_in_a_new_directory_with_a_plain_virtual_environment(
        self, tmp_path: Path, options: dict[str, Any]
    ) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)

        with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), **options) as working_dir:
            sent_by_the_body = list(shell.sent)

        assert re.fullmatch(rf"{re.escape(host.remote_base_path)}/out-test_case_[0-9a-f]{{16}}", working_dir)
        assert sent_by_the_body == [_venv_command(working_dir)]
        assert shell.sent == [_venv_command(working_dir), f"rm -rf {working_dir}"]
        assert shell.installs == []

    def test_a_chosen_name_is_the_working_directory_and_what_was_left_in_it_is_removed(self, tmp_path: Path) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)
        _write_files(Path(host.remote_base_path) / "run_7", _LEFTOVER)

        with host.prepare_host(
            str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=RemoteSetup(working_dir_name="run_7")
        ) as working_dir:
            held = _tree(Path(working_dir))

        assert working_dir == f"{host.remote_base_path}/run_7"
        assert held == {**_UPLOADED, **thm._VENV}
        # The leftover went before the upload, so the setup after the upload found only what was uploaded.
        assert shell.held_at_setup == _UPLOADED
        assert shell.removals == [(working_dir, _LEFTOVER), (working_dir, {**_UPLOADED, **thm._VENV})]
        assert not Path(working_dir).exists()

    def test_a_leftover_is_removed_even_when_the_working_directory_is_kept_afterwards(self, tmp_path: Path) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)
        _write_files(Path(host.remote_base_path) / "run_7", _LEFTOVER)

        with host.prepare_host(
            str(_artifact_dir(tmp_path)),
            NoopMetricsCollector(),
            skip_remote_cleanup=True,
            remote_setup=RemoteSetup(working_dir_name="run_7"),
        ) as working_dir:
            pass

        assert shell.removals == [(working_dir, _LEFTOVER)]
        assert _tree(Path(working_dir)) == {**_UPLOADED, **thm._VENV}

    def test_a_leftover_that_cannot_be_removed_ends_the_preparation_before_anything_is_uploaded(
        self, tmp_path: Path
    ) -> None:
        removal_error = "rm: cannot remove: Device or resource busy"
        shell = _SetupShell(removal_error=removal_error)
        host = thm._preparing_host(tmp_path, shell)
        leftover = Path(host.remote_base_path) / "run_7"
        _write_files(leftover, _LEFTOVER)

        with pytest.raises(RemoteExecutionException, match="Unable to cleanup remote folder") as excinfo:
            with host.prepare_host(
                str(_artifact_dir(tmp_path)),
                NoopMetricsCollector(),
                remote_setup=RemoteSetup(working_dir_name="run_7"),
            ):
                raise pytest.fail.Exception("the body must not run when the preparation fails")

        assert removal_error in str(excinfo.value)
        assert _tree(leftover) == _LEFTOVER
        assert shell.held_at_setup is None

    def test_the_virtual_environment_sees_the_interpreters_packages_when_asked(self, tmp_path: Path) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)

        with host.prepare_host(
            str(_artifact_dir(tmp_path)),
            NoopMetricsCollector(),
            remote_setup=RemoteSetup(system_site_packages=True),
        ) as working_dir:
            sent_by_the_body = list(shell.sent)

        assert sent_by_the_body == [f"python3 -m venv --system-site-packages {working_dir}/.venv"]
        assert shell.installs == []

    def test_wheels_are_installed_after_the_environment_is_made_and_before_the_body_runs(self, tmp_path: Path) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)

        with host.prepare_host(
            str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=RemoteSetup(wheels=_WHEELS)
        ) as working_dir:
            sent_by_the_body = list(shell.sent)

        assert sent_by_the_body == [_venv_command(working_dir), _install_command(working_dir)]
        # It ran once the upload had filled the working directory and the environment existed.
        [(_, held_at_install)] = shell.installs
        assert held_at_install == {**_UPLOADED, **thm._VENV}

    def test_the_wheel_install_alone_is_given_more_time_than_a_control_command(self, tmp_path: Path) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)
        _write_files(Path(host.remote_base_path) / "run_7", _LEFTOVER)
        setup = RemoteSetup(working_dir_name="run_7", system_site_packages=True, wheels=_WHEELS)

        with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=setup) as working_dir:
            pass

        control = host._comm.CONTROL_COMMAND_TIMEOUT
        removal = f"rm -rf {working_dir}"
        assert shell.timeouts == [
            (removal, control),  # what an earlier run left
            (_venv_command(working_dir, system_site_packages=True), control),
            (_install_command(working_dir), WHEEL_INSTALL_TIMEOUT_SECONDS),
            (removal, control),  # the working directory once the body is done
        ]
        assert WHEEL_INSTALL_TIMEOUT_SECONDS > control

    def test_a_wheel_path_reaches_the_remote_shell_as_one_word(self, tmp_path: Path) -> None:
        wheel = "wheels/odd name's-1.0-py3-none-any.whl"
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)

        with host.prepare_host(
            str(_artifact_dir(tmp_path, {wheel: b"odd"})),
            NoopMetricsCollector(),
            remote_setup=RemoteSetup(wheels=(wheel,)),
        ) as working_dir:
            pass

        [(words, held_at_install)] = shell.installs
        assert words[-1] == f"{working_dir}/{wheel}"
        assert held_at_install[wheel] == b"odd"

    def test_the_paths_of_the_setup_commands_reach_the_remote_shell_as_one_word_each(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stubs = tmp_path / "stubs"
        stubs.mkdir()
        python3 = stubs / "python3"
        python3.write_text(_RECORDING_PYTHON)
        python3.chmod(0o755)
        starts = tmp_path / "starts.log"
        monkeypatch.setenv("PATH", f"{stubs}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("RECORDED_STARTS", str(starts))
        host = thm._make_ssh_host(tmp_path)
        host._comm = _paramiko_comm_on(_LocalShellConnection(), alias=host.ssh_alias)
        working_dir = f"{tmp_path}/odd name's dir/run_7"

        host.__install_prerequisites__(working_dir, RemoteSetup(system_site_packages=True, wheels=_WHEELS))

        venv, install = (line.split("\t") for line in starts.read_text().splitlines())
        assert (venv[1], shlex.split(venv[2])) == (
            str(python3),
            ["-m", "venv", "--system-site-packages", f"{working_dir}/.venv"],
        )
        assert (install[0], install[1]) == ("1", f"{working_dir}/.venv/bin/python")
        assert shlex.split(install[2]) == [
            *["-m", "pip", "install", "--no-deps", "--no-index", "--ignore-installed", "--disable-pip-version-check"],
            *(f"{working_dir}/{wheel}" for wheel in _WHEELS),
        ]

    @pytest.mark.parametrize("name", ["run_7", "run.7", "run+7", "run-7"])
    def test_a_chosen_name_removes_its_own_directory_and_none_beside_it(self, tmp_path: Path, name: str) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)
        base = Path(host.remote_base_path)
        runs = ("run_7", "run.7", "run+7", "run-7", "run.7.bak", "unrelated")
        for run in runs:
            _write_files(base / run, _LEFTOVER)

        with host.prepare_host(
            str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=RemoteSetup(working_dir_name=name)
        ) as working_dir:
            assert working_dir == f"{base}/{name}"

        beside = [run for run in runs if run != name]
        assert sorted(os.listdir(base)) == sorted(beside)
        assert all(_tree(base / run) == _LEFTOVER for run in beside)

    def test_a_failed_install_removes_the_working_directory(self, tmp_path: Path) -> None:
        shell = _SetupShell(install_error=_INSTALL_ERROR)
        host = thm._preparing_host(tmp_path, shell)

        with pytest.raises(
            RemoteExecutionException, match=r"Unable to install 2 wheel\(s\) into \S+/\.venv"
        ) as excinfo:
            with host.prepare_host(
                str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=RemoteSetup(wheels=_WHEELS)
            ):
                raise pytest.fail.Exception("the body must not run when the install fails")

        assert _INSTALL_ERROR in str(excinfo.value)
        assert [held for _, held in shell.removals] == [{**_UPLOADED, **thm._VENV}]
        assert os.listdir(host.remote_base_path) == []

    def test_a_failed_install_keeps_the_working_directory_with_skip_remote_cleanup(self, tmp_path: Path) -> None:
        shell = _SetupShell(install_error=_INSTALL_ERROR)
        host = thm._preparing_host(tmp_path, shell)

        with pytest.raises(RemoteExecutionException, match="Unable to install 2 wheel"):
            with host.prepare_host(
                str(_artifact_dir(tmp_path)),
                NoopMetricsCollector(),
                skip_remote_cleanup=True,
                remote_setup=RemoteSetup(wheels=_WHEELS),
            ):
                raise pytest.fail.Exception("the body must not run when the install fails")

        assert shell.removals == []
        [working_dir] = os.listdir(host.remote_base_path)
        assert _tree(Path(host.remote_base_path) / working_dir) == {**_UPLOADED, **thm._VENV}

    def test_wheels_are_not_installed_when_the_environment_cannot_be_made(self, tmp_path: Path) -> None:
        shell = _SetupShell(venv_error=thm._VENV_ERROR)
        host = thm._preparing_host(tmp_path, shell)
        setup = RemoteSetup(system_site_packages=True, wheels=_WHEELS)

        with pytest.raises(RemoteExecutionException, match="Unable to initialize python virtual env"):
            with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=setup):
                raise pytest.fail.Exception("the body must not run when the setup fails")

        assert shell.installs == []

    @pytest.mark.parametrize(
        ("setup", "expected"),
        [
            pytest.param(None, lambda wd: [_venv_command(wd), f"rm -rf {wd}"], id="no_setup"),
            pytest.param(
                RemoteSetup(system_site_packages=True),
                lambda wd: [_venv_command(wd, system_site_packages=True), f"rm -rf {wd}"],
                id="interpreters_packages",
            ),
            pytest.param(
                RemoteSetup(wheels=_WHEELS),
                lambda wd: [_venv_command(wd), _install_command(wd), f"rm -rf {wd}"],
                id="wheels",
            ),
            pytest.param(
                RemoteSetup(working_dir_name="run_7", system_site_packages=True, wheels=_WHEELS),
                lambda wd: [
                    f"rm -rf {wd}",
                    _venv_command(wd, system_site_packages=True),
                    _install_command(wd),
                    f"rm -rf {wd}",
                ],
                id="every_option_but_package_dirs",
            ),
        ],
    )
    def test_a_setup_without_package_directories_sends_exactly_the_commands_of_one_that_knows_none(
        self, tmp_path: Path, setup: RemoteSetup | None, expected: Callable[[str], list[str]]
    ) -> None:
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell)
        options: dict[str, Any] = {} if setup is None else {"remote_setup": setup}

        with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), **options) as working_dir:
            pass

        assert shell.sent == expected(working_dir)


class _RealVenvShell(_SetupShell):
    """A ``_SetupShell`` whose virtual environment is a real one, made without pip by the interpreter of the tests, so
    that its interpreter reads the ``.pth`` files of its site-packages. Installing wheels is still only recorded."""

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        venv = re.fullmatch(r"python3 -m venv( --system-site-packages)? (\S+)/\.venv", command)
        if venv is None:
            return super().run(command, hide=hide, warn=warn, timeout=timeout)
        self.sent.append(command)
        self.timeouts.append((command, timeout))
        made = f"{shlex.quote(sys.executable)} -m venv --without-pip{venv.group(1) or ''} {venv.group(2)}/.venv"
        return _LocalShellConnection.run(self, made, hide=hide, warn=warn, timeout=timeout)


def _package_dir(root: Path, scripts: Mapping[str, str] | None = None) -> Path:
    """A directory of packages under ``root``, holding a module and, in ``bin``, a file of each of ``scripts``, by name,
    with its text."""
    programs = {f"bin/{name}": text.encode() for name, text in (scripts or {}).items()}
    _write_files(root, {"shared_module.py": b"", **programs})
    return root


def _site_packages(venv: Path) -> Path:
    (site_packages,) = venv.glob("lib/python3*/site-packages")
    return site_packages


class TestSshHostPackageDirs:
    """A setup's package directories must exist on the host before the wheels install; the run's virtual environment then
    lists them in a ``.pth`` file of its site-packages and links their programs into its ``bin``."""

    def test_a_missing_directory_fails_the_setup_before_any_wheel_is_installed_naming_the_host_and_the_directory(
        self, tmp_path: Path
    ) -> None:
        present, missing = _package_dir(tmp_path / "shared/a/site"), tmp_path / "shared/missing/site"
        shell = _SetupShell()
        host = thm._preparing_host(tmp_path, shell, alias="trn2-box")
        setup = RemoteSetup(wheels=_WHEELS, package_dirs=(str(present), str(missing)))

        with pytest.raises(RemoteExecutionException) as refused:
            with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=setup):
                raise pytest.fail.Exception("the body must not run when a package directory is missing")

        message = str(refused.value).splitlines()[0]
        assert "trn2-box" in message and str(missing) in message and str(present) not in message
        assert shell.installs == []
        assert not [command for command in shell.sent if ".pth" in command]
        assert os.listdir(host.remote_base_path) == []

    def test_the_directories_are_checked_after_the_environment_is_made_and_listed_once_the_wheels_are_installed(
        self, tmp_path: Path
    ) -> None:
        first, second = _package_dir(tmp_path / "shared/a/site"), _package_dir(tmp_path / "shared/b/site")
        shell = _RealVenvShell()
        host = thm._preparing_host(tmp_path, shell)
        setup = RemoteSetup(system_site_packages=True, wheels=_WHEELS, package_dirs=(str(first), str(second)))

        with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=setup) as working_dir:
            sent_by_the_body = list(shell.sent)

        venv_command, *checks, install, listing = sent_by_the_body
        assert venv_command == _venv_command(working_dir, system_site_packages=True)
        assert checks == [f"test -d {first}", f"test -d {second}"]
        assert install == _install_command(working_dir)
        assert listing.startswith(f"PYTHONNOUSERSITE=1 {working_dir}/.venv/bin/python -c ")

    def test_each_program_of_a_directory_is_linked_into_the_environment_unless_its_name_is_taken(
        self, tmp_path: Path
    ) -> None:
        first = _package_dir(tmp_path / "shared/a/site", {"tool": "first tool", "only-a": "a", "python": "not python"})
        second = _package_dir(tmp_path / "shared/b/site", {"tool": "second tool", "only-b": "b"})
        without_programs = _package_dir(tmp_path / "shared/c/site")
        shell = _RealVenvShell()
        host = thm._preparing_host(tmp_path, shell)
        setup = RemoteSetup(package_dirs=(str(first), str(without_programs), str(second)))

        with host.prepare_host(str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=setup) as working_dir:
            bin_dir = Path(working_dir) / ".venv" / "bin"
            links = {
                path.name: os.readlink(path) for path in bin_dir.iterdir() if path.name in ("tool", "only-a", "only-b")
            }
            interpreter = os.path.realpath(bin_dir / "python")
            tool_text = (bin_dir / "tool").read_text()

        assert links == {
            "tool": str(first / "bin" / "tool"),
            "only-a": str(first / "bin" / "only-a"),
            "only-b": str(second / "bin" / "only-b"),
        }
        assert tool_text == "first tool"
        assert interpreter != str(first / "bin" / "python")

    def test_every_member_of_a_group_checks_and_lists_the_same_directories(self, tmp_path: Path) -> None:
        directory = _package_dir(tmp_path / "shared/a/site")
        shells = [_RealVenvShell(), _RealVenvShell()]
        a, b = (
            thm._preparing_host(tmp_path, shell, alias=alias) for shell, alias in zip(shells, ("a", "b"), strict=True)
        )
        setup = RemoteSetup(working_dir_name="run_7", package_dirs=(str(directory),))

        with SshHostGroup((a, b)).prepare_host(
            str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=setup
        ) as paths:
            listed = [next(_site_packages(Path(path) / ".venv").glob("*.pth")).read_text() for path in paths]

        assert listed == [f"{directory}\n"] * 2
        assert [[command for command in shell.sent if command.startswith("test -d ")] for shell in shells] == [
            [f"test -d {directory}"]
        ] * 2


class TestLocalHostRemoteSetup:
    """A local host works in the artifact directory and in the controller's own environment."""

    def test_a_local_host_ignores_the_setup_and_runs_nothing(self, tmp_path: Path) -> None:
        artifact_dir = _artifact_dir(tmp_path)
        host = LocalHost("/opt/aws/neuron/bin", "localhost", str(tmp_path / "core_locks"))
        setup = RemoteSetup(working_dir_name="run_7", system_site_packages=True, wheels=_WHEELS)
        before = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*"))

        with (
            patch.object(subprocess, "run", side_effect=AssertionError("a command was run")),
            patch.object(subprocess, "Popen", side_effect=AssertionError("a process was started")),
        ):
            with host.prepare_host(str(artifact_dir), NoopMetricsCollector(), remote_setup=setup) as prepared:
                pass

        assert prepared is None
        assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*")) == before


class TestSshHostGroupRemoteSetup:
    """A group hands its setup to every member, which is then prepared as a single host is."""

    def test_every_member_is_prepared_in_a_directory_of_the_chosen_name(self, tmp_path: Path) -> None:
        shells = [_SetupShell(), _SetupShell()]
        a, b = (
            thm._preparing_host(tmp_path, shell, alias=alias) for shell, alias in zip(shells, ("a", "b"), strict=True)
        )
        setup = RemoteSetup(working_dir_name="run_7", system_site_packages=True, wheels=_WHEELS)

        with SshHostGroup((a, b)).prepare_host(
            str(_artifact_dir(tmp_path)), NoopMetricsCollector(), remote_setup=setup
        ) as paths:
            held = [_tree(Path(path)) for path in paths]
            sent_by_the_body = [list(shell.sent) for shell in shells]

        assert paths == (f"{a.remote_base_path}/run_7", f"{b.remote_base_path}/run_7")
        assert held == [{**_UPLOADED, **thm._VENV}] * 2
        assert sent_by_the_body == [
            [
                f"rm -rf {path}",
                _venv_command(path, system_site_packages=True),
                _install_command(path),
            ]
            for path in paths
        ]
        assert not any(Path(path).exists() for path in paths)


# =============================================================================
# Keeping a soft-joined queue slot while a setup's wheels install.
#
# Each host is reached over a local shell (see thm._heartbeat_host), and its remote executor is the real one, on a
# connection whose channels serve the real lock helper from a local lock directory, so the helper's queue shows what the
# refreshes did.
# =============================================================================


class _CommandObservingShell(_SetupShell):
    """A ``_SetupShell`` that runs ``on_command``, given each command, before the command runs."""

    def __init__(self, on_command: Callable[[str], None], **options: Any) -> None:
        super().__init__(**options)
        self._on_command = on_command

    def run(self, command: str, *, hide: bool, warn: bool, timeout: float) -> fabric2.Result:
        self._on_command(command)
        return super().run(command, hide=hide, warn=warn, timeout=timeout)


def _is_venv(command: str) -> bool:
    return command.startswith("python3 -m venv ")


def _is_install(command: str) -> bool:
    return " -m pip install " in command


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("controller_environment")
class TestSshHostQueueSlotDuringSetup:
    """While a setup's wheels install, the host refreshes the queue slot the attempt soft-joined, as it does while the
    attempt's files upload, so an install that outlasts the lock helper's stale threshold does not cost the attempt its
    place. The install is timed on its own. A setup without wheels is prepared as it always was."""

    _write_locks = thm.TestSshHostPollLoopIntegration._write_locks
    _read_events = thm.TestSshHostPollLoopIntegration._read_events

    def test_refreshes_the_slot_while_the_environment_is_made_and_the_wheels_install(self, tmp_path: Path) -> None:
        """Three refreshes are answered during each of the two steps, none of them sent by the preparing thread, which
        is busy running the step. The refreshes end with the install: the body sees none, and no thread is left."""
        caller = threading.current_thread()
        refreshed_by: dict[str, set[threading.Thread]] = {}

        def refreshed_during(command: str) -> None:
            step = "the environment" if _is_venv(command) else "the install" if _is_install(command) else None
            if step is None:
                return
            polls_before = len(connection.polls())
            thm._wait_until(lambda: len(connection.polls()) >= polls_before + 3, f"three refreshes during {step}")
            refreshed_by[step] = set(connection.polls()[polls_before:])

        host, connection = thm._heartbeat_host(tmp_path, shell=_CommandObservingShell(refreshed_during))
        collector = thm._RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
        threads_before = set(threading.enumerate())

        with host.prepare_host(str(_artifact_dir(tmp_path)), collector, remote_setup=RemoteSetup(wheels=_WHEELS)):
            polls_in_body = len(connection.polls())
            threading.Event().wait(20 * thm._TEST_HEARTBEAT_PERIOD_SECONDS)
            polls_later_in_body = len(connection.polls())

        assert set(refreshed_by) == {"the environment", "the install"}
        assert all(threads and caller not in threads for threads in refreshed_by.values())
        assert polls_in_body == polls_later_in_body
        assert set(threading.enumerate()) - threads_before == set()

    def test_the_environment_and_the_install_are_timed_apart_from_the_upload(self, tmp_path: Path) -> None:
        """The upload's timer has ended when the environment is made, the setup's timer is then running, and it records
        once, for the environment and the install together."""
        collector = thm._RecordingCollector()
        timed_at: dict[str, dict[str, int]] = {}

        def note_what_was_timed(command: str) -> None:
            step = "the environment" if _is_venv(command) else "the install" if _is_install(command) else None
            if step is not None:
                timed_at[step] = {
                    name: len(thm._recorded(collector, name))
                    for name in (MetricName.FILE_TRANSFER_UPLOAD_TIME, MetricName.REMOTE_SETUP_TIME)
                }

        host = thm._preparing_host(tmp_path, _CommandObservingShell(note_what_was_timed))

        with host.prepare_host(str(_artifact_dir(tmp_path)), collector, remote_setup=RemoteSetup(wheels=_WHEELS)):
            pass

        running = {MetricName.FILE_TRANSFER_UPLOAD_TIME: 1, MetricName.REMOTE_SETUP_TIME: 0}
        assert timed_at == {"the environment": running, "the install": running}
        assert len(thm._recorded(collector, MetricName.FILE_TRANSFER_UPLOAD_TIME)) == 1
        assert len(thm._recorded(collector, MetricName.REMOTE_SETUP_TIME)) == 1

    @pytest.mark.parametrize(
        ("setup", "named", "site_packages"),
        [
            pytest.param(None, False, False, id="no_setup"),
            pytest.param(RemoteSetup(), False, False, id="default_setup"),
            pytest.param(RemoteSetup(system_site_packages=True), False, True, id="interpreters_packages"),
            pytest.param(RemoteSetup(working_dir_name="run_7"), True, False, id="chosen_name"),
        ],
    )
    def test_without_wheels_the_slot_is_refreshed_only_while_the_upload_runs(
        self, tmp_path: Path, setup: RemoteSetup | None, named: bool, site_packages: bool
    ) -> None:
        """Without wheels the environment is made once the refreshes have ended, as before, and nothing is timed as a
        setup. The commands sent, and their order, are those of a host with no soft-joined slot."""
        at_the_environment: dict[str, Any] = {}

        def note_the_refreshes(command: str) -> None:
            if _is_venv(command):
                at_the_environment.update(
                    threads=set(threading.enumerate()) - threads_before, polls=len(connection.polls())
                )

        shell = _CommandObservingShell(note_the_refreshes)
        host, connection = thm._heartbeat_host(tmp_path, shell=shell)
        collector = thm._RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
        threads_before = set(threading.enumerate())
        options: dict[str, Any] = {} if setup is None else {"remote_setup": setup}

        with host.prepare_host(str(_artifact_dir(tmp_path)), collector, **options) as working_dir:
            polls_in_body = len(connection.polls())

        removal = f"rm -rf {working_dir}"
        assert at_the_environment == {"threads": set(), "polls": polls_in_body}
        assert shell.sent == [
            *([removal] if named else []),
            _venv_command(working_dir, system_site_packages=site_packages),
            removal,
        ]
        assert thm._recorded(collector, MetricName.REMOTE_SETUP_TIME) == []

    def test_keeps_the_slot_through_an_install_longer_than_the_stale_threshold(self, tmp_path: Path) -> None:
        """The attempt soft-joins at t0 behind locks that end at t0+90, and its wheels take 80 s to install, longer than
        STALE_THRESHOLD, with the slot refreshed every UPLOAD_HEARTBEAT_PERIOD. The lock helper never drops the entry:
        the acquisition finds it still queued and commits it when the locks end."""
        clock = thm._FakeClock(start=thm._REALISTIC_EPOCH)
        periods = [UPLOAD_HEARTBEAT_PERIOD] * 4
        installing = threading.Event()

        def a_period_before_each_of_four_install_polls(verb: str) -> None:
            if verb == "poll" and installing.is_set() and periods:
                clock.sleep(periods.pop(0))

        def install_for_four_periods(command: str) -> None:
            if _is_install(command):
                installing.set()
                thm._wait_until(lambda: not periods, "four refreshes during the install")
                installing.clear()

        host, connection = thm._heartbeat_host(
            tmp_path,
            shell=_CommandObservingShell(install_for_four_periods),
            before_call=a_period_before_each_of_four_install_polls,
        )
        self._write_locks(connection.locks_json, locked_until=int(thm._REALISTIC_EPOCH) + 90)
        collector = thm._RecordingCollector()

        with (
            patch("time.time", clock.time),
            patch("time.sleep", clock.sleep),
            patch("random.uniform", return_value=0.0),
            patch.object(host, "get_instance_type", return_value="trn1"),
        ):
            host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector, remote_setup=RemoteSetup(wheels=_WHEELS)):
                with host.get_core_allocation(collector, collective_ranks=1, lnc_config=2, timeout_seconds=300):
                    committed_at = clock.time()

        events = [event["event"] for event in self._read_events(connection.locks_json)]
        assert 4 * UPLOAD_HEARTBEAT_PERIOD > STALE_THRESHOLD
        assert committed_at == thm._REALISTIC_EPOCH + 90
        assert "PRUNE" not in events and events.count("ENQUEUE") == 1
        assert thm._recorded(collector, MetricName.CORE_LOCK_REENQUEUE_COUNT) == [0]

    def test_a_failed_install_stops_the_refreshes_and_is_the_error_raised(self, tmp_path: Path) -> None:
        shell = _SetupShell(install_error=_INSTALL_ERROR)
        host, connection = thm._heartbeat_host(tmp_path, shell=shell)
        collector = thm._RecordingCollector()
        host.soft_join_queue(collector, collective_ranks=1, lnc_config=2)
        threads_before = set(threading.enumerate())

        with pytest.raises(RemoteExecutionException, match=r"Unable to install 2 wheel\(s\)") as excinfo:
            with host.prepare_host(str(_artifact_dir(tmp_path)), collector, remote_setup=RemoteSetup(wheels=_WHEELS)):
                raise pytest.fail.Exception("the body must not run when the install fails")
        polls_when_raised = len(connection.polls())
        threading.Event().wait(20 * thm._TEST_HEARTBEAT_PERIOD_SECONDS)
        polls_later = len(connection.polls())
        host.abandon_queue()

        assert _INSTALL_ERROR in str(excinfo.value)
        assert polls_later == polls_when_raised
        assert set(threading.enumerate()) - threads_before == set()
        assert [held for _, held in shell.removals] == [{**_UPLOADED, **thm._VENV}]
        assert connection.queue() == []


@pytest.mark.timeout(60)
@pytest.mark.usefixtures("controller_environment")
class TestSshHostGroupQueueSlotDuringSetup:
    """A group member whose setup has wheels installs them as soon as its own upload has ended, while its slot is
    refreshed as during the upload. The group's upload barrier then counts the member as having arrived once the install
    has ended too: the member holds its slot and goes on refreshing it until every member is prepared, and a member
    whose install fails aborts the barrier as one whose upload fails does."""

    def test_a_member_prepared_before_the_others_holds_its_slot_and_refreshes_it_until_they_are_prepared(
        self, tmp_path: Path
    ) -> None:
        """Member a installs its wheels while member b is still uploading, its slot not yet held, so no core of its host
        is set aside for it. Once a is prepared its slot is held with the attempt's hold cap, and a goes on refreshing
        it, held, while b installs: b's install ends only after three more refreshes of a. Once the group is prepared,
        neither slot is refreshed and no thread the preparation started is still running."""
        connections: dict[str, thm._LockHelperConnection] = {}
        a_installing = threading.Event()
        seen: dict[str, list[dict]] = {}

        def a_installs(command: str) -> None:
            if _is_install(command):
                seen["a_installing"] = connections["a"].locked_queue()
                a_installing.set()

        def b_installs_once_a_has_refreshed_its_held_slot_three_times(command: str) -> None:
            if _is_install(command):
                thm._wait_until(lambda: thm._holds_its_slot(connections["a"]), "a to hold its slot")
                polls_when_held = len(connections["a"].polls())
                thm._wait_until(
                    lambda: len(connections["a"].polls()) >= polls_when_held + 3, "three refreshes of a once held"
                )
                seen["a_while_b_installs"] = connections["a"].locked_queue()

        a, connections["a"] = thm._heartbeat_host(tmp_path, alias="a", shell=_CommandObservingShell(a_installs))
        b, connections["b"] = thm._heartbeat_host(
            tmp_path,
            alias="b",
            shell=_CommandObservingShell(b_installs_once_a_has_refreshed_its_held_slot_three_times),
            before_upload=lambda: thm._wait_until(a_installing.is_set, "a to install while b uploads"),
        )
        group, hold_cap = thm._seeded_group(a, b)
        collector = thm._RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        threads_before = set(threading.enumerate())

        with group.prepare_host(str(_artifact_dir(tmp_path)), collector, remote_setup=RemoteSetup(wheels=_WHEELS)):
            polls_in_body = thm._poll_counts(connections)
            threading.Event().wait(20 * thm._TEST_HEARTBEAT_PERIOD_SECONDS)
            polls_later_in_body = thm._poll_counts(connections)

        (while_a_installs,) = seen["a_installing"]
        (while_b_installs,) = seen["a_while_b_installs"]
        assert (while_a_installs.get("hold", False), while_a_installs.get("reserved_region", [])) == (False, [])
        assert (while_b_installs["hold"], while_b_installs["hold_cap"]) == (True, hold_cap)
        assert len(while_b_installs["reserved_region"]) == 4
        assert polls_in_body == polls_later_in_body == thm._poll_counts(connections)
        assert set(threading.enumerate()) - threads_before == set()
        # Only the primary's collector records, and the member's install is timed once.
        assert len(thm._recorded(collector, MetricName.REMOTE_SETUP_TIME)) == 1

    def test_a_member_whose_install_fails_aborts_the_barrier_so_no_member_holds_its_slot(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Member b's install fails while member a is still uploading, which a does only once b has removed its working
        directory. The failure aborts the barrier, which is logged once, naming b and its error, so a's slot is never
        held. The group's preparation raises b's error once every entry is dequeued and both working directories are
        removed, and no thread is left."""
        connections: dict[str, thm._LockHelperConnection] = {}
        shells = {"a": _SetupShell(), "b": _SetupShell(install_error=_INSTALL_ERROR)}
        queue_of_a_when_dequeued: list[list[dict]] = []

        def note_the_queue_of_a_when_dequeued(verb: str) -> None:
            if verb == "dequeue":
                queue_of_a_when_dequeued.append(connections["a"].queue())

        a, connections["a"] = thm._heartbeat_host(
            tmp_path,
            alias="a",
            shell=shells["a"],
            before_upload=lambda: thm._wait_until(
                lambda: bool(shells["b"].removals), "b to fail its install and remove its working directory"
            ),
            before_call=note_the_queue_of_a_when_dequeued,
        )
        b, connections["b"] = thm._heartbeat_host(tmp_path, alias="b", shell=shells["b"])
        group = SshHostGroup((a, b))
        collector = thm._RecordingCollector()
        group.soft_join_queue(collector, collective_ranks=4, lnc_config=2)
        threads_before = set(threading.enumerate())

        with caplog.at_level("INFO"):
            with pytest.raises(RemoteExecutionException, match=r"Unable to install 2 wheel\(s\)") as excinfo:
                with group.prepare_host(
                    str(_artifact_dir(tmp_path)), collector, remote_setup=RemoteSetup(wheels=_WHEELS)
                ):
                    raise pytest.fail.Exception("the body must not run when a member fails to prepare")

        (aborted,) = [
            record.getMessage()
            for record in caplog.records
            if "aborting the group's upload barrier" in record.getMessage()
        ]
        ((entry_of_a,),) = queue_of_a_when_dequeued
        assert getattr(excinfo.value, "failed_host_id", None) == "b"
        assert aborted.startswith("[b] ") and "Unable to install 2 wheel(s)" in aborted
        assert (entry_of_a.get("hold", False), entry_of_a.get("reserved_region", [])) == (False, [])
        assert connections["a"].queue() == connections["b"].queue() == []
        assert [len(shell.removals) for shell in shells.values()] == [1, 1]
        assert set(threading.enumerate()) - threads_before == set()


def _host_manager(tmp_path: Path, *, needs_local_host: bool = False) -> HostManager:
    """A host manager over an empty host-state store in ``tmp_path``. With ``needs_local_host`` it builds the local host,
    on a machine whose platform and core count are stood in for."""
    host_management = sys.modules[HostManager.__module__]
    with (
        patch.object(host_management, "detect_local_platform", return_value=Platforms.TRN2),
        patch.object(LocalHost, "get_total_physical_cores", return_value=8),
    ):
        return HostManager(
            state_store=thm._initialized_store(str(tmp_path), []),
            neuron_installation_path="/opt/aws/neuron/bin",
            ssh_config_path="~/.ssh/config",
            testrun_uid="test-run",
            needs_local_host=needs_local_host,
        )


class TestWorkingDirectoryFor:
    """Before any host is claimed, ``HostManager.working_directory_for`` names the directory the host serving a test will
    work in: the test's output directory once the manager has built the local host, which works there, and otherwise the
    directory of the run's name under the base path, where a host reached over SSH works once prepared with that
    name."""

    def test_a_manager_that_built_the_local_host_names_the_output_directory(self, tmp_path: Path) -> None:
        manager = _host_manager(tmp_path, needs_local_host=True)
        artifacts = str(tmp_path / "out-test_case")

        assert manager.working_directory_for(unique_remote_dir_name("out-test_case"), artifacts) == artifacts

    @pytest.mark.parametrize(
        "aliases",
        [
            pytest.param((), id="no_hosts"),
            pytest.param(("trn2-a", "trn2-b"), id="hosts_reached_over_ssh"),
            pytest.param((HostManager.LOCAL_HOST_ID,), id="a_host_reached_over_ssh_under_the_local_id"),
        ],
    )
    def test_a_manager_without_the_local_host_names_the_directory_of_the_name_under_the_base_path(
        self, tmp_path: Path, aliases: tuple[str, ...]
    ) -> None:
        manager = _host_manager(tmp_path)
        for alias in aliases:
            manager._get_host(alias)
        name = unique_remote_dir_name("out-test_case")

        working_dir = manager.working_directory_for(name, str(tmp_path / "out-test_case"))

        assert working_dir == f"{REMOTE_TESTS_BASE_PATH}/{name}"

    def test_a_local_host_under_another_id_is_not_the_local_host(self, tmp_path: Path) -> None:
        manager = _host_manager(tmp_path)
        manager.target_hosts["elsewhere"] = LocalHost("/opt/aws/neuron/bin", "elsewhere", str(tmp_path / "core_locks"))
        name = unique_remote_dir_name("out-test_case")

        working_dir = manager.working_directory_for(name, str(tmp_path / "out-test_case"))

        assert working_dir == f"{REMOTE_TESTS_BASE_PATH}/{name}"

    def test_the_directory_is_where_the_managers_host_reached_over_ssh_works_once_prepared_with_the_name(
        self, tmp_path: Path
    ) -> None:
        manager = _host_manager(tmp_path)
        artifact_dir = thm._artifact_dir(tmp_path)
        name = unique_remote_dir_name(artifact_dir.name)
        named = manager.working_directory_for(name, str(artifact_dir))
        host = manager._get_host("trn2-a")
        assert isinstance(host, SshHost)
        # Nothing may be made under the default base path, outside tmp_path: every command sent succeeds without running.
        connection = MagicMock()
        connection.run.return_value = MagicMock(failed=False)
        host._comm = connection

        with host.prepare_host(
            str(artifact_dir), NoopMetricsCollector(), remote_setup=RemoteSetup(working_dir_name=name)
        ) as working_dir:
            pass

        assert working_dir == host.remote_full_path == named


def test_the_remote_base_path_is_where_a_host_puts_working_directories_by_default(tmp_path: Path) -> None:
    """A pin on a contract and not a behaviour: callers that build the path of a working directory before the host is
    prepared in it do so from this default."""
    assert REMOTE_TESTS_BASE_PATH == "/tmp/neuronx-cc/tests"
    assert thm._make_ssh_host(tmp_path).remote_base_path == REMOTE_TESTS_BASE_PATH
