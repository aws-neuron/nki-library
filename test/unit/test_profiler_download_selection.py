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
"""Run profile staging and real artifact transfer code without hardware or network access."""

import shlex
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ..utils.host_io import RemoteParamikoIO, RemoteS3IO, ScpIO
from ..utils.host_management import LocalHost
from ..utils.kernel_backend import _files_to_copy
from ..utils.metrics_collector import MetricName, MetricsCollector
from ..utils.profiler_tables import profile_table_files, read_profile_summary
from ..utils.profiler_utils import MemberLayout, ProfilerCommands
from .test_group_inference_integration import _LocalPipeChannel
from .test_host_io import _LocalShellTransport

_SUMMARY = {"total_time": 1e-3, "total_exec_time": 8e-4, "mbu_estimated_percent": 0.25}


def _profile_commands(tmp_path, layout, **options):
    template = tmp_path / "template"
    template.mkdir()
    table = pd.DataFrame([_SUMMARY])
    if layout == "single":
        table.to_parquet(template / "Summary.parquet", index=False)
    elif layout in ("shards", "placeholder"):
        table.iloc[:0].to_parquet(template / "Summary_2.parquet", index=False)
        table.to_parquet(template / "Summary_10.parquet", index=False)
        if layout == "placeholder":
            (template / "Summary.parquet").touch()
    # Other tables, malformed shard names, and nested files must not enter a summary-only download.
    for name in ("Instruction_0.parquet", "DmaPacket.parquet", "Summary_extra.parquet", "Summary_1x.parquet"):
        (template / name).write_bytes(b"bulk table data" * 4096)
    (template / "nested").mkdir()
    (template / "nested" / "Summary.parquet").write_bytes(b"not a top-level table")
    explorer = tmp_path / "explorer"
    explorer.write_text(
        "#!/bin/bash\n"
        "if [[ $1 == show-session ]]; then echo '{}'; exit 0; fi\n"
        "for arg in \"$@\"; do\n"
        "  if [[ $arg == --output-file=* ]]; then db=${arg#--output-file=}; fi\n"
        "done\n"
        "mkdir -p \"$db\"\n"
        f"cp -R {shlex.quote(str(template))}/. \"$db/\"\n"
    )
    explorer.chmod(0o755)
    commands = ProfilerCommands(
        num_runs=options.pop("num_runs", 1),
        profile_all_runs=options.pop("profile_all_runs", False),
        profiler_binary_path=str(explorer),
        explorer_binary_path=str(explorer),
        kernel_input_args="",
        metrics_enabled=options.pop("metrics_enabled", True),
        **options,
    )
    source = tmp_path / "source"
    source.mkdir()
    for name in commands.expected_ntff_files:
        (source / name).write_bytes(b"raw trace")
    (source / "out").write_bytes(b"kernel output")
    with (source / "log-infer.txt").open("w") as log:
        subprocess.run(
            ["bash", "-c", commands.get_post_lock_command()],
            cwd=source,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=10,
        )
    return commands, source, template


def _download(backend, source, destination, commands, collector, monkeypatch):
    selector = _files_to_copy(commands, False)
    stdout = 'saved output "out" as "out"'
    if backend == "local":
        host = LocalHost("/unused", "local", str(source))
        return Path(host._collect_artifacts(str(source), stdout, selector, collector))
    if backend == "scp":
        directory = ScpIO("/unused", "host", str(source), collector)
        monkeypatch.setattr(directory, "_ssh_cmd", lambda command: ["bash", "-c", command])
    else:
        transport = _LocalShellTransport()
        if backend == "paramiko":
            monkeypatch.setattr(transport, "open_channel", _LocalPipeChannel)
            directory = RemoteParamikoIO(transport, str(source), collector)
        else:
            # The real remote archive, checksum, download, and extraction path; only S3 is a local copy.
            s3_object = destination.parent / "s3-object.tar"
            client = MagicMock()
            client.download_file.side_effect = lambda bucket, key, path: shutil.copyfile(s3_object, path)
            monkeypatch.setattr("test.utils.host_io.get_s3_client_and_session", lambda _: (client, MagicMock()))
            monkeypatch.setattr("test.utils.host_io.generate_s3_key", lambda *_: "artifacts.tar")
            monkeypatch.setattr(
                "test.utils.host_io.build_remote_s3_cli_command",
                lambda bucket, key, path, creds, direction, region: (
                    f"cp {shlex.quote(path)} {shlex.quote(str(s3_object))}"
                ),
            )
            directory = RemoteS3IO(
                transport, str(source), MagicMock(bucket="bucket", profile=None, region="us-east-1"), collector
            )
    return Path(directory.download(str(destination), selector(stdout)))


@pytest.mark.parametrize("backend", ["local", "scp", "paramiko", "s3"])
@pytest.mark.parametrize("layout", ["single", "shards", "placeholder"])
@pytest.mark.parametrize("mode", ["metrics", "analysis", "separation"])
def test_download_keeps_only_needed_profile_tables(tmp_path, monkeypatch, backend, layout, mode):
    commands, source, template = _profile_commands(
        tmp_path, layout, perf_analysis_enabled=mode == "analysis", separation_pass_enabled=mode == "separation"
    )
    collector = MetricsCollector()
    collector.start_test()
    downloaded = _download(backend, source, tmp_path / "download", commands, collector, monkeypatch)
    db = downloaded / "profiler_db"
    assert read_profile_summary(db) == _SUMMARY
    assert (downloaded / "out").read_bytes() == b"kernel output"
    assert (downloaded / commands.expected_ntff_files[0]).read_bytes() == b"raw trace"
    assert (downloaded / "show_session_0.json").is_file()
    assert not (downloaded / "profiler_db_full").exists()
    if mode == "metrics":
        expected = {p.name for p in profile_table_files(template, "Summary")}
        if layout == "placeholder":
            expected.add("Summary.parquet")
        assert {p.name for p in db.iterdir()} == expected
        # Full tables remain available on the execution host, not destroyed by staging.
        assert (source / "profiler_db_full" / "Instruction_0.parquet").is_file()
    else:
        expected = {p.relative_to(template) for p in template.rglob("*") if p.is_file()}
        assert {p.relative_to(db) for p in db.rglob("*") if p.is_file()} == expected

    collector._parse_profile_summaries(downloaded, "trn2")
    assert collector.get_metric(MetricName.INFERENCE_TIME) == pytest.approx(1e-3)
    assert collector.get_metric(MetricName.MBU_ESTIMATED_PERCENT) == 25


def test_each_profiled_run_and_rank_gets_its_own_summary(tmp_path, monkeypatch):
    commands, source, _ = _profile_commands(
        tmp_path, "shards", num_runs=3, profile_all_runs=True, collective_ranks=2, profile_all_ranks=True
    )
    collector = MetricsCollector()
    collector.start_test()
    downloaded = _download("scp", source, tmp_path / "download", commands, collector, monkeypatch)
    assert commands.expected_parquet_dirs == [f"profiler_db_{i}" for i in range(6)]
    for name in commands.expected_parquet_dirs:
        assert read_profile_summary(downloaded / name) == _SUMMARY
        assert not (downloaded / name / "Instruction_0.parquet").exists()
    collector._parse_profile_summaries(downloaded, "trn2")
    assert collector.get_metric(MetricName.ACTIVE_INFERENCE_TIME_SAMPLES) == 6


def test_missing_summary_does_not_download_full_database_as_fallback(tmp_path, monkeypatch):
    commands, source, _ = _profile_commands(tmp_path, "missing")
    collector = MetricsCollector()
    collector.start_test()
    collector.record_timer(MetricName.INFERENCE_TIME, 2.5)
    downloaded = _download("scp", source, tmp_path / "download", commands, collector, monkeypatch)
    assert list((downloaded / "profiler_db").iterdir()) == []
    collector._parse_profile_summaries(downloaded, "trn2")
    assert collector.get_metric(MetricName.INFERENCE_TIME) == 2.5
    assert collector.get_metric(MetricName.MBU_ESTIMATED_PERCENT) == -1


@pytest.mark.parametrize(
    "options",
    [
        {"hw_profile_enabled": False},
        {"metrics_enabled": False},
        {"collective_ranks": 2, "member_layout": MemberLayout(2, 1, 1, profile_this_member=False)},
    ],
)
def test_no_staging_without_profile_export(tmp_path, options):
    commands, source, _ = _profile_commands(tmp_path, "single", **options)
    assert commands.expected_parquet_dirs == []
    assert not list(source.glob("profiler_db*"))
