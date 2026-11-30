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
"""Merging the artifacts each member of a multi-host capture downloaded into one inference-artifact directory.

Each member's download is staged in ``members/<k>`` of the artifact directory. The merge moves every rank's output
directory, already named by its global rank, to the top of the artifact directory and places the primary member's log
and profile files there, where a capture on one host leaves them. Every member keeps its own log and debug output in
its staging directory. Nothing moves unless each member staged only its own ranks, nothing from an earlier attempt is
in the way, and every expected rank holds every expected output file, non-empty.

The world here has 8 ranks on two members of 4; the primary member 0 also downloaded its profile trace and the files
derived from it. The kernel has one named output and runs twice, saving both executions' outputs.
"""

import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from test.utils.artifact_merge import (
    ArtifactCoverageError,
    ArtifactMergeError,
    CoverageSpec,
    MemberArtifactLayout,
    MergeProblemKind,
    MergeReport,
    member_staging_dir,
    merge_member_artifacts,
)
from test.utils.inference_execution import declared_capture_artifacts
from test.utils.metrics_collector import IMetricsCollector, MetricName, MetricsCollector, NoopMetricsCollector

_WORLD_SIZE = 8
_LAYOUTS = (
    MemberArtifactLayout(member_index=0, global_rank_range=range(0, 4), primary=True),
    MemberArtifactLayout(member_index=1, global_rank_range=range(4, 8), primary=False),
)
# Both executions' file names for the kernel's one output.
_RUN_FILES = ("out", "out.2")


class _RecordingCollector(NoopMetricsCollector):
    """Keeps every recorded metric, so the values a merge records can be read back."""

    def __init__(self) -> None:
        super().__init__()
        self.metrics: list[tuple[str, float, str]] = []

    def record_metric(self, name: str, value: float, unit: str = "None") -> None:  # noqa: D102
        self.metrics.append((name, value, unit))


@pytest.fixture
def infer_dir(tmp_path: Path) -> Path:
    """The inference-artifact directory, under the test's artifact directory."""
    return tmp_path / "infer_result"


def _coverage() -> CoverageSpec:
    return CoverageSpec.for_saved_outputs(range(_WORLD_SIZE), ["out"], num_runs=2, save_all_outputs=True)


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode() if isinstance(content, str) else content)


def _staging(infer_dir: Path, member_index: int) -> Path:
    return Path(member_staging_dir(str(infer_dir), member_index))


def _stage_rank(infer_dir: Path, member_index: int, rank: int) -> None:
    """Stage, in member ``member_index``'s download, the output directory of global rank ``rank``."""
    for name in _RUN_FILES:
        _write(_staging(infer_dir, member_index) / f"output_worker_{rank}" / name, f"rank {rank} {name}")


def _show_session(cycles: int) -> str:
    """A show-session summary of one run in which physical core 0 took ``cycles``."""
    return json.dumps({"NeffNodes": [{"NodeInfo": {"Graphs": [{"NC": 0, "CycleCount": cycles}]}}]})


def _stage_world(infer_dir: Path) -> None:
    """Stage what each member downloads: its own ranks' outputs, its log and its debug output; the profiled primary
    member also its trace, the summaries derived from it and its profiler database."""
    for layout in _LAYOUTS:
        for rank in layout.global_rank_range:
            _stage_rank(infer_dir, layout.member_index, rank)
        staging = _staging(infer_dir, layout.member_index)
        _write(staging / "log-infer.txt", f"member {layout.member_index} log")
        _write(staging / "debug_output" / "dump.bin", f"member {layout.member_index} dump")
    primary = _staging(infer_dir, 0)
    _write(primary / "profile_rank_0.ntff", "trace of rank 0")
    _write(primary / "show_session_0.json", _show_session(1000))
    _write(primary / "ntff.json", "{}")
    _write(primary / "profiler_db" / "part-0.parquet", "profile rows")


def _drop_a_run_output(infer_dir: Path) -> None:
    """Remove the second execution's output of rank 3, which member 0 runs."""
    (_staging(infer_dir, 0) / "output_worker_3" / "out.2").unlink()


def _drop_member_1(infer_dir: Path) -> None:
    """Remove everything member 1 downloaded, as when its download produced nothing."""
    shutil.rmtree(_staging(infer_dir, 1))


def _tree(directory: Path) -> dict[str, bytes]:
    """Every file under ``directory``, by its POSIX path relative to ``directory``, with its contents."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _merge(
    infer_dir: Path,
    *,
    layouts: Sequence[MemberArtifactLayout] = _LAYOUTS,
    collector: IMetricsCollector | None = None,
) -> MergeReport:
    return merge_member_artifacts(
        str(infer_dir), layouts, _coverage(), collector=collector if collector is not None else NoopMetricsCollector()
    )


def _rejected(
    infer_dir: Path,
    error: type[ArtifactMergeError] = ArtifactMergeError,
    collector: IMetricsCollector | None = None,
) -> ArtifactMergeError:
    """The error a merge of ``infer_dir`` raises, checked to have left every file where it was."""
    before = _tree(infer_dir)
    with pytest.raises(error) as excinfo:
        _merge(infer_dir, collector=collector)
    assert _tree(infer_dir) == before, "a rejected merge moves nothing"
    return excinfo.value


def _problems(error: ArtifactMergeError) -> set[tuple[MergeProblemKind, str]]:
    return {(problem.kind, problem.path) for problem in error.problems}


class TestMergedLayout:
    def test_ranks_join_the_primary_members_log_and_profile_files_at_the_top(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)

        report = _merge(infer_dir)

        rank_outputs = {
            f"output_worker_{rank}/{name}": f"rank {rank} {name}".encode()
            for rank in range(_WORLD_SIZE)
            for name in _RUN_FILES
        }
        assert _tree(infer_dir) == {
            **rank_outputs,
            "log-infer.txt": b"member 0 log",
            "profile_rank_0.ntff": b"trace of rank 0",
            "show_session_0.json": _show_session(1000).encode(),
            "ntff.json": b"{}",
            "profiler_db/part-0.parquet": b"profile rows",
            "members/0/log-infer.txt": b"member 0 log",
            "members/0/debug_output/dump.bin": b"member 0 dump",
            "members/1/log-infer.txt": b"member 1 log",
            "members/1/debug_output/dump.bin": b"member 1 dump",
        }
        assert sorted(os.listdir(infer_dir / "members")) == ["0", "1"]
        assert report == MergeReport(
            ranks_merged=_WORLD_SIZE,
            root_artifacts=("log-infer.txt", "ntff.json", "profile_rank_0.ntff", "profiler_db", "show_session_0.json"),
            diagnostics_kept=(
                "members/0/debug_output",
                "members/0/log-infer.txt",
                "members/1/debug_output",
                "members/1/log-infer.txt",
            ),
        )

    def test_profile_summaries_read_from_the_top_are_the_primary_members_alone(
        self, tmp_path: Path, infer_dir: Path
    ) -> None:
        _stage_world(infer_dir)
        _write(_staging(infer_dir, 0) / "log-infer.txt", "NEURON_PROFILE_CAPTURE_TIME: 1.5\n")
        # Another member's summaries of its own physical core 0, as if it had been profiled too.
        _write(_staging(infer_dir, 1) / "log-infer.txt", "NEURON_PROFILE_CAPTURE_TIME: 7.25\n")
        _write(_staging(infer_dir, 1) / "show_session_0.json", _show_session(9000))

        _merge(infer_dir)

        collector = MetricsCollector()
        collector.parse_artifacts(str(tmp_path), infer_dir.name, "trn2")
        assert collector.get_metric(MetricName.NEURON_PROFILE_CAPTURE_TIME) == 1.5
        assert collector.get_metric(MetricName.TPB_SG_CYCLES_SUM) == 1000
        assert (_staging(infer_dir, 1) / "show_session_0.json").read_text() == _show_session(9000)

    def test_output_files_beyond_the_expected_ones_move_with_their_rank(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)
        _write(_staging(infer_dir, 1) / "output_worker_7" / "unnamed_output", "an output the test does not name")

        _merge(infer_dir)

        assert (infer_dir / "output_worker_7" / "unnamed_output").read_text() == "an output the test does not name"


class TestRejectedStaging:
    def test_an_output_directory_outside_the_members_ranks_is_an_unexpected_rank(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)
        # Member 0 numbered rank 3's outputs as rank 9, which no member runs.
        staging = _staging(infer_dir, 0)
        (staging / "output_worker_3").rename(staging / "output_worker_9")

        error = _rejected(infer_dir)

        # The misnumbered directory is what is wrong, so the error is not one of coverage alone.
        assert not isinstance(error, ArtifactCoverageError)
        assert _problems(error) == {
            (MergeProblemKind.UNEXPECTED_RANK, "members/0/output_worker_9"),
            (MergeProblemKind.MISSING_OUTPUT, "members/0/output_worker_3/out"),
            (MergeProblemKind.MISSING_OUTPUT, "members/0/output_worker_3/out.2"),
        }
        assert "rank 9 is outside member 0's global ranks 0..3" in str(error)

    def test_a_rank_staged_by_two_members_is_a_duplicate_rank(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)
        # Member 0 also wrote rank 5, which is member 1's.
        _stage_rank(infer_dir, 0, 5)

        error = _rejected(infer_dir)

        assert _problems(error) == {
            (MergeProblemKind.DUPLICATE_RANK, "output_worker_5"),
            (MergeProblemKind.UNEXPECTED_RANK, "members/0/output_worker_5"),
        }
        assert "rank 5 is staged by members 0 and 1" in str(error)

    @pytest.mark.parametrize("name", ["output_worker_05", "output_worker_x", "output_worker_"])
    def test_an_output_directory_not_named_by_a_global_rank_is_unexpected(self, infer_dir: Path, name: str) -> None:
        _stage_world(infer_dir)
        _write(_staging(infer_dir, 1) / name / "out", "outputs of no rank")

        error = _rejected(infer_dir)

        assert _problems(error) == {(MergeProblemKind.UNEXPECTED_RANK, f"members/1/{name}")}

    def test_entries_already_in_the_artifact_directory_are_stale(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)
        _write(infer_dir / "output_worker_3" / "out", "rank 3 of an earlier attempt")
        _write(infer_dir / "log-infer.txt", "log of an earlier attempt")
        # Staging left by an earlier attempt with more members.
        _write(infer_dir / "members" / "2" / "log-infer.txt", "member 2 of an earlier attempt")

        error = _rejected(infer_dir)

        assert _problems(error) == {
            (MergeProblemKind.STALE_ARTIFACT, "output_worker_3"),
            (MergeProblemKind.STALE_ARTIFACT, "log-infer.txt"),
            (MergeProblemKind.STALE_ARTIFACT, "members/2"),
        }


class TestCoverage:
    def test_a_missing_run_output_names_its_rank_and_file(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)
        _drop_a_run_output(infer_dir)
        collector = _RecordingCollector()

        error = _rejected(infer_dir, ArtifactCoverageError, collector)

        assert isinstance(error, ArtifactCoverageError)
        assert error.missing == ((3, "out.2"),)
        assert _problems(error) == {(MergeProblemKind.MISSING_OUTPUT, "members/0/output_worker_3/out.2")}
        assert "rank 3 output out.2 is absent" in str(error)
        # Every rank but rank 3 holds every expected output.
        assert collector.metrics == [(MetricName.OUTPUT_COVERAGE_RANK_COUNT, 7, "Count")]

    def test_an_empty_output_file_does_not_cover_its_rank(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)
        (_staging(infer_dir, 1) / "output_worker_6" / "out").write_bytes(b"")

        error = _rejected(infer_dir, ArtifactCoverageError)

        assert isinstance(error, ArtifactCoverageError)
        assert error.missing == ((6, "out"),)
        assert "rank 6 output out is empty" in str(error)

    def test_a_member_that_staged_nothing_leaves_each_of_its_rank_outputs_missing(self, infer_dir: Path) -> None:
        _stage_world(infer_dir)
        _drop_member_1(infer_dir)
        collector = _RecordingCollector()

        error = _rejected(infer_dir, ArtifactCoverageError, collector)

        assert isinstance(error, ArtifactCoverageError)
        assert error.missing == tuple((rank, name) for rank in range(4, 8) for name in _RUN_FILES)
        # Only member 0's four ranks hold every expected output.
        assert collector.metrics == [(MetricName.OUTPUT_COVERAGE_RANK_COUNT, 4, "Count")]

    def test_records_how_many_ranks_have_every_expected_output(self, infer_dir: Path) -> None:
        """A complete merge counts every rank; a merge refused for missing outputs counts the ranks it found whole (see
        the tests above)."""
        _stage_world(infer_dir)
        collector = _RecordingCollector()

        _merge(infer_dir, collector=collector)

        assert collector.metrics == [(MetricName.OUTPUT_COVERAGE_RANK_COUNT, _WORLD_SIZE, "Count")]


class TestCoverageSpec:
    @pytest.mark.parametrize(
        ("num_runs", "save_all_outputs", "files"),
        [
            (1, False, {"out", "k_out"}),
            (3, True, {"out", "out.2", "out.3", "k_out", "k_out.2", "k_out.3"}),
            (3, False, {"out.3", "k_out.3"}),
        ],
        ids=["one_run", "every_run_saved", "last_run_saved"],
    )
    def test_expects_the_files_the_capture_is_declared_to_write_for_each_rank(
        self, num_runs: int, save_all_outputs: bool, files: set[str]
    ) -> None:
        spec = CoverageSpec.for_saved_outputs(
            range(4, 8), ["out", "k_out"], num_runs=num_runs, save_all_outputs=save_all_outputs
        )

        assert spec.output_files_per_rank == files
        declared = declared_capture_artifacts(["out", "k_out"], range(4, 8), num_runs, save_all_outputs, ())
        assert {f"output_worker_{rank}/{name}" for rank in spec.ranks for name in files} == declared.required

    @pytest.mark.parametrize(
        ("ranks", "files", "error"),
        [
            (range(4), frozenset(), ValueError),
            (range(4), frozenset({"output_worker_0/out"}), ValueError),
            (range(4), frozenset({".."}), ValueError),
            (range(4), "out", TypeError),
            (range(0), frozenset({"out"}), ValueError),
            (range(0, 8, 2), frozenset({"out"}), ValueError),
        ],
        ids=["no_files", "path_not_name", "parent_dir", "lone_string", "no_ranks", "ranks_with_gaps"],
    )
    def test_refuses_a_spec_it_could_not_check(
        self, ranks: range, files: frozenset[str], error: type[Exception]
    ) -> None:
        with pytest.raises(error):
            CoverageSpec(ranks, files)

    def test_covers_the_rank_outputs_the_members_are_declared_to_write_but_not_their_traces(self) -> None:
        """Each member declares its own ranks' outputs, run suffixes included, and the primary member its trace too,
        which is no rank's output."""
        declared = [
            declared_capture_artifacts(["out", "k_out"], range(0, 4), 2, True, ["profile_rank_0.ntff"]),
            declared_capture_artifacts(["out", "k_out"], range(4, 8), 2, True, ()),
        ]

        spec = CoverageSpec.from_declared(range(_WORLD_SIZE), declared)

        assert spec == CoverageSpec(range(_WORLD_SIZE), frozenset({"out", "out.2", "k_out", "k_out.2"}))

    @pytest.mark.parametrize(
        "declared",
        [
            [declared_capture_artifacts([], range(0, 4), 1, False, ["profile_rank_0.ntff"])],
            [declared_capture_artifacts(["out"], None, 1, False, ())],
            [
                declared_capture_artifacts(["out"], range(0, 4), 1, False, ()),
                declared_capture_artifacts(["out"], range(8, 12), 1, False, ()),
            ],
        ],
        ids=["no_output_declared", "outputs_of_no_rank", "a_rank_outside_the_world"],
    )
    def test_refuses_declarations_whose_rank_coverage_it_could_not_check(self, declared) -> None:
        with pytest.raises(ValueError):
            CoverageSpec.from_declared(range(_WORLD_SIZE), declared)


class TestLayouts:
    @pytest.mark.parametrize(
        "layouts",
        [
            (MemberArtifactLayout(0, range(0, 4), True), MemberArtifactLayout(1, range(5, 8), False)),
            (MemberArtifactLayout(0, range(0, 5), True), MemberArtifactLayout(1, range(4, 8), False)),
            (MemberArtifactLayout(1, range(4, 8), False), MemberArtifactLayout(0, range(0, 4), True)),
            (MemberArtifactLayout(0, range(0, 4), False), MemberArtifactLayout(1, range(4, 8), False)),
            (MemberArtifactLayout(0, range(0, 4), True), MemberArtifactLayout(1, range(4, 8), True)),
        ],
        ids=["rank_gap", "rank_overlap", "out_of_member_order", "no_primary", "two_primaries"],
    )
    def test_refuses_members_that_do_not_split_the_ranks_once_around_one_primary(
        self, infer_dir: Path, layouts: tuple[MemberArtifactLayout, ...]
    ) -> None:
        _stage_world(infer_dir)
        before = _tree(infer_dir)

        with pytest.raises(ValueError):
            _merge(infer_dir, layouts=layouts)

        assert _tree(infer_dir) == before

    @pytest.mark.parametrize(
        ("member_index", "ranks"),
        [(-1, range(4)), (True, range(4)), (0, range(0)), (0, range(0, 8, 2)), (0, range(-1, 3))],
        ids=["negative_index", "bool_index", "no_ranks", "ranks_with_gaps", "negative_rank"],
    )
    def test_a_layout_needs_a_member_index_and_a_run_of_global_ranks(self, member_index: int, ranks: range) -> None:
        with pytest.raises(ValueError):
            MemberArtifactLayout(member_index, ranks, primary=True)
