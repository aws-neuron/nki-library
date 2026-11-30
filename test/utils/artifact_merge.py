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
"""Merge the artifacts each member of a multi-host capture downloaded into one inference-artifact directory.

A capture that spans several hosts runs one capture process per member host, each on a consecutive run of global
ranks, and each writes a rank's outputs to that rank's output directory, already named by its global rank. Each
member's download lands in a staging directory of its own, ``members/<k>`` of the artifact directory. The merge then
gives the artifact directory the layout a capture on one host leaves: every rank output directory at the top, next to
the primary member's log, raw profile traces and the files derived from them, which the consumers of a single-host
artifact directory read there. Everything else a member downloaded, its own log and debug output among them, stays in
its staging directory, so no other member's summary is read as the capture's.

Everything is checked before anything moves, and nothing moves when a check fails: a member's output directory of a
rank it does not run, a rank staged by more than one member, an entry already in the artifact directory before the
merge, which an earlier attempt left there, and an expected output file that is absent or empty each fail the merge,
leaving every staging directory as it was downloaded.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import shutil
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from .inference_execution import (
    RANK_OUTPUT_DIRECTORY_PREFIX,
    CaptureArtifactSet,
    declared_capture_artifacts,
    rank_output_directory,
)
from .metrics_collector import IMetricsCollector, MetricName

# Directory of the artifact directory that holds each member's staged download, in a subdirectory named by the
# member's index.
MEMBER_STAGING_DIR = "members"

# Log of a capture and of the profile processing that follows it.
_CAPTURE_LOG = "log-infer.txt"
# Raw profile traces and the summaries and profiler databases derived from them.
_PROFILE_FILE_PATTERNS = ("*.ntff", "show_session_*.json", "ntff*.json", "profiler_db*")
# Problems named in an error message before the rest are only counted.
_MAX_LISTED_PROBLEMS = 10


class MergeProblemKind(Enum):
    """Why the members' staged artifacts cannot be merged."""

    STALE_ARTIFACT = "stale artifact"  # in the artifact directory before the merge, so not this attempt's download
    UNEXPECTED_RANK = "unexpected rank"  # an output directory of a rank its member does not run, or of no rank
    DUPLICATE_RANK = "duplicate rank"  # a rank whose output directory more than one member staged
    MISSING_OUTPUT = "missing output"  # an expected output file of an expected rank, absent or empty


@dataclass(frozen=True)
class MergeProblem:
    """One reason the members' staged artifacts cannot be merged.

    Attributes:
        kind: What is wrong.
        path: The entry concerned, relative to the artifact directory with ``/`` separators: where it is staged or
            already is, or, for a rank staged twice, where its output directory would be merged to.
        detail: What is wrong with the entry.
    """

    kind: MergeProblemKind
    path: str
    detail: str

    def describe(self) -> str:
        """One line naming the problem, its entry and what is wrong with it."""
        return f"{self.kind.value} {self.path}: {self.detail}"


class ArtifactMergeError(Exception):
    """The members' staged artifacts cannot be merged into the artifact directory, so nothing was moved.

    ``problems`` lists every problem found.
    """

    def __init__(self, artifact_dir: str, problems: Iterable[MergeProblem]) -> None:
        self.artifact_dir = artifact_dir
        self.problems = tuple(problems)
        super().__init__(_message(self._summary(), self.problems))

    def _summary(self) -> str:
        return (
            f"Cannot merge the member artifacts staged in {self.artifact_dir}: {_count(len(self.problems), 'problem')}"
        )


class ArtifactCoverageError(ArtifactMergeError):
    """The only problems are expected output files of expected ranks that are absent or empty, so nothing was moved.

    ``missing`` names each such file as a (global rank, file name) pair, in rank order.
    """

    def __init__(self, artifact_dir: str, problems: Iterable[MergeProblem], missing: Iterable[tuple[int, str]]) -> None:
        self.missing = tuple(missing)
        super().__init__(artifact_dir, problems)

    def _summary(self) -> str:
        return (
            f"The member artifacts staged in {self.artifact_dir} do not cover every expected rank output: "
            f"{_count(len(self.missing), 'expected output file')} absent or empty"
        )


@dataclass(frozen=True)
class MemberArtifactLayout:
    """Where one member's download is staged, and what the merge takes from it.

    Attributes:
        member_index: Position of the member in rank order; its download is staged in ``members/<member_index>``.
        global_rank_range: Global ranks the member runs, whose output directories are the only ones it may stage.
        primary: Whether the member's log and profile files go to the top of the artifact directory, where they stand
            for the whole capture. Exactly one member of a merge is primary.

    Raises:
        ValueError: ``member_index`` is not a non-negative integer, or ``global_rank_range`` is not a non-empty run of
            consecutive non-negative ranks.
    """

    member_index: int
    global_rank_range: range
    primary: bool

    def __post_init__(self) -> None:
        index = self.member_index
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"member_index must be a non-negative integer, got {index!r}")
        _check_rank_run("global_rank_range", self.global_rank_range)


@dataclass(frozen=True)
class CoverageSpec:
    """The output files every expected rank must hold, non-empty, for the members' artifacts to merge.

    Other files in a rank's output directory, such as outputs the test does not name, are allowed and are merged with
    their rank.

    Attributes:
        ranks: Global ranks whose output directories the merged artifact directory must hold.
        output_files_per_rank: Names of the files each of those directories must hold, run suffixes included.

    Raises:
        TypeError: ``output_files_per_rank`` is a single string.
        ValueError: ``ranks`` is not a non-empty run of consecutive non-negative ranks, or ``output_files_per_rank``
            is empty or holds something other than file names.
    """

    ranks: range
    output_files_per_rank: frozenset[str]

    def __post_init__(self) -> None:
        _check_rank_run("ranks", self.ranks)
        # A lone string would otherwise be read as a set of one-character file names.
        if isinstance(self.output_files_per_rank, str):
            raise TypeError(
                f"output_files_per_rank must be a collection of file names, got the string {self.output_files_per_rank!r}"
            )
        files = frozenset(self.output_files_per_rank)
        if not files:
            raise ValueError("coverage needs at least one expected output file per rank; an empty set checks nothing")
        for name in files:
            if not isinstance(name, str) or name in ("", ".", "..") or "/" in name:
                raise ValueError(f"expected output {name!r} must be the name of a file in a rank's output directory")
        object.__setattr__(self, "output_files_per_rank", files)

    @classmethod
    def for_saved_outputs(
        cls, ranks: range, output_files: Iterable[str], *, num_runs: int, save_all_outputs: bool
    ) -> CoverageSpec:
        """Coverage of the outputs a capture saves for each of ``ranks``: every execution's when ``save_all_outputs``,
        else only the last's, under the names the capture saves them as.

        Args:
            ranks: Global ranks whose outputs the capture saves.
            output_files: Output names as the compiled kernel names them.
            num_runs: Executions per capture.
            save_all_outputs: Whether every execution's outputs are saved, rather than only the last's.

        Raises:
            ValueError: ``num_runs`` is not positive, or ``output_files`` names no output, or one that is not a file
                name.
        """
        # Declared without ranks, a capture's outputs are the file names it saves them under, which a collective
        # capture uses within each rank's output directory.
        saved = declared_capture_artifacts(output_files, None, num_runs, save_all_outputs, ())
        return cls(ranks, saved.required)

    @classmethod
    def from_declared(cls, ranks: range, declared: Iterable[CaptureArtifactSet]) -> CoverageSpec:
        """Coverage of the rank outputs the members' captures are declared to write, for each of ``ranks``.

        A declared artifact in a rank's output directory names a file that every one of ``ranks`` must hold, so a rank
        declared with fewer files than another is still held to all of them. Any other declared artifact, such as a
        raw profile trace at the top of a member's working directory, is no rank's output and is left out.

        Args:
            ranks: Global ranks the members run together.
            declared: Each member's declared capture artifacts.

        Raises:
            ValueError: ``ranks`` is not a non-empty run of consecutive non-negative ranks; a rank output is declared
                for a rank outside ``ranks``, or below a subdirectory of its rank's output directory; or no declared
                artifact is a rank's output, so the coverage would check nothing.
        """
        _check_rank_run("ranks", ranks)
        files: set[str] = set()
        outside: set[int] = set()
        for artifacts in declared:
            for path in artifacts.required:
                directory, _, name = path.partition("/")
                rank = _rank_of(directory)
                if rank is None or not name:
                    continue
                if rank not in ranks:
                    outside.add(rank)
                files.add(name)
        if outside:
            raise ValueError(
                f"rank outputs are declared for ranks {sorted(outside)}, outside the expected ranks {ranks!r}"
            )
        return cls(ranks, frozenset(files))


@dataclass(frozen=True)
class MergeReport:
    """What a merge placed in the artifact directory and what it left staged.

    Attributes:
        ranks_merged: Rank output directories moved to the top of the artifact directory.
        root_artifacts: Names of the primary member's log and profile files now at the top of the artifact directory.
            The log is copied, so the primary member's staging directory keeps its own too; the rest are moved.
        diagnostics_kept: Entries left in the staging directories, relative to the artifact directory, in member order:
            each member's own log and debug output among them.
    """

    ranks_merged: int
    root_artifacts: tuple[str, ...]
    diagnostics_kept: tuple[str, ...]


def member_staging_dir(infer_dir: str, member_index: int) -> str:
    """Directory of the inference-artifact directory ``infer_dir`` that member ``member_index``'s download is staged
    in."""
    return os.path.join(infer_dir, MEMBER_STAGING_DIR, str(member_index))


@dataclass(frozen=True)
class _CoverageGap:
    """An expected output file, ``name`` of global rank ``rank``, that is absent or empty where it was staged."""

    rank: int
    name: str
    problem: MergeProblem


def merge_member_artifacts(
    infer_dir: str,
    layouts: Sequence[MemberArtifactLayout],
    coverage: CoverageSpec,
    *,
    collector: IMetricsCollector,
) -> MergeReport:
    """Merge every member's staged download into the inference-artifact directory ``infer_dir``.

    Each rank output directory moves from its member's staging directory to the top of ``infer_dir``, and the primary
    member's log and profile files are placed there too. Everything else stays staged. Nothing moves unless every
    check passes: ``infer_dir`` holds nothing but the staging directories of the members of ``layouts``, each member
    staged output directories of its own ranks only, no rank was staged by two members, and each rank of ``coverage``
    holds each of its expected files, non-empty.

    Records ``OUTPUT_COVERAGE_RANK_COUNT`` on ``collector``: how many ranks of ``coverage`` hold every expected file,
    recorded before any merge error is raised.

    Args:
        infer_dir: The inference-artifact directory; member k's download is staged in
            ``member_staging_dir(infer_dir, k)``.
        layouts: One layout per member, in member order, splitting ``coverage.ranks`` into consecutive runs; exactly
            one member is primary.
        coverage: The output files each rank must hold.
        collector: Collector the coverage is recorded on.

    Raises:
        ArtifactCoverageError: The only problems are expected output files that are absent or empty.
        ArtifactMergeError: Another problem was found; every problem found is listed, missing outputs included.
        ValueError: ``layouts`` do not split ``coverage.ranks`` into consecutive runs in member order, or do not have
            exactly one primary member; nothing was checked or recorded.
    """
    layouts = tuple(layouts)
    _check_layouts(layouts, coverage)
    problems = _stale_entries(infer_dir, layouts) + _misplaced_rank_outputs(infer_dir, layouts)
    gaps = _coverage_gaps(infer_dir, layouts, coverage)
    covered_ranks = len(coverage.ranks) - len({gap.rank for gap in gaps})
    collector.record_metric(MetricName.OUTPUT_COVERAGE_RANK_COUNT, covered_ranks, "Count")
    problems += [gap.problem for gap in gaps]
    if problems:
        if len(problems) == len(gaps):
            raise ArtifactCoverageError(infer_dir, problems, [(gap.rank, gap.name) for gap in gaps])
        raise ArtifactMergeError(infer_dir, problems)

    report = _move_into_place(infer_dir, layouts)
    primary = next(layout.member_index for layout in layouts if layout.primary)
    logging.info(
        f"Merged {report.ranks_merged} rank output directories from {len(layouts)} members into {infer_dir}; "
        f"member {primary} provided {', '.join(report.root_artifacts) or 'no log or profile files'}; "
        f"kept per-member diagnostics: {', '.join(report.diagnostics_kept) or 'none'}"
    )
    return report


def _check_rank_run(name: str, ranks: range) -> None:
    if not isinstance(ranks, range) or not ranks or ranks.step != 1 or ranks.start < 0:
        raise ValueError(f"{name} must be a non-empty run of consecutive non-negative ranks, got {ranks!r}")


def _check_layouts(layouts: Sequence[MemberArtifactLayout], coverage: CoverageSpec) -> None:
    """Check that ``layouts`` are members 0..n-1 in order, splitting ``coverage.ranks`` into consecutive runs, with
    exactly one primary member."""
    indices = [layout.member_index for layout in layouts]
    if not layouts or indices != list(range(len(layouts))):
        raise ValueError(f"member layouts must be members 0..n-1 in member order, got members {indices}")
    next_rank = coverage.ranks.start
    for layout in layouts:
        ranks = layout.global_rank_range
        if ranks.start != next_rank:
            raise ValueError(
                f"member {layout.member_index} starts at global rank {ranks.start}, but the ranks before it end "
                f"at {next_rank - 1}"
            )
        next_rank = ranks.stop
    if next_rank != coverage.ranks.stop:
        raise ValueError(f"the members run ranks up to {next_rank - 1}, but the expected ranks are {coverage.ranks!r}")
    primaries = [layout.member_index for layout in layouts if layout.primary]
    if len(primaries) != 1:
        raise ValueError(f"exactly one member must be primary, got members {primaries}")


def _entries(directory: str) -> list[str]:
    """Names in ``directory``, sorted; none when it is not a directory."""
    return sorted(os.listdir(directory)) if os.path.isdir(directory) else []


def _staging_path(member_index: int) -> str:
    """Member ``member_index``'s staging directory, relative to the artifact directory."""
    return f"{MEMBER_STAGING_DIR}/{member_index}"


def _rank_of(name: str) -> int | None:
    """Global rank whose output directory ``name`` is, or None when it names no rank's output directory."""
    digits = name.removeprefix(RANK_OUTPUT_DIRECTORY_PREFIX)
    if digits == name or not (digits.isascii() and digits.isdigit()):
        return None
    rank = int(digits)
    # Only the exact name a capture gives the directory counts: a zero-padded one could pass for another rank's.
    return rank if rank_output_directory(rank) == name else None


def _stale_entries(infer_dir: str, layouts: Sequence[MemberArtifactLayout]) -> list[MergeProblem]:
    """Entries in ``infer_dir`` other than the members' staging directories: before the merge, nothing else is this
    attempt's."""
    problems = [
        MergeProblem(MergeProblemKind.STALE_ARTIFACT, name, "was in the artifact directory before the merge")
        for name in _entries(infer_dir)
        if not (name == MEMBER_STAGING_DIR and os.path.isdir(os.path.join(infer_dir, name)))
    ]
    member_names = {str(layout.member_index) for layout in layouts}
    problems += [
        MergeProblem(
            MergeProblemKind.STALE_ARTIFACT, f"{MEMBER_STAGING_DIR}/{name}", "is the staging directory of no member"
        )
        for name in _entries(os.path.join(infer_dir, MEMBER_STAGING_DIR))
        if name not in member_names
    ]
    return problems


def _misplaced_rank_outputs(infer_dir: str, layouts: Sequence[MemberArtifactLayout]) -> list[MergeProblem]:
    """Staged rank output entries that cannot be merged: those not a directory of a rank their member runs, and the
    output directories of ranks that more than one member staged."""
    problems: list[MergeProblem] = []
    stagers: defaultdict[int, list[int]] = defaultdict(list)
    for layout in layouts:
        staging = member_staging_dir(infer_dir, layout.member_index)
        entries = [
            (_rank_of(name), name) for name in _entries(staging) if name.startswith(RANK_OUTPUT_DIRECTORY_PREFIX)
        ]
        # Output directories of ranks in rank order, then names of no rank.
        for rank, name in sorted(entries, key=lambda entry: (entry[0] is None, entry[0] or 0, entry[1])):
            path = f"{_staging_path(layout.member_index)}/{name}"
            if rank is None:
                detail = "is not the output directory of a global rank"
            elif not os.path.isdir(os.path.join(staging, name)):
                detail = "is not a directory"
            else:
                stagers[rank].append(layout.member_index)
                if rank in layout.global_rank_range:
                    continue
                ranks = layout.global_rank_range
                detail = f"rank {rank} is outside member {layout.member_index}'s global ranks {ranks[0]}..{ranks[-1]}"
            problems.append(MergeProblem(MergeProblemKind.UNEXPECTED_RANK, path, detail))
    problems += [
        MergeProblem(
            MergeProblemKind.DUPLICATE_RANK,
            rank_output_directory(rank),
            f"rank {rank} is staged by members {_and_join(members)}",
        )
        for rank, members in sorted(stagers.items())
        if len(members) > 1
    ]
    return problems


def _coverage_gaps(
    infer_dir: str, layouts: Sequence[MemberArtifactLayout], coverage: CoverageSpec
) -> list[_CoverageGap]:
    """Each expected output file that is absent or empty where its rank's member staged it, in rank order."""
    gaps: list[_CoverageGap] = []
    for layout in layouts:
        for rank in layout.global_rank_range:
            directory = f"{_staging_path(layout.member_index)}/{rank_output_directory(rank)}"
            for name in sorted(coverage.output_files_per_rank):
                path = f"{directory}/{name}"
                local_path = os.path.join(infer_dir, *path.split("/"))
                if not os.path.isfile(local_path):
                    state = "absent"
                elif os.path.getsize(local_path) == 0:
                    state = "empty"
                else:
                    continue
                detail = f"rank {rank} output {name} is {state}"
                gaps.append(_CoverageGap(rank, name, MergeProblem(MergeProblemKind.MISSING_OUTPUT, path, detail)))
    return gaps


def _is_profile_file(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _PROFILE_FILE_PATTERNS)


def _move_into_place(infer_dir: str, layouts: Sequence[MemberArtifactLayout]) -> MergeReport:
    """Move every member's rank output directories, and the primary member's log and profile files, to the top of
    ``infer_dir``, once every check has passed."""
    ranks_merged = 0
    for layout in layouts:
        staging = member_staging_dir(infer_dir, layout.member_index)
        for rank in layout.global_rank_range:
            name = rank_output_directory(rank)
            shutil.move(os.path.join(staging, name), os.path.join(infer_dir, name))
            ranks_merged += 1

    primary = next(layout for layout in layouts if layout.primary)
    primary_staging = member_staging_dir(infer_dir, primary.member_index)
    root_artifacts = tuple(name for name in _entries(primary_staging) if name == _CAPTURE_LOG or _is_profile_file(name))
    for name in root_artifacts:
        source, destination = os.path.join(primary_staging, name), os.path.join(infer_dir, name)
        if name == _CAPTURE_LOG:
            # Copied, so that every member's staging directory keeps its own log.
            shutil.copy2(source, destination)
        else:
            shutil.move(source, destination)

    diagnostics_kept = tuple(
        f"{_staging_path(layout.member_index)}/{name}"
        for layout in layouts
        for name in _entries(member_staging_dir(infer_dir, layout.member_index))
    )
    return MergeReport(ranks_merged, root_artifacts, diagnostics_kept)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _and_join(items: Sequence[int]) -> str:
    """``items`` as an English list: ``0 and 1``, ``0, 1 and 2``."""
    words = [str(item) for item in items]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _message(summary: str, problems: Sequence[MergeProblem]) -> str:
    lines = [summary, *(f"  {problem.describe()}" for problem in problems[:_MAX_LISTED_PROBLEMS])]
    hidden = len(problems) - _MAX_LISTED_PROBLEMS
    if hidden > 0:
        lines.append(f"  ... and {hidden} more")
    return "\n".join(lines)
