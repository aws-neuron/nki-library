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
"""Typed execution model for one inference request.

A request (``InferenceExecutionRequest``) lists one ``MemberExecutionSpec`` per capture process, in rank
order: a single-host run has one member and a multi-host run has one per host. Once a member's cores are
committed it gets a ``MemberLaunchPlan`` carrying its allocation-derived deadline. Each launch ends in a
``MemberCaptureOutcome``, and ``resolve_execution_outcome`` combines them into one ``ExecutionOutcome``.

A capture whose result never reached the controller, because its connection was interrupted, the
controller's wait expired or the controller failed while waiting, may still have completed. When every
member ran and none reported a failure, such a member counts as completed once every artifact its capture
is declared to produce exists. Presence stands in for the lost result only to decide control flow: it
proves neither that the process exited nor that its outputs are correct, so the normal processing and
validation that follow still decide the test. A reported failure anywhere rules this recovery out even
when the files exist, and so does a member whose capture never ran: it was never sent, or it refused to
start. A capture is never started again to make up for a lost result.

A capture that exited with a status ``timeout`` gives a capture it stopped (124, 137) counts as stopped at its remote
deadline only when the status arrived no sooner than that deadline could have sent TERM: the capture's own 124, and a
SIGKILL from the out-of-memory killer or a ``kill -9``, give the same statuses at any time.
"""

from __future__ import annotations

import math
import posixpath
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from .core_lock.manager import LeaseBudget
from .exceptions import InferenceException
from .hold_budget import HoldBudget
from .host_state import is_collective_address
from .profiler_utils import CAPTURE_START_REFUSED_EXIT_CODE, CLEANUP_MARGIN_SECONDS, KILL_GRACE_SECONDS, CaptureTimeout

# Exit status of `timeout` when it stopped the capture with TERM at the deadline. A capture that exits 124 itself is
# reported the same way.
TIMEOUT_TERM_EXIT_CODE = 124
# Exit status (128 + SIGKILL) of a capture that ignored TERM and was killed after the grace. A capture killed by
# SIGKILL for any other reason, as by the out-of-memory killer or a `kill -9`, exits the same way. Either status is a
# reported failure; when it arrived tells the deadline's apart (see `MemberCaptureOutcome.stopped_at_remote_deadline`).
TIMEOUT_KILL_EXIT_CODE = 137

# Prefix of the directory a collective capture writes each rank's outputs to; the rest of its name is the rank's global
# rank.
RANK_OUTPUT_DIRECTORY_PREFIX = "output_worker_"
# Missing artifacts named in a failure cause before the rest are only counted.
_MAX_LISTED_ARTIFACTS = 10
# Characters that would split or truncate a path the presence check prints on one output line.
_UNREPORTABLE_PATH_CHARACTERS = ("\n", "\r", "\0")
# A rendezvous port number in decimal, without leading zeros, and the highest port there is.
_PORT_NUMBER = re.compile(r"[1-9][0-9]{0,4}")
_HIGHEST_PORT = 65535


class ExecutionPhase(Enum):
    """Phase of an inference attempt in which its outcome was decided."""

    PRE_LAUNCH = "pre_launch"  # cores were allocated but no capture was submitted
    CAPTURE = "capture"  # decided by the capture results the members reported
    RECOVERY = "recovery"  # decided by checking the declared capture artifacts of lost results
    POST_LOCK = "post_lock"  # profile processing after the cores were released
    ARTIFACT_COLLECTION = "artifact_collection"  # download of the capture artifacts


class CompletionBasis(Enum):
    """Evidence on which a capture counts as completed, or not."""

    REPORTED_SUCCESS = "reported_success"  # every member reported a zero exit status
    RECOVERED_ARTIFACT_PRESENCE = "recovered_artifact_presence"  # results were lost; every declared artifact exists
    FAILED = "failed"  # a member reported a failure, or a declared artifact is missing
    UNKNOWN = "unknown"  # a lost result could not be resolved either way


class MemberOutcomeKind(Enum):
    """How one member's capture invocation ended, as the controller observed it.

    Every kind but SUCCEEDED is exactly one of: a lost result (``eligible_for_artifact_recovery``), a failure the
    capture reported (``is_known_failure``), or a capture known not to have run (``did_not_run``).
    """

    SUCCEEDED = "succeeded"
    REMOTE_FAILURE = "remote_failure"
    REMOTE_CAPTURE_TIMEOUT = "remote_capture_timeout"
    START_REFUSED = "start_refused"
    NOT_SUBMITTED = "not_submitted"
    CONNECTION_INTERRUPTED = "connection_interrupted"
    CONTROLLER_WAIT_EXPIRED = "controller_wait_expired"
    CONTROLLER_ERROR = "controller_error"

    @property
    def eligible_for_artifact_recovery(self) -> bool:
        """Whether the result was lost, so the capture may have completed without the controller seeing it."""
        return self in _RESULT_LOSS_KINDS

    @property
    def is_known_failure(self) -> bool:
        """Whether the capture ran and reported a failure."""
        return self in _KNOWN_FAILURE_KINDS

    @property
    def did_not_run(self) -> bool:
        """Whether the capture is known never to have run: it was never sent, or it refused to start."""
        return self in _NOT_RUN_KINDS


_RESULT_LOSS_KINDS = frozenset(
    {
        MemberOutcomeKind.CONNECTION_INTERRUPTED,
        MemberOutcomeKind.CONTROLLER_WAIT_EXPIRED,
        MemberOutcomeKind.CONTROLLER_ERROR,
    }
)
# Lost results whose elapsed time is when the controller lost sight of the capture, not when its wait for the result ran
# out, which comes only after the remote deadline.
_TIMED_RESULT_LOSS_KINDS = frozenset({MemberOutcomeKind.CONNECTION_INTERRUPTED, MemberOutcomeKind.CONTROLLER_ERROR})
_KNOWN_FAILURE_KINDS = frozenset({MemberOutcomeKind.REMOTE_FAILURE, MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT})
_NOT_RUN_KINDS = frozenset({MemberOutcomeKind.NOT_SUBMITTED, MemberOutcomeKind.START_REFUSED})
# Kinds read from the exit status the capture reported; the others mean no exit status was observed.
_EXIT_STATUS_KINDS = frozenset(
    {
        MemberOutcomeKind.SUCCEEDED,
        MemberOutcomeKind.REMOTE_FAILURE,
        MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT,
        MemberOutcomeKind.START_REFUSED,
    }
)
_DESCRIPTIONS = {
    MemberOutcomeKind.SUCCEEDED: "reported capture success",
    MemberOutcomeKind.REMOTE_FAILURE: "capture exited with status {exit_code}",
    MemberOutcomeKind.START_REFUSED: (
        "capture refused to start: too little of its core lease was left (exit {exit_code})"
    ),
    MemberOutcomeKind.NOT_SUBMITTED: "capture was not submitted",
    MemberOutcomeKind.CONNECTION_INTERRUPTED: "connection was interrupted before the capture result arrived",
    MemberOutcomeKind.CONTROLLER_WAIT_EXPIRED: "capture result did not arrive within the controller wait",
    MemberOutcomeKind.CONTROLLER_ERROR: "controller failed before the capture result arrived",
}


def classify_exit_code(code: int) -> MemberOutcomeKind:
    """Kind of a capture that reported exit status ``code``.

    Raises:
        TypeError: ``code`` is not an integer exit status.
    """
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError(f"exit status must be an integer, got {code!r}")
    if code == 0:
        return MemberOutcomeKind.SUCCEEDED
    if code in (TIMEOUT_TERM_EXIT_CODE, TIMEOUT_KILL_EXIT_CODE):
        return MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT
    if code == CAPTURE_START_REFUSED_EXIT_CODE:
        return MemberOutcomeKind.START_REFUSED
    return MemberOutcomeKind.REMOTE_FAILURE


@dataclass(frozen=True)
class RemoteDeadlineWindow:
    """When, counted from a capture's launch, its remote deadline can stop it.

    Attributes:
        planned_seconds: The capture's planned duration: the longest its host lets it run before TERM.
        earliest_seconds: The soonest the deadline can send TERM, from 0 to ``planned_seconds``: sooner than planned
            when the host cuts a late start short to the time its lock has left (see
            ``CaptureTimeout.earliest_term_seconds``).
    """

    planned_seconds: int
    earliest_seconds: float

    def __post_init__(self) -> None:
        if not 0 <= self.earliest_seconds <= self.planned_seconds:
            raise ValueError(
                f"the earliest TERM must come between the launch and the planned {self.planned_seconds}s, "
                f"got {self.earliest_seconds!r}"
            )


@dataclass(frozen=True)
class MemberCaptureOutcome:
    """How one member's capture invocation ended.

    Attributes:
        member_index: Position of the member in rank order.
        host_id: Host the member ran on.
        kind: How the capture ended.
        exit_code: Exit status the capture reported. Kinds read from an exit status carry it; a lost result
            or a capture that was never sent has none.
        stdout: Capture output the controller received.
        stderr: Capture error output the controller received.
        error: Transport or launch error detail, if any.
        elapsed_seconds: Time from the launch attempt until the controller stopped waiting for the result.
        submission_error: For a capture that was never sent, and only for one, the error that kept it from being
            sent.
        remote_deadline_monotonic: For a capture that was sent, and only for one, when its remote deadline, kill grace
            included, stops it if it is still running: the ``time.monotonic()`` value its launch began at, plus its
            duration and kill grace. The time the capture took to start on its host is not counted.
        deadline_window: For a capture that reported an exit status, and only for one, when its remote deadline can have
            stopped it, counted from its launch like ``elapsed_seconds``.
    """

    member_index: int
    host_id: str
    kind: MemberOutcomeKind
    exit_code: int | None
    stdout: str
    stderr: str
    error: str | None
    elapsed_seconds: float
    submission_error: BaseException | None = field(default=None, compare=False, repr=False)
    remote_deadline_monotonic: float | None = None
    deadline_window: RemoteDeadlineWindow | None = None

    def __post_init__(self) -> None:
        # Success is only ever an observed zero exit; finding the artifacts does not make a lost result one.
        if self.kind in _EXIT_STATUS_KINDS:
            if self.exit_code is None:
                raise ValueError(f"a {self.kind.value} outcome needs the exit status it was read from")
            classified = classify_exit_code(self.exit_code)
            if classified is not self.kind:
                raise ValueError(f"exit status {self.exit_code} is {classified.value}, not {self.kind.value}")
        elif self.exit_code is not None:
            raise ValueError(f"a {self.kind.value} outcome has no exit status, got {self.exit_code}")
        if (self.kind is MemberOutcomeKind.NOT_SUBMITTED) != (self.submission_error is not None):
            raise ValueError(
                f"exactly a {MemberOutcomeKind.NOT_SUBMITTED.value} outcome carries the error that kept its capture "
                f"from being sent, got a {self.kind.value} outcome with submission_error={self.submission_error!r}"
            )
        # Whatever became of a capture that was sent, only its remote deadline is sure to stop it.
        if (self.kind is MemberOutcomeKind.NOT_SUBMITTED) != (self.remote_deadline_monotonic is None):
            raise ValueError(
                f"exactly a {MemberOutcomeKind.NOT_SUBMITTED.value} outcome has no remote deadline, got a "
                f"{self.kind.value} outcome with remote_deadline_monotonic={self.remote_deadline_monotonic!r}"
            )
        # A reported status is read against the window in which its remote deadline could have stopped the capture.
        if (self.kind in _EXIT_STATUS_KINDS) != (self.deadline_window is not None):
            raise ValueError(
                "exactly an outcome read from an exit status carries a deadline window, got a "
                f"{self.kind.value} outcome with deadline_window={self.deadline_window!r}"
            )

    @property
    def stopped_at_remote_deadline(self) -> bool:
        """Whether the capture exited with a status ``timeout`` gives a capture it stopped (124, 137) no sooner than its
        remote deadline could have sent TERM. The capture's own 124, and a SIGKILL from elsewhere, end it with the same
        statuses; only one that arrived before the deadline could have stopped the capture is told apart."""
        return self.kind is MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT and not self.ended_before(
            self._reported_window.earliest_seconds
        )

    @property
    def killed_before_remote_deadline(self) -> bool:
        """Whether a SIGKILL that did not come from the remote deadline ended the capture: it exited 137 before that
        deadline could have sent TERM, as when the out-of-memory killer or a ``kill -9`` ends it."""
        return self.exit_code == TIMEOUT_KILL_EXIT_CODE and not self.stopped_at_remote_deadline

    def ended_before(self, term_seconds: float) -> bool:
        """Whether the capture, which reported an exit status, ended sooner than ``term_seconds`` after its launch, the
        soonest a remote deadline could have sent TERM. It is judged by ``elapsed_seconds``, when its status arrived,
        never sooner than it ended, so only an end that came first for certain counts. A lost result gives no time of
        its end: its loss is noticed only some time after it happens."""
        assert self.kind in _EXIT_STATUS_KINDS, (
            f"a {self.kind.value} outcome reported no exit status to time its end by"
        )
        return self.elapsed_seconds < term_seconds

    def describe(self) -> str:
        """One line naming the member, its host and how its capture ended."""
        text = f"{_member_label(self)} {self._ending()}"
        return f"{text}: {self.error}" if self.error else text

    @property
    def _reported_window(self) -> RemoteDeadlineWindow:
        """The deadline window of an outcome read from an exit status, which always carries one."""
        window = self.deadline_window
        assert window is not None, f"a {self.kind.value} outcome reported no exit status, so it has no deadline window"
        return window

    def _ending(self) -> str:
        """How the capture ended; a status of ``timeout`` is read against the soonest its remote deadline could have
        stopped it and named with the capture's planned duration."""
        if self.kind is not MemberOutcomeKind.REMOTE_CAPTURE_TIMEOUT:
            return _DESCRIPTIONS[self.kind].format(exit_code=self.exit_code)
        limit = f"capture limit {self._reported_window.planned_seconds}s"
        if self.stopped_at_remote_deadline:
            return f"capture was stopped at its remote deadline (exit {self.exit_code}; {limit})"
        if self.killed_before_remote_deadline:
            return f"capture was killed before its remote deadline (exit {self.exit_code}; {limit})"
        return f"capture exited with status {self.exit_code} before its remote deadline ({limit})"


@dataclass(frozen=True)
class CaptureArtifactSet:
    """Files one member's capture is declared to produce, relative to its working directory.

    Only the capture's own outputs and raw traces belong here, not files derived from them after the cores
    are released. An empty set never establishes that a capture completed.
    """

    required: frozenset[str]

    def __post_init__(self) -> None:
        # A lone string would otherwise be read as a set of one-character paths.
        if isinstance(self.required, str):
            raise TypeError(f"required must be a collection of paths, got the string {self.required!r}")
        required = frozenset(self.required)
        for path in required:
            _check_relative_path(path)
        object.__setattr__(self, "required", required)

    def missing(self, present: Iterable[str]) -> frozenset[str]:
        """Required artifacts that are not in ``present``."""
        return self.required - frozenset(present)


_NO_ARTIFACTS = CaptureArtifactSet(frozenset())


def expected_output_file_name(name: str, run_index: int, num_runs: int, save_all_outputs: bool) -> str:
    """File name under which execution ``run_index`` of ``num_runs`` saves output ``name``.

    Args:
        name: The output's base file name, under which its first execution saves it: the name the compiled kernel
            gives the output, or the name its saved files are renamed to for validation, source and destination being
            named alike (see ``run_output_file_name``).
        run_index: Execution number, counted from 1.
        num_runs: Executions per capture.
        save_all_outputs: Whether every execution's outputs are saved, rather than only the last's.

    Raises:
        ValueError: ``num_runs`` is not positive, ``run_index`` is outside 1..``num_runs``, or only the last
            execution's outputs are saved and ``run_index`` is another execution.
    """
    _check_run_count(num_runs)
    if isinstance(run_index, bool) or not isinstance(run_index, int) or not 1 <= run_index <= num_runs:
        raise ValueError(f"run_index must be an execution number in 1..{num_runs}, got {run_index!r}")
    if not save_all_outputs and run_index != num_runs:
        raise ValueError(
            f"execution {run_index} of {num_runs} saves no outputs: only the last execution's outputs are saved"
        )
    # Saving only execution N is taken to keep that execution's suffix, mirroring the names the explorer reports for the
    # outputs it saves.
    return run_output_file_name(name, run_index)


def run_output_file_name(name: str, run_index: int) -> str:
    """File name of execution ``run_index``'s output whose base file name is ``name`` (see
    ``expected_output_file_name``): ``name`` for the first execution and ``name.k`` for execution k after it.

    Raises:
        ValueError: ``run_index`` is not an execution number, counted from 1.
    """
    if isinstance(run_index, bool) or not isinstance(run_index, int) or run_index < 1:
        raise ValueError(f"run_index must be an execution number counted from 1, got {run_index!r}")
    return name if run_index == 1 else f"{name}.{run_index}"


def saved_run_indices(num_runs: int, save_all_outputs: bool) -> tuple[int, ...]:
    """Executions, counted from 1 and in order, whose outputs a capture of ``num_runs`` executions saves: every one
    when ``save_all_outputs``, else only the last, as a capture run with ``--save-nth-output`` set to ``num_runs``
    does.

    Raises:
        ValueError: ``num_runs`` is not positive.
    """
    _check_run_count(num_runs)
    return tuple(range(1, num_runs + 1)) if save_all_outputs else (num_runs,)


def rank_output_directory(rank: int) -> str:
    """Directory, relative to its working directory, that a collective capture writes global rank ``rank``'s outputs
    to."""
    return f"{RANK_OUTPUT_DIRECTORY_PREFIX}{rank}"


def declared_capture_artifacts(
    output_files: Iterable[str],
    ranks: range | None,
    num_runs: int,
    save_all_outputs: bool,
    trace_files: Iterable[str],
) -> CaptureArtifactSet:
    """Artifacts a capture writes: its saved outputs for every rank and saved execution, plus its raw traces.

    Args:
        output_files: Output names as the compiled kernel names them.
        ranks: Global ranks whose outputs the capture writes into per-rank directories, or None for a capture
            without collectives, which writes its outputs at the top of its working directory.
        num_runs: Executions per capture.
        save_all_outputs: Whether every execution's outputs are saved, rather than only the last's.
        trace_files: Raw profile traces the capture writes. Files derived from them later are not capture
            artifacts.

    Raises:
        ValueError: ``num_runs`` is not positive, or a path is not relative to the working directory.
    """
    saved_runs = saved_run_indices(num_runs, save_all_outputs)
    names = [
        expected_output_file_name(name, run_index, num_runs, save_all_outputs)
        for name in output_files
        for run_index in saved_runs
    ]
    if ranks is None:
        outputs = names
    else:
        outputs = [f"{rank_output_directory(rank)}/{name}" for rank in ranks for name in names]
    return CaptureArtifactSet(frozenset(outputs).union(trace_files))


@dataclass(frozen=True)
class RecoveryVerdict:
    """Whether lost capture results may be resolved by checking the declared capture artifacts.

    Attributes:
        eligible: At least one result was lost, every member's capture ran and no member reported a failure.
        reason: Why, for logs and failure messages.
        affected_members: Members that did not report success, in rank order.
    """

    eligible: bool
    reason: str
    affected_members: tuple[int, ...]


def recovery_eligibility(outcomes: Iterable[MemberCaptureOutcome]) -> RecoveryVerdict:
    """Decide whether artifact presence may stand in for the members' lost results.

    Eligible when at least one member did not report success and every such member lost its result. A member whose
    capture did not run rules recovery out, and so does one that reported a failure. No member has to have succeeded,
    so a single host, or a group that lost every result, follows the same rule. The reason names the lowest-ranked
    member whose capture did not run, or else what ``resolve_execution_outcome`` names as the cause of the reported
    failures (see ``_reported_failure_cause``).

    Raises:
        ValueError: ``outcomes`` is not exactly one outcome for each of members 0..n-1.
    """
    unsuccessful = [outcome for outcome in _in_rank_order(outcomes) if outcome.kind is not MemberOutcomeKind.SUCCEEDED]
    affected = tuple(outcome.member_index for outcome in unsuccessful)
    if not unsuccessful:
        return RecoveryVerdict(False, "every member reported capture success", affected)
    not_run = _first_not_run(unsuccessful)
    if not_run is not None:
        return RecoveryVerdict(
            False, f"{not_run.describe()}; a capture that did not run rules out recovery from artifacts", affected
        )
    cause = _reported_failure_cause(unsuccessful)
    if cause is not None:
        return RecoveryVerdict(False, f"{cause}; a reported failure rules out recovery from artifacts", affected)
    lost = ", ".join(_member_label(outcome) for outcome in unsuccessful)
    return RecoveryVerdict(True, f"capture results were lost from {lost} with no reported failure", affected)


@dataclass(frozen=True)
class ExecutionOutcome:
    """Outcome of an inference attempt's capture, and of any later phase that failed.

    Attributes:
        phase: Phase in which the outcome was decided.
        basis: Evidence on which the capture counts as completed, or not.
        primary_cause: What failed first, or None while nothing has failed.
        affected_members: Members that did not report capture success, in rank order.
        member_outcomes: Every member's capture outcome, in rank order.
        recovered_members: Affected members whose lost result was resolved by finding every declared capture
            artifact; empty unless recovery was eligible.
        hold_budget: The hold budget the attempt's cores were locked for, which the failure message names when only
            remote deadlines stopped the capture.
    """

    phase: ExecutionPhase
    basis: CompletionBasis
    primary_cause: str | None
    affected_members: tuple[int, ...]
    member_outcomes: tuple[MemberCaptureOutcome, ...]
    recovered_members: tuple[int, ...]
    hold_budget: HoldBudget

    @property
    def completed(self) -> bool:
        """Whether the capture counts as completed, by reported success or by recovered artifact presence."""
        return self.basis in (CompletionBasis.REPORTED_SUCCESS, CompletionBasis.RECOVERED_ARTIFACT_PRESENCE)

    @property
    def unconfirmed_members(self) -> tuple[int, ...]:
        """Members whose result was lost and not recovered, so their capture may still be running."""
        recovered = set(self.recovered_members)
        return tuple(
            outcome.member_index
            for outcome in self.member_outcomes
            if outcome.kind.eligible_for_artifact_recovery and outcome.member_index not in recovered
        )

    @property
    def nothing_ran(self) -> bool:
        """Whether members were launched and no member's capture ran: each was never sent, or refused to start."""
        return bool(self.member_outcomes) and all(outcome.kind.did_not_run for outcome in self.member_outcomes)


def resolve_execution_outcome(
    outcomes: Iterable[MemberCaptureOutcome],
    artifact_sets: Mapping[int, CaptureArtifactSet],
    presence: Mapping[int, frozenset[str] | None],
    *,
    hold_budget: HoldBudget,
) -> ExecutionOutcome:
    """Combine the members' capture outcomes, and the artifacts found for lost results, into one outcome.

    Every member reporting success completes the capture. Otherwise a member whose capture did not run fails it, the
    lowest-ranked such member being the primary cause: the members that ran waited in a world without its ranks, so
    their own failures may follow from it. Else a reported failure fails it, the primary cause being, for the same
    reason, the failure that ended first among those that ended before their remote deadline could stop them. When none
    did and one is a deadline stop, it is the result whose loss to an interrupted connection or a controller error was
    noticed first, whenever that was, or else the lowest-ranked deadline stop (see ``_reported_failure_cause``). Lost
    results with neither are resolved from ``presence``: every affected member's declared artifacts found completes the
    capture, a missing artifact fails it, and a member that could not be checked, or declares no artifacts, leaves it
    unknown.

    Args:
        outcomes: One capture outcome per member.
        artifact_sets: Each member's declared capture artifacts; a member without an entry declares none.
        presence: Declared artifacts found for members whose result was lost, or None for a member the check
            could not reach. A member without an entry was not checked.
        hold_budget: The request's hold budget, carried on the outcome.

    Raises:
        ValueError: ``outcomes`` is not exactly one outcome for each of members 0..n-1, or ``artifact_sets``
            or ``presence`` names a member without an outcome.
    """
    ordered = tuple(_in_rank_order(outcomes))
    for label, entries in (("artifact_sets", artifact_sets), ("presence", presence)):
        unknown = sorted(set(entries) - {outcome.member_index for outcome in ordered})
        if unknown:
            raise ValueError(f"{label} names members without a capture outcome: {unknown}")

    verdict = recovery_eligibility(ordered)
    affected = verdict.affected_members
    if not affected:
        return ExecutionOutcome(
            ExecutionPhase.CAPTURE, CompletionBasis.REPORTED_SUCCESS, None, (), ordered, (), hold_budget=hold_budget
        )
    if not verdict.eligible:
        not_run = _first_not_run(ordered)
        cause = not_run.describe() if not_run is not None else _reported_failure_cause(ordered)
        return ExecutionOutcome(
            ExecutionPhase.CAPTURE,
            CompletionBasis.FAILED,
            cause or verdict.reason,
            affected,
            ordered,
            (),
            hold_budget=hold_budget,
        )

    recovered: list[int] = []
    causes: list[str] = []
    artifact_missing = False
    for outcome in ordered:
        if outcome.member_index not in affected:
            continue
        declared = artifact_sets.get(outcome.member_index, _NO_ARTIFACTS)
        found = presence.get(outcome.member_index)
        if not declared.required:
            causes.append(
                f"{_member_label(outcome)} declares no capture artifacts, "
                "so artifact presence cannot show its capture completed"
            )
        elif found is None:
            causes.append(f"recovery check could not reach {_member_label(outcome)}")
        elif missing := declared.missing(found):
            artifact_missing = True
            causes.append(
                f"{_member_label(outcome)} is missing {len(missing)} of {len(declared.required)} capture artifacts: "
                f"{_list_paths(missing)}"
            )
        else:
            recovered.append(outcome.member_index)

    if not causes:
        return ExecutionOutcome(
            ExecutionPhase.RECOVERY,
            CompletionBasis.RECOVERED_ARTIFACT_PRESENCE,
            None,
            affected,
            ordered,
            tuple(recovered),
            hold_budget=hold_budget,
        )
    # A missing artifact is a definite failure; a member that could not be resolved alone leaves it unknown.
    basis = CompletionBasis.FAILED if artifact_missing else CompletionBasis.UNKNOWN
    return ExecutionOutcome(
        ExecutionPhase.RECOVERY, basis, "; ".join(causes), affected, ordered, tuple(recovered), hold_budget=hold_budget
    )


class ExecutionFailed(InferenceException):
    """An inference attempt failed; ``outcome`` records the phase, the cause and the affected members.

    The message also says what the members' endings imply for the hold budget (see ``_hold_budget_advice``).
    """

    outcome: ExecutionOutcome

    def __init__(self, outcome: ExecutionOutcome) -> None:
        super().__init__(_failure_message(outcome))
        self.outcome = outcome


@dataclass(frozen=True)
class MemberExecutionSpec:
    """What one member runs, independent of the host and cores it is placed on.

    Attributes:
        member_index: Position of the member in rank order.
        global_rank_offset: Global rank of the member's first worker.
        workers: Ranks the member runs.
        profiled: Whether the member records a hardware profile.
        kernel_input_args: Kernel input arguments of the member's capture.
        post_lock_command: Profile processing to run on the member after its cores are released, if any.
        files_to_copy: Files to download from the member, given the capture's output.
        required_capture_artifacts: Files the member's capture is declared to produce.
    """

    member_index: int
    global_rank_offset: int
    workers: int
    profiled: bool
    kernel_input_args: str
    post_lock_command: str | None
    files_to_copy: Callable[[str], list[str]]
    required_capture_artifacts: CaptureArtifactSet

    @property
    def global_ranks(self) -> range:
        """Global ranks the member runs."""
        return range(self.global_rank_offset, self.global_rank_offset + self.workers)


@dataclass(frozen=True)
class InferenceExecutionRequest:
    """One inference request: its hold budget, its runtime environment and its members in rank order.

    Member k has index k and starts at the global rank where member k-1 ends, so together the members run
    every one of the ``collective_ranks`` ranks once. ``env_vars`` is kept as a read-only copy.
    """

    collective_ranks: int
    lnc_config: int
    hold_budget: HoldBudget
    skip_core_reset: bool
    env_vars: Mapping[str, str]
    members: tuple[MemberExecutionSpec, ...]
    target_directory: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "env_vars", MappingProxyType(dict(self.env_vars)))
        object.__setattr__(self, "members", tuple(self.members))
        if not self.members:
            raise ValueError("an inference request needs at least one member")
        next_rank = 0
        for position, member in enumerate(self.members):
            if member.member_index != position:
                raise ValueError(f"member at position {position} has index {member.member_index}")
            if member.workers < 1:
                raise ValueError(f"member {position} runs {member.workers} ranks; each member runs at least one")
            if member.global_rank_offset != next_rank:
                raise ValueError(
                    f"member {position} starts at global rank {member.global_rank_offset}, "
                    f"but the members before it end at rank {next_rank - 1}"
                )
            next_rank += member.workers
        if next_rank != self.collective_ranks:
            raise ValueError(f"members run {next_rank} ranks, but the request has {self.collective_ranks}")


@dataclass(frozen=True)
class MemberLaunchPlan:
    """Where, and under which deadline, one member's capture runs; fixed once its cores are committed.

    Attributes:
        member_index: Position of the member in rank order.
        host_id: Host the member runs on.
        global_rank_range: Global ranks the member runs.
        logical_core_ids: Logical cores the member's ranks run on, one per rank, in rank order.
        lnc_config: Physical cores per logical core.
        root_address: Address of the host running global rank 0, which every member's bootstrap reaches: an IP address
            literal or a host name (see ``is_collective_address``).
        root_endpoint: ``root_address`` and the rendezvous port, as ``address:port``, an IPv6 literal in brackets.
        topology_mode: Topology mode the members share, or None for a single-host run.
        remote_working_dir: The member's working directory for this attempt.
        attempt_id: Identifier of this attempt.
        capture_timeout: Deadline of the member's capture.
        lease: The member's committed core lease.
        reset_cores: Whether the runtime resets the cores before the capture.
    """

    member_index: int
    host_id: str
    global_rank_range: range
    logical_core_ids: tuple[int, ...]
    lnc_config: int
    root_address: str
    root_endpoint: str
    topology_mode: str | None
    remote_working_dir: str
    attempt_id: str
    capture_timeout: CaptureTimeout
    lease: LeaseBudget
    reset_cores: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "logical_core_ids", tuple(self.logical_core_ids))
        if not self.global_rank_range or self.global_rank_range.step != 1:
            raise ValueError(f"global_rank_range must be a non-empty run of ranks, got {self.global_rank_range!r}")
        if len(self.logical_core_ids) != len(self.global_rank_range):
            raise ValueError(
                f"{len(self.global_rank_range)} ranks need one logical core each, "
                f"got {len(self.logical_core_ids)} cores"
            )
        # Both reach the shell that starts the capture, so neither may hold anything but an address and a port.
        if not is_collective_address(self.root_address):
            raise ValueError(f"root_address {self.root_address!r} is not an IP address or host name")
        # Only an IPv6 literal has colons of its own.
        host = f"[{self.root_address}]" if ":" in self.root_address else self.root_address
        port = self.root_endpoint.removeprefix(f"{host}:")
        if port == self.root_endpoint or _PORT_NUMBER.fullmatch(port) is None or int(port) > _HIGHEST_PORT:
            raise ValueError(f"root_endpoint {self.root_endpoint!r} is not {host}:<port>")


def _member_label(outcome: MemberCaptureOutcome) -> str:
    return f"member {outcome.member_index} ({outcome.host_id})"


def _reported_failure_cause(outcomes: Sequence[MemberCaptureOutcome]) -> str | None:
    """The primary cause to name for a capture in which every member ran and some reported a failure, from
    ``outcomes`` in rank order; None when none reported one.

    It is the reported failure ``_primary_reported_failure`` names, unless a deadline stop is among the reported
    failures, none of which ended before the deadlines, and a result was lost beside them (see
    ``_result_lost_beside_deadline_stops``): peers wait in the collective for a member whose capture died until their
    own deadline stops them, so the lost result is named instead, with when its loss was noticed.
    """
    lost = _result_lost_beside_deadline_stops(outcomes)
    if lost is not None:
        return (
            f"{lost.describe()}; loss noticed after {lost.elapsed_seconds:.1f}s; its peers were stopped at their remote "
            "deadline"
        )
    failure = _primary_reported_failure(outcomes)
    return failure.describe() if failure is not None else None


def _result_lost_beside_deadline_stops(outcomes: Sequence[MemberCaptureOutcome]) -> MemberCaptureOutcome | None:
    """The lost result that heads a capture whose reported failures include a deadline stop and none that ended before
    the deadlines (see ``_failures_before_the_deadlines``), from ``outcomes`` in rank order: of the results lost to an
    interrupted connection or a controller error, the one whose loss was noticed first, the lower rank breaking a tie.
    A loss is noticed only some time after it happens, as once keepalive probes go unanswered, so however late that
    was it may have come before the stops, and so before any failure that ended once a deadline could have sent TERM.
    None when no reported failure is a deadline stop, when one ended before the deadlines, or when no result was lost
    that way.
    """
    failures = [outcome for outcome in outcomes if outcome.kind.is_known_failure]
    if not any(failure.stopped_at_remote_deadline for failure in failures) or _failures_before_the_deadlines(failures):
        return None
    lost = [outcome for outcome in outcomes if outcome.kind in _TIMED_RESULT_LOSS_KINDS]
    if not lost:
        return None
    return min(lost, key=lambda outcome: (outcome.elapsed_seconds, outcome.member_index))


def _primary_reported_failure(outcomes: Iterable[MemberCaptureOutcome]) -> MemberCaptureOutcome | None:
    """The reported failure to name as the cause, from ``outcomes`` in rank order; None when none reported one.

    A member that fails before its remote deadline leaves its peers waiting in the collective until theirs, so their
    deadline stops may follow from it: of the failures that ended before any remote deadline could send TERM (see
    ``_failures_before_the_deadlines``), the one that ended first is named, the lower rank breaking a tie. Deadline
    stops alone end together, and the lowest-ranked is named; so it is when the only other failures ended once a
    deadline could have sent TERM, since those may follow from a stopped peer. A result lost beside deadline stops is
    not a reported failure (see ``_reported_failure_cause``).
    """
    failures = [outcome for outcome in outcomes if outcome.kind.is_known_failure]
    early = _failures_before_the_deadlines(failures)
    if early:
        return min(early, key=lambda outcome: (outcome.elapsed_seconds, outcome.member_index))
    return next((failure for failure in failures if failure.stopped_at_remote_deadline), None)


def _failures_before_the_deadlines(failures: Sequence[MemberCaptureOutcome]) -> list[MemberCaptureOutcome]:
    """The failures of ``failures``, reported failures in rank order, that ended before any remote deadline could stop
    the capture: each is not a deadline stop, and ended sooner than the soonest TERM a deadline stop among ``failures``
    could have been sent (see ``_earliest_deadline_term``). A failure after that TERM may follow from the stopped peer,
    as when a member's runtime notices it; without a deadline stop, every failure counts.
    """
    first_term = _earliest_deadline_term(failures)
    return [
        failure for failure in failures if not failure.stopped_at_remote_deadline and failure.ended_before(first_term)
    ]


def _earliest_deadline_term(outcomes: Iterable[MemberCaptureOutcome]) -> float:
    """The soonest, counted from its launch, that the remote deadline of any capture of ``outcomes`` stopped at its
    deadline could have sent TERM; infinite when there is no such capture."""
    return min(
        (outcome._reported_window.earliest_seconds for outcome in outcomes if outcome.stopped_at_remote_deadline),
        default=math.inf,
    )


def _first_not_run(outcomes: Iterable[MemberCaptureOutcome]) -> MemberCaptureOutcome | None:
    """First outcome, in the given order, of a capture known never to have run."""
    return next((outcome for outcome in outcomes if outcome.kind.did_not_run), None)


def _in_rank_order(outcomes: Iterable[MemberCaptureOutcome]) -> list[MemberCaptureOutcome]:
    """``outcomes`` sorted by member index, checked to hold exactly one outcome for each of members 0..n-1."""
    ordered = sorted(outcomes, key=lambda outcome: outcome.member_index)
    indices = [outcome.member_index for outcome in ordered]
    if not ordered or indices != list(range(len(ordered))):
        raise ValueError(f"expected one capture outcome for each of members 0..n-1, got members {indices}")
    return ordered


def _check_run_count(num_runs: int) -> None:
    if isinstance(num_runs, bool) or not isinstance(num_runs, int) or num_runs < 1:
        raise ValueError(f"num_runs must be a positive integer, got {num_runs!r}")


def _check_relative_path(path: str) -> None:
    """Reject a path that is not a canonical relative path inside the working directory, or that the presence check
    could not report on one output line."""
    if (
        not isinstance(path, str)
        or path in ("", ".", "..")
        or path.startswith(("/", "../"))
        or posixpath.normpath(path) != path
    ):
        raise ValueError(f"capture artifact {path!r} must be a canonical path relative to the working directory")
    if any(character in path for character in _UNREPORTABLE_PATH_CHARACTERS):
        raise ValueError(
            f"capture artifact {path!r} contains a line break or NUL, so its presence could never be reported"
        )


def _list_paths(paths: Iterable[str]) -> str:
    ordered = sorted(paths)
    listed = ", ".join(ordered[:_MAX_LISTED_ARTIFACTS])
    hidden = len(ordered) - _MAX_LISTED_ARTIFACTS
    return f"{listed} and {hidden} more" if hidden > 0 else listed


def _failure_message(outcome: ExecutionOutcome) -> str:
    cause = outcome.primary_cause or "no cause was recorded"
    lines = [f"inference failed in phase {outcome.phase.value} (completion basis {outcome.basis.value}): {cause}"]
    lines += _hold_budget_advice(outcome)
    for member in outcome.member_outcomes:
        if member.kind is MemberOutcomeKind.SUCCEEDED:
            continue
        lines += [
            f"--- {member.describe()} (after {member.elapsed_seconds:.1f}s) ---",
            "===STDOUT===",
            member.stdout,
            "===STDERR===",
            member.stderr,
        ]
    return "\n".join(lines)


def _hold_budget_advice(outcome: ExecutionOutcome) -> list[str]:
    """Lines saying what the members' endings imply for the hold budget.

    A member killed before its remote deadline did not run out of time, so a longer budget would not help. When every
    member that did not succeed reported a failure, at least one was stopped at its remote deadline and none ended
    before such a deadline could have sent TERM (see ``_failures_before_the_deadlines``), the capture reached its
    budget's limit: it may need more time, or it hung, and a kill from elsewhere in its last seconds before TERM reads
    the same. The line names the budget, where it came from and how to lengthen it. A failure before the deadlines, a
    lost result or a capture that did not run calls for neither, since its peers wait for such a member in the
    collective until their own deadline: a loss is noticed only some time after it happens, so however late that was it
    may have come before the stops, and a controller wait that expired says nothing of when its capture ended.
    """
    unsuccessful = [member for member in outcome.member_outcomes if member.kind is not MemberOutcomeKind.SUCCEEDED]
    killed = [member for member in unsuccessful if member.killed_before_remote_deadline]
    if killed:
        return [
            "Killed before the remote deadline, so not a deadline stop: "
            f"{', '.join(_member_label(member) for member in killed)}. A SIGKILL from outside the harness, as from "
            "the out-of-memory killer or a kill -9, ends a capture with the same exit 137 as the deadline's KILL; a "
            "longer hold budget would not help."
        ]
    if (
        not unsuccessful
        # Also keeps members without an exit status, lost or not sent, from the deadline comparison, which needs one.
        or not all(member.kind.is_known_failure for member in unsuccessful)
        or not any(member.stopped_at_remote_deadline for member in unsuccessful)
        or _failures_before_the_deadlines(unsuccessful)
    ):
        return []
    budget = outcome.hold_budget
    return [
        f"Hold budget: the capture reached the limit its {budget.effective_seconds}s hardware-hold budget allows and "
        "was stopped at its remote deadline: it may need more time, or it hung (a kill from elsewhere in its last "
        "seconds reads the same). The capture gets what the budget has left once it is launched, less the "
        f"{KILL_GRACE_SECONDS}s kill grace and {CLEANUP_MARGIN_SECONDS}s cleanup margin. The budget "
        f"{budget.origin()}; if it needs more time, {budget.how_to_lengthen()}."
    ]
