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
"""Typed model of one inference execution: member outcomes, lost-result recovery and declared artifacts.

A capture that reported an exit status is classified from that status. A capture whose result never
reached the controller may still have completed: when no member reported a failure, it counts as
completed once every artifact it was declared to produce is found. A reported failure anywhere rules
that recovery out, even when the files exist.
"""

import math
import shutil
import subprocess
from dataclasses import replace
from typing import cast

import pytest

from test.utils.core_lock_manager import LeaseBudget
from test.utils.exceptions import InferenceException
from test.utils.hold_budget import HoldBudget, HoldBudgetSource
from test.utils.inference_execution import (
    CaptureArtifactSet,
    CompletionBasis,
    ExecutionFailed,
    ExecutionPhase,
    InferenceExecutionRequest,
    MemberCaptureOutcome,
    MemberExecutionSpec,
    MemberLaunchPlan,
    MemberOutcomeKind,
    RemoteDeadlineWindow,
    classify_exit_code,
    declared_capture_artifacts,
    expected_output_file_name,
    recovery_eligibility,
    resolve_execution_outcome,
)
from test.utils.profiler_utils import (
    CLEANUP_MARGIN_SECONDS,
    KILL_GRACE_SECONDS,
    CaptureTimeout,
    ProfilerCommands,
    extract_and_filter_output_files,
)

Kind = MemberOutcomeKind
Phase = ExecutionPhase
Basis = CompletionBasis

# The remote deadline every capture that was sent carries here; how a capture ended is decided without it.
_REMOTE_DEADLINE = 160.0
# The hold budget a request is given here when its value does not matter.
_HOLD_BUDGET = HoldBudget(effective_seconds=60, source=HoldBudgetSource.DEFAULT, requested_seconds=None)
# When the remote deadline of a capture planned for 80 s, as in a group's 90 s budget, can stop it: TERM no sooner than
# 80 s after its launch.
_WINDOW_OF_80S = RemoteDeadlineWindow(planned_seconds=80, earliest_seconds=80.0)
# The same for a capture planned for 233 s, as on a single host with a 240 s budget.
_WINDOW_OF_233S = RemoteDeadlineWindow(planned_seconds=233, earliest_seconds=233.0)
# Kinds read from an exit status the capture reported, which alone carry a deadline window.
_REPORTED_KINDS = frozenset({Kind.SUCCEEDED, Kind.REMOTE_FAILURE, Kind.REMOTE_CAPTURE_TIMEOUT, Kind.START_REFUSED})


def _outcome(
    member_index: int,
    kind: MemberOutcomeKind,
    exit_code: int | None = None,
    *,
    host_id: str | None = None,
    stdout: str = "",
    stderr: str = "",
    error: str | None = None,
    submission_error: BaseException | None = None,
    elapsed_seconds: float = 1.0,
    deadline_window: RemoteDeadlineWindow | None = None,
) -> MemberCaptureOutcome:
    """An outcome of ``kind``; a capture that was not submitted carries ``submission_error``, by default a refused
    connection described by ``error``, and every other capture was sent, so it carries a remote deadline. An outcome
    read from an exit status carries ``deadline_window``, by default that of a capture planned for 80 s that its host
    did not cut short."""
    if kind is Kind.NOT_SUBMITTED and submission_error is None:
        submission_error = ConnectionRefusedError(error or "refused")
    if kind in _REPORTED_KINDS and deadline_window is None:
        deadline_window = _WINDOW_OF_80S
    return MemberCaptureOutcome(
        member_index=member_index,
        host_id=host_id if host_id is not None else f"host-{member_index}",
        kind=kind,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        error=error,
        elapsed_seconds=elapsed_seconds,
        submission_error=submission_error,
        remote_deadline_monotonic=None if kind is Kind.NOT_SUBMITTED else _REMOTE_DEADLINE,
        deadline_window=deadline_window,
    )


def _deadline_stop(member_index: int, elapsed: float = 88.0) -> MemberCaptureOutcome:
    """A capture that ignored TERM at its 80 s deadline and was killed after the grace, reported ``elapsed`` seconds
    after its launch."""
    return _outcome(
        member_index, Kind.REMOTE_CAPTURE_TIMEOUT, 137, elapsed_seconds=elapsed, deadline_window=_WINDOW_OF_80S
    )


def _killed_early(member_index: int, elapsed: float = 16.0) -> MemberCaptureOutcome:
    """A capture planned for 80 s that a SIGKILL from elsewhere ended, reported ``elapsed`` seconds after its launch."""
    return _outcome(
        member_index, Kind.REMOTE_CAPTURE_TIMEOUT, 137, elapsed_seconds=elapsed, deadline_window=_WINDOW_OF_80S
    )


def _lost(member_index: int, kind: MemberOutcomeKind, elapsed: float) -> MemberCaptureOutcome:
    """A capture whose result was lost, as ``kind`` says, the loss noticed ``elapsed`` seconds after its launch."""
    return _outcome(member_index, kind, elapsed_seconds=elapsed)


# What a primary cause naming a result lost beside its peers' deadline stops adds to that member's description.
_LOST_BESIDE_THE_DEADLINE_STOPS = "; loss noticed after {seconds:.1f}s; its peers were stopped at their remote deadline"


def _killed_advice(members: str) -> str:
    """The line a failure message gives when ``members`` were killed before their remote deadline."""
    return (
        f"Killed before the remote deadline, so not a deadline stop: {members}. A SIGKILL from outside the harness, "
        "as from the out-of-memory killer or a kill -9, ends a capture with the same exit 137 as the deadline's KILL; "
        "a longer hold budget would not help."
    )


def _budget_advice(budget_seconds: int, origin_and_remedy: str) -> str:
    """The line a failure message gives when remote deadlines stopped a capture held for ``budget_seconds``, ending
    with where the budget came from and how to lengthen it."""
    return (
        f"Hold budget: the capture reached the limit its {budget_seconds}s hardware-hold budget allows and was stopped "
        "at its remote deadline: it may need more time, or it hung (a kill from elsewhere in its last seconds reads "
        f"the same). The capture gets what the budget has left once it is launched, less the {KILL_GRACE_SECONDS}s "
        f"kill grace and {CLEANUP_MARGIN_SECONDS}s cleanup margin. {origin_and_remedy}"
    )


# Where the default budget comes from and how to lengthen it, as the budget line ends.
_DEFAULT_BUDGET_ORIGIN_AND_REMEDY = (
    "The budget is the default, as the test declares none; if it needs more time, declare a longer budget in "
    "InferenceArgs.hold_budget_seconds, up to the 3600s maximum."
)


def _advice(error: ExecutionFailed) -> list[str]:
    """The lines of ``error``'s message that say what the members' endings imply for the hold budget: every line between
    the one naming the failure's cause and the first failed member's output."""
    lines = str(error).splitlines()
    first_member = next((index for index, line in enumerate(lines) if line.startswith("--- ")), len(lines))
    return lines[1:first_member]


def _succeeded(member_index: int) -> MemberCaptureOutcome:
    return _outcome(member_index, Kind.SUCCEEDED, 0)


def _interrupted(member_index: int) -> MemberCaptureOutcome:
    return _outcome(member_index, Kind.CONNECTION_INTERRUPTED, error="connection reset by peer")


def _wait_expired(member_index: int) -> MemberCaptureOutcome:
    return _outcome(member_index, Kind.CONTROLLER_WAIT_EXPIRED)


def _refused(member_index: int) -> MemberCaptureOutcome:
    return _outcome(member_index, Kind.START_REFUSED, 97)


def _not_sent(member_index: int) -> MemberCaptureOutcome:
    return _outcome(member_index, Kind.NOT_SUBMITTED, error="connection refused")


def _declared(member_index: int) -> CaptureArtifactSet:
    """Two executions of one output on the member's own rank directory."""
    return CaptureArtifactSet(frozenset({f"output_worker_{member_index}/out", f"output_worker_{member_index}/out.2"}))


def _all_declared(member_count: int) -> dict[int, CaptureArtifactSet]:
    return {member_index: _declared(member_index) for member_index in range(member_count)}


class TestExitStatusClassification:
    @pytest.mark.parametrize(
        ("exit_code", "kind"),
        [
            (0, Kind.SUCCEEDED),
            (124, Kind.REMOTE_CAPTURE_TIMEOUT),  # stopped with TERM at the deadline
            (137, Kind.REMOTE_CAPTURE_TIMEOUT),  # ignored TERM and was killed after the grace
            (97, Kind.START_REFUSED),
            (1, Kind.REMOTE_FAILURE),
        ],
        ids=["zero", "term", "kill", "start-refused", "one"],
    )
    def test_exit_status_classifies_the_capture(self, exit_code, kind):
        assert classify_exit_code(exit_code) is kind

    @pytest.mark.parametrize("exit_code", [None, True, 1.0, "0"], ids=["none", "bool", "float", "str"])
    def test_non_integer_status_is_rejected(self, exit_code):
        with pytest.raises(TypeError):
            classify_exit_code(exit_code)


@pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("timeout") is None,
    reason="needs bash and coreutils timeout, as on execution hosts",
)
class TestRenderedCaptureStatusClassification:
    """The statuses the rendered capture command exits with on an execution host classify as intended.

    The statuses of a capture that succeeded, refused to start or was stopped at its deadline are pinned where the
    command is run, in test_profiler_utils.py, and their kinds by ``TestExitStatusClassification``. The cases here are
    statuses an explorer that ran and failed chose, which must classify as its failure and not as the wrapper's own."""

    @pytest.mark.parametrize(
        ("explorer_body", "capture_timeout", "kind"),
        [
            ("exit 3", CaptureTimeout(30, 1), Kind.REMOTE_FAILURE),
            # The explorer ran and failed, whatever status it chose: only the wrapper refuses a start.
            ("exit 97", CaptureTimeout(30, 1), Kind.REMOTE_FAILURE),
            ("exit 97", CaptureTimeout(30, 1, remote_expiry_epoch=2**40), Kind.REMOTE_FAILURE),
        ],
        ids=["failure", "explorer-exits-97", "explorer-exits-97-under-a-lock-expiry"],
    )
    def test_capture_exit_status_classifies_as(self, tmp_path, explorer_body, capture_timeout, kind):
        explorer = tmp_path / "neuron-explorer"
        explorer.write_text(f"#!/bin/sh\n{explorer_body}\n")
        explorer.chmod(0o755)
        commands = ProfilerCommands(
            num_runs=1,
            profile_all_runs=False,
            profiler_binary_path=str(explorer),
            kernel_input_args="--arg1 val1",
            metrics_enabled=False,
        )

        result = subprocess.run(
            ["bash", "-c", commands.capture_command_for(capture_timeout)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=20,
        )

        assert classify_exit_code(result.returncode) is kind


class TestOutcomeKinds:
    def test_only_lost_results_are_eligible_for_artifact_recovery(self):
        """Safety-set pin: a kind in this set may be completed from artifact presence and keeps its cores locked while
        it is unconfirmed, so adding or removing one must be a deliberate change to this literal set."""
        assert {kind for kind in Kind if kind.eligible_for_artifact_recovery} == {
            Kind.CONNECTION_INTERRUPTED,
            Kind.CONTROLLER_WAIT_EXPIRED,
            Kind.CONTROLLER_ERROR,
        }

    def test_every_kind_is_exactly_one_of_success_lost_result_known_failure_or_not_run(self):
        """``recovery_eligibility`` rules out a capture that did not run first, then a failure that a capture which ran
        reported, and recovers every other unsuccessful kind from artifacts. Each kind is in exactly one class, the same
        by its predicates as by that decision, so the lost results that recovery stands in for are exactly the kinds
        ``unconfirmed_members`` withholds a release for."""
        classes = {
            Kind.SUCCEEDED: "success",
            Kind.REMOTE_FAILURE: "known failure",
            Kind.REMOTE_CAPTURE_TIMEOUT: "known failure",
            Kind.START_REFUSED: "did not run",
            Kind.NOT_SUBMITTED: "did not run",
            Kind.CONNECTION_INTERRUPTED: "lost result",
            Kind.CONTROLLER_WAIT_EXPIRED: "lost result",
            Kind.CONTROLLER_ERROR: "lost result",
        }
        statuses = {Kind.SUCCEEDED: 0, Kind.REMOTE_FAILURE: 3, Kind.REMOTE_CAPTURE_TIMEOUT: 124, Kind.START_REFUSED: 97}
        ruled_out_by = {
            "did not run": "a capture that did not run rules out recovery from artifacts",
            "known failure": "a reported failure rules out recovery from artifacts",
        }

        def by_predicates(kind: MemberOutcomeKind) -> list[str]:
            predicates = {
                "success": kind is Kind.SUCCEEDED,
                "did not run": kind.did_not_run,
                "known failure": kind.is_known_failure,
                "lost result": kind.eligible_for_artifact_recovery,
            }
            return [name for name, holds in predicates.items() if holds]

        def by_recovery_eligibility(kind: MemberOutcomeKind) -> str:
            verdict = recovery_eligibility([_outcome(0, kind, statuses.get(kind))])
            if not verdict.affected_members:
                return "success"
            if verdict.eligible:
                return "lost result"
            ruled_out = [name for name, rule in ruled_out_by.items() if verdict.reason.endswith(f"; {rule}")]
            return ruled_out[0] if ruled_out else verdict.reason

        assert {kind: by_predicates(kind) for kind in Kind} == {kind: [name] for kind, name in classes.items()}
        assert {kind: by_recovery_eligibility(kind) for kind in Kind} == classes


class TestMemberCaptureOutcome:
    @pytest.mark.parametrize(
        ("kind", "exit_code"),
        [
            (Kind.SUCCEEDED, None),  # success is an observed zero exit, never assumed
            (Kind.SUCCEEDED, 1),
            (Kind.REMOTE_FAILURE, 0),
            (Kind.REMOTE_CAPTURE_TIMEOUT, 1),
            (Kind.START_REFUSED, None),
            (Kind.CONNECTION_INTERRUPTED, 0),  # a lost result has no exit status
            (Kind.CONTROLLER_WAIT_EXPIRED, 124),
            (Kind.CONTROLLER_ERROR, 0),
            (Kind.NOT_SUBMITTED, 1),  # nothing was sent, so nothing exited
        ],
    )
    def test_kind_must_agree_with_the_exit_status(self, kind, exit_code):
        with pytest.raises(ValueError):
            _outcome(0, kind, exit_code)

    def test_a_capture_that_was_not_sent_carries_the_error_that_kept_it_from_being_sent(self):
        refused = ConnectionRefusedError("refused")

        outcome = _outcome(0, Kind.NOT_SUBMITTED, error="refused", submission_error=refused)

        assert outcome.submission_error is refused
        with pytest.raises(ValueError):
            MemberCaptureOutcome(0, "host-0", Kind.NOT_SUBMITTED, None, "", "", "refused", 1.0)

    @pytest.mark.parametrize("kind", list(Kind), ids=lambda kind: kind.value)
    def test_exactly_a_capture_that_was_sent_has_a_remote_deadline(self, kind):
        """Whatever became of a capture that was sent, its remote deadline stops it on its host; a capture that was never
        sent has none."""
        statuses = {Kind.SUCCEEDED: 0, Kind.REMOTE_FAILURE: 3, Kind.REMOTE_CAPTURE_TIMEOUT: 124, Kind.START_REFUSED: 97}
        sent = kind is not Kind.NOT_SUBMITTED

        def outcome(remote_deadline_monotonic: float | None) -> MemberCaptureOutcome:
            return MemberCaptureOutcome(
                member_index=0,
                host_id="host-0",
                kind=kind,
                exit_code=statuses.get(kind),
                stdout="",
                stderr="",
                error=None,
                elapsed_seconds=1.0,
                submission_error=None if sent else ConnectionRefusedError("refused"),
                remote_deadline_monotonic=remote_deadline_monotonic,
                deadline_window=_WINDOW_OF_80S if kind in _REPORTED_KINDS else None,
            )

        assert outcome(_REMOTE_DEADLINE if sent else None).remote_deadline_monotonic == (
            _REMOTE_DEADLINE if sent else None
        )
        with pytest.raises(ValueError, match="remote deadline"):
            outcome(None if sent else _REMOTE_DEADLINE)

    @pytest.mark.parametrize("kind", list(Kind), ids=lambda kind: kind.value)
    def test_exactly_an_outcome_read_from_an_exit_status_carries_a_deadline_window(self, kind):
        """Only a capture that reported an exit status can be told by when it ended against its remote deadline, and
        every one is: a capture whose result was lost, or that was never sent, has none."""
        statuses = {Kind.SUCCEEDED: 0, Kind.REMOTE_FAILURE: 3, Kind.REMOTE_CAPTURE_TIMEOUT: 124, Kind.START_REFUSED: 97}
        reported = kind in _REPORTED_KINDS

        def outcome(deadline_window: RemoteDeadlineWindow | None) -> MemberCaptureOutcome:
            return MemberCaptureOutcome(
                member_index=0,
                host_id="host-0",
                kind=kind,
                exit_code=statuses.get(kind),
                stdout="",
                stderr="",
                error=None,
                elapsed_seconds=1.0,
                submission_error=ConnectionRefusedError("refused") if kind is Kind.NOT_SUBMITTED else None,
                remote_deadline_monotonic=None if kind is Kind.NOT_SUBMITTED else _REMOTE_DEADLINE,
                deadline_window=deadline_window,
            )

        assert outcome(_WINDOW_OF_80S if reported else None).deadline_window == (_WINDOW_OF_80S if reported else None)
        with pytest.raises(ValueError, match="deadline window"):
            outcome(None if reported else _WINDOW_OF_80S)

    @pytest.mark.parametrize("kind", [kind for kind in Kind if kind is not Kind.NOT_SUBMITTED], ids=lambda k: k.value)
    def test_only_a_capture_that_was_not_sent_carries_a_submission_error(self, kind):
        status = {Kind.SUCCEEDED: 0, Kind.REMOTE_FAILURE: 3, Kind.REMOTE_CAPTURE_TIMEOUT: 124, Kind.START_REFUSED: 97}

        with pytest.raises(ValueError):
            _outcome(0, kind, status.get(kind), submission_error=ConnectionRefusedError("refused"))

    @pytest.mark.parametrize("kind", list(Kind), ids=lambda kind: kind.value)
    def test_every_kind_describes_its_member_host_and_detail(self, kind):
        failure_statuses = {Kind.REMOTE_FAILURE: 3, Kind.REMOTE_CAPTURE_TIMEOUT: 124, Kind.START_REFUSED: 97}
        status = 0 if kind is Kind.SUCCEEDED else failure_statuses.get(kind)

        text = _outcome(2, kind, status, host_id="trn-b", error="detail").describe()

        assert text.startswith("member 2 (trn-b) ")
        assert text.endswith(": detail")
        # A failure read from an exit status names that status.
        assert kind not in failure_statuses or str(failure_statuses[kind]) in text


class TestTimeoutStatusReading:
    """The statuses ``timeout`` gives a capture it stopped, 124 and 137, are also those of a capture that exits 124 itself
    and of one a SIGKILL from elsewhere ends, as the out-of-memory killer's or a ``kill -9``. Such a status reads as the
    remote deadline's only once that deadline could have sent TERM, and is named with the capture's planned duration;
    either way it remains a reported failure."""

    @pytest.mark.parametrize(
        ("exit_code", "elapsed_seconds", "window", "at_deadline", "reads"),
        [
            # A status that arrived exactly when the earliest TERM could have been sent is the deadline's.
            (
                137,
                23.0,
                RemoteDeadlineWindow(23, 23.0),
                True,
                "capture was stopped at its remote deadline (exit 137; capture limit 23s)",
            ),
            # The host cut a late start short to what its lock had left, so TERM came before the planned 55 s.
            (
                124,
                53.6,
                RemoteDeadlineWindow(55, 53.5),
                True,
                "capture was stopped at its remote deadline (exit 124; capture limit 55s)",
            ),
            (
                137,
                22.9,
                RemoteDeadlineWindow(23, 23.0),
                False,
                "capture was killed before its remote deadline (exit 137; capture limit 23s)",
            ),
            (
                124,
                3.0,
                RemoteDeadlineWindow(233, 233.0),
                False,
                "capture exited with status 124 before its remote deadline (capture limit 233s)",
            ),
            # Any other status is no deadline stop, however late it arrived.
            (139, 90.0, _WINDOW_OF_80S, False, "capture exited with status 139"),
        ],
        ids=[
            "kill-at-the-earliest-term",
            "term-of-a-late-start-cut-by-its-host",
            "killed-just-before-the-earliest-term",
            "own-124-before-the-limit",
            "crash-after-the-limit",
        ],
    )
    def test_a_timeout_status_reads_as_the_deadlines_only_once_the_deadline_could_have_sent_term(
        self, exit_code, elapsed_seconds, window, at_deadline, reads
    ):
        outcome = _outcome(
            0, classify_exit_code(exit_code), exit_code, elapsed_seconds=elapsed_seconds, deadline_window=window
        )

        assert outcome.stopped_at_remote_deadline is at_deadline
        assert outcome.describe() == f"member 0 (host-0) {reads}"
        assert recovery_eligibility([outcome]).reason == (
            f"member 0 (host-0) {reads}; a reported failure rules out recovery from artifacts"
        )


class TestRemoteDeadlineWindow:
    @pytest.mark.parametrize(
        ("earliest_seconds", "accepted"),
        [(-0.5, False), (0.0, True), (55.0, True), (55.5, False), (math.nan, False)],
        ids=["before-the-launch", "at-the-launch", "as-planned", "after-the-planned-duration", "nan"],
    )
    def test_the_earliest_term_must_fall_between_the_launch_and_the_planned_duration(self, earliest_seconds, accepted):
        if accepted:
            assert RemoteDeadlineWindow(55, earliest_seconds).earliest_seconds == earliest_seconds
        else:
            with pytest.raises(ValueError, match="earliest TERM"):
                RemoteDeadlineWindow(55, earliest_seconds)


class TestRecoveryEligibility:
    @pytest.mark.parametrize(
        ("outcomes", "affected"),
        [
            ([_wait_expired(0)], (0,)),
            ([_succeeded(0), _wait_expired(1)], (1,)),
            ([_interrupted(0), _succeeded(1), _wait_expired(2)], (0, 2)),
        ],
        ids=["single-host", "beside-a-success", "both-loss-kinds"],
    )
    def test_lost_results_without_a_reported_failure_are_eligible(self, outcomes, affected):
        verdict = recovery_eligibility(outcomes)

        assert verdict.eligible
        assert verdict.affected_members == affected

    def test_a_reported_failure_anywhere_rules_out_recovery(self):
        failure = _outcome(1, Kind.REMOTE_FAILURE, 1)

        verdict = recovery_eligibility([_interrupted(0), failure])

        assert not verdict.eligible
        assert verdict.affected_members == (0, 1)
        assert verdict.reason == f"{failure.describe()}; a reported failure rules out recovery from artifacts"

    @pytest.mark.parametrize("not_run", [_refused(1), _not_sent(1)], ids=["start-refused", "not-submitted"])
    def test_a_member_whose_capture_did_not_run_rules_out_recovery(self, not_run):
        """Its peers' world never had every rank, so nothing found for their lost results can show it completed."""
        verdict = recovery_eligibility([_interrupted(0), not_run])

        assert not verdict.eligible
        assert verdict.affected_members == (0, 1)
        assert verdict.reason == f"{not_run.describe()}; a capture that did not run rules out recovery from artifacts"

    def test_all_successes_leave_nothing_to_recover(self):
        verdict = recovery_eligibility([_succeeded(0), _succeeded(1)])

        assert not verdict.eligible
        assert verdict.affected_members == ()

    def test_reason_names_the_lowest_ranked_failure_whatever_the_order(self):
        verdict = recovery_eligibility(
            [
                _outcome(3, Kind.REMOTE_FAILURE, 2),
                _interrupted(0),
                _outcome(1, Kind.REMOTE_FAILURE, 3),
                _succeeded(2),
            ]
        )

        assert verdict.affected_members == (0, 1, 3)
        assert "member 1 (host-1)" in verdict.reason
        assert "member 3" not in verdict.reason

    def test_reason_names_a_member_that_did_not_run_before_any_reported_failure(self):
        """Peers of a member that never ran fail waiting for it, so it is named even beside a lower-ranked failure."""
        verdict = recovery_eligibility([_outcome(0, Kind.REMOTE_CAPTURE_TIMEOUT, 124), _succeeded(1), _not_sent(2)])

        assert verdict.affected_members == (0, 2)
        assert verdict.reason.startswith("member 2 (host-2) capture was not submitted")

    @pytest.mark.parametrize(
        "outcomes",
        [[], [_succeeded(0), _interrupted(0)], [_succeeded(0), _succeeded(2)]],
        ids=["none", "duplicate-member", "missing-member"],
    )
    def test_outcomes_must_cover_each_member_once(self, outcomes):
        with pytest.raises(ValueError):
            recovery_eligibility(outcomes)


class TestCaptureArtifactSet:
    def test_missing_is_exactly_the_required_artifacts_not_present(self):
        artifacts = CaptureArtifactSet(frozenset({"out", "out.2", "profile.ntff"}))

        assert artifacts.missing({"out", "profile.ntff", "log-infer.txt"}) == frozenset({"out.2"})
        assert artifacts.missing(artifacts.required) == frozenset()
        assert artifacts.missing(()) == artifacts.required

    @pytest.mark.parametrize(
        "path",
        ["/tmp/out", "../out", "output_worker_0/../out", "./out", "output_worker_0/", "a//b", "", "."],
    )
    def test_paths_must_be_canonical_and_inside_the_working_directory(self, path):
        with pytest.raises(ValueError):
            CaptureArtifactSet(frozenset({path}))

    def test_a_single_path_string_is_not_a_set_of_paths(self):
        with pytest.raises(TypeError):
            CaptureArtifactSet(cast(frozenset[str], "out"))

    @pytest.mark.parametrize(
        "path",
        ["out\nforged", "out\r", "out\0", "output_worker_0/out\nput"],
        ids=["line_feed", "carriage_return", "nul", "inside_a_rank_directory"],
    )
    def test_names_with_a_line_break_or_nul_are_rejected(self, path):
        """The presence check reports one path per line, so such a name could never be found."""
        with pytest.raises(ValueError, match="line break or NUL"):
            CaptureArtifactSet(frozenset({"out", path}))


# Explorer output for three executions of a kernel with outputs `out` and `k_out`, saving every execution.
_SINGLE_RANK_STDOUT = """
saved output "out" as "out"
saved output "k_out" as "k_out"
saved output "out" as "out.2"
saved output "k_out" as "k_out.2"
saved output "out" as "out.3"
saved output "k_out" as "k_out.3"
"""
# The same over two collective ranks, each writing into its own rank directory.
_TWO_RANK_STDOUT = """
saved output "out" as "output_worker_0/out"
saved output "k_out" as "output_worker_0/k_out"
saved output "out" as "output_worker_1/out"
saved output "k_out" as "output_worker_1/k_out"
saved output "out" as "output_worker_0/out.2"
saved output "k_out" as "output_worker_0/k_out.2"
saved output "out" as "output_worker_1/out.2"
saved output "k_out" as "output_worker_1/k_out.2"
saved output "out" as "output_worker_0/out.3"
saved output "k_out" as "output_worker_0/k_out.3"
saved output "out" as "output_worker_1/out.3"
saved output "k_out" as "output_worker_1/k_out.3"
"""


class TestExpectedOutputFileName:
    @pytest.mark.parametrize(("run_index", "expected"), [(1, "out"), (2, "out.2"), (3, "out.3")])
    def test_saving_every_execution_suffixes_the_executions_after_the_first(self, run_index, expected):
        assert expected_output_file_name("out", run_index, 3, True) == expected

    @pytest.mark.parametrize(("num_runs", "expected"), [(1, "out"), (3, "out.3")])
    def test_saving_only_the_last_execution_keeps_its_suffix(self, num_runs, expected):
        assert expected_output_file_name("out", num_runs, num_runs, False) == expected

    @pytest.mark.parametrize(
        ("run_index", "num_runs", "save_all_outputs"),
        [(2, 3, False), (0, 3, True), (4, 3, True), (1, 0, True)],
        ids=["not-saved", "numbered-from-one", "beyond-last", "no-executions"],
    )
    def test_executions_that_save_no_outputs_are_rejected(self, run_index, num_runs, save_all_outputs):
        with pytest.raises(ValueError):
            expected_output_file_name("out", run_index, num_runs, save_all_outputs)


class TestDeclaredCaptureArtifacts:
    @pytest.mark.parametrize("save_all_outputs", [True, False], ids=["every-execution", "last-execution"])
    @pytest.mark.parametrize(
        ("ranks", "stdout"),
        [(None, _SINGLE_RANK_STDOUT), (range(2), _TWO_RANK_STDOUT)],
        ids=["no-collectives", "two-ranks"],
    )
    def test_declared_outputs_are_the_outputs_the_explorer_reports_saving(self, ranks, stdout, save_all_outputs):
        """Every saved output of every rank and execution, under the name the explorer reports saving it as, and the
        raw trace."""
        trace = "profile_rank_0.ntff"
        declared = declared_capture_artifacts(["out", "k_out"], ranks, 3, save_all_outputs, trace_files=[trace])

        reported = frozenset(extract_and_filter_output_files(stdout, download_all=save_all_outputs))
        assert declared.required == reported | {trace}

    def test_rank_directories_use_global_ranks(self):
        declared = declared_capture_artifacts(["out"], range(64, 66), 1, False, trace_files=[])

        assert declared.required == frozenset({"output_worker_64/out", "output_worker_65/out"})

    def test_a_capture_must_run_at_least_once(self):
        with pytest.raises(ValueError):
            declared_capture_artifacts(["out"], None, 0, True, trace_files=[])


class TestResolveExecutionOutcome:
    def test_every_member_reporting_success_completes_the_capture(self):
        outcomes = [_succeeded(0), _succeeded(1)]

        outcome = resolve_execution_outcome(outcomes, _all_declared(2), {}, hold_budget=_HOLD_BUDGET)

        assert (outcome.phase, outcome.basis, outcome.primary_cause) == (Phase.CAPTURE, Basis.REPORTED_SUCCESS, None)
        assert (outcome.affected_members, outcome.recovered_members) == ((), ())
        assert outcome.member_outcomes == tuple(outcomes)
        assert outcome.completed
        assert outcome.unconfirmed_members == ()

    @pytest.mark.parametrize(
        "outcomes",
        [
            [_succeeded(0), _interrupted(1), _succeeded(2), _wait_expired(3)],
            [_interrupted(0), _interrupted(1), _wait_expired(2), _interrupted(3)],
            [_wait_expired(0)],
        ],
        ids=["beside-successes", "every-result-lost", "single-host"],
    )
    def test_lost_results_with_every_declared_artifact_present_are_recovered(self, outcomes):
        lost = tuple(member.member_index for member in outcomes if member.kind is not Kind.SUCCEEDED)
        presence = {member_index: _declared(member_index).required | {"log-infer.txt"} for member_index in lost}

        outcome = resolve_execution_outcome(outcomes, _all_declared(len(outcomes)), presence, hold_budget=_HOLD_BUDGET)

        assert (outcome.phase, outcome.basis, outcome.primary_cause) == (
            Phase.RECOVERY,
            Basis.RECOVERED_ARTIFACT_PRESENCE,
            None,
        )
        assert outcome.affected_members == lost
        assert outcome.recovered_members == lost
        assert outcome.completed
        assert outcome.unconfirmed_members == ()

    @pytest.mark.parametrize("presence", [{1: None}, {}], ids=["unreachable", "not-checked"])
    def test_a_member_whose_artifacts_could_not_be_checked_leaves_completion_unknown(self, presence):
        outcome = resolve_execution_outcome(
            [_succeeded(0), _interrupted(1)], _all_declared(2), presence, hold_budget=_HOLD_BUDGET
        )

        assert (outcome.phase, outcome.basis) == (Phase.RECOVERY, Basis.UNKNOWN)
        assert outcome.primary_cause == "recovery check could not reach member 1 (host-1)"
        assert (outcome.affected_members, outcome.recovered_members) == ((1,), ())
        assert not outcome.completed
        assert outcome.unconfirmed_members == (1,)

    def test_a_missing_artifact_fails_recovery_and_is_named(self):
        presence = {1: frozenset({"output_worker_1/out"})}

        outcome = resolve_execution_outcome(
            [_succeeded(0), _interrupted(1)], _all_declared(2), presence, hold_budget=_HOLD_BUDGET
        )

        assert (outcome.phase, outcome.basis) == (Phase.RECOVERY, Basis.FAILED)
        assert outcome.primary_cause == "member 1 (host-1) is missing 1 of 2 capture artifacts: output_worker_1/out.2"
        assert (outcome.affected_members, outcome.recovered_members) == ((1,), ())
        assert not outcome.completed
        assert outcome.unconfirmed_members == (1,)

    def test_a_long_list_of_missing_artifacts_is_shortened(self):
        declared = CaptureArtifactSet(frozenset(f"output_worker_{rank}/out" for rank in range(12)))

        outcome = resolve_execution_outcome(
            [_wait_expired(0)], {0: declared}, {0: frozenset()}, hold_budget=_HOLD_BUDGET
        )

        listed = ", ".join(sorted(declared.required)[:10])
        assert outcome.primary_cause == f"member 0 (host-0) is missing 12 of 12 capture artifacts: {listed} and 2 more"

    def test_members_recovered_beside_a_failed_recovery_stay_recovered(self):
        outcomes = [_interrupted(0), _interrupted(1), _wait_expired(2)]
        presence = {0: _declared(0).required, 1: frozenset(), 2: None}

        outcome = resolve_execution_outcome(outcomes, _all_declared(3), presence, hold_budget=_HOLD_BUDGET)

        # A missing artifact is a definite failure, so it outranks the member that could not be reached.
        assert outcome.basis is Basis.FAILED
        assert outcome.affected_members == (0, 1, 2)
        assert outcome.recovered_members == (0,)
        assert outcome.unconfirmed_members == (1, 2)
        assert outcome.primary_cause == (
            "member 1 (host-1) is missing 2 of 2 capture artifacts: output_worker_1/out, output_worker_1/out.2; "
            "recovery check could not reach member 2 (host-2)"
        )

    @pytest.mark.parametrize(
        "artifact_sets",
        [{0: CaptureArtifactSet(frozenset())}, {}],
        ids=["empty-set", "no-set"],
    )
    def test_a_member_declaring_no_artifacts_never_recovers(self, artifact_sets):
        outcome = resolve_execution_outcome(
            [_interrupted(0)],
            artifact_sets,
            {0: frozenset({"out", "profile.ntff", "log-infer.txt"})},
            hold_budget=_HOLD_BUDGET,
        )

        assert (outcome.phase, outcome.basis) == (Phase.RECOVERY, Basis.UNKNOWN)
        assert outcome.primary_cause == (
            "member 0 (host-0) declares no capture artifacts, so artifact presence cannot show its capture completed"
        )
        assert not outcome.completed
        assert outcome.recovered_members == ()
        assert outcome.unconfirmed_members == (0,)

    def test_a_reported_failure_fails_the_capture_even_with_every_artifact_present(self):
        failure = _outcome(1, Kind.REMOTE_FAILURE, 1)
        outcomes = [_succeeded(0), failure, _interrupted(2)]
        presence = {member_index: _declared(member_index).required for member_index in range(3)}

        outcome = resolve_execution_outcome(outcomes, _all_declared(3), presence, hold_budget=_HOLD_BUDGET)

        assert (outcome.phase, outcome.basis) == (Phase.CAPTURE, Basis.FAILED)
        assert outcome.primary_cause == "member 1 (host-1) capture exited with status 1"
        assert outcome.affected_members == (1, 2)
        assert outcome.recovered_members == ()
        assert not outcome.completed
        # Member 2's result was lost and its recovery was ruled out, so its capture may still be running.
        assert outcome.unconfirmed_members == (2,)

    def test_the_primary_cause_is_the_lowest_ranked_failure(self):
        outcomes = [
            _outcome(3, Kind.REMOTE_CAPTURE_TIMEOUT, 124),
            _succeeded(0),
            _outcome(2, Kind.REMOTE_FAILURE, 1),
            _succeeded(1),
        ]

        outcome = resolve_execution_outcome(outcomes, {}, {}, hold_budget=_HOLD_BUDGET)

        assert outcome.primary_cause == "member 2 (host-2) capture exited with status 1"
        assert outcome.affected_members == (2, 3)
        assert [member.member_index for member in outcome.member_outcomes] == [0, 1, 2, 3]
        assert outcome.unconfirmed_members == ()

    @pytest.mark.parametrize(
        ("outcomes", "named", "ruled_out_by"),
        [
            ([_deadline_stop(0), _deadline_stop(1), _killed_early(2), _deadline_stop(3)], 2, "a reported failure"),
            (
                [
                    _deadline_stop(0),
                    _outcome(1, Kind.REMOTE_FAILURE, 1, elapsed_seconds=30.0, deadline_window=_WINDOW_OF_80S),
                    _deadline_stop(2),
                    _outcome(3, Kind.REMOTE_FAILURE, 1, elapsed_seconds=10.0, deadline_window=_WINDOW_OF_80S),
                ],
                3,
                "a reported failure",
            ),
            (
                [_deadline_stop(0, 88.0), _deadline_stop(1, 87.0), _deadline_stop(2, 86.0), _deadline_stop(3, 85.0)],
                0,
                "a reported failure",
            ),
            (
                [
                    _deadline_stop(0),
                    _deadline_stop(1),
                    _outcome(2, Kind.REMOTE_FAILURE, 1, elapsed_seconds=80.4, deadline_window=_WINDOW_OF_80S),
                    _deadline_stop(3),
                ],
                0,
                "a reported failure",
            ),
        ],
        ids=[
            "one-member-killed-early",
            "two-crashes",
            "every-member-at-its-deadline",
            "a-crash-once-the-deadlines-could-send-term",
        ],
    )
    def test_the_primary_cause_is_the_failure_that_ended_first_before_its_remote_deadline(
        self, outcomes, named, ruled_out_by
    ):
        """Peers of a member that fails before its remote deadline wait for it in the collective until theirs, so of the
        failures that ended before any remote deadline could send TERM the one that ended first is named, in the outcome
        as in the recovery verdict. Deadline stops alone end together, and the lowest-ranked is named, as it is when
        the only other failures ended once a deadline could have sent TERM: those may follow from a stopped peer."""
        cause = outcomes[named].describe()

        outcome = resolve_execution_outcome(outcomes, _all_declared(len(outcomes)), {}, hold_budget=_HOLD_BUDGET)

        assert (outcome.phase, outcome.basis) == (Phase.CAPTURE, Basis.FAILED)
        assert outcome.primary_cause == cause
        assert recovery_eligibility(outcomes).reason == f"{cause}; {ruled_out_by} rules out recovery from artifacts"

    @pytest.mark.parametrize(
        ("outcomes", "named", "lost_first", "ruled_out_by"),
        [
            (
                [_deadline_stop(0), _lost(1, Kind.CONTROLLER_ERROR, 8.0), _deadline_stop(2), _deadline_stop(3)],
                1,
                True,
                "a reported failure",
            ),
            (
                [
                    _deadline_stop(0),
                    _lost(1, Kind.CONNECTION_INTERRUPTED, 20.0),
                    _lost(2, Kind.CONNECTION_INTERRUPTED, 8.0),
                    _deadline_stop(3),
                ],
                2,
                True,
                "a reported failure",
            ),
            (
                [_deadline_stop(0), _deadline_stop(1), _lost(2, Kind.CONNECTION_INTERRUPTED, 95.0), _deadline_stop(3)],
                2,
                True,
                "a reported failure",
            ),
            (
                [
                    _deadline_stop(0),
                    _deadline_stop(1),
                    _lost(2, Kind.CONTROLLER_WAIT_EXPIRED, 106.0),
                    _deadline_stop(3),
                ],
                0,
                False,
                "a reported failure",
            ),
            (
                [
                    _deadline_stop(0),
                    _outcome(1, Kind.REMOTE_FAILURE, 1, elapsed_seconds=30.0, deadline_window=_WINDOW_OF_80S),
                    _lost(2, Kind.CONNECTION_INTERRUPTED, 8.0),
                    _deadline_stop(3),
                ],
                1,
                False,
                "a reported failure",
            ),
            (
                [
                    _deadline_stop(0),
                    _killed_early(1, 16.0),
                    _lost(2, Kind.CONNECTION_INTERRUPTED, 8.0),
                    _deadline_stop(3),
                ],
                1,
                False,
                "a reported failure",
            ),
            # The deadline stops are the only reported failures, so the lost result would head them: the member that
            # did not run is named ahead of it.
            (
                [_deadline_stop(0), _refused(1), _lost(2, Kind.CONNECTION_INTERRUPTED, 8.0), _deadline_stop(3)],
                1,
                False,
                "a capture that did not run",
            ),
            (
                [
                    _deadline_stop(0),
                    _deadline_stop(1),
                    _outcome(2, Kind.REMOTE_FAILURE, 1, elapsed_seconds=80.4, deadline_window=_WINDOW_OF_80S),
                    _lost(3, Kind.CONNECTION_INTERRUPTED, 95.0),
                ],
                3,
                True,
                "a reported failure",
            ),
        ],
        ids=[
            "controller-error-before-the-deadline-stops",
            "the-result-lost-first",
            "loss-noticed-once-a-deadline-could-have-sent-term",
            "a-wait-expiry-beside-the-deadline-stops",
            "beside-a-crash-before-the-deadlines",
            "beside-a-kill-before-the-deadlines",
            "beside-a-member-that-did-not-run",
            "a-crash-once-the-deadlines-could-send-term-beside-a-lost-result",
        ],
    )
    def test_a_result_lost_beside_deadline_stops_is_the_primary_cause(self, outcomes, named, lost_first, ruled_out_by):
        """Peers waiting in the collective for a member whose capture died are stopped at their own remote deadline, and
        the member's result may be all that is lost. So when a reported failure is a deadline stop and none ended before
        the deadlines, a result lost to an interrupted connection or a controller error heads the failure, the one whose
        loss was noticed first among several, saying when that was. A loss is noticed only some time after it happens,
        as once keepalive probes go unanswered, so however late it was noticed, here after the stops reported, it may
        have come before them, and before a crash that ended once a deadline could have sent TERM. A result whose
        controller wait expired says nothing of when its capture ended and heads nothing. A crash or a kill that ended
        before the deadlines heads as before, and a member that did not run before anything else."""
        cause = outcomes[named].describe()
        if lost_first:
            cause += _LOST_BESIDE_THE_DEADLINE_STOPS.format(seconds=outcomes[named].elapsed_seconds)

        outcome = resolve_execution_outcome(outcomes, _all_declared(len(outcomes)), {}, hold_budget=_HOLD_BUDGET)

        assert (outcome.phase, outcome.basis) == (Phase.CAPTURE, Basis.FAILED)
        assert outcome.primary_cause == cause
        assert recovery_eligibility(outcomes).reason == f"{cause}; {ruled_out_by} rules out recovery from artifacts"

    def test_a_member_that_did_not_run_fails_the_capture_as_its_primary_cause(self):
        """Members 0 and 2 ran beside member 1, which refused to start, and member 3, which was never sent its
        capture. The capture fails on member 1 although member 0 failed first in rank order, and only member 2, whose
        capture may still be running, has its release withheld."""
        outcomes = [_outcome(0, Kind.REMOTE_CAPTURE_TIMEOUT, 124), _refused(1), _interrupted(2), _not_sent(3)]

        outcome = resolve_execution_outcome(outcomes, _all_declared(4), {}, hold_budget=_HOLD_BUDGET)

        assert (outcome.phase, outcome.basis) == (Phase.CAPTURE, Basis.FAILED)
        assert outcome.primary_cause == (
            "member 1 (host-1) capture refused to start: too little of its core lease was left (exit 97)"
        )
        assert (outcome.affected_members, outcome.recovered_members) == ((0, 1, 2, 3), ())
        assert outcome.unconfirmed_members == (2,)
        assert not outcome.nothing_ran

    @pytest.mark.parametrize(
        ("outcomes", "nothing_ran"),
        [
            ([_not_sent(0)], True),
            ([_refused(0)], True),
            ([_refused(0), _not_sent(1), _refused(2), _refused(3)], True),
            ([_refused(0), _succeeded(1)], False),
            ([_not_sent(0), _interrupted(1)], False),
            ([_not_sent(0), _outcome(1, Kind.REMOTE_FAILURE, 1)], False),
        ],
        ids=[
            "not-sent",
            "refused",
            "none-ran-anywhere",
            "beside-a-success",
            "beside-a-lost-result",
            "beside-a-failure",
        ],
    )
    def test_nothing_ran_only_when_no_member_ran_its_capture(self, outcomes, nothing_ran):
        outcome = resolve_execution_outcome(outcomes, _all_declared(len(outcomes)), {}, hold_budget=_HOLD_BUDGET)

        assert outcome.nothing_ran is nothing_ran
        assert (outcome.phase, outcome.basis) == (Phase.CAPTURE, Basis.FAILED)
        # A capture known not to have run is never still running, so it never withholds its release.
        assert not set(outcome.unconfirmed_members) & {
            member.member_index for member in outcomes if member.kind.did_not_run
        }

    @pytest.mark.parametrize(
        ("artifact_sets", "presence"),
        [({2: _declared(2)}, {}), ({}, {2: frozenset()})],
        ids=["artifact-set", "presence"],
    )
    def test_entries_for_members_without_an_outcome_are_rejected(self, artifact_sets, presence):
        with pytest.raises(ValueError):
            resolve_execution_outcome(
                [_succeeded(0), _interrupted(1)], artifact_sets, presence, hold_budget=_HOLD_BUDGET
            )


class TestExecutionFailed:
    def test_is_an_inference_failure_carrying_the_outcome_and_the_failed_members_output(self):
        outcome = resolve_execution_outcome(
            [
                _outcome(0, Kind.SUCCEEDED, 0, stdout="member zero log"),
                _outcome(1, Kind.REMOTE_FAILURE, 2, stdout="kernel crashed", stderr="runtime error 7"),
            ],
            {},
            {},
            hold_budget=_HOLD_BUDGET,
        )

        error = ExecutionFailed(outcome)

        assert isinstance(error, InferenceException)
        assert error.outcome is outcome
        message = str(error)
        assert message.startswith(
            "inference failed in phase capture (completion basis failed): "
            "member 1 (host-1) capture exited with status 2"
        )
        assert "kernel crashed" in message
        assert "runtime error 7" in message
        assert "member zero log" not in message

    @pytest.mark.parametrize(
        ("hold_budget", "origin_and_remedy"),
        [
            (
                HoldBudget(900, HoldBudgetSource.TEST, 900),
                "The budget was declared by the test (InferenceArgs.hold_budget_seconds); if it needs more time, declare "
                "a longer budget in InferenceArgs.hold_budget_seconds, up to the 3600s maximum.",
            ),
            (
                HoldBudget(3600, HoldBudgetSource.TEST, 3600),
                "The budget was declared by the test (InferenceArgs.hold_budget_seconds); if it needs more time, raise "
                "the 3600s maximum a test may declare (MAX_HOLD_BUDGET_SECONDS), then declare a longer budget in "
                "InferenceArgs.hold_budget_seconds.",
            ),
            (HoldBudget(60, HoldBudgetSource.DEFAULT, None), _DEFAULT_BUDGET_ORIGIN_AND_REMEDY),
        ],
        ids=["declared-below-the-maximum", "declared-at-the-maximum", "default"],
    )
    def test_a_capture_only_remote_deadlines_stopped_names_its_hold_budget_where_it_came_from_and_how_to_lengthen_it(
        self, hold_budget, origin_and_remedy
    ):
        """Each of four members ignored TERM at its remote deadline, 8 s short of the hold budget, and was killed after
        the grace. The failure names the first member's deadline stop with its capture limit and, once, says the capture
        reached its budget's limit, so it may need more time or have hung, where the budget came from and how to
        lengthen it."""
        limit = hold_budget.effective_seconds - 8
        window = RemoteDeadlineWindow(limit, float(limit))
        members = [
            _outcome(k, Kind.REMOTE_CAPTURE_TIMEOUT, 137, elapsed_seconds=limit + 6.0, deadline_window=window)
            for k in range(4)
        ]
        hint = _budget_advice(hold_budget.effective_seconds, origin_and_remedy)

        outcome = resolve_execution_outcome(members, {}, {}, hold_budget=hold_budget)
        lines = str(ExecutionFailed(outcome)).splitlines()

        assert outcome.hold_budget is hold_budget
        assert lines[0] == (
            "inference failed in phase capture (completion basis failed): member 0 (host-0) capture was stopped at "
            f"its remote deadline (exit 137; capture limit {limit}s)"
        )
        assert lines[1] == hint
        assert lines.count(hint) == 1
        assert (
            f"--- member 3 (host-3) capture was stopped at its remote deadline (exit 137; capture limit {limit}s) "
            f"(after {limit + 6}.0s) ---"
        ) in lines

    @pytest.mark.parametrize(
        ("outcomes", "advice"),
        [
            (
                [_deadline_stop(0), _deadline_stop(1), _killed_early(2), _deadline_stop(3)],
                [_killed_advice("member 2 (host-2)")],
            ),
            (
                [_deadline_stop(0), _deadline_stop(1), _lost(2, Kind.CONNECTION_INTERRUPTED, 8.0), _deadline_stop(3)],
                [],
            ),
            (
                [_deadline_stop(0), _deadline_stop(1), _lost(2, Kind.CONNECTION_INTERRUPTED, 95.0), _deadline_stop(3)],
                [],
            ),
            (
                [
                    _deadline_stop(0),
                    _deadline_stop(1),
                    _lost(2, Kind.CONTROLLER_WAIT_EXPIRED, 106.0),
                    _deadline_stop(3),
                ],
                [],
            ),
            (
                [_outcome(0, Kind.REMOTE_FAILURE, 139, elapsed_seconds=90.0, deadline_window=_WINDOW_OF_80S)],
                [],
            ),
            (
                [_outcome(0, Kind.REMOTE_CAPTURE_TIMEOUT, 124, elapsed_seconds=3.0, deadline_window=_WINDOW_OF_233S)],
                [],
            ),
            (
                [
                    _deadline_stop(0),
                    _deadline_stop(1),
                    _outcome(2, Kind.REMOTE_FAILURE, 1, elapsed_seconds=80.4, deadline_window=_WINDOW_OF_80S),
                    _deadline_stop(3),
                ],
                [_budget_advice(60, _DEFAULT_BUDGET_ORIGIN_AND_REMEDY)],
            ),
            (
                [
                    _deadline_stop(0),
                    _deadline_stop(1),
                    _outcome(2, Kind.REMOTE_FAILURE, 1, elapsed_seconds=80.4, deadline_window=_WINDOW_OF_80S),
                    _lost(3, Kind.CONNECTION_INTERRUPTED, 95.0),
                ],
                [],
            ),
            ([_deadline_stop(0), _not_sent(1), _deadline_stop(2)], []),
        ],
        ids=[
            "one-member-killed-beside-peers-at-their-deadline",
            "a-result-lost-before-its-peers-deadline-stops",
            "a-loss-noticed-once-the-deadlines-could-send-term",
            "a-wait-expiry-beside-the-deadline-stops",
            "crash-after-the-limit",
            "own-124-before-the-limit",
            "a-crash-once-the-deadlines-could-send-term",
            "a-crash-once-the-deadlines-could-send-term-beside-a-lost-result",
            "a-capture-that-did-not-run-beside-the-deadline-stops",
        ],
    )
    def test_hold_budget_advice_only_when_remote_deadlines_alone_stopped_the_capture(self, outcomes, advice):
        """A member killed before its remote deadline did not run out of time, which the message says, naming only the
        members killed. A member that crashed or exited by itself before any remote deadline could send TERM leaves no
        advice: its peers wait for it in the collective until their own deadline, so their deadline stops say nothing
        about the budget. Nor does a lost result, whenever it was noticed: a loss is noticed only some time after it
        happens, so it may have come before the stops, and a controller wait that expired says nothing of when its
        capture ended. Nor does a capture that did not run, whose peers waited for its ranks. A crash once a deadline
        could have sent TERM may follow from a stopped peer and leaves the advice standing."""
        outcome = resolve_execution_outcome(outcomes, {}, {}, hold_budget=_HOLD_BUDGET)

        assert _advice(ExecutionFailed(outcome)) == advice

    def test_no_hold_budget_advice_for_a_failure_no_capture_had_a_part_in(self):
        """A failure once every capture succeeded, as of post-lock processing or of collecting the artifacts, carries the
        attempt's hold budget but says nothing of it: no capture was stopped."""
        outcome = replace(
            resolve_execution_outcome([_succeeded(0), _succeeded(1)], {}, {}, hold_budget=_HOLD_BUDGET),
            phase=Phase.POST_LOCK,
            primary_cause="post-lock processing failed",
        )

        assert _advice(ExecutionFailed(outcome)) == []


def _spec(member_index: int, global_rank_offset: int, workers: int) -> MemberExecutionSpec:
    ranks = range(global_rank_offset, global_rank_offset + workers)
    return MemberExecutionSpec(
        member_index=member_index,
        global_rank_offset=global_rank_offset,
        workers=workers,
        profiled=member_index == 0,
        kernel_input_args=f"--multi-input member{member_index}_inputs.txt",
        post_lock_command=None,
        files_to_copy=lambda stdout: [],
        required_capture_artifacts=declared_capture_artifacts(["out"], ranks, 1, False, trace_files=[]),
    )


def _request(
    members: list[MemberExecutionSpec], collective_ranks: int, env_vars: dict[str, str] | None = None
) -> InferenceExecutionRequest:
    return InferenceExecutionRequest(
        collective_ranks=collective_ranks,
        lnc_config=2,
        hold_budget=_HOLD_BUDGET,
        skip_core_reset=False,
        env_vars=env_vars if env_vars is not None else {},
        members=tuple(members),
        target_directory="/artifacts/test",
    )


class TestInferenceExecutionRequest:
    def test_members_tiling_the_world_in_rank_order_are_accepted(self):
        request = _request([_spec(member_index, 64 * member_index, 64) for member_index in range(4)], 256)

        assert [member.global_ranks for member in request.members] == [
            range(0, 64),
            range(64, 128),
            range(128, 192),
            range(192, 256),
        ]

    @pytest.mark.parametrize(
        "layout",
        [
            [],
            [(1, 0, 4)],
            [(0, 0, 2), (1, 3, 2)],
            [(0, 0, 2), (1, 1, 2)],
            [(0, 0, 2), (1, 2, 1)],
            [(0, 0, 0), (1, 0, 4)],
        ],
        ids=["no-members", "index-out-of-order", "gap", "overlap", "short-of-world", "member-without-ranks"],
    )
    def test_members_must_tile_the_world_in_rank_order(self, layout):
        with pytest.raises(ValueError):
            _request([_spec(*member) for member in layout], collective_ranks=4)

    def test_environment_is_a_read_only_snapshot(self):
        env_vars = {"NEURON_RT_LOG_LEVEL": "INFO"}
        request = _request([_spec(0, 0, 1)], 1, env_vars)

        env_vars["NEURON_RT_LOG_LEVEL"] = "DEBUG"

        assert request.env_vars == {"NEURON_RT_LOG_LEVEL": "INFO"}
        with pytest.raises(TypeError):
            cast(dict[str, str], request.env_vars)["NEURON_RT_LOG_LEVEL"] = "DEBUG"


class TestMemberLaunchPlan:
    @staticmethod
    def _plan(
        global_rank_range: range = range(64, 128),
        logical_core_ids: tuple[int, ...] = tuple(range(64)),
        *,
        root_address: str = "10.0.0.1",
        root_endpoint: str = "10.0.0.1:61234",
    ) -> MemberLaunchPlan:
        return MemberLaunchPlan(
            member_index=1,
            host_id="host-1",
            global_rank_range=global_rank_range,
            logical_core_ids=logical_core_ids,
            lnc_config=2,
            root_address=root_address,
            root_endpoint=root_endpoint,
            topology_mode="1",
            remote_working_dir="/tmp/attempt-1",
            attempt_id="attempt-1",
            capture_timeout=CaptureTimeout.within(60),
            lease=LeaseBudget(hold_seconds=60, remote_expiry_epoch=1_000_060, local_deadline_monotonic=160.0),
            reset_cores=True,
        )

    @pytest.mark.parametrize(
        ("global_rank_range", "logical_core_ids"),
        [(range(64, 128), tuple(range(32))), (range(64, 64), ())],
        ids=["fewer-cores-than-ranks", "no-ranks"],
    )
    def test_ranks_and_cores_must_pair_up(self, global_rank_range, logical_core_ids):
        with pytest.raises(ValueError):
            self._plan(global_rank_range, logical_core_ids)

    @pytest.mark.parametrize(
        ("root_address", "root_endpoint"),
        [
            ("10.0.0.1", "10.0.0.1:61234"),
            ("fd00::1", "[fd00::1]:61234"),
            ("node-0.peer", "node-0.peer:61234"),
            ("localhost", "localhost:1"),
            ("10.0.0.1", "10.0.0.1:65535"),
        ],
        ids=["ipv4", "ipv6", "host-name", "single-host", "highest-port"],
    )
    def test_root_is_an_ip_address_or_host_name_reached_at_a_port(self, root_address, root_endpoint):
        plan = self._plan(root_address=root_address, root_endpoint=root_endpoint)

        assert (plan.root_address, plan.root_endpoint) == (root_address, root_endpoint)

    @pytest.mark.parametrize(
        "root_address",
        [
            "",
            "10.0.0.1 ",
            "node 0",
            "node-0\n",
            'node"0',
            "node'0",
            "$(reboot)",
            "node`id`",
            "node;0",
            "node_0",
            "-node0",
            "node0.",
            "[fd00::1]",
            "fe80::1%$(reboot)",
        ],
    )
    def test_a_root_address_that_is_not_an_ip_address_or_host_name_is_rejected(self, root_address):
        """The address reaches the shell that starts each member's capture, so nothing but an IP address literal or a
        host name of letters, digits, dots and hyphens is accepted."""
        with pytest.raises(ValueError, match="is not an IP address or host name"):
            self._plan(root_address=root_address, root_endpoint=f"{root_address}:61234")

    @pytest.mark.parametrize(
        ("root_address", "root_endpoint"),
        [
            ("10.0.0.1", "10.0.0.2:61234"),
            ("10.0.0.1", "10.0.0.1"),
            ("10.0.0.1", "10.0.0.1:"),
            ("10.0.0.1", "10.0.0.1:0"),
            ("10.0.0.1", "10.0.0.1:65536"),
            ("10.0.0.1", "10.0.0.1:061234"),
            ("10.0.0.1", "10.0.0.1:61234 "),
            ("10.0.0.1", '10.0.0.1:61234"; reboot; "'),
            ("fd00::1", "fd00::1:61234"),
            ("10.0.0.1", "[10.0.0.1]:61234"),
        ],
        ids=[
            "another-address",
            "no-port",
            "empty-port",
            "port-zero",
            "port-too-high",
            "leading-zero",
            "trailing-space",
            "shell-text",
            "ipv6-unbracketed",
            "ipv4-bracketed",
        ],
    )
    def test_the_root_endpoint_must_be_the_root_address_and_a_port(self, root_address, root_endpoint):
        with pytest.raises(ValueError, match="root_endpoint"):
            self._plan(root_address=root_address, root_endpoint=root_endpoint)
