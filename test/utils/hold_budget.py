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
"""Committed hardware-hold budget for one inference request.

The hold budget is the total window a request may keep its cores locked: launch,
execution, kill grace, and cleanup all fit inside it. A test declares its budget in
``InferenceArgs.hold_budget_seconds``, shorter or longer than the default lock timeout
(60 s) that a test declaring none is held to, and at most ``MAX_HOLD_BUDGET_SECONDS``.
Nothing in the environment changes a budget, the default or the maximum. No budget may
be shorter than the request's minimum: by default ``MIN_HOLD_BUDGET_SECONDS``, the least
in which a capture still fits once the cores of one remote host are committed. A capture
across several hosts needs more, and its request is resolved against a minimum of its
own (see ``HoldBudgetMinimum``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from . import core_lock_client as lock_client
from .core_lock_manager import LOCK_EXPIRY_RESOLUTION_SECONDS
from .profiler_utils import CLEANUP_MARGIN_SECONDS, KILL_GRACE_SECONDS, MIN_CAPTURE_SECONDS

# Longest hold budget a test may declare. An hour leaves long captures ample room and stays well under the deadline
# for acquiring a host (host_management.DEFAULT_ACQUISITION_DEADLINE_SECONDS), so the whole lease of one request never
# uses up the deadline of a request queued behind it.
MAX_HOLD_BUDGET_SECONDS = 3600
# Environment variable that once set every request's lock timeout. Nothing reads its value now; a hardware request made
# while it is set is refused (see ``reject_removed_lock_timeout_variable``).
REMOVED_LOCK_TIMEOUT_ENV_VAR = "MEGA_LOCK_TIMEOUT"
# The whole second a lease has always lost by the time its capture is checked to fit: the lease counts from the start
# of the poll that committed the cores, and whether the shortest capture still fits is judged from the whole seconds
# left on it once that poll answered.
COMMIT_ALLOWANCE_SECONDS = 1
# Shortest hold budget a capture fits in on one remote host: the shortest capture with its kill grace and cleanup
# margin, in a lease counted short by the lock's whole-second expiry and checked after the commit.
MIN_HOLD_BUDGET_SECONDS = (
    MIN_CAPTURE_SECONDS
    + KILL_GRACE_SECONDS
    + CLEANUP_MARGIN_SECONDS
    + LOCK_EXPIRY_RESOLUTION_SECONDS
    + COMMIT_ALLOWANCE_SECONDS
)


@dataclass(frozen=True)
class HoldBudgetMinimum:
    """The shortest hold budget in which a request's capture fits once its cores are committed.

    ``composition`` says what the minimum is made of, for the error that rejects a budget below it.
    """

    seconds: int
    composition: str


# The minimum of a request whose capture runs on one host.
SINGLE_HOST_HOLD_BUDGET_MINIMUM = HoldBudgetMinimum(
    MIN_HOLD_BUDGET_SECONDS,
    f"the shortest capture ({MIN_CAPTURE_SECONDS}s) with its {KILL_GRACE_SECONDS}s kill grace and "
    f"{CLEANUP_MARGIN_SECONDS}s cleanup margin, in a lease counted {LOCK_EXPIRY_RESOLUTION_SECONDS}s short for the "
    f"lock's whole-second expiry and {COMMIT_ALLOWANCE_SECONDS}s for committing the cores before the capture is planned",
)


class HoldBudgetSource(Enum):
    """Where the effective hold budget came from."""

    TEST = "test"
    DEFAULT = "default"


class HoldBudgetError(ValueError):
    """A hold budget is invalid for its request, or the removed lock-timeout variable is set."""


@dataclass(frozen=True)
class HoldBudget:
    """The effective hold budget for one request and how it was resolved."""

    effective_seconds: int
    source: HoldBudgetSource
    requested_seconds: int | None  # the test's declared budget; None when unspecified

    def __post_init__(self) -> None:
        if not 0 < self.effective_seconds <= MAX_HOLD_BUDGET_SECONDS:
            raise HoldBudgetError(
                f"effective hold budget {self.effective_seconds}s must be positive and within "
                f"the {MAX_HOLD_BUDGET_SECONDS}s maximum"
            )

    def origin(self) -> str:
        """Where the budget came from, as a message says it after "The budget"."""
        if self.source is HoldBudgetSource.TEST:
            return "was declared by the test (InferenceArgs.hold_budget_seconds)"
        return "is the default, as the test declares none"

    def how_to_lengthen(self) -> str:
        """How a capture that needs more time gets a longer budget, as a message says it after "if it needs more time,".

        Below ``MAX_HOLD_BUDGET_SECONDS`` the test declares a longer budget itself; at it, the maximum must be raised
        first.
        """
        if self.effective_seconds < MAX_HOLD_BUDGET_SECONDS:
            return (
                f"declare a longer budget in InferenceArgs.hold_budget_seconds, up to the {MAX_HOLD_BUDGET_SECONDS}s "
                "maximum"
            )
        return (
            f"raise the {MAX_HOLD_BUDGET_SECONDS}s maximum a test may declare (MAX_HOLD_BUDGET_SECONDS), then "
            "declare a longer budget in InferenceArgs.hold_budget_seconds"
        )


def reject_removed_lock_timeout_variable(environ: Mapping[str, str]) -> None:
    """Refuse a request made while ``REMOVED_LOCK_TIMEOUT_ENV_VAR`` is set in ``environ``.

    The variable once held every request's cores for its value. Nothing reads it now, so a capture that relied on it
    would be stopped at the default budget's deadline; refusing the request before anything runs says how to declare
    the budget instead.

    Raises:
        HoldBudgetError: ``environ`` sets the variable.
    """
    value = environ.get(REMOVED_LOCK_TIMEOUT_ENV_VAR)
    if value is not None:
        raise HoldBudgetError(
            f"{REMOVED_LOCK_TIMEOUT_ENV_VAR}={value!r} is no longer read: a test whose capture needs its cores for "
            f"longer than the default {lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS}s declares "
            f"InferenceArgs(hold_budget_seconds=N), at most {MAX_HOLD_BUDGET_SECONDS}s; unset the variable"
        )


def resolve_hold_budget(
    requested_seconds: int | None,
    *,
    minimum: HoldBudgetMinimum = SINGLE_HOST_HOLD_BUDGET_MINIMUM,
) -> HoldBudget:
    """Resolve the effective hold budget for one request.

    A declared budget is the request's budget, shorter or longer than the default, up to
    ``MAX_HOLD_BUDGET_SECONDS``; a request that declares none is held for the default lock
    timeout. A budget above the maximum is rejected rather than clamped, so a test never runs
    with less time than it declared. A budget shorter than ``minimum``, the default included,
    is rejected too: the request's capture does not fit in it, so the request would only
    queue for cores it cannot use.

    Args:
        requested_seconds: The test's declared budget, or None for the default.
        minimum: The shortest budget the request's capture fits in; defaults to that of a
            capture on one host.

    Raises:
        HoldBudgetError: The declared budget is not a positive integer, exceeds the maximum
            or is below ``minimum``; or none is declared and the default is below ``minimum``.
    """
    if requested_seconds is None:
        default_seconds = lock_client.DEFAULT_LOCK_TIMEOUT_SECONDS
        if default_seconds < minimum.seconds:
            raise HoldBudgetError(
                f"the default hold budget {default_seconds}s is below the minimum {minimum.seconds}s: "
                f"{minimum.composition}; declare InferenceArgs.hold_budget_seconds of at least {minimum.seconds}s"
            )
        return HoldBudget(effective_seconds=default_seconds, source=HoldBudgetSource.DEFAULT, requested_seconds=None)
    # bool is an int subclass; reject it explicitly so True is not read as 1 s.
    if isinstance(requested_seconds, bool) or not isinstance(requested_seconds, int) or requested_seconds <= 0:
        raise HoldBudgetError(f"hold budget must be a positive integer number of seconds, got {requested_seconds!r}")
    if requested_seconds > MAX_HOLD_BUDGET_SECONDS:
        raise HoldBudgetError(
            f"requested hold budget {requested_seconds}s exceeds the maximum {MAX_HOLD_BUDGET_SECONDS}s a test may "
            "declare; lower the request"
        )
    if requested_seconds < minimum.seconds:
        raise HoldBudgetError(
            f"requested hold budget {requested_seconds}s is below the minimum {minimum.seconds}s: "
            f"{minimum.composition}; raise the request"
        )
    return HoldBudget(
        effective_seconds=requested_seconds,
        source=HoldBudgetSource.TEST,
        requested_seconds=requested_seconds,
    )
