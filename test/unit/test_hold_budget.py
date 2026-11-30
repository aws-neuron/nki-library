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
"""Resolution of the committed hardware-hold budget for one inference request.

A budget the test declares is the request's budget, shorter or longer than the 60 s
default a test declaring none is held to, up to a fixed maximum. Nothing in the
environment changes a budget, the default or the maximum. A budget above the maximum,
one too short for the request's capture once its cores are committed on a remote
host, or one that is not a positive integer, is a configuration error and is never
clamped. A request made while the removed lock-timeout variable is set is refused.
"""

import importlib.util
import sys

import pytest

from test.utils.core_lock import client as core_lock_client
from test.utils.core_lock.manager import LOCK_EXPIRY_RESOLUTION_SECONDS
from test.utils.hold_budget import (
    MAX_HOLD_BUDGET_SECONDS,
    MIN_HOLD_BUDGET_SECONDS,
    REMOVED_LOCK_TIMEOUT_ENV_VAR,
    HoldBudget,
    HoldBudgetError,
    HoldBudgetMinimum,
    HoldBudgetSource,
    reject_removed_lock_timeout_variable,
    resolve_hold_budget,
)
from test.utils.host_management import DEFAULT_ACQUISITION_DEADLINE_SECONDS
from test.utils.profiler_utils import MIN_CAPTURE_SECONDS, CaptureTimeout, InsufficientCaptureBudgetError


class TestUnspecifiedBudget:
    def test_unspecified_budget_is_the_60_second_default_whatever_the_environment(self, monkeypatch):
        """Resolution reads no environment: with the removed lock-timeout variable set, a request that declares no
        budget is still held for the default 60 s, and the budget says it is the default."""
        monkeypatch.setenv(REMOVED_LOCK_TIMEOUT_ENV_VAR, "900")

        assert resolve_hold_budget(None) == HoldBudget(
            effective_seconds=60, source=HoldBudgetSource.DEFAULT, requested_seconds=None
        )

    def test_the_default_is_60_seconds_in_a_lock_client_loaded_while_the_variable_is_set(self, monkeypatch):
        """The default lock timeout, which an undeclared budget takes, is not read from the environment when the lock
        client is loaded: a copy loaded while the removed lock-timeout variable is set still has 60 s."""
        monkeypatch.setenv(REMOVED_LOCK_TIMEOUT_ENV_VAR, "900")
        spec = importlib.util.spec_from_file_location(
            "test.utils.core_lock._lock_client_loaded_afresh", core_lock_client.__file__
        )
        assert spec is not None and spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        # Registered while it loads, as an import registers a module: its dataclasses look their module up there.
        monkeypatch.setitem(sys.modules, spec.name, loaded)

        spec.loader.exec_module(loaded)

        assert loaded.DEFAULT_LOCK_TIMEOUT_SECONDS == 60


class TestDeclaredBudget:
    def test_a_declared_budget_is_the_request_s_budget(self):
        """A declared budget longer than the default wins, up to and including the maximum; so does one shorter than
        the default, down to the minimum (see
        ``test_an_11_second_budget_is_rejected_naming_the_12_second_minimum_and_a_12_second_one_is_allowed``)."""
        assert resolve_hold_budget(MAX_HOLD_BUDGET_SECONDS) == HoldBudget(
            effective_seconds=MAX_HOLD_BUDGET_SECONDS,
            source=HoldBudgetSource.TEST,
            requested_seconds=MAX_HOLD_BUDGET_SECONDS,
        )

    def test_a_budget_above_the_maximum_is_rejected_not_clamped(self):
        with pytest.raises(HoldBudgetError) as excinfo:
            resolve_hold_budget(MAX_HOLD_BUDGET_SECONDS + 1)

        assert str(excinfo.value) == (
            "requested hold budget 3601s exceeds the maximum 3600s a test may declare; lower the request"
        )

    @pytest.mark.parametrize(
        "requested",
        [
            0,  # the boundary of the positive integers
            True,  # a bool is an int subclass and would otherwise pass as 1 s
            45.0,  # positive and under the maximum, but not an integer number of seconds
            "45",
        ],
        ids=["zero", "bool", "float", "str"],
    )
    def test_invalid_request_is_rejected(self, requested):
        with pytest.raises(HoldBudgetError, match="positive integer number of seconds") as excinfo:
            resolve_hold_budget(requested)
        assert repr(requested) in str(excinfo.value)

    def test_an_11_second_budget_is_rejected_naming_the_12_second_minimum_and_a_12_second_one_is_allowed(self):
        """The minimum is 12 s, as the documentation says: a second less is rejected, naming the minimum and what it is
        made of, and the minimum itself is the request's budget. So is 1 s rejected, the least a positive integer
        allows: it passes the positivity check and fails the minimum alone."""
        assert MIN_HOLD_BUDGET_SECONDS == 12
        with pytest.raises(HoldBudgetError) as excinfo:
            resolve_hold_budget(11)
        message = str(excinfo.value)
        assert "requested hold budget 11s is below the minimum 12s" in message
        # The message says what the minimum is made of.
        assert "shortest capture (5s)" in message and "3s kill grace" in message and "2s cleanup margin" in message
        with pytest.raises(HoldBudgetError, match="requested hold budget 1s is below the minimum 12s"):
            resolve_hold_budget(1)

        assert resolve_hold_budget(12) == HoldBudget(
            effective_seconds=12, source=HoldBudgetSource.TEST, requested_seconds=12
        )

    @pytest.mark.parametrize("planned_after", [0.001, 0.5, 0.999])
    def test_a_lease_of_the_minimum_fits_the_shortest_capture_once_its_cores_are_committed(self, planned_after):
        """A committed lease counts its hold from the start of the poll that committed the cores, short by the lock's
        whole-second expiry, and the capture is planned from the whole seconds left on it once the commit answered,
        some time later. The minimum still fits the shortest capture with its kill grace and cleanup margin then, and
        a budget a second shorter does not."""
        left = MIN_HOLD_BUDGET_SECONDS - LOCK_EXPIRY_RESOLUTION_SECONDS - planned_after

        assert CaptureTimeout.within(left).duration_seconds == MIN_CAPTURE_SECONDS
        with pytest.raises(InsufficientCaptureBudgetError):
            CaptureTimeout.within(left - 1)


class TestMaximum:
    def test_the_longest_declarable_lease_is_shorter_than_the_acquisition_deadline(self):
        """A request queued behind one that holds a host's cores for the longest budget a test may declare can still
        acquire that host before its own acquisition deadline: the whole lease of one predecessor never uses it up."""
        assert MAX_HOLD_BUDGET_SECONDS < DEFAULT_ACQUISITION_DEADLINE_SECONDS


class TestMinimumOfTheRequest:
    """A request whose capture needs more of its lease than the shortest capture on one host, as one across the hosts of
    a deployment does, is resolved against a minimum of its own: a declared budget below it is rejected, and so is an
    undeclared one when the default is below it, naming that minimum and what it is made of."""

    _MINIMUM = HoldBudgetMinimum(29, "what a launch across 4 hosts needs")

    def test_request_below_the_minimum_of_the_request_is_rejected_naming_it(self):
        with pytest.raises(HoldBudgetError) as excinfo:
            resolve_hold_budget(28, minimum=self._MINIMUM)

        assert str(excinfo.value) == (
            "requested hold budget 28s is below the minimum 29s: what a launch across 4 hosts needs; raise the request"
        )

    def test_request_of_the_minimum_of_the_request_is_allowed(self):
        assert resolve_hold_budget(29, minimum=self._MINIMUM) == HoldBudget(
            effective_seconds=29, source=HoldBudgetSource.TEST, requested_seconds=29
        )

    def test_an_undeclared_budget_is_rejected_when_the_default_is_below_the_minimum_of_the_request(self):
        minimum = HoldBudgetMinimum(61, "what a launch across 4 hosts needs")

        with pytest.raises(HoldBudgetError) as excinfo:
            resolve_hold_budget(None, minimum=minimum)

        assert str(excinfo.value) == (
            "the default hold budget 60s is below the minimum 61s: what a launch across 4 hosts needs; declare "
            "InferenceArgs.hold_budget_seconds of at least 61s"
        )
        assert resolve_hold_budget(61, minimum=minimum).effective_seconds == 61


class TestRemovedLockTimeoutVariable:
    def test_a_request_made_while_the_variable_is_set_is_refused_naming_its_replacement(self):
        with pytest.raises(HoldBudgetError) as excinfo:
            reject_removed_lock_timeout_variable({"MEGA_LOCK_TIMEOUT": "900"})

        assert str(excinfo.value) == (
            "MEGA_LOCK_TIMEOUT='900' is no longer read: a test whose capture needs its cores for longer than the "
            "default 60s declares InferenceArgs(hold_budget_seconds=N), at most 3600s; unset the variable"
        )
        # Without the variable, the request is not refused.
        assert reject_removed_lock_timeout_variable({"NEURON_RT_LOG_LEVEL": "INFO"}) is None


class TestHoldBudgetInvariant:
    @pytest.mark.parametrize(
        "effective",
        [0, MAX_HOLD_BUDGET_SECONDS + 1],
        ids=["nonpositive", "above-maximum"],
    )
    def test_directly_constructed_budget_must_be_positive_and_within_the_maximum(self, effective):
        with pytest.raises(HoldBudgetError):
            HoldBudget(effective_seconds=effective, source=HoldBudgetSource.DEFAULT, requested_seconds=None)
