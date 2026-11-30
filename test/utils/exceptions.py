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
import subprocess
from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Protocol, final

# Defined beside the fetched-weight rules, in a module that imports only the standard library, so that code which runs
# where nothing else is installed can raise and catch it; re-exported here with the other errors a hardware run raises.
from .fetched_weights_schema import FetchedWeightError as FetchedWeightError

# Defined beside the lock helper's rendezvous checks, so that the lock client needs nothing but the helper's file;
# re-exported here with the other errors a hardware run raises.
from .scripts.remote_lock_scripts import LockHelperOutdatedError as LockHelperOutdatedError

if TYPE_CHECKING:
    from .file_presence import FilePresenceReport


@final
class TestStatus(str, Enum):
    """Test execution status."""

    SUCCESS = "SUCCESS"
    COMPILATION_FAILURE = "COMPILATION_FAILURE"
    INFERENCE_FAILURE = "INFERENCE_FAILURE"
    VALIDATION_FAILURE = "VALIDATION_FAILURE"
    EXPECTED_FAILURE = "EXPECTED_FAILURE"
    TEST_EXECUTION_FAILURE = "TEST_EXECUTION_FAILURE"


class CommandOutput(Protocol):
    """The output surface an execution failure message reads from a result.

    Satisfied by ``fabric2.Result``, by the backend-neutral result type the
    native transport returns, and by ``subprocess.CompletedProcess``.
    """

    @property
    def stdout(self) -> str: ...

    @property
    def stderr(self) -> str: ...


class RemoteExecutionException(Exception):
    def __init__(self, message: str, result: CommandOutput, *args: object) -> None:
        super().__init__(
            f"{message}\n===STDOUT===\n{result.stdout}\n===STDERR===\n{result.stderr}\n",
            *args,
        )


class RemoteFileTransferException(Exception):
    def __init__(self, message: str, e: Exception, *args: object) -> None:
        super().__init__(f"{message}\n", e, *args)


class LocalExecutionException(Exception):
    def __init__(self, message: str, result: subprocess.CompletedProcess, *args: object) -> None:
        super().__init__(
            f"{message}\n===STDOUT===\n{result.stdout}\n===STDERR===\n{result.stderr}\n",
            *args,
        )


class TimeoutException(Exception):
    def __init__(self, *args: object):
        super().__init__(*args)


class TransportInterruptedException(Exception):
    """Raised when the connection to a host fails after a command may have been sent to it.

    The command may never have started, may still be running, or may have finished, so its
    outcome is unknown. A command reported this way must not be sent again on the assumption
    that it never ran.
    """

    def __init__(self, host_id: str, detail: str) -> None:
        super().__init__(f"[{host_id}] connection interrupted; the remote command's outcome is unknown: {detail}")
        self.host_id = host_id
        self.detail = detail


class CommandNotSubmittedException(ConnectionError):
    """Raised when a command could not be sent to a host because the connection to it, or the session the command was
    to run in, could not be opened.

    Nothing reached the host, so the command did not run there and may be sent again, to this host or another. Like
    any connection failure before a capture runs, it counts against the host when it ends an attempt.
    """

    def __init__(self, host_id: str, detail: str) -> None:
        super().__init__(f"[{host_id}] the command was not sent: {detail}")
        self.host_id = host_id
        self.detail = detail


class QueuePatienceRotation(TimeoutException):
    """Transient signal that this host's core-allocation queue ETA exceeds the
    caller's patience right now, so the caller should release its slot and try a
    different host. This is not a host failure; the host stays eligible for
    re-selection. Subclasses the timeout error so existing catch sites that expect
    a timeout continue to work until a caller branches on this type explicitly.

    ``retry_not_before`` is a ``time.time()`` value before which another attempt on
    the same hosts would only wait behind the same lock, as when a multi-node group
    withdrew while a member waited behind another caller's lease; None when no such
    time is known."""

    def __init__(self, *args: object, retry_not_before: float | None = None) -> None:
        super().__init__(*args)
        self.retry_not_before = retry_not_before


class RendezvousPortExhausted(QueuePatienceRotation):
    """Raised when none of the ports a multi-node group tries for its rendezvous can be bound on every member right now.

    Like a busy queue, this is transient contention for the hosts, not a host failure: it is raised before any capture
    is launched, the hosts stay eligible, and the retry loop backs off and tries again. ``host_id`` identifies the
    group by its primary member and ``ports`` holds the ports tried.
    """

    def __init__(self, host_id: str, ports: range) -> None:
        super().__init__(
            f"[{host_id}] none of ports {ports.start}-{ports.stop - 1} can be bound on every member of the group right "
            "now; no capture was launched"
        )
        self.host_id = host_id
        self.ports = ports


class CaptureStartRefused(QueuePatienceRotation):
    """Raised when no capture of an attempt ran because every one refused to start: too little of its core lease was
    left when it reached its host.

    Nothing ran, so, like a busy queue, this is transient contention, not a host failure: the cores were released, the
    hosts stay eligible, and the retry loop backs off and tries again. ``host_id`` identifies the execution target, a
    multi-node group by its primary member.
    """

    def __init__(self, host_id: str, detail: str) -> None:
        super().__init__(f"[{host_id}] no capture ran: {detail}")
        self.host_id = host_id
        self.detail = detail


class FetchedWeightMissing(Exception):
    """Signal that a claimed host lacks files of the test's fetched-weight store, or holds them with another size.

    The host is healthy, so this is deliberately not a connection error: it does not subclass ``OSError``,
    ``TimeoutError`` or ``TimeoutException``, which the host-assignment retry loop treats as host failures. The loop
    gives the host up for the rest of the request and claims another one.

    ``store_label`` names the store as ``<id> (<description>)``. ``reports`` maps the id of each physical host found
    lacking files (any member of a multi-node group) to what it lacks.
    """

    def __init__(self, store_label: str, reports: Mapping[str, "FilePresenceReport"]) -> None:
        super().__init__(f"Fetched-weight store {store_label} is incomplete on {', '.join(reports)}")
        self.store_label = store_label
        self.reports = dict(reports)


class NoNeuronDevicesException(Exception):
    def __init__(self, host_alias: str):
        super().__init__(f"No Neuron devices found on {host_alias}")


class CompilationException(Exception):
    """Raised when kernel compilation fails."""

    status = TestStatus.COMPILATION_FAILURE


class InferenceException(Exception):
    """Raised when kernel execution fails on hardware."""

    status = TestStatus.INFERENCE_FAILURE


class FleetEmptyError(InferenceException):
    """Raised when a host claim is attempted while the fleet is poisoned — no hosts
    are available and the fleet stayed empty long enough, so an individual claim must fail
    fast. Unretriable.

    Subclasses ``InferenceException`` so the orchestrator surfaces it as a clean
    inference failure."""


class RequestTooLargeError(FleetEmptyError):
    """Raised when a claim needs more physical cores than the largest single host that
    could ever be provisioned.

    Subclasses ``FleetEmptyError`` since it reprends the same kind of error."""


class IncompatibleDeploymentsError(FleetEmptyError):
    """Raised when only a multi-node deployment could serve a claim and every deployment in the pool
    is known to be unable to, so waiting for capacity cannot help. Unretriable.

    ``reasons`` maps each deployment's id to why it cannot serve the request."""

    def __init__(self, request: str, reasons: Mapping[str, str]) -> None:
        self.reasons = dict(reasons)
        details = "; ".join(f"deployment {deployment}: {reason}" for deployment, reason in self.reasons.items())
        super().__init__(
            f"No host can serve {request}: no single host is large enough and no multi-node deployment "
            f"is suitable - {details}"
        )


class DeploymentIncompatibleError(InferenceException):
    """Raised when a claimed multi-node deployment proves unable to run the request after the claim, for example
    because one of its hosts fails the architecture check.

    It is not a host failure, so no host is marked unavailable and other requests may still use the deployment. The
    request stops claiming the deployment for as long as the deployment's recorded facts stay as they were when it
    was claimed, and tries another one.

    ``unit_id`` identifies the claimed unit (the alias of its primary host), ``fingerprint`` is the fingerprint of the
    deployment's facts as claimed (see ``host_state.ClaimedDeployment``), and ``reason`` says why the deployment
    cannot run the request."""

    def __init__(self, unit_id: str, fingerprint: str, reason: str) -> None:
        super().__init__(f"The multi-node deployment claimed as {unit_id} cannot run this request: {reason}")
        self.unit_id = unit_id
        self.fingerprint = fingerprint
        self.reason = reason


class FetchedWeightUnavailableError(InferenceException):
    """Raised when every eligible host lacks the files of the test's fetched-weight store.

    The host-assignment retry loop raises it once each eligible unit has been tried. The message names the store and,
    for each host, the missing or wrong-size files. Unretriable.

    Subclasses ``InferenceException`` so the orchestrator surfaces it as a clean inference failure."""


class ValidationException(Exception):
    """Raised when output validation fails."""

    status = TestStatus.VALIDATION_FAILURE


class HostsBusyError(Exception):
    """Raised when no host could be reserved for an exclusive session."""


class UnimplementedException(Exception):
    def __init__(self, message: str = "Unimplemented", *args: object) -> None:
        super().__init__(message, *args)
