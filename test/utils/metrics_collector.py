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
"""
Metrics collector for NKL tests - actively measures and records metrics during test execution.


Architecture:
1. MetricsCollector: In-memory metric storage and measurement
2. MetricsEmitter: Output formatting and delivery
3. Relationship: Emitter reads from Collector (via get_metrics_context())
"""

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, final

import numpy as np
from aws_embedded_metrics.logger.metrics_context import MetricsContext
from typing_extensions import override

from .exceptions import UnimplementedException
from .metadata_loader import match_model_config_id
from .profiler_tables import read_profile_summary


class MetricName:
    """
    Centralized metric name constants.
    """

    # ==========================================================================
    # Top-level timing metrics
    # ==========================================================================

    ELAPSED_ALL_SEC = "ElapsedAllSec"
    COMPILATION_TIME = "CompilationTime"
    # Wall-clock time spent in the NKI front-end (compile_to_bir): Python->MLIR
    # trace, MLIR emission/serialization, and first-call backend imports. This
    # runs on every execution regardless of the NEFF cache, since the cache key
    # is derived from the traced BIR. Distinct from MLIR_TO_BIR_TIME, which is
    # the compiler's self-reported inner MLIR->BIR pass time.
    FRONTEND_TRACE_TIME = "FrontendTraceTime"
    MLIR_TO_BIR_TIME = "MlirToBirTime"
    BIR_TO_NEFF_TIME = "BirToNeffTime"
    INFERENCE_TIME_TOTAL = "InferenceTimeTotal"
    VALIDATION_TIME = "ValidationTime"
    INPUT_DUMP_TIME = "InputDumpTime"
    ARTIFACT_PARSE_TIME = "ArtifactParseTime"

    # ==========================================================================
    # Simulation metrics
    # ==========================================================================
    SIMULATION_TIME = "SimulationTime"

    # ==========================================================================
    # Host management metrics
    # ==========================================================================
    HOST_LOCK_TIME = "HostLockTime"
    HOST_ARCH_VALIDATION_TIME = "HostArchValidationTime"
    CORE_ALLOCATION_TIME = "CoreAllocationTime"
    # Core allocation sub-metrics (components of CORE_ALLOCATION_TIME)
    CORE_LOCK_INIT_TIME = "CoreLockInitTime"
    CORE_LOCK_DEPLOY_TIME = "CoreLockDeployTime"
    CORE_LOCK_ACQUIRE_TIME = "CoreLockAcquireTime"
    CORE_LOCK_VERSION_CHECK_TIME = "CoreLockVersionCheckTime"
    # A release that left cores locked until their lease expires: it did not complete, even when sent again, or it did
    # not unlock cores the attempt's lease still held, as under a lock an older lock helper wrote without an owner, and
    # which the release then sent naming only their lock's expiry may still have unlocked. Also the release of a commit
    # refused for reporting no lock expiry that left some of its cores locked.
    CORE_LOCK_RELEASE_FAILED_COUNT = "CoreLockReleaseFailedCount"
    # A core allocation ended while the outcome of the capture it ran could not be
    # confirmed; a remote host's cores are then left locked until their lease expires.
    UNCONFIRMED_STOP_COUNT = "UnconfirmedExecutionStopCount"
    # Seconds an inference request's cores are locked for once committed: the test's own
    # hold budget when it declares one, else the default 60 s.
    HOLD_BUDGET_EFFECTIVE_SECONDS = "HoldBudgetEffectiveSeconds"
    # Seconds left on the core lease when an attempt's capture phase ended (on the lease
    # that ends first, for a multi-host attempt), by the controller's count of the lease,
    # which ends before the lock does on its host. A capture is cut to the lock itself, so
    # after a slow commit one that legitimately uses its lock can record 0.
    CAPTURE_LEASE_HEADROOM_TIME = "CaptureLeaseHeadroomTime"
    # 1 when an attempt's capture counted as completed because, after its result was lost,
    # every declared capture artifact was found; 0 otherwise.
    ARTIFACT_PRESENCE_RECOVERY_COUNT = "ArtifactPresenceRecoveryCount"
    # Members of an attempt whose capture neither reported success nor was recovered from
    # its declared capture artifacts.
    MEMBER_CAPTURE_FAILURE_COUNT = "MemberCaptureFailureCount"
    # Core lock contention metrics
    CORE_LOCK_NO_CORES_COUNT = "CoreLockNoCoresCount"
    CORE_LOCK_CONTENTION_WAIT_TIME = "CoreLockContentionWaitTime"
    CORE_LOCK_HOLD_TIME = "CoreLockHoldTime"
    FAILED_HOSTS_COUNT = "FailedHostsCount"
    # An attempt completed, but removing its remote working directory failed: the directory is left on the host. The
    # attempt's result stands and no host is counted as failed.
    REMOTE_CLEANUP_FAILED_COUNT = "RemoteCleanupFailedCount"
    # Seconds to make a run's virtual environment on its host and install the run's wheels into it, apart from the
    # upload of the run's files. Recorded only for a run that installs wheels.
    REMOTE_SETUP_TIME = "RemoteSetupTime"
    # A multi-node deployment a request claimed and then found unable to run it. The
    # request no longer claims it while its recorded facts are unchanged; its hosts
    # are not counted as failed.
    DEPLOYMENT_INCOMPATIBLE_COUNT = "DeploymentIncompatibleCount"
    RECOVERABLE_HOST_WAIT_TIME = "RecoverableHostWaitTime"
    FLEET_STARTUP_WAIT_TIME = "FleetStartupWaitTime"
    INSTANCE_TYPE = "InstanceType"
    # Core lock FIFO-queue fairness metrics. The queue wait, and the position and ETA at enqueue, are those of the
    # acquisition's first poll that found the entry queued; none is recorded when the acquisition never queued.
    CORE_LOCK_QUEUE_WAIT_TIME = "CoreLockQueueWaitTime"
    CORE_LOCK_QUEUE_POSITION_AT_ENQUEUE = "CoreLockQueuePositionAtEnqueue"
    CORE_LOCK_ETA_AT_ENQUEUE = "CoreLockEtaAtEnqueue"
    # How much longer the acquisition waited in the queue, from its first queued poll, than the worst-case ETA that
    # poll quoted (clamped to >= 0). A positive value means the quote under-estimated the wait.
    CORE_LOCK_ETA_OVERRUN_TIME = "CoreLockEtaOverrunTime"
    # Times the acquisition's polls found the entry bumped to the tail of the queue.
    CORE_LOCK_BUMP_COUNT = "CoreLockBumpCount"
    CORE_LOCK_REENQUEUE_COUNT = "CoreLockReenqueueCount"
    # Seconds an attempt's soft-joined queue slot was held before its acquisition began, or, when it never began,
    # before the attempt was abandoned.
    CORE_LOCK_SOFT_JOIN_HOLD_TIME = "CoreLockSoftJoinHoldTime"
    # Refreshes of an attempt's soft-joined queue slot that the lock helper answered while the slot was held.
    CORE_LOCK_SOFT_JOIN_HEARTBEAT_COUNT = "CoreLockSoftJoinHeartbeatCount"
    # Times the soft-join or a refresh found an attempt's soft-joined queue slot bumped to the tail while the slot was
    # held, as the lock helper bumps a slot that is not ready once its readiness grace lapses; not counted in
    # CORE_LOCK_BUMP_COUNT.
    CORE_LOCK_SOFT_JOIN_BUMP_COUNT = "CoreLockSoftJoinBumpCount"
    # Seconds, within CORE_LOCK_SOFT_JOIN_HOLD_TIME, that the soft-joined slot was also refreshed as a held entry: a
    # multi-node group member's, from the first held refresh the lock helper answered once the member's own upload had
    # ended. A held entry has cores set aside for it only once the helper has placed it, which an entry behind one that
    # holds the same cores waits for. Not recorded for a slot none of whose held refreshes was answered.
    CORE_LOCK_SOFT_JOIN_CORES_HELD_TIME = "CoreLockSoftJoinCoresHeldTime"
    CORE_LOCK_HOST_ROTATION_COUNT = "CoreLockHostRotationCount"
    # Rotations, also counted in CORE_LOCK_HOST_ROTATION_COUNT, of a single host whose worst-case wait grew past its
    # patience while it acquired its cores, after its upload: unlike a rotation at the soft-join, before any upload,
    # each throws a finished upload away.
    CORE_LOCK_PATIENCE_ROTATION_AFTER_UPLOAD_COUNT = "CoreLockPatienceRotationAfterUploadCount"
    # Rotations, also counted in CORE_LOCK_HOST_ROTATION_COUNT, of an attempt that held its cores and launched no
    # capture: every capture refused to start; no rendezvous port was free on every member of a multi-node group; or
    # the check that every member reaches the group's rendezvous could not tell. Unlike a busy queue, these can repeat
    # until the acquisition deadline for one cause, so each is counted apart.
    CAPTURE_START_REFUSED_ROTATION_COUNT = "CaptureStartRefusedRotationCount"
    RENDEZVOUS_PORT_EXHAUSTED_ROTATION_COUNT = "RendezvousPortExhaustedRotationCount"
    RENDEZVOUS_CHECK_INCONCLUSIVE_ROTATION_COUNT = "RendezvousCheckInconclusiveRotationCount"
    CORE_LOCK_DRAIN_WAIT_TIME = "CoreLockDrainWaitTime"
    # A multi-host commit round that did not lock every member and released the committed ones.
    GROUP_COMMIT_ROLLBACK_COUNT = "GroupCommitRollbackCount"
    # Highest per-member bump / re-enqueue count of a multi-host allocation that locked every member.
    GROUP_MEMBER_MAX_BUMP_COUNT = "GroupMemberMaxBumpCount"
    GROUP_MEMBER_MAX_REENQUEUE_COUNT = "GroupMemberMaxReenqueueCount"
    # Longest CORE_LOCK_SOFT_JOIN_CORES_HELD_TIME of any member of a multi-host allocation that locked every member; not
    # recorded when no member's held refresh was answered.
    GROUP_MEMBER_MAX_CORES_HELD_TIME = "GroupMemberMaxCoresHeldTime"
    # A multi-host allocation that withdrew every member's queue entry, to try again, because it stayed partially
    # assembled while a lagging member waited on another queue entry for its stall budget: one datapoint per withdrawal.
    # Each is also counted in CORE_LOCK_HOST_ROTATION_COUNT.
    GROUP_STALL_WITHDRAWAL_COUNT = "GroupStallWithdrawalCount"
    # Seconds a request waited, holding no claim, before claiming again after a multi-host allocation withdrew while a
    # member waited behind another caller's lease and no other eligible unit was untried: until that lease was due to
    # end, less the upload a retry takes, and never past the request's deadline. One datapoint per such wait.
    GROUP_LEASE_BACKOFF_TIME = "GroupLeaseBackoffTime"
    # Member lock helper calls of a multi-host allocation that were not answered within the answer wait of the cycle
    # that sent them, each counted once however long it stayed unanswered: one datapoint per allocation, however it
    # ended.
    GROUP_UNANSWERED_POLL_COUNT = "GroupUnansweredPollCount"
    # Wall time to prepare every member of a multi-host target concurrently.
    GROUP_PREPARE_TIME = "GroupPrepareTime"
    # Time from the first submission of a multi-host attempt's member captures until the last member's capture call
    # began.
    GROUP_LAUNCH_TIME = "GroupLaunchTime"
    # Time from the first submission of a multi-host attempt's member captures until every member's capture call had
    # ended, with a result or without one.
    GROUP_CAPTURE_TIME = "GroupCaptureTime"
    # Ranks of a multi-host attempt whose every expected output file was found, non-empty, in the
    # member downloads being merged into one inference-artifact directory.
    OUTPUT_COVERAGE_RANK_COUNT = "OutputCoverageRankCount"

    # ==========================================================================
    # File transfer metrics
    # ==========================================================================
    FILE_TRANSFER_UPLOAD_TIME = "FileTransferUploadTime"
    FILE_TRANSFER_DOWNLOAD_TIME = "FileTransferDownloadTime"

    # ==========================================================================
    # SFTP file transfer metrics
    # ==========================================================================
    FILE_TRANSFER_COMPRESSION_TIME = "FileTransferCompressionTime"
    FILE_TRANSFER_BYTES_COMPRESSED = "FileTransferBytesCompressed"
    FILE_TRANSFER_BYTES_UNCOMPRESSED = "FileTransferBytesUncompressed"

    # ==========================================================================
    # SFTP transfer timing metrics
    # ==========================================================================
    SFTP_UPLOAD_TIME = "SftpUploadTime"
    SFTP_DOWNLOAD_TIME = "SftpDownloadTime"

    # ==========================================================================
    # S3 transfer timing metrics
    # ==========================================================================
    S3_UPLOAD_LOCAL_ARCHIVE_TIME = "S3UploadLocalArchiveTime"
    S3_UPLOAD_LOCAL_TO_S3_TIME = "S3UploadLocalToS3Time"
    S3_UPLOAD_S3_TO_REMOTE_TIME = "S3UploadS3ToRemoteTime"
    S3_UPLOAD_REMOTE_EXTRACT_TIME = "S3UploadRemoteExtractTime"
    S3_DOWNLOAD_REMOTE_ARCHIVE_TIME = "S3DownloadRemoteArchiveTime"
    S3_DOWNLOAD_REMOTE_TO_S3_TIME = "S3DownloadRemoteToS3Time"
    S3_DOWNLOAD_S3_TO_LOCAL_TIME = "S3DownloadS3ToLocalTime"
    S3_DOWNLOAD_LOCAL_EXTRACT_TIME = "S3DownloadLocalExtractTime"

    # ==========================================================================
    # S3 transfer bytes and rates
    # ==========================================================================
    S3_UPLOAD_BYTES = "S3UploadBytes"
    S3_DOWNLOAD_BYTES = "S3DownloadBytes"
    S3_UPLOAD_LOCAL_TO_S3_RATE = "S3UploadLocalToS3Rate"
    S3_UPLOAD_S3_TO_REMOTE_RATE = "S3UploadS3ToRemoteRate"
    S3_DOWNLOAD_REMOTE_TO_S3_RATE = "S3DownloadRemoteToS3Rate"
    S3_DOWNLOAD_S3_TO_LOCAL_RATE = "S3DownloadS3ToLocalRate"

    # ==========================================================================
    # Neuron profiler timing metrics (parsed from log-infer.txt)
    # ==========================================================================
    NEURON_PROFILE_CAPTURE_TIME = "NeuronProfileCaptureTime"
    NEURON_PROFILE_SHOW_TIME = "NeuronProfileShowTime"
    PROFILE_PARQUET_GENERATION_TIME = "ProfileParquetGenerationTime"

    # ==========================================================================
    # Profiler performance metrics (parsed from the Parquet Summary table)
    # ==========================================================================
    INFERENCE_TIME = "InferenceTime"
    ACTIVE_INFERENCE_TIME = "ActiveInferenceTime"
    ACTIVE_INFERENCE_TIME_OUTLIERS = "ActiveInferenceTimeOutliers"
    ACTIVE_INFERENCE_TIME_QCD = "ActiveInferenceTimeQCD"
    ACTIVE_INFERENCE_TIME_SAMPLES = "ActiveInferenceTimeSamples"
    MBU_ESTIMATED_PERCENT = "MbuEstimatedPercent"
    PROFILER_MFU = "ProfilerMFU"

    # ==========================================================================
    # Device-time metrics (parsed from show_session_*.json)
    #
    # UNITS: show_session's `CycleCount` — and therefore TpbSgCyclesSum — is a
    # DURATION IN PICOSECONDS, not a cycle count and not a sum. InferenceTime,
    # which comes from an independent source (the ntff's total_time, in seconds),
    # equals it * 1e-12 exactly. Never divide these by a clock frequency; ps/1e6
    # is microseconds. The metric NAME is kept for wire compatibility with the
    # OpenSearch/SQS consumers and dashboards that already key off it.
    # ==========================================================================
    TPB_SG_CYCLES_SUM = "TpbSgCyclesSum"
    CYCLE_OUTLIERS_PREFIX = "CycleOutliers_CIdx_"
    CYCLE_QCD_PREFIX = "CycleQCD_CIdx_"

    # ==========================================================================
    # Compilation metrics (parsed from info.json)
    # ==========================================================================
    TPB_COUNT = "TPBCount"

    # ==========================================================================
    # Validation metrics
    # ==========================================================================
    # Total wall time to acquire the golden at validation time, from any source
    # (a fresh reference compute, or a torch-ref cache download). Parent of
    # GOLDEN_COMPUTATION_TIME — do not sum the two.
    GOLDEN_ACQUISITION_TIME = "GoldenAcquisitionTime"
    # Wall time of the reference compute itself. Recorded only when the golden is
    # actually computed (cache miss or caching disabled); absent on a cache hit.
    GOLDEN_COMPUTATION_TIME = "GoldenComputationTime"
    VALIDATION_OUTPUT_LOAD_TIME = "ValidationOutputLoadTime"
    VALIDATION_COMPARE_TIME = "ValidationCompareTime"
    ACCURACY_HW = "AccuracyHw"
    IS_VALIDATION_SKIPPED = "IsValidationSkipped"
    DETERMINISM_CHECK_TIME = "DeterminismCheckTime"

    # ==========================================================================
    # Separation pass metrics (parsed from analysis_nc*.log)
    # ==========================================================================
    SEPARATED_MEMORY_TIME = "SeparatedMemoryTime"
    SEPARATED_COMPUTE_TIME = "SeparatedComputeTime"

    # ==========================================================================
    # BIR-to-NEFF S3 cache metrics
    # ==========================================================================
    NEFF_CACHE_LOOKUP_TIME = "NeffCacheLookupTime"
    NEFF_CACHE_STORE_TIME = "NeffCacheStoreTime"
    NEFF_CACHE_HIT = "NeffCacheHit"

    TORCH_REF_CACHE_LOOKUP_TIME = "TorchRefCacheLookupTime"
    TORCH_REF_CACHE_STORE_TIME = "TorchRefCacheStoreTime"
    TORCH_REF_CACHE_HIT = "TorchRefCacheHit"

    # ==========================================================================
    # Explorer upload metrics
    # ==========================================================================
    EXPLORER_PROFILE_URL = "ExplorerProfileURL"

    # ==========================================================================
    # Fetched-weight metrics
    # ==========================================================================
    # Wall time to obtain a weight store's manifest from S3; near zero when the process already holds it.
    FETCHED_WEIGHT_MANIFEST_TIME = "FetchedWeightManifestTime"
    # Wall time of the checks that a test's weight files exist on the inference hosts, summed over the attempts.
    FETCHED_WEIGHT_PRESENCE_CHECK_TIME = "FetchedWeightPresenceCheckTime"
    # One data point of 1 each time a host that lacks the weight files is given up for another host.
    FETCHED_WEIGHT_HOST_ROTATION_COUNT = "FetchedWeightHostRotationCount"
    # Dimension: the id of the weight store the test ran against.
    FETCHED_WEIGHT_ID = "FetchedWeightId"


# Truncate the captured failure reason to keep it queryable as a doc field.
MAX_FAILURE_REASON_LEN = 240

# Written for a dimension whose value is empty, which EMF rejects (see _emittable_dimensions).
EMPTY_DIMENSION_VALUE = "unknown"


def sanitize_dimension_value(value: str) -> str:
    """Coerce an arbitrary string into a valid CloudWatch/EMF dimension value.

    The EMF library rejects a dimension value that is non-ASCII or empty/whitespace-only
    (aws_embedded_metrics.validator.validate_dimension_set), and a raised
    InvalidDimensionError aborts the whole metrics emit — which would drop the real
    FailureReason and spam errors. Failure messages routinely contain non-ASCII (e.g. an
    em-dash) and newlines, so normalize here: collapse whitespace, drop non-ASCII, truncate.
    Returns "" if nothing usable remains (caller then skips the dimension)."""
    ascii_only = value.encode("ascii", "ignore").decode("ascii")
    collapsed = " ".join(ascii_only.split())  # also strips newlines/leading/trailing ws
    return collapsed[:MAX_FAILURE_REASON_LEN]


def add_rerun_dimensions(
    collector: "IMetricsCollector",
    attempt_number: int,
    failed: bool,
    failure_reason: str | None = None,
) -> None:
    """Record per-attempt rerun dimensions on the metrics record.

    Adds AttemptNumber (1-based; a rerun is AttemptNumber > 1) and, on a failed
    attempt, a short FailureReason.

    Takes primitives (not pytest objects) so this stays free of pytest types;
    the makereport hook extracts attempt_number/failed/failure_reason.
    """
    collector.add_dimension({"AttemptNumber": str(attempt_number)})
    if failed:
        reason = sanitize_dimension_value(failure_reason or "")
        if reason:  # skip if nothing usable remains — an empty value would fail EMF validation
            collector.add_dimension({"FailureReason": reason})


class IMetricsCollector(ABC):
    """
    Collects metrics during test execution using timers and measurements.
    Example Usage:
        collector = MetricsCollector()

        # Start test
        collector.start_test()

        # Measure compilation
        with collector.timer(MetricName.COMPILATION_TIME):
            compile_kernel()

        # Record validation result
        collector.record_metric(MetricName.ACCURACY_HW, 0.001, unit="Percent")

        # Set dimensions
        collector.set_dimensions({"TestName": "test_rmsnorm", "Target": "trn2"})
    """

    @property
    @abstractmethod
    def metrics_enabled(self) -> bool:
        """Whether metrics collection is enabled."""
        raise UnimplementedException()

    @abstractmethod
    def set_namespace(self, namespace: str) -> None:
        raise UnimplementedException()

    @abstractmethod
    def start_test(self) -> None:
        raise UnimplementedException()

    @abstractmethod
    def timer(self, name: str) -> "_TimerContext":
        """
        Context manager for timing a code block.

        Usage:
            with collector.timer(MetricName.COMPILATION_TIME):
                compile_kernel()
        """
        raise UnimplementedException()

    def cumulative_timer(self, name: str) -> "CumulativeTimer":
        """
        Context manager for timing a code block that may run several times, recorded as one total.

        Each ``segment()`` adds the time its block takes, whether or not the block raises. On exit the total is
        recorded as a single data point, and nothing is recorded if no segment ran. A timer that has exited times
        nothing more: a later segment raises ``RuntimeError``, as entering the timer again does.

        Usage:
            with collector.cumulative_timer(MetricName.FETCHED_WEIGHT_PRESENCE_CHECK_TIME) as check_timer:
                for host in hosts:
                    with check_timer.segment():
                        check(host)
        """
        return CumulativeTimer(self, name)

    @abstractmethod
    def record_timer(self, name: str, duration_seconds: float) -> None:
        """
        Record a timed duration

        Args:
            name: Timer name
            duration_seconds: Duration in seconds
        """
        raise UnimplementedException()

    @abstractmethod
    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        """
        Record a metric value.

        Args:
            name: Metric name
            value: Metric value
            unit: CloudWatch unit
        """
        raise UnimplementedException()

    def has_metric(self, name: str) -> bool:
        """
        Check if a metric has been recorded.

        Args:
            name: Metric name to check

        Returns:
            True if metric exists, False otherwise
        """
        raise UnimplementedException()

    @abstractmethod
    def get_finalized_metrics_context(self) -> MetricsContext | None:
        """
        Finalize and return the metrics context for emission.
        Returns:
            MetricsContext containing all collected metrics
        """
        raise UnimplementedException()

    @abstractmethod
    def parse_artifacts(self, artifact_dir: str, inference_artifact_dir: str, target: str) -> None:
        """
        Parse test artifacts to extract metrics (compilation time, latency, MBU, etc.)
        """
        raise UnimplementedException()

    @abstractmethod
    def set_test_name(self, test_name: str) -> None:
        raise UnimplementedException()

    @abstractmethod
    def match_and_add_metadata_dimensions(
        self, test_metadata_key: dict[str, Any], metadata_list: list[dict[str, Any]]
    ) -> None:
        raise UnimplementedException()

    @abstractmethod
    def add_dimension(self, dimensions: dict[str, str]) -> None:
        raise UnimplementedException()

    @abstractmethod
    def set_kernel_params(self, params: dict[str, Any]) -> None:
        """
        Store kernel parameters for metrics emission.

        Args:
            params: Dict of kernel parameters (scalars only, no tensors)
        """
        raise UnimplementedException()

    @abstractmethod
    def get_kernel_params(self) -> dict[str, Any]:
        """
        Get stored kernel parameters.
        """
        raise UnimplementedException()

    @abstractmethod
    def set_pytest_marks(self, marks: list[str]) -> None:
        """Store resolved pytest marker names for metrics emission."""
        raise UnimplementedException()

    @abstractmethod
    def get_pytest_marks(self) -> list[str]:
        """Get resolved pytest marker names."""
        raise UnimplementedException()

    @abstractmethod
    def set_output_dir(self, output_dir: str) -> None:
        """Set the output directory of the test."""
        raise UnimplementedException()

    @abstractmethod
    def get_output_dir(self) -> str | None:
        """Get the output directory of the test."""
        raise UnimplementedException()

    def get_metric(self, name: str) -> float | None:
        """Return the most recently recorded value for `name`, or None.

        Read-back exists so tests can assert on a device metric they just
        recorded (e.g. a latency budget gate). Implementations that do not
        retain values return None, and callers must treat None as
        "unavailable" rather than as a failure. Deliberately concrete, not
        abstract, so existing IMetricsCollector implementations keep working.
        """
        return None


@dataclass
class MetricsCollector(IMetricsCollector):
    """
    Collects metrics during test execution using timers and measurements.
    Example Usage:
        collector = MetricsCollector()

        # Start test
        collector.start_test()

        # Measure compilation
        with collector.timer(MetricName.COMPILATION_TIME):
            compile_kernel()

        # Record validation result
        collector.record_metric(MetricName.ACCURACY_HW, 0.001, unit="Percent")

        # Set dimensions
        collector.set_dimensions({"TestName": "test_rmsnorm", "Target": "trn2"})
    """

    test_name: str = ""
    """Test name for logging purposes"""

    dimensions: dict[str, str] = field(default_factory=dict)
    """Common dimensions to apply to all metrics (e.g., TestName, Target, LNCCores)"""

    kernel_params: dict[str, Any] = field(default_factory=dict)
    """Kernel test parameters (scalars only) for metrics emission"""

    pytest_marks: list[str] = field(default_factory=list)
    """Resolved pytest marker names for the test"""

    output_dir: str | None = field(default=None)
    """Output directory of the test"""

    _start_time: float = field(default=0.0, init=False)
    """Test start timestamp"""

    _metrics_context: MetricsContext | None = field(default=None, init=False)
    """AWS EMF MetricsContext for metric storage"""

    logger: logging.Logger = field(default_factory=lambda: logging.getLogger(__name__), init=False)

    def __post_init__(self):
        """Initialize MetricsContext immediately so it's available for early measurements in test code (e.g. golden compilation time)"""
        self._metrics_context = MetricsContext.empty()

    @property
    @override
    def metrics_enabled(self) -> bool:
        return True

    @override
    def set_namespace(self, namespace: str) -> None:
        """
        Set the CloudWatch namespace for metrics.
        """
        assert self._metrics_context
        self._metrics_context.namespace = namespace

    @override
    def start_test(self) -> None:
        """Mark the start of test execution (record start time)."""
        self._start_time = time.time()

    @override
    def timer(self, name: str) -> "_TimerContext":
        """
        Context manager for timing a code block.

        Usage:
            with collector.timer(MetricName.COMPILATION_TIME):
                compile_kernel()
        """
        return _TimerContext(self, name)

    @override
    def record_timer(self, name: str, duration_seconds: float) -> None:
        """
        Record a timed duration

        Args:
            name: Timer name
            duration_seconds: Duration in seconds
        """
        assert self._metrics_context
        self._metrics_context.put_metric(name, duration_seconds, "Seconds")

    @override
    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        """
        Record a metric value.

        Args:
            name: Metric name
            value: Metric value
            unit: CloudWatch unit
        """
        assert self._metrics_context
        # The EMF serializer is json.dumps, which rejects numpy scalars. NumPy 2 keeps
        # float32 through `python_float / np.float32`, so an np.float32 here (e.g. the
        # validation accuracy) made the whole record unemittable at emit time. .item() gives
        # the matching python scalar (an int stays an int); other values pass through.
        if isinstance(value, np.generic):
            value = value.item()
        self._metrics_context.put_metric(name, value, unit)

    @override
    def get_metric(self, name: str) -> float | None:
        """Return the last value recorded for `name` from the metrics context."""
        if not self._metrics_context:
            return None
        metric = self._metrics_context.metrics.get(name)
        if metric is None or not metric.values:
            return None
        return float(metric.values[-1])

    @override
    def add_dimension(self, dimensions: dict[str, str]) -> None:
        """
        Add dimension(s) to metrics context.

        Args:
            dimensions: Dict of dimensions to add (e.g., {"TestName": "test_foo", "Target": "trn2"})

        Examples:
            collector.add_dimension({"TestName": "test_foo", "Target": "trn2"})
            collector.add_dimension({"ConfigSupported": "true"})
        """
        self.dimensions.update(dimensions)

    @override
    def match_and_add_metadata_dimensions(
        self, test_metadata_key: dict[str, Any], metadata_list: list[dict[str, Any]]
    ) -> None:
        """
        Match test configuration to metadata and add model dimensions.

        Searches metadata_list for entries where all keys in test_metadata_key
        match test_settings. On match, computes a ModelConfigId (SHA256 hash)
        for association.
        """
        config_id = match_model_config_id(test_metadata_key, metadata_list)
        if config_id:
            self.add_dimension({"ModelConfigId": config_id})
        else:
            self.logger.warning(f"No model config match found in {len(metadata_list)} entries")

    @override
    def has_metric(self, name: str) -> bool:
        """
        Check if a metric has been recorded.

        Args:
            name: Metric name to check

        Returns:
            True if metric exists, False otherwise
        """
        assert self._metrics_context
        return name in self._metrics_context.metrics

    @override
    def get_finalized_metrics_context(self) -> MetricsContext | None:
        """
        Finalize and return the metrics context for emission.
        Returns:
            MetricsContext containing all collected metrics
        """
        assert self._metrics_context
        # Add dimensions
        if self.dimensions:
            self._metrics_context.set_dimensions([self._emittable_dimensions()])

        # Add kernel parameters as properties
        if self.kernel_params:
            for key, value in self.kernel_params.items():
                self._metrics_context.set_property(key, value)

        self._metrics_context.set_property("PytestMarks", self.pytest_marks)

        # Add total elapsed time
        if self._start_time > 0:
            elapsed = time.time() - self._start_time
            self._metrics_context.put_metric(MetricName.ELAPSED_ALL_SEC, elapsed, "Seconds")

        return self._metrics_context

    def _emittable_dimensions(self) -> dict[str, str]:
        """The dimensions with each empty value replaced by EMPTY_DIMENSION_VALUE.

        EMF rejects a dimension set that holds an empty value (InvalidDimensionError), which
        drops the whole record, so an empty value (e.g. an InstanceType a neuron-ls format did
        not report) is written as EMPTY_DIMENSION_VALUE with a warning. The dimension set, and
        with it the CloudWatch series, stays the same. Other values pass through unchanged."""
        empty = sorted(name for name, value in self.dimensions.items() if not value or not str(value).strip())
        if empty:
            self.logger.warning(
                f"Empty metric dimension(s) {empty} written as {EMPTY_DIMENSION_VALUE!r}: "
                "EMF rejects empty dimension values"
            )
        return {name: EMPTY_DIMENSION_VALUE if name in empty else value for name, value in self.dimensions.items()}

    @override
    def parse_artifacts(self, artifact_dir: str, inference_artifact_dir: str, target: str) -> None:
        """
        Parse test artifacts to extract metrics (compilation time, latency, MBU, etc.)
        """
        artifact_path = Path(artifact_dir)

        # Parse info.json for NEFF metadata
        info_json = artifact_path / "info.json"
        self._parse_neff_info(info_json)

        # Parse log-infer.txt for timing metrics
        log_infer = artifact_path / inference_artifact_dir / "log-infer.txt"
        if log_infer.exists():
            self._parse_log_infer(log_infer)
        else:
            self.logger.warning("log-infer.txt not found")

        # Parse show-session JSON files for cycle counts
        self._parse_show_session_json_files(artifact_path / inference_artifact_dir)

        self._parse_profile_summaries(artifact_path / inference_artifact_dir, target)

    @override
    def set_test_name(self, test_name: str) -> None:
        self.test_name = test_name
        self.add_dimension({"TestName": test_name})

    @override
    def set_kernel_params(self, params: dict[str, Any]) -> None:
        self.kernel_params = params

    @override
    def get_kernel_params(self) -> dict[str, Any]:
        return self.kernel_params

    @override
    def set_pytest_marks(self, marks: list[str]) -> None:
        self.pytest_marks = list(marks)

    @override
    def get_pytest_marks(self) -> list[str]:
        return self.pytest_marks

    @override
    def set_output_dir(self, output_dir: str) -> None:
        self.output_dir = output_dir

    @override
    def get_output_dir(self) -> str | None:
        return self.output_dir

    def _parse_neff_info(self, info_path) -> None:
        """Parse info.json for NEFF metadata."""
        try:
            with open(info_path, "r") as f:
                info = json.load(f)

            if "num_tpb" in info:
                self.record_metric(MetricName.TPB_COUNT, float(info["num_tpb"]), "Count")
        except Exception as e:
            self.logger.warning(f"Failed to parse info.json: {e}")
            self.record_metric(MetricName.TPB_COUNT, -1.0, "Count")

    def _parse_and_record_time_metric(self, log_content: str, metric_name: str, pattern_prefix: str) -> None:
        """Parse a timing metric from log content and record it. Uses findall to capture the last run."""
        matches = re.findall(rf"{pattern_prefix}(?:_RUN_\d+)?:\s+(\d+\.?\d*)", log_content)
        if matches:
            # Take the last run's timing
            time_value = float(matches[-1])
            self.record_metric(metric_name, time_value, "Seconds")

    def _parse_log_infer(self, log_path) -> None:
        """Parse log-infer.txt for timing metrics."""
        try:
            with open(log_path, "r") as f:
                log_content = f.read()

            # Parse timing metrics from neuron-explorer commands
            timing_metrics = [
                (MetricName.PROFILE_PARQUET_GENERATION_TIME, "PROFILE_PARQUET_GENERATION_TIME"),
                (MetricName.NEURON_PROFILE_CAPTURE_TIME, "NEURON_PROFILE_CAPTURE_TIME"),
                (MetricName.NEURON_PROFILE_SHOW_TIME, "NEURON_PROFILE_SHOW_TIME"),
            ]
            for metric_name, pattern in timing_metrics:
                self._parse_and_record_time_metric(log_content, metric_name, pattern)

        except Exception as e:
            self.logger.warning(f"Failed to parse log-infer.txt: {e}")

    def _parse_show_session_json_files(self, inference_artifact_dir) -> None:
        """
        Parse show-session JSON files to extract cycle counts per physical core.

        Collects cycle counts from all runs, groups by physical core (NC), applies IQR
        filtering per core, then takes the max of the filtered averages.
        Records -1 if any errors occur during parsing or calculation.
        """
        try:
            inference_path = Path(inference_artifact_dir)

            # Find all show_session_*.json files
            show_session_files = sorted(inference_path.glob("show_session_*.json"))
            if not show_session_files:
                self.logger.warning(f"No show_session_*.json files found in {inference_artifact_dir}")
                self.record_metric(MetricName.TPB_SG_CYCLES_SUM, -1.0, "Count")
                return

            # Collect cycle counts per physical core across all runs
            # Key: physical core ID (NC), Value: list of cycle counts from each run
            cycles_per_core: dict[int, list[float]] = {}

            for json_file in show_session_files:
                with open(json_file, "r") as f:
                    data = json.load(f)

                # Extract cycle counts from each graph (physical core)
                for neff_node in data.get("NeffNodes", []):
                    for graph in neff_node.get("NodeInfo", {}).get("Graphs", []):
                        nc = graph.get("NC")
                        cycle_count = graph.get("CycleCount")
                        if nc is None:
                            self.logger.warning(f"Missing NC (physical core ID) in graph in {json_file}")
                            continue
                        if cycle_count is None:
                            self.logger.warning(f"Missing CycleCount for NC={nc} in {json_file}")
                            continue
                        if nc not in cycles_per_core:
                            cycles_per_core[nc] = []
                        cycles_per_core[nc].append(float(cycle_count))

            if not cycles_per_core:
                self.logger.warning(f"No cycle counts found in show-session JSON files in {inference_artifact_dir}")
                self.record_metric(MetricName.TPB_SG_CYCLES_SUM, -1.0, "Count")
                return

            # Apply IQR filtering per core and compute filtered average for each
            # Use zero-based index for metric names (sorted by core ID)
            filtered_averages: dict[int, float] = {}
            for idx, (nc, cycles_list) in enumerate(sorted(cycles_per_core.items())):
                filtered_avg, outliers_count, qcd = self._iqr_filtered_average(cycles_list, core_id=nc)
                filtered_averages[nc] = int(filtered_avg)
                self.logger.info(f"Physical core NC={nc} (index {idx}): filtered average = {filtered_avg:.0f}")

                # Record per-core metrics using zero-based index
                self.record_metric(f"{MetricName.CYCLE_OUTLIERS_PREFIX}{idx}", float(outliers_count), "Count")
                self.record_metric(f"{MetricName.CYCLE_QCD_PREFIX}{idx}", qcd, "None")

            # Final cycle count is the max of all filtered averages
            max_cycles = max(filtered_averages.values())
            self.logger.info(f"Final cycle count (max of filtered averages): {max_cycles:.0f}")
            self.record_metric(MetricName.TPB_SG_CYCLES_SUM, max_cycles, "Count")

        except Exception as e:
            self.logger.warning(f"Failed to parse show-session JSON files: {e}")
            self.record_metric(MetricName.TPB_SG_CYCLES_SUM, -1.0, "Count")

    def _get_hardware_specs(self, target_instance_family: str) -> tuple[float, int]:
        """
        Get hardware specifications for a target instance family.

        Args:
            target_instance_family: Instance family

        Returns:
            Tuple of (pe_frequency_hz, tensor_engine_size)

        """
        if any(target_instance_family.startswith(family) for family in ("trn2", "trn3")):
            peFreq = 2.4e9
            tensor_engine_size = 128

            return (peFreq, tensor_engine_size)
        else:
            raise ValueError(f"Unknown target instance family: {target_instance_family}")

    def _record_profile_summary(self, summary: dict[str, Any], target: str) -> None:
        """Record last-capture metrics without changing the MFU definition or units."""
        infer_sec = mbu = mfu = -1.0
        try:
            total_time = summary.get("total_time")
            if total_time is not None and np.isfinite(total_time) and total_time > 0:
                infer_sec = float(total_time)

            mbu_estimated = summary.get("mbu_estimated_percent")
            if mbu_estimated is not None and np.isfinite(mbu_estimated) and mbu_estimated >= 0:
                mbu = float(mbu_estimated) * 100

            # Profiles without Tensor Engine instructions have null FLOP totals.
            actual_flops = float(summary.get("adjusted_hardware_flops") or 0) - float(
                summary.get("adjusted_transpose_flops") or 0
            )
            if infer_sec > 0 and np.isfinite(actual_flops) and actual_flops >= 0:
                pe_freq, tensor_engine_size = self._get_hardware_specs(target)
                num_lnc = int(self.dimensions["LNCCores"])
                max_flops = 2 * tensor_engine_size**2 * pe_freq * infer_sec * num_lnc
                if max_flops > 0:
                    mfu = actual_flops / max_flops * 100
        except Exception as e:
            self.logger.warning(f"Failed to calculate profiler summary metrics: {e}")

        # Preserve the host timer when no usable profile duration is available.
        if infer_sec > 0 or not self.has_metric(MetricName.INFERENCE_TIME):
            self.record_metric(MetricName.INFERENCE_TIME, infer_sec, "Seconds")
        self.record_metric(MetricName.MBU_ESTIMATED_PERCENT, mbu, "Percent")
        self.record_metric(MetricName.PROFILER_MFU, mfu, "Percent")

    def _parse_profile_summaries(self, inference_path: Path, target: str) -> None:
        """Read each capture's Summary once: last-capture metrics and IQR-filtered active time.

        Directory suffixes number captures, not table shards. Sort them numerically
        so capture 10 follows 9. A failed last capture must not select an earlier
        capture's MBU/MFU/latency as a substitute.
        """
        single = inference_path / "profiler_db"
        if single.is_dir():
            profile_dirs = [single]
        else:
            profile_dirs = sorted(
                (
                    p
                    for p in inference_path.glob("profiler_db_*")
                    if p.is_dir() and re.fullmatch(r"profiler_db_\d+", p.name)
                ),
                key=lambda p: int(p.name.removeprefix("profiler_db_")),
            )

        last_summary: dict[str, Any] = {}
        active_times = []
        for profile_dir in profile_dirs:
            last_summary = {}
            try:
                last_summary = read_profile_summary(profile_dir)
                total_exec = last_summary.get("total_exec_time")
                if total_exec is not None and np.isfinite(total_exec) and total_exec > 0:
                    active_times.append(float(total_exec))
                else:
                    self.logger.warning(f"Missing or invalid total_exec_time in {profile_dir}/Summary")
            except Exception as e:
                self.logger.warning(f"Failed to read profiler summary in {profile_dir}: {e}")

        self._record_profile_summary(last_summary, target)
        if active_times:
            active_time, outliers_count, qcd = self._iqr_filtered_average(active_times)
            self.record_metric(MetricName.ACTIVE_INFERENCE_TIME, active_time, "Seconds")
            self.record_metric(MetricName.ACTIVE_INFERENCE_TIME_OUTLIERS, float(outliers_count), "Count")
            self.record_metric(MetricName.ACTIVE_INFERENCE_TIME_QCD, qcd, "None")
            self.record_metric(MetricName.ACTIVE_INFERENCE_TIME_SAMPLES, len(active_times), "Count")
        else:
            self.record_metric(MetricName.ACTIVE_INFERENCE_TIME, -1.0, "Seconds")

    def _iqr_filtered_average(self, cycle_list, core_id: int | None = None) -> tuple[float, int, float]:
        """
        Filter outliers from a list of cycle counts using the Interquartile Range (IQR) method
        and return the average of the remaining items along with statistics.

        Args:
          cycle_list: List of cycle count values
          core_id: Optional physical core ID for logging context

        Returns:
          tuple: (filtered_average, outliers_count, qcd)
            - filtered_average: Average cycle count after removing outliers
            - outliers_count: Number of outliers removed
            - qcd: Quartile Coefficient of Dispersion (IQR / Median)
        """
        core_prefix = f"NC={core_id}: " if core_id is not None else ""
        self.logger.info(f'{core_prefix}Measured cycle counts: {cycle_list}')

        # Calculate quartiles, IQR, and median
        Q1 = np.percentile(cycle_list, 25)
        Q3 = np.percentile(cycle_list, 75)
        IQR = Q3 - Q1
        median = np.median(cycle_list)

        # Calculate QCD (Quartile Coefficient of Dispersion)
        qcd = ((IQR / median) * 100.0) if median > 0 else -1.0

        # Define outlier bounds
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Filter outliers
        filtered = [x for x in cycle_list if lower_bound <= x <= upper_bound]
        outliers_count = len(cycle_list) - len(filtered)

        # Calculate average of filtered values, fallback to original if all filtered out
        if filtered:
            avg_cycles = sum(filtered) / len(filtered)
        else:
            avg_cycles = sum(cycle_list) / len(cycle_list)

        self.logger.info(
            f'{core_prefix}Filtered out {outliers_count} outliers (bounds: {lower_bound:.2f} - {upper_bound:.2f}), '
            f'QCD: {qcd:.6f}'
        )

        return avg_cycles, outliers_count, qcd


@final
class _TimerContext:
    """Context manager for timing code blocks."""

    def __init__(self, collector: IMetricsCollector, name: str):
        self.collector = collector
        self.name = name
        self.start_time = 0.0
        self.duration = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.duration = time.time() - self.start_time
        self.collector.record_timer(self.name, self.duration)
        return False  # Don't suppress exceptions


@final
class CumulativeTimer:
    """Sums the time of its segments and records the total once, on exit, if any segment ran."""

    def __init__(self, collector: IMetricsCollector, name: str):
        self.collector = collector
        self.name = name
        self.total_seconds: float | None = None
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError(f"Cumulative timer {self.name} has already recorded its total")
        return self

    @contextmanager
    def segment(self) -> Iterator[None]:
        if self._closed:
            raise RuntimeError(f"Cumulative timer {self.name} has already recorded its total")
        started = time.perf_counter()
        try:
            yield
        finally:
            self.total_seconds = (self.total_seconds or 0.0) + (time.perf_counter() - started)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._closed = True
        if self.total_seconds is not None:
            self.collector.record_timer(self.name, self.total_seconds)
        return False  # Don't suppress exceptions


class NoopMetricsCollector(IMetricsCollector):
    """
    Metrics Collector that does nothing. Useful when metrics emissions needs to be disabled
    """

    test_name: str = ""

    @property
    @override
    def metrics_enabled(self) -> bool:
        return False

    @override
    def set_namespace(self, namespace: str) -> None:
        pass

    @override
    def start_test(self) -> None:
        pass

    @override
    def timer(self, name: str) -> "_TimerContext":
        """
        Context manager for timing a code block.

        Usage:
            with collector.timer(MetricName.COMPILATION_TIME):
                compile_kernel()
        """
        return _TimerContext(self, name)

    @override
    def record_timer(self, name: str, duration_seconds: float) -> None:
        """
        Record a timed duration

        Args:
            name: Timer name
            duration_seconds: Duration in seconds
        """
        pass

    @override
    def record_metric(self, name: str, value: float, unit: str = "None") -> None:
        """
        Record a metric value.

        Args:
            name: Metric name
            value: Metric value
            unit: CloudWatch unit
        """
        pass

    @override
    def get_metric(self, name: str) -> float | None:
        """No-op collector retains nothing, so no value is ever available."""
        return None

    @override
    def add_dimension(self, dimensions: dict[str, str]) -> None:
        """No-op: add dimension(s) to metrics context"""
        pass

    @override
    def match_and_add_metadata_dimensions(
        self, test_metadata_key: dict[str, Any], metadata_list: list[dict[str, Any]]
    ) -> None:
        """
        No-op implementation
        """
        pass

    @override
    def has_metric(self, name: str) -> bool:
        """
        Check if a metric has been recorded.

        Args:
            name: Metric name to check

        Returns:
            True if metric exists, False otherwise
        """
        return False

    @override
    def get_finalized_metrics_context(self) -> MetricsContext | None:
        """
        Finalize and return the metrics context for emission.
        Returns:
            MetricsContext containing all collected metrics
        """
        return None

    @override
    def parse_artifacts(self, artifact_dir: str, inference_artifact_dir: str, target: str) -> None:
        """
        Parse test artifacts to extract metrics (compilation time, latency, MBU, etc.)
        """
        pass

    @override
    def set_test_name(self, test_name: str) -> None:
        self.test_name = test_name

    @override
    def set_kernel_params(self, params: dict[str, Any]) -> None:
        pass

    @override
    def get_kernel_params(self) -> dict[str, Any]:
        return {}

    @override
    def set_pytest_marks(self, marks: list[str]) -> None:
        pass

    @override
    def get_pytest_marks(self) -> list[str]:
        return []

    @override
    def set_output_dir(self, output_dir: str) -> None:
        pass

    @override
    def get_output_dir(self) -> str | None:
        return None


# Default no metrics collector
NOOP_METRICS_COLLECTOR = NoopMetricsCollector()
