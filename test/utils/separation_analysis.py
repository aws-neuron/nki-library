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
"""Performance analysis of a kernel's separated memory (DMA) and compute sections: the perf-sim trace analyzed for each
subgraph, the analysis log written from each, and the separated compute and memory times recorded from those logs."""

import logging
import re
from pathlib import Path
from typing import NamedTuple

from .common_dataclasses import INF_ARTIFACT_DIR_NAME
from .metrics_collector import IMetricsCollector, MetricName


class SeparationTraceCandidates(NamedTuple):
    """Where to look for the perf-sim trace of one subgraph."""

    subgraph: str
    log_name: str
    # Glob patterns under artifacts/, in priority order. The BB name in the file name varies
    # by compiler version (e.g. "bb", "Block1"), hence the globs.
    patterns: tuple[str, ...]
    # Every kernel has this subgraph, so finding no trace for it is a warning (sg01 exists
    # only for LNC2).
    always_present: bool


class SeparationTrace(NamedTuple):
    """The perf-sim trace chosen for one subgraph, and the analysis log written from it."""

    trace: Path
    subgraph: str
    log_name: str


SEPARATION_TRACE_CANDIDATES = (
    SeparationTraceCandidates(
        subgraph="sg00",
        log_name="analysis_nc00.log",
        patterns=(
            # vnc_2 (LNC2): one trace per NeuronCore, directly in artifacts/.
            "perf_sim_at_end_trace.nc00_sg00.sg0000.*.json",
            # vnc_1 (LNC1): one module-level trace, directly in artifacts/ (compilers in the
            # nightly from about 2026-09-30) or in artifacts/sg00/ (earlier ones).
            "perf_sim_at_end_trace.module.sg0000.*.json",
            "sg00/perf_sim_at_end_trace.module.sg0000.*.json",
        ),
        always_present=True,
    ),
    SeparationTraceCandidates(
        subgraph="sg01",
        log_name="analysis_nc01.log",
        patterns=("perf_sim_at_end_trace.nc01_sg00.sg0000.*.json",),
        always_present=False,
    ),
)


def find_separation_traces(artifacts_dir: Path) -> list[SeparationTrace]:
    """Return the perf-sim trace to analyze for each subgraph that has one.

    At most one trace per subgraph: the first pattern in SEPARATION_TRACE_CANDIDATES with a
    match wins, and within it the first match in sorted order, so a subgraph is analyzed
    and its log written once, deterministically. No trace for sg00 is logged as a warning
    naming the patterns tried: without it the separated leg records no SeparatedComputeTime
    or SeparatedMemoryTime.
    """
    found = []
    for candidates in SEPARATION_TRACE_CANDIDATES:
        for pattern in candidates.patterns:
            matches = sorted(artifacts_dir.glob(pattern))
            if matches:
                if len(matches) > 1:
                    logging.info(
                        f"Perf analysis for {candidates.subgraph}: using {matches[0]} of {len(matches)} matches"
                    )
                found.append(SeparationTrace(matches[0], candidates.subgraph, candidates.log_name))
                break
        else:
            message = (
                f"Perf analysis: no perf-sim trace for {candidates.subgraph} in {artifacts_dir} "
                f"(tried {', '.join(candidates.patterns)}); {candidates.log_name} is not written"
            )
            if candidates.always_present:
                logging.warning(message)
            else:
                logging.debug(message)
    return found


def run_separated_perf_analysis(test_dir: str, target_instance_family: str, profiled_file: str = "profiler_db") -> None:
    """Run performance analysis on separation pass trace files.

    The separation pass splits a kernel's execution trace into distinct memory (DMA) and
    compute sections. By analyzing these separately, we can determine whether a kernel is
    memory-bounded or compute-bounded, quantify DMA bandwidth utilization vs compute
    throughput (e.g. matmul initiation intervals) for each section, and estimate the
    maximum achievable performance.

    This function analyzes one trace per NeuronCore (nc00/nc01), correlating postscheduler
    trace events with profiled runtime data from infer_result artifacts. The trace for each
    NeuronCore is chosen by find_separation_traces.

    Args:
        test_dir: Path to the test output directory containing trace files and infer_result/.
        target_instance_family: Instance family (e.g. 'trn2', 'trn3') for DMA bandwidth selection.
    """
    test_root = Path(test_dir)
    for found in find_separation_traces(test_root / "artifacts"):
        try:
            from .perf_analysis_private import analyze_trace

            analyze_trace(
                input_file=found.trace,
                profiled_file=test_root / INF_ARTIFACT_DIR_NAME / profiled_file,
                subgraph=found.subgraph,
                base_dir=test_root,
                output_filename=found.log_name,
                target_instance_family=target_instance_family,
            )
        except Exception as e:
            logging.exception(e)


def record_separation_pass_metrics(collector: IMetricsCollector, test_dir: str) -> None:
    """Parse analysis_nc*.log files and record max compute/memory time across cores."""
    compute_times = []
    memory_times = []
    for log_name in ("analysis_nc00.log", "analysis_nc01.log"):
        log_path = Path(test_dir) / log_name
        if not log_path.exists():
            continue
        content = log_path.read_text()
        m = re.search(r"Duration excluding overlap \(profiled\):\s+(\d+)", content)
        if m:
            compute_times.append(float(m.group(1)))
        m = re.search(r"DMA duration.*?:\s+(\d+)", content)
        if m:
            memory_times.append(float(m.group(1)))
    if compute_times:
        collector.record_metric(MetricName.SEPARATED_COMPUTE_TIME, max(compute_times) / 1e9, "Seconds")
    if memory_times:
        collector.record_metric(MetricName.SEPARATED_MEMORY_TIME, max(memory_times) / 1e9, "Seconds")
