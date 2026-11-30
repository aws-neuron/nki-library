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

"""Results table of a hardware run of test_bitonic_sort_perf.py: latency, elements per us, engine busy, compile time.

Usage: python bench_report.py RUN_OUTPUT_DIR [TORCH_BASELINE.json]
RUN_OUTPUT_DIR is the harness --output-directory of the run; TORCH_BASELINE.json is the output of a script that
timed the stock PyTorch paths (list of {rows, cols, descending, stable, <path>_us | <path>_error}).
"""

import csv
import glob
import json
import os
import re
import sys

_ENGINES = [
    ("DVE", "vector_engine_active_time"),
    ("ACT", "scalar_engine_active_time"),
    ("POOL", "gpsimd_engine_active_time"),
    ("DMA", "dma_active_time"),
]


def _latency_us(run_dir: str) -> dict[str, float]:
    out = {}
    for path in glob.glob(os.path.join(run_dir, "qor_data_*.csv")):
        for row in csv.DictReader(open(path)):
            times = json.loads(row["InferenceTime"])
            out[row["TestName"]] = float(times[1]) * 1e6
    return out


def _compile_s(config_dir: str) -> float | None:
    for path in glob.glob(os.path.join(config_dir, "metrics", "*.json")):
        data = json.load(open(path))
        if "CompilationTime" in data:
            return float(data["CompilationTime"]) + float(data.get("FrontendTraceTime", 0.0))
    return None


def _engines(config_dir: str) -> dict[str, float]:
    path = os.path.join(config_dir, "infer_result", "ntff.json")
    if not os.path.exists(path):
        return {}
    summary = next(iter(json.load(open(path)).values()))
    total = float(summary.get("total_time", 0.0)) or 1.0
    return {name: 100.0 * float(summary.get(key, 0.0)) / total for name, key in _ENGINES}


def _shape(name: str) -> tuple[int, int] | None:
    match = re.search(r"_trn2_(\d+)_(\d+)", name)
    return (int(match.group(1)), int(match.group(2))) if match else None


def main() -> None:
    run_dir = sys.argv[1]
    latency = _latency_us(run_dir)
    print("| test | rows x row_len | latency (us) | elements/us | DVE % | ACT % | POOL % | DMA % | compile (s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in sorted(latency):
        config_dir = os.path.join(run_dir, f"out-{name}")
        shape = _shape(name)
        if shape is None and "single_row" in name:
            match = re.search(r"_(\d+)$", name)
            if match:
                shape = (1, int(match.group(1)))
        rows, cols = shape if shape else (0, 0)
        engines = _engines(config_dir)
        compile_s = _compile_s(config_dir)
        rate = rows * cols / latency[name] if latency[name] else 0.0
        engine_cells = " | ".join(f"{engines.get(e, 0.0):.0f}" for e, _ in _ENGINES)
        compile_cell = f"{compile_s:.1f}" if compile_s is not None else "-"
        print(f"| {name} | {rows} x {cols} | {latency[name]:.1f} | {rate:.1f} | {engine_cells} | {compile_cell} |")
    if len(sys.argv) > 2:
        print()
        print("| rows x row_len | descending | stable | stock path | latency (us) |")
        print("|---|---|---|---|---:|")
        for row in json.load(open(sys.argv[2])):
            for key in sorted(row):
                if key.endswith("_us") or key.endswith("_error"):
                    value = row[key] if key.endswith("_us") else "fails: " + row[key][:60]
                    path = key.rsplit("_", 1)[0]
                    print(
                        f"| {row['rows']} x {row['cols']} | {row['descending']} | {row['stable']} | {path} | {value} |"
                    )


if __name__ == "__main__":
    main()
