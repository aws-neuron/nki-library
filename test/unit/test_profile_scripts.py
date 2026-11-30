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
"""Standalone profile scripts consume one Parquet export instead of Explorer JSON."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

_SUMMARY = {
    "total_time": 1e-3,
    "total_exec_time": 8e-4,
    "total_active_time": 5e-4,
    "mfu_estimated_percent": 0.25,
    "mbu_estimated_percent": 0.5,
    "dma_active_time": 1e-4,
    **{f"{engine}_engine_active_time": 2e-4 for engine in ("tensor", "vector", "scalar", "gpsimd")},
}


def _explorer_standin(calls, *, failure=None, summary=None):
    def run(command, **kwargs):
        calls.append(command)
        if command[1] == "capture":
            trace = Path(command[command.index("-s") + 1])
            trace.write_bytes(b"trace")
        else:
            assert command[1] == "view"
            assert "--output-format=parquet" in command
            assert "--ingest-only" in command
            db = Path(next(arg.split("=", 1)[1] for arg in command if arg.startswith("--output-file=")))
            assert db.is_dir()
            if failure is None:
                pd.DataFrame([_SUMMARY if summary is None else summary]).to_parquet(db / "Summary_2.parquet")
        return SimpleNamespace(returncode=1 if failure == "view" and command[1] == "view" else 0, stdout="", stderr="")

    return SimpleNamespace(run=run)


@pytest.mark.parametrize("script", ["cache_bf16_baselines", "cache_bf16_backward_baselines"])
@pytest.mark.parametrize("failure", [None, "view", "missing_table"])
def test_baseline_profile_uses_parquet(tmp_path, monkeypatch, script, failure):
    module = importlib.import_module(f"test.integration.nkilib.experimental.matmul_mxfp8.{script}")
    monkeypatch.setattr(module, "WORK_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(module, "subprocess", _explorer_standin(calls, failure=failure))
    # A prior export cannot turn a failed/missing export into a successful measurement.
    stale = tmp_path / "shape" / "profile" / "profiler_db_old"
    stale.mkdir(parents=True)
    pd.DataFrame([_SUMMARY]).to_parquet(stale / "Summary.parquet")

    result = module._profile_neff("shape", "file.neff")
    if failure:
        assert result is None
    else:
        assert result == {
            "inference_time": 1e-3,
            "active_inference_time": 8e-4,
            "mfu_percent": 25.0,
            "mbu_percent": 50.0,
        }
    assert [call[1] for call in calls] == ["capture", "view"]


@pytest.mark.parametrize("script", ["cache_bf16_baselines", "cache_bf16_backward_baselines"])
def test_baseline_missing_active_time_is_not_total_active_time(tmp_path, monkeypatch, script):
    module = importlib.import_module(f"test.integration.nkilib.experimental.matmul_mxfp8.{script}")
    monkeypatch.setattr(module, "WORK_DIR", str(tmp_path))
    summary = {k: v for k, v in _SUMMARY.items() if k != "total_exec_time"}
    monkeypatch.setattr(module, "subprocess", _explorer_standin([], summary=summary))
    assert module._profile_neff("shape", "file.neff")["active_inference_time"] == -1


def test_gdn_profile_preserves_its_active_time_definition(tmp_path, monkeypatch):
    module = importlib.import_module("test.integration.nkilib.experimental.gdn.profile_gdn_cte")
    (tmp_path / "kernel.neff").write_bytes(b"neff")
    monkeypatch.setattr(module, "input_names", lambda _: [])
    calls = []
    monkeypatch.setattr(module, "subprocess", _explorer_standin(calls))
    result = module.profile_phase({}, str(tmp_path), "schur")
    assert [call[1] for call in calls] == ["capture", "view"]
    assert result["total_time_us"] == 1000
    assert result["total_active_time_us"] == 500
    assert result["mfu_percent"] == 25
    assert result["mbu_percent"] == 50
    assert result["dma_active_us"] == 100
    for engine in ("tensor", "vector", "scalar", "gpsimd"):
        assert result[f"{engine}_active_us"] == 200
