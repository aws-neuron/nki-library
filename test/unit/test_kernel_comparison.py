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
"""Unit tests for the reference-vs-candidate kernel comparison framework."""

import gc
import json
import os
import traceback
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import cast

import ml_dtypes
import numpy as np
import pytest

from ..utils import kernel_comparison as kernel_comparison_module
from ..utils.kernel_comparison import (
    ComparisonConfig,
    ComparisonContractError,
    ComparisonReason,
    ComparisonType,
    KernelOutputs,
    LoadedTensorSet,
    TensorSection,
    compare_artifacts,
    compare_implementations,
    compare_tensor_sets,
    dump_tensor_set,
    load_tensor_set,
    write_report,
)


def _three_runs(candidate_delta: float):
    reference = {"y": np.array([1.0, 2.0], dtype=np.float32)}
    reduced = {"y": np.array([1.1, 2.0], dtype=np.float32)}
    candidate = {"y": np.array([1.0 + candidate_delta, 2.0], dtype=np.float32)}
    return reference, reduced, candidate


def _count_open_artifact_descriptors(directory) -> int:
    descriptor_directory = "/proc/self/fd"
    artifact_prefix = f"{directory.resolve()}{os.sep}"
    count = 0
    for descriptor in os.listdir(descriptor_directory):
        try:
            target = os.readlink(os.path.join(descriptor_directory, descriptor))
        except OSError:
            continue
        if target.startswith(artifact_prefix):
            count += 1
    return count


def test_ratio_below_threshold_passes():
    reference, reduced, candidate = _three_runs(candidate_delta=0.05)

    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
    )

    assert report.passed
    assert report.tensors[0].ratio == pytest.approx(0.5, rel=2e-6)
    assert report.tensors[0].reason == "within_threshold"


def test_default_comparison_policy_is_explicit_and_serialized():
    reference, reduced, candidate = _three_runs(candidate_delta=0.05)

    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
    )

    assert report.config.comparison_type is ComparisonType.DTYPE_AWARE
    assert report.tensors[0].section is TensorSection.OUTPUTS
    assert report.tensors[0].comparison is ComparisonType.FROBENIUS_RATIO
    assert report.tensors[0].reason is ComparisonReason.WITHIN_THRESHOLD
    assert report.to_dict()["config"]["comparison_type"] == "dtype_aware"
    assert report.to_dict()["tensors"][0]["comparison"] == "frobenius_ratio"
    assert report.to_dict()["tensors"][0]["reason"] == "within_threshold"


def test_tensor_comparison_normalizes_legacy_string_fields():
    reference, reduced, candidate = _three_runs(candidate_delta=0.05)
    result = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
    ).tensors[0]

    legacy = replace(
        result,
        section=cast(TensorSection, "outputs"),
        comparison=cast(ComparisonType, "frobenius_ratio"),
        reason=cast(ComparisonReason, "within_threshold"),
    )

    assert legacy.section is TensorSection.OUTPUTS
    assert legacy.comparison is ComparisonType.FROBENIUS_RATIO
    assert legacy.reason is ComparisonReason.WITHIN_THRESHOLD
    assert legacy.to_dict()["comparison"] == "frobenius_ratio"


def test_dtype_aware_policy_supports_mixed_float_and_integer_outputs():
    reference = KernelOutputs(
        outputs={"value": np.array([0.0], dtype=np.float32), "index": np.array([3], dtype=np.int32)}
    )
    reduced = KernelOutputs(
        outputs={"value": np.array([1.0], dtype=np.float32), "index": np.array([3], dtype=np.int32)}
    )
    candidate = KernelOutputs(
        outputs={"value": np.array([0.5], dtype=np.float32), "index": np.array([3], dtype=np.int32)}
    )

    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
    )

    comparisons = {result.name: result.comparison for result in report.tensors}
    assert comparisons == {
        "index": ComparisonType.EXACT,
        "value": ComparisonType.FROBENIUS_RATIO,
    }
    payload = report.to_dict()
    assert payload["metric"] == "per_tensor_comparison"
    assert payload["comparison"] == "dtype_aware"
    assert {tensor["name"]: tensor["comparison"] for tensor in payload["tensors"]} == {
        "index": "exact",
        "value": "frobenius_ratio",
    }
    assert report.passed


def test_explicit_frobenius_policy_compares_inexact_tensors():
    reference, reduced, candidate = _three_runs(candidate_delta=0.05)

    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
        config=ComparisonConfig(comparison_type=ComparisonType.FROBENIUS_RATIO),
    )

    assert report.tensors[0].comparison is ComparisonType.FROBENIUS_RATIO
    assert report.passed


def test_explicit_exact_policy_compares_matching_float_dtypes():
    report = compare_tensor_sets(
        reference={"y": np.array([1.0], dtype=np.float32)},
        reduced_precision_reference={"y": np.array([1.0], dtype=np.float32)},
        candidate={"y": np.array([1.5], dtype=np.float32)},
        config=ComparisonConfig(comparison_type=ComparisonType.EXACT),
    )

    assert report.tensors[0].comparison is ComparisonType.EXACT
    assert report.tensors[0].reason == "exact_mismatch"
    payload = report.to_dict()
    assert payload["schema_version"] == 1
    assert payload["metric"] == "per_tensor_comparison"
    assert payload["comparison"] == "exact"
    assert not report.passed


def test_explicit_frobenius_policy_rejects_discrete_tensors():
    values = {"index": np.array([3], dtype=np.int32)}

    with pytest.raises(ComparisonContractError, match="frobenius_ratio requires"):
        compare_tensor_sets(
            reference=values,
            reduced_precision_reference=values,
            candidate=values,
            config=ComparisonConfig(comparison_type=ComparisonType.FROBENIUS_RATIO),
        )


def test_explicit_exact_policy_requires_matching_dtypes():
    with pytest.raises(ComparisonContractError, match="exact comparison requires matching dtypes"):
        compare_tensor_sets(
            reference={"y": np.array([1.0], dtype=np.float32)},
            reduced_precision_reference={"y": np.array([1.0], dtype=np.float16)},
            candidate={"y": np.array([1.0], dtype=np.float32)},
            config=ComparisonConfig(comparison_type=ComparisonType.EXACT),
        )


def test_dtype_aware_policy_rejects_discrete_peer_for_float_reference():
    with pytest.raises(ComparisonContractError, match="all tensors to be inexact or all to be discrete"):
        compare_tensor_sets(
            reference={"y": np.array([1.0], dtype=np.float32)},
            reduced_precision_reference={"y": np.array([1], dtype=np.int32)},
            candidate={"y": np.array([1.0], dtype=np.float32)},
        )


def test_dtype_aware_policy_rejects_mismatched_discrete_dtypes():
    with pytest.raises(ComparisonContractError, match="dtype_aware exact comparison requires matching dtypes"):
        compare_tensor_sets(
            reference={"index": np.array([1], dtype=np.int32)},
            reduced_precision_reference={"index": np.array([1], dtype=np.int64)},
            candidate={"index": np.array([1], dtype=np.int32)},
        )


def test_comparison_config_rejects_non_enum_policy_at_runtime():
    with pytest.raises(TypeError, match="ComparisonType"):
        ComparisonConfig(comparison_type=cast(ComparisonType, "exact"))


def test_ratio_above_threshold_fails():
    reference, reduced, candidate = _three_runs(candidate_delta=0.12)

    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
    )

    assert not report.passed
    assert report.failed_tensors == ("outputs/y",)
    with pytest.raises(AssertionError, match="outputs/y"):
        report.assert_passed()


def test_ratio_threshold_is_strict():
    reference = {"y": np.array([0.0], dtype=np.float64)}
    reduced = {"y": np.array([10.0], dtype=np.float64)}
    candidate = {"y": np.array([11.0], dtype=np.float64)}

    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
    )

    assert report.tensors[0].ratio == pytest.approx(1.1)
    assert not report.passed


def test_zero_baseline_passes_only_for_matching_candidate():
    reference = {"y": np.array([1.0], dtype=np.float32)}

    matching = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reference,
        candidate=reference,
    )
    mismatching = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reference,
        candidate={"y": np.array([1.01], dtype=np.float32)},
    )

    assert matching.passed
    assert matching.tensors[0].reason == "zero_baseline_match"
    assert not mismatching.passed
    assert mismatching.tensors[0].reason == "zero_baseline_mismatch"
    assert np.isinf(mismatching.tensors[0].ratio)


def test_nonfinite_value_fails_and_report_remains_strict_json():
    report = compare_tensor_sets(
        reference={"y": np.array([1.0])},
        reduced_precision_reference={"y": np.array([1.1])},
        candidate={"y": np.array([np.nan])},
    )

    payload = report.to_dict()
    encoded = json.dumps(payload, allow_nan=False)

    assert not report.passed
    assert report.tensors[0].candidate_nonfinite_count == 1
    assert payload["tensors"][0]["frobenius"]["ratio"] is None
    assert "NaN" not in encoded
    assert "Infinity" not in encoded


@pytest.mark.parametrize("comparison_type", [ComparisonType.FROBENIUS_RATIO, ComparisonType.EXACT])
@pytest.mark.parametrize(
    ("reference", "candidate"),
    [
        # Mostly-inf reference against a finite candidate whose one shared entry is exact.
        ([np.inf, np.inf, np.inf, 1.0], [5.0, 6.0, 7.0, 1.0]),
        # Non-finite values at identical positions in every run.
        ([np.inf, 1.0], [np.inf, 1.0]),
    ],
)
def test_nonfinite_values_fail_regardless_of_position(reference, candidate, comparison_type):
    reference_array = np.array(reference, dtype=np.float32)
    report = compare_tensor_sets(
        reference={"y": reference_array},
        reduced_precision_reference={"y": reference_array.copy()},
        candidate={"y": np.array(candidate, dtype=np.float32)},
        config=ComparisonConfig(comparison_type=comparison_type),
    )

    assert not report.passed
    assert report.tensors[0].reason == "non_finite_values"


def test_outputs_and_intermediates_are_all_compared():
    reference = KernelOutputs(
        outputs={"y": np.array([1.0])},
        intermediates={"activation": np.array([2.0])},
    )
    reduced = KernelOutputs(
        outputs={"y": np.array([1.1])},
        intermediates={"activation": np.array([2.2])},
    )
    candidate = KernelOutputs(
        outputs={"y": np.array([1.05])},
        intermediates={"activation": np.array([2.1])},
    )

    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
    )

    assert report.passed
    assert [result.qualified_name for result in report.tensors] == [
        "outputs/y",
        "intermediates/activation",
    ]


def test_missing_intermediate_is_a_contract_error():
    with pytest.raises(ComparisonContractError, match=r"missing=\['activation'\]"):
        compare_tensor_sets(
            reference=KernelOutputs(outputs={}, intermediates={"activation": np.array([1.0])}),
            reduced_precision_reference=KernelOutputs(outputs={}, intermediates={"activation": np.array([1.1])}),
            candidate=KernelOutputs(outputs={}, intermediates={}),
        )


def test_shape_mismatch_is_a_contract_error():
    with pytest.raises(ComparisonContractError, match="shape mismatch for outputs/y"):
        compare_tensor_sets(
            reference={"y": np.zeros((2, 2))},
            reduced_precision_reference={"y": np.zeros((2, 2))},
            candidate={"y": np.zeros(4)},
        )


def test_object_dtype_is_rejected():
    with pytest.raises(TypeError, match="numeric dtype"):
        compare_tensor_sets(
            reference={"y": np.array([object()])},
            reduced_precision_reference={"y": np.array([object()])},
            candidate={"y": np.array([object()])},
        )


def test_empty_and_scalar_tensors_are_supported():
    report = compare_tensor_sets(
        reference=KernelOutputs(outputs={"scalar": np.array(1.0), "empty": np.array([])}),
        reduced_precision_reference=KernelOutputs(outputs={"scalar": np.array(1.1), "empty": np.array([])}),
        candidate=KernelOutputs(outputs={"scalar": np.array(1.05), "empty": np.array([])}),
    )

    assert report.passed
    assert {result.name: result.shape for result in report.tensors} == {"empty": (0,), "scalar": ()}


def test_implementations_receive_isolated_inputs():
    observed = []

    def run(x):
        observed.append(x.copy())
        result = x.copy()
        x[:] = -999
        return {"y": result}

    inputs = {"x": np.array([1.0, 2.0], dtype=np.float32)}
    report = compare_implementations(
        reference=run,
        reduced_precision_reference=run,
        candidate=run,
        inputs=inputs,
    )

    assert report.passed
    assert all(np.array_equal(value, inputs["x"]) for value in observed)
    assert np.array_equal(inputs["x"], np.array([1.0, 2.0], dtype=np.float32))


def test_artifacts_can_be_produced_and_compared_independently(tmp_path):
    reference, reduced, candidate = _three_runs(candidate_delta=0.05)
    reference_dir = dump_tensor_set(tmp_path / "reference", reference)
    reduced_dir = dump_tensor_set(tmp_path / "reduced", reduced)
    candidate_dir = dump_tensor_set(tmp_path / "candidate", candidate)

    report_path = tmp_path / "report.json"
    with load_tensor_set(reference_dir) as loaded:
        report = compare_artifacts(
            reference_directory=reference_dir,
            reduced_precision_reference_directory=reduced_dir,
            candidate_directory=candidate_dir,
            report_path=report_path,
        )
        assert np.array_equal(loaded.outputs["y"], reference["y"])

    assert report.passed
    assert json.loads(report_path.read_text())["passed"] is True


def test_dump_refuses_nonempty_directory(tmp_path):
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    (artifact_dir / "unrelated.txt").write_text("keep")

    with pytest.raises(FileExistsError, match="not empty"):
        dump_tensor_set(artifact_dir, {"y": np.array([1.0])})

    assert (artifact_dir / "unrelated.txt").read_text() == "keep"


def test_load_rejects_artifact_path_traversal(tmp_path):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][0]["file"] = "../outside.npy"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ComparisonContractError, match="escapes its directory"):
        load_tensor_set(artifact_dir)


def test_write_report_serializes_infinite_ratio_as_null(tmp_path):
    reference = {"y": np.array([1.0])}
    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reference,
        candidate={"y": np.array([2.0])},
    )

    path = write_report(tmp_path / "nested" / "report.json", report)
    payload = json.loads(path.read_text())

    assert payload["tensors"][0]["frobenius"]["ratio"] is None


def test_nonzero_baseline_always_uses_ratio():
    report = compare_tensor_sets(
        reference={"y": np.array([0.0], dtype=np.float64)},
        reduced_precision_reference={"y": np.array([5e-13], dtype=np.float64)},
        candidate={"y": np.array([9e-13], dtype=np.float64)},
    )

    assert report.tensors[0].ratio == pytest.approx(1.8)
    assert not report.passed


def test_empty_tensor_contract_is_rejected():
    with pytest.raises(ComparisonContractError, match="at least one output"):
        compare_tensor_sets(reference={}, reduced_precision_reference={}, candidate={})


def test_large_integer_outputs_use_exact_comparison():
    reference = {"index": np.array([2**63], dtype=np.uint64)}
    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reference,
        candidate={"index": np.array([2**63 + 1], dtype=np.uint64)},
    )

    assert report.tensors[0].comparison == "exact"
    assert report.tensors[0].reason == "exact_mismatch"
    assert not report.passed


def test_compare_implementations_artifact_mode_is_reloadable(tmp_path):
    def reference(x):
        return {"y": x}

    def reduced(x):
        return {"y": x + 0.1}

    def candidate(x):
        return {"y": x + 0.05}

    artifact_directory = tmp_path / "comparison"
    report = compare_implementations(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
        inputs={"x": np.array([1.0], dtype=np.float32)},
        artifact_directory=artifact_directory,
    )

    assert report.passed
    assert (artifact_directory / "comparison_report.json").is_file()
    with load_tensor_set(artifact_directory / "candidate") as loaded:
        assert loaded.outputs["y"] == pytest.approx([1.05])


@pytest.mark.parametrize("artifact_mode", [False, True])
@pytest.mark.parametrize("candidate_size", [1, 2])
def test_compare_implementations_closes_loaded_outputs(tmp_path, artifact_mode, candidate_size):
    reference_dir = dump_tensor_set(tmp_path / "source-reference", {"y": np.array([1.0])})
    reduced_dir = dump_tensor_set(tmp_path / "source-reduced", {"y": np.array([1.1])})
    candidate_dir = dump_tensor_set(
        tmp_path / "source-candidate",
        {"y": np.full((candidate_size,), 1.05)},
    )
    loaded_sets = []

    def implementation(directory):
        def run():
            loaded = load_tensor_set(directory)
            loaded_sets.append(loaded)
            return loaded

        return run

    kwargs = {"artifact_directory": tmp_path / "comparison"} if artifact_mode else {}
    if candidate_size == 1:
        report = compare_implementations(
            reference=implementation(reference_dir),
            reduced_precision_reference=implementation(reduced_dir),
            candidate=implementation(candidate_dir),
            inputs={},
            **kwargs,
        )
        assert report.passed
    else:
        with pytest.raises(ComparisonContractError, match="shape mismatch"):
            compare_implementations(
                reference=implementation(reference_dir),
                reduced_precision_reference=implementation(reduced_dir),
                candidate=implementation(candidate_dir),
                inputs={},
                **kwargs,
            )

    memory_maps = [
        kernel_comparison_module._find_memory_map(output)
        for loaded in loaded_sets
        for output in loaded.outputs.values()
    ]
    assert len(loaded_sets) == 3
    assert all(memory_map is None or memory_map.closed for memory_map in memory_maps)


@pytest.mark.parametrize(
    "target,value,match",
    [
        ("schema_version", True, "schema version"),
        ("schema_version", 1.0, "schema version"),
        ("shape", [True], "invalid artifact tensor entry"),
        ("dtype", "not-a-dtype", "invalid artifact tensor dtype"),
        ("sha256", "not-a-sha", "invalid artifact tensor entry"),
    ],
)
def test_manifest_rejects_malformed_typed_fields(tmp_path, target, value, match):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if target == "schema_version":
        manifest[target] = value
    else:
        manifest["tensors"][0][target] = value
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ComparisonContractError, match=match):
        load_tensor_set(artifact_dir)


@pytest.mark.parametrize("relative_file", ["/tmp/absolute.npy", "tensors/invalid\x00.npy"])
def test_manifest_rejects_invalid_tensor_file_path(tmp_path, relative_file):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][0]["file"] = relative_file
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ComparisonContractError, match="invalid artifact tensor entry"):
        load_tensor_set(artifact_dir)


@pytest.mark.parametrize("dtype", ["<U1", "datetime64[D]", "V4"])
def test_manifest_rejects_nonnumeric_dtypes(tmp_path, dtype):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][0]["dtype"] = dtype
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ComparisonContractError, match="dtype must be numeric"):
        load_tensor_set(artifact_dir)


def test_manifest_rejects_invalid_utf8(tmp_path):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    (artifact_dir / "manifest.json").write_bytes(b"\xff")

    with pytest.raises(ComparisonContractError, match="cannot read artifact manifest"):
        load_tensor_set(artifact_dir)


@pytest.mark.parametrize("artifact_mode", [False, True])
def test_compare_implementations_preserves_borrowed_memmap_outputs(tmp_path, artifact_mode):
    values = np.memmap(tmp_path / "values.bin", dtype=np.float32, mode="w+", shape=(1,))
    values[:] = 1.0
    memory_map = kernel_comparison_module._find_memory_map(values)
    assert memory_map is not None

    def implementation(x):
        return {"y": x}

    kwargs = {"artifact_directory": tmp_path / "comparison"} if artifact_mode else {}
    report = compare_implementations(
        reference=implementation,
        reduced_precision_reference=implementation,
        candidate=implementation,
        inputs={"x": values},
        copy_inputs=False,
        **kwargs,
    )

    assert report.passed
    assert not memory_map.closed
    assert values[0] == 1.0
    memory_map.close()


def test_load_rejects_non_object_manifest(tmp_path):
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    (artifact_dir / "manifest.json").write_text("[]")

    with pytest.raises(ComparisonContractError, match="JSON object"):
        load_tensor_set(artifact_dir)


def test_load_rejects_modified_tensor_artifact(tmp_path):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    np.save(artifact_dir / "tensors" / "00000.npy", np.array([2.0]), allow_pickle=False)

    with pytest.raises(ComparisonContractError, match="hash mismatch"):
        load_tensor_set(artifact_dir)


def test_verified_tensor_mapping_is_pinned_to_hashed_inode(tmp_path, monkeypatch):
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("inode-pinned mmap loading requires procfs")
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    tensor_path = artifact_dir / "tensors" / "00000.npy"
    replacement = tmp_path / "replacement.npy"
    np.save(replacement, np.array([9.0]), allow_pickle=False)
    original_hash = kernel_comparison_module._sha256_stream
    replaced = False

    def replace_path_after_hash(file):
        nonlocal replaced
        digest = original_hash(file)
        if not replaced:
            os.replace(replacement, tensor_path)
            replaced = True
        return digest

    monkeypatch.setattr(kernel_comparison_module, "_sha256_stream", replace_path_after_hash)
    with load_tensor_set(artifact_dir) as loaded:
        np.testing.assert_array_equal(loaded.outputs["y"], np.array([1.0]))
    np.testing.assert_array_equal(np.load(tensor_path), np.array([9.0]))


def test_tiny_finite_errors_do_not_underflow_the_ratio():
    report = compare_tensor_sets(
        reference={"y": np.array([0.0], dtype=np.float64)},
        reduced_precision_reference={"y": np.array([1e-200], dtype=np.float64)},
        candidate={"y": np.array([2e-200], dtype=np.float64)},
    )

    assert report.tensors[0].ratio == pytest.approx(2.0)
    assert not report.passed


def test_huge_equal_errors_do_not_overflow_the_ratio():
    report = compare_tensor_sets(
        reference={"y": np.array([0.0], dtype=np.float64)},
        reduced_precision_reference={"y": np.array([1e308], dtype=np.float64)},
        candidate={"y": np.array([1e308], dtype=np.float64)},
    )

    assert report.tensors[0].ratio == pytest.approx(1.0)
    assert report.passed


def test_discrete_cross_dtype_values_are_a_contract_error():
    value = 2**63 + 1

    with pytest.raises(ComparisonContractError, match="all tensors to be inexact or all to be discrete"):
        compare_tensor_sets(
            reference={"index": np.array([value], dtype=np.uint64)},
            reduced_precision_reference={"index": np.array([value], dtype=np.uint64)},
            candidate={"index": np.array([value], dtype=np.float64)},
        )


def test_loaded_artifacts_are_closeable_numpy_arrays(tmp_path):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})

    with load_tensor_set(artifact_dir) as loaded:
        assert isinstance(loaded, LoadedTensorSet)
        values = loaded.outputs["y"]
        memory_map = kernel_comparison_module._find_memory_map(values)
        if memory_map is not None:
            assert not memory_map.closed
    if memory_map is not None:
        assert memory_map.closed


def test_load_tensor_set_falls_back_without_procfs_descriptor(tmp_path, monkeypatch):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    original_exists = kernel_comparison_module.Path.exists

    def hide_descriptor_path(path):
        if str(path).startswith("/proc/self/fd/"):
            return False
        return original_exists(path)

    monkeypatch.setattr(kernel_comparison_module.Path, "exists", hide_descriptor_path)
    with load_tensor_set(artifact_dir) as loaded:
        values = loaded.outputs["y"]
        assert isinstance(values, np.ndarray)
        assert not isinstance(values, np.memmap)
    np.testing.assert_array_equal(values, np.array([1.0]))


def test_load_rejects_and_closes_non_array_numpy_payload(tmp_path):
    descriptor_directory = "/proc/self/fd"
    if not os.path.isdir(descriptor_directory):
        pytest.skip("descriptor accounting requires procfs")
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    tensor_path = artifact_dir / "tensors" / "00000.npy"
    with tensor_path.open("wb") as file:
        np.savez(file, y=np.array([1.0]))
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][0]["sha256"] = kernel_comparison_module._sha256_file(tensor_path)
    manifest_path.write_text(json.dumps(manifest))

    assert _count_open_artifact_descriptors(artifact_dir) == 0
    with pytest.raises(ComparisonContractError, match="must contain one ndarray") as error:
        load_tensor_set(artifact_dir)

    traceback_frames = [frame.name for frame in traceback.extract_tb(error.value.__traceback__)]
    assert "_load_verified_tensor" in traceback_frames
    assert _count_open_artifact_descriptors(artifact_dir) == 0


def test_kernel_outputs_context_closes_bfloat16_memory_map_view(tmp_path):
    raw = np.memmap(tmp_path / "values.bin", dtype=np.uint16, mode="w+", shape=(4,))
    bfloat16_view = raw.view(ml_dtypes.bfloat16)
    memory_map = kernel_comparison_module._find_memory_map(raw)
    assert memory_map is not None

    with KernelOutputs(outputs={"y": bfloat16_view}) as loaded:
        assert np.asarray(loaded.outputs["y"]).dtype == np.dtype(ml_dtypes.bfloat16)
        assert not memory_map.closed

    assert memory_map.closed
    loaded.close()  # Closing an already closed set is harmless.


def test_kernel_outputs_close_handles_memmap_subclass_without_mmap():
    values = np.array([1.0], dtype=np.float32).view(np.memmap)
    assert getattr(values, "_mmap", None) is None

    KernelOutputs(outputs={"y": values}).close()


def test_kernel_outputs_context_is_noop_for_ordinary_arrays():
    values = np.array([1.0], dtype=np.float32)

    with KernelOutputs(outputs={"y": values}) as loaded:
        np.testing.assert_array_equal(np.asarray(loaded.outputs["y"]), values)

    np.testing.assert_array_equal(np.asarray(loaded.outputs["y"]), values)


def test_repeated_context_loads_do_not_accumulate_descriptors(tmp_path):
    descriptor_directory = "/proc/self/fd"
    if not os.path.isdir(descriptor_directory):
        pytest.skip("descriptor accounting requires procfs")
    artifact_dir = dump_tensor_set(
        tmp_path / "artifact",
        {f"tensor_{index}": np.array([index], dtype=np.float32) for index in range(16)},
    )
    retained_sets = []
    retained_maps = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        descriptors_before = _count_open_artifact_descriptors(artifact_dir)
        for _ in range(64):
            loaded = load_tensor_set(artifact_dir)
            with loaded:
                for output in loaded.outputs.values():
                    memory_map = kernel_comparison_module._find_memory_map(output)
                    assert memory_map is not None
                    retained_maps.append(memory_map)
            retained_sets.append(loaded)
        descriptors_after = _count_open_artifact_descriptors(artifact_dir)
    finally:
        if gc_was_enabled:
            gc.enable()

    assert retained_sets
    assert all(memory_map.closed for memory_map in retained_maps)
    assert descriptors_before == descriptors_after == 0


def test_partial_tensor_set_load_closes_memory_maps(tmp_path, monkeypatch):
    artifact_dir = dump_tensor_set(
        tmp_path / "artifact",
        {"first": np.array([1.0]), "second": np.array([2.0])},
    )
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][1]["shape"] = [2]
    manifest_path.write_text(json.dumps(manifest))
    loaded_arrays = []
    original_load = kernel_comparison_module._load_verified_tensor

    def track_load(path, expected_sha256, root=None):
        array = original_load(path, expected_sha256, root)
        loaded_arrays.append(array)
        return array

    monkeypatch.setattr(kernel_comparison_module, "_load_verified_tensor", track_load)
    with pytest.raises(ComparisonContractError, match="metadata mismatch") as error:
        load_tensor_set(artifact_dir)

    memory_maps = [array._mmap for array in loaded_arrays if isinstance(array, np.memmap)]
    traceback_frames = [frame.name for frame in traceback.extract_tb(error.value.__traceback__)]
    assert "load_tensor_set" in traceback_frames
    assert "_load_tensor_entries" in traceback_frames
    if memory_maps:
        assert len(memory_maps) == 2
        assert all(memory_map.closed for memory_map in memory_maps)


def test_compare_artifacts_closes_maps_when_second_artifact_load_fails(tmp_path, monkeypatch):
    reference_dir = dump_tensor_set(tmp_path / "reference", {"y": np.array([1.0])})
    reduced_dir = dump_tensor_set(
        tmp_path / "reduced",
        {"first": np.array([1.0]), "second": np.array([2.0])},
    )
    candidate_dir = dump_tensor_set(tmp_path / "candidate", {"y": np.array([1.0])})
    manifest_path = reduced_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][1]["shape"] = [2]
    manifest_path.write_text(json.dumps(manifest))
    loaded_arrays = []
    original_load = kernel_comparison_module._load_verified_tensor

    def track_load(path, expected_sha256, root=None):
        array = original_load(path, expected_sha256, root)
        loaded_arrays.append(array)
        return array

    monkeypatch.setattr(kernel_comparison_module, "_load_verified_tensor", track_load)
    with pytest.raises(ComparisonContractError, match="metadata mismatch") as error:
        compare_artifacts(
            reference_directory=reference_dir,
            reduced_precision_reference_directory=reduced_dir,
            candidate_directory=candidate_dir,
        )

    memory_maps = [array._mmap for array in loaded_arrays if isinstance(array, np.memmap)]
    traceback_frames = [frame.name for frame in traceback.extract_tb(error.value.__traceback__)]
    assert "compare_artifacts" in traceback_frames
    assert "_load_tensor_entries" in traceback_frames
    if memory_maps:
        assert len(memory_maps) == 3
        assert all(memory_map.closed for memory_map in memory_maps)


def test_load_rejects_unhashable_section_value(tmp_path):
    artifact_dir = dump_tensor_set(tmp_path / "artifact", {"y": np.array([1.0])})
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][0]["section"] = []
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ComparisonContractError, match="invalid artifact tensor entry"):
        load_tensor_set(artifact_dir)


def test_report_path_cannot_overlap_source_artifacts(tmp_path):
    reference_dir = dump_tensor_set(tmp_path / "reference", {"y": np.array([1.0])})
    reduced_dir = dump_tensor_set(tmp_path / "reduced", {"y": np.array([1.1])})
    candidate_dir = dump_tensor_set(tmp_path / "candidate", {"y": np.array([1.05])})

    with pytest.raises(ComparisonContractError, match="outside source artifact"):
        compare_artifacts(
            reference_directory=reference_dir,
            reduced_precision_reference_directory=reduced_dir,
            candidate_directory=candidate_dir,
            report_path=reference_dir / "manifest.json",
        )

    assert json.loads((reference_dir / "manifest.json").read_text())["format"] == "nki_kernel_comparison_tensor_set"


@pytest.mark.parametrize("candidate,expect_error", [([1.05], False), ([1.05, 2.0], True)])
def test_compare_artifacts_closes_loaded_memory_maps(tmp_path, monkeypatch, candidate, expect_error):
    reference_dir = dump_tensor_set(tmp_path / "reference", {"y": np.array([1.0])})
    reduced_dir = dump_tensor_set(tmp_path / "reduced", {"y": np.array([1.1])})
    candidate_dir = dump_tensor_set(tmp_path / "candidate", {"y": np.array(candidate)})
    loaded_sets = []
    original_load = kernel_comparison_module.load_tensor_set

    def track_load(directory):
        loaded = original_load(directory)
        loaded_sets.append(loaded)
        return loaded

    monkeypatch.setattr(kernel_comparison_module, "load_tensor_set", track_load)
    if expect_error:
        with pytest.raises(ComparisonContractError, match="shape mismatch"):
            compare_artifacts(
                reference_directory=reference_dir,
                reduced_precision_reference_directory=reduced_dir,
                candidate_directory=candidate_dir,
            )
    else:
        report = compare_artifacts(
            reference_directory=reference_dir,
            reduced_precision_reference_directory=reduced_dir,
            candidate_directory=candidate_dir,
        )
        assert report.passed

    assert len(loaded_sets) == 3
    memory_maps = [
        output._mmap for loaded in loaded_sets for output in loaded.outputs.values() if isinstance(output, np.memmap)
    ]
    assert not memory_maps or all(memory_map.closed for memory_map in memory_maps)


def test_report_write_does_not_follow_predictable_temporary_symlink(tmp_path):
    reference = {"y": np.array([1.0])}
    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reference,
        candidate=reference,
    )
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    (tmp_path / ".report.json.tmp").symlink_to(victim)

    write_report(tmp_path / "report.json", report)

    assert victim.read_text() == "keep"
    assert json.loads((tmp_path / "report.json").read_text())["passed"] is True


def test_opposite_sign_huge_errors_have_stable_ratio():
    report = compare_tensor_sets(
        reference={"y": np.array([1e308], dtype=np.float64)},
        reduced_precision_reference={"y": np.array([-1e308], dtype=np.float64)},
        candidate={"y": np.array([-1e308], dtype=np.float64)},
    )

    assert report.tensors[0].ratio == pytest.approx(1.0)
    assert report.passed


def test_discrete_reduced_reference_cross_dtype_is_a_contract_error():
    with pytest.raises(ComparisonContractError, match="all tensors to be inexact or all to be discrete"):
        compare_tensor_sets(
            reference={"index": np.array([7], dtype=np.int64)},
            reduced_precision_reference={"index": np.array([np.nan], dtype=np.float64)},
            candidate={"index": np.array([7], dtype=np.int64)},
        )


def test_equal_huge_values_do_not_mask_subnormal_differences():
    maximum = np.finfo(np.float64).max
    minimum = np.nextafter(0.0, 1.0)
    report = compare_tensor_sets(
        reference={"y": np.array([maximum, 0.0], dtype=np.float64)},
        reduced_precision_reference={"y": np.array([maximum, minimum], dtype=np.float64)},
        candidate={"y": np.array([maximum, 2 * minimum], dtype=np.float64)},
    )

    assert report.tensors[0].ratio == pytest.approx(2.0)
    assert not report.passed


def test_report_path_is_pinned_before_artifact_loading(tmp_path, monkeypatch):
    reference_dir = dump_tensor_set(tmp_path / "reference", {"y": np.array([1.0])})
    reduced_dir = dump_tensor_set(tmp_path / "reduced", {"y": np.array([1.1])})
    candidate_dir = dump_tensor_set(tmp_path / "candidate", {"y": np.array([1.05])})
    safe_directory = tmp_path / "safe"
    safe_directory.mkdir()
    report_parent = tmp_path / "report-parent"
    report_parent.symlink_to(safe_directory, target_is_directory=True)

    original_load = kernel_comparison_module.load_tensor_set
    load_count = 0

    def retarget_after_first_load(directory):
        nonlocal load_count
        result = original_load(directory)
        load_count += 1
        if load_count == 1:
            report_parent.unlink()
            report_parent.symlink_to(reference_dir, target_is_directory=True)
        return result

    monkeypatch.setattr(kernel_comparison_module, "load_tensor_set", retarget_after_first_load)
    compare_artifacts(
        reference_directory=reference_dir,
        reduced_precision_reference_directory=reduced_dir,
        candidate_directory=candidate_dir,
        report_path=report_parent / "report.json",
    )

    assert (safe_directory / "report.json").is_file()
    assert json.loads((reference_dir / "manifest.json").read_text())["format"] == "nki_kernel_comparison_tensor_set"


def test_partial_report_write_removes_temporary_file(tmp_path, monkeypatch):
    reference = {"y": np.array([1.0])}
    report = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reference,
        candidate=reference,
    )

    def fail_after_partial_write(_payload, file, **_kwargs):
        file.write("{")
        raise OSError("injected write failure")

    monkeypatch.setattr(kernel_comparison_module.json, "dump", fail_after_partial_write)
    with pytest.raises(OSError, match="injected write failure"):
        write_report(tmp_path / "failed-report.json", report)

    assert list(tmp_path.glob(".failed-report.json.*")) == []


def test_bfloat16_tensors_use_frobenius_ratio():
    report = compare_tensor_sets(
        reference={"y": np.array([0.0], dtype=np.float32)},
        reduced_precision_reference={"y": np.array([1.0], dtype=ml_dtypes.bfloat16)},
        candidate={"y": np.array([0.5], dtype=ml_dtypes.bfloat16)},
    )

    result = report.tensors[0]
    assert result.comparison == "frobenius_ratio"
    assert result.reduced_precision_dtype == "bfloat16"
    assert result.candidate_dtype == "bfloat16"
    assert result.ratio == pytest.approx(0.5)
    assert report.passed


def test_each_output_and_intermediate_gets_an_independent_ratio():
    report = compare_tensor_sets(
        reference=KernelOutputs(
            outputs={"y": np.array([0.0]), "aux": np.array([0.0])},
            intermediates={"activation": np.array([0.0]), "pre_activation": np.array([0.0])},
        ),
        reduced_precision_reference=KernelOutputs(
            outputs={"y": np.array([1.0]), "aux": np.array([1.0])},
            intermediates={"activation": np.array([1.0]), "pre_activation": np.array([1.0])},
        ),
        candidate=KernelOutputs(
            outputs={"y": np.array([0.5]), "aux": np.array([0.25])},
            intermediates={"activation": np.array([2.0]), "pre_activation": np.array([0.75])},
        ),
    )

    results = {result.qualified_name: result for result in report.tensors}
    assert {name: result.ratio for name, result in results.items()} == pytest.approx(
        {
            "outputs/aux": 0.25,
            "outputs/y": 0.5,
            "intermediates/activation": 2.0,
            "intermediates/pre_activation": 0.75,
        }
    )
    assert results["outputs/aux"].passed
    assert results["outputs/y"].passed
    assert not results["intermediates/activation"].passed
    assert results["intermediates/pre_activation"].passed
    assert report.failed_tensors == ("intermediates/activation",)


def test_bfloat16_artifacts_preserve_and_compare_intermediates(tmp_path):
    reference = KernelOutputs(
        outputs={"y": np.array([0.0], dtype=np.float32)},
        intermediates={"activation": np.array([0.0], dtype=np.float32)},
    )
    reduced = KernelOutputs(
        outputs={"y": np.array([1.0], dtype=ml_dtypes.bfloat16)},
        intermediates={"activation": np.array([2.0], dtype=ml_dtypes.bfloat16)},
    )
    candidate = KernelOutputs(
        outputs={"y": np.array([0.5], dtype=ml_dtypes.bfloat16)},
        intermediates={"activation": np.array([1.0], dtype=ml_dtypes.bfloat16)},
    )

    reference_dir = dump_tensor_set(tmp_path / "reference", reference)
    reduced_dir = dump_tensor_set(tmp_path / "reduced", reduced)
    candidate_dir = dump_tensor_set(tmp_path / "candidate", candidate)
    with load_tensor_set(candidate_dir) as loaded_candidate:
        report = compare_artifacts(
            reference_directory=reference_dir,
            reduced_precision_reference_directory=reduced_dir,
            candidate_directory=candidate_dir,
        )

        activation = loaded_candidate.intermediates["activation"]
        assert activation.dtype == np.dtype(ml_dtypes.bfloat16)
        memory_map = kernel_comparison_module._find_memory_map(activation)
        if memory_map is not None:
            assert not memory_map.closed
    if memory_map is not None:
        assert memory_map.closed
    assert {result.qualified_name: result.ratio for result in report.tensors} == pytest.approx(
        {"outputs/y": 0.5, "intermediates/activation": 0.5}
    )
    assert report.passed


def test_output_buffer_wrapper_can_return_named_intermediates():
    def make_runner(delta):
        def kernel(x, *, output, debug_outputs):
            output[:] = x + delta
            debug_outputs["activation"][:] = 2 * (x + delta)

        def run(x):
            output = np.empty_like(x)
            debug_outputs = {"activation": np.empty_like(x)}
            kernel(x, output=output, debug_outputs=debug_outputs)
            return KernelOutputs(outputs={"y": output}, intermediates=debug_outputs)

        return run

    report = compare_implementations(
        reference=make_runner(0.0),
        reduced_precision_reference=make_runner(1.0),
        candidate=make_runner(0.5),
        inputs={"x": np.array([0.0], dtype=np.float32)},
    )

    assert {result.qualified_name: result.ratio for result in report.tensors} == pytest.approx(
        {"outputs/y": 0.5, "intermediates/activation": 0.5}
    )
    assert report.passed


def test_artifact_extension_dtype_cannot_be_relabeled_as_builtin(tmp_path):
    artifact_dir = dump_tensor_set(
        tmp_path / "artifact",
        {"y": np.array([1.0], dtype=ml_dtypes.bfloat16)},
    )
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][0]["dtype"] = "uint16"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ComparisonContractError, match="metadata mismatch"):
        load_tensor_set(artifact_dir)


def test_strict_threshold_uses_extended_ratio_before_reporting_rounding():
    threshold = 1.1
    previous = np.nextafter(threshold, 0.0)
    report = compare_tensor_sets(
        reference={"y": np.array([0.0, 0.0], dtype=np.float64)},
        reduced_precision_reference={"y": np.array([1.0, 1.0], dtype=np.float64)},
        candidate={"y": np.array([threshold, previous], dtype=np.float64)},
    )

    assert report.tensors[0].ratio < threshold
    assert report.passed


def test_equal_longdouble_maximum_does_not_mask_minimum_differences():
    maximum = np.finfo(np.longdouble).max
    minimum = np.nextafter(np.longdouble(0.0), np.longdouble(1.0))
    report = compare_tensor_sets(
        reference={"y": np.array([maximum, 0.0], dtype=np.longdouble)},
        reduced_precision_reference={"y": np.array([maximum, minimum], dtype=np.longdouble)},
        candidate={"y": np.array([maximum, 2 * minimum], dtype=np.longdouble)},
    )

    assert report.tensors[0].ratio == pytest.approx(2.0)
    assert not report.passed


def test_reduced_reference_missing_output_is_a_contract_error():
    with pytest.raises(ComparisonContractError, match=r"reduced_precision_reference outputs.*missing=\['aux'\]"):
        compare_tensor_sets(
            reference={"y": np.array([1.0]), "aux": np.array([2.0])},
            reduced_precision_reference={"y": np.array([1.1])},
            candidate={"y": np.array([1.05]), "aux": np.array([2.1])},
        )


def test_candidate_extra_intermediate_is_a_contract_error():
    with pytest.raises(ComparisonContractError, match=r"candidate intermediates.*extra=\['debug'\]"):
        compare_tensor_sets(
            reference=KernelOutputs(outputs={"y": np.array([1.0])}),
            reduced_precision_reference=KernelOutputs(outputs={"y": np.array([1.1])}),
            candidate=KernelOutputs(
                outputs={"y": np.array([1.05])},
                intermediates={"debug": np.array([2.0])},
            ),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ratio_threshold", 0.0),
        ("ratio_threshold", -1.0),
        ("ratio_threshold", float("nan")),
        ("ratio_threshold", float("inf")),
        ("zero_baseline_tolerance", -1.0),
        ("zero_baseline_tolerance", float("nan")),
        ("zero_baseline_tolerance", float("inf")),
    ],
)
def test_config_rejects_invalid_numeric_policy(field, value):
    with pytest.raises(ValueError, match=field):
        ComparisonConfig(**{field: value})


def test_custom_ratio_threshold_changes_verdict():
    reference, reduced, candidate = _three_runs(candidate_delta=0.15)

    default = compare_tensor_sets(reference=reference, reduced_precision_reference=reduced, candidate=candidate)
    relaxed = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate=candidate,
        config=ComparisonConfig(ratio_threshold=2.0),
    )

    assert default.tensors[0].ratio == pytest.approx(1.5, rel=1e-5)
    assert not default.passed
    assert relaxed.passed
    assert relaxed.tensors[0].threshold == 2.0


def test_zero_baseline_tolerance_routes_small_baseline_through_zero_branch():
    reference = {"y": np.array([1.0], dtype=np.float64)}
    reduced = {"y": np.array([1.0 + 1e-9], dtype=np.float64)}
    config = ComparisonConfig(zero_baseline_tolerance=1e-6)

    matching = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate={"y": np.array([1.0 + 5e-7], dtype=np.float64)},
        config=config,
    )
    mismatching = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate={"y": np.array([1.0 + 1e-3], dtype=np.float64)},
        config=config,
    )
    untolerated = compare_tensor_sets(
        reference=reference,
        reduced_precision_reference=reduced,
        candidate={"y": np.array([1.0 + 5e-7], dtype=np.float64)},
    )

    assert matching.tensors[0].reason == ComparisonReason.ZERO_BASELINE_MATCH
    assert matching.passed
    assert mismatching.tensors[0].reason == ComparisonReason.ZERO_BASELINE_MISMATCH
    assert not mismatching.passed
    assert untolerated.tensors[0].reason == ComparisonReason.RATIO_NOT_BELOW_THRESHOLD


def test_complex_tensors_use_modulus_in_frobenius_ratio():
    report = compare_tensor_sets(
        reference={"z": np.array([0j], dtype=np.complex128)},
        reduced_precision_reference={"z": np.array([1j], dtype=np.complex128)},
        candidate={"z": np.array([0.3 + 0.4j], dtype=np.complex64)},
    )

    assert report.tensors[0].comparison is ComparisonType.FROBENIUS_RATIO
    assert report.tensors[0].ratio == pytest.approx(0.5)
    assert report.passed


def test_bare_tensor_and_sequence_outputs_get_generated_names():
    bare = compare_tensor_sets(
        reference=np.array([1.0]),
        reduced_precision_reference=np.array([1.1]),
        candidate=np.array([1.05]),
    )
    sequence = compare_tensor_sets(
        reference=[np.array([1.0]), np.array([2.0])],
        reduced_precision_reference=(np.array([1.1]), np.array([2.1])),
        candidate=[np.array([1.05]), np.array([2.05])],
    )

    assert [result.name for result in bare.tensors] == ["output"]
    assert [result.name for result in sequence.tensors] == ["output_0", "output_1"]


def test_absolute_error_diagnostics_are_reported():
    report = compare_tensor_sets(
        reference={"y": np.array([0.0, 0.0])},
        reduced_precision_reference={"y": np.array([10.0, 0.0])},
        candidate={"y": np.array([3.0, 4.0])},
    )

    result = report.tensors[0]
    assert result.max_abs_error == 4.0
    assert result.mean_abs_error == 3.5
    assert result.candidate_error == 5.0
    assert report.to_dict()["tensors"][0]["absolute_error"] == {"max": 4.0, "mean": 3.5}


class _NumpyBacked:
    def __init__(self, array):
        self._array = array

    def to_numpy(self):
        return self._array


def test_supports_to_numpy_inputs_are_converted():
    report = compare_tensor_sets(
        reference={"y": _NumpyBacked(np.array([1.0, 2.0], dtype=np.float32))},
        reduced_precision_reference={"y": _NumpyBacked(np.array([1.1, 2.0], dtype=np.float32))},
        candidate={"y": _NumpyBacked(np.array([1.05, 2.0], dtype=np.float32))},
    )

    result = report.tensors[0]
    assert result.shape == (2,)
    assert result.candidate_dtype == "float32"
    assert report.passed


def test_report_summary_and_tensor_fields_serialize():
    report = compare_tensor_sets(
        reference={"a": np.array([1.0, 2.0], dtype=np.float32), "b": np.array([1.0], dtype=np.float32)},
        reduced_precision_reference={
            "a": np.array([1.1, 2.0], dtype=ml_dtypes.bfloat16),
            "b": np.array([1.1], dtype=np.float32),
        },
        candidate={"a": np.array([1.05, 2.0], dtype=np.float32), "b": np.array([2.0], dtype=np.float32)},
    )

    payload = report.to_dict()
    assert payload["summary"] == {
        "tensor_count": 2,
        "failed_tensor_count": 1,
        "failed_tensors": ["outputs/b"],
    }
    tensor = payload["tensors"][0]
    assert tensor["name"] == "a"
    assert tensor["shape"] == [2]
    assert tensor["dtypes"] == {
        "reference": "float32",
        "reduced_precision_reference": "bfloat16",
        "candidate": "float32",
    }
    assert tensor["nonfinite_count"] == {"reference": 0, "reduced_precision_reference": 0, "candidate": 0}


def test_norm_reconstruction_is_exact_for_representable_values():
    report = compare_tensor_sets(
        reference={"y": np.zeros(3)},
        reduced_precision_reference={"y": np.array([0.1, 0.2, 0.3])},
        candidate={"y": np.array([0.1, 0.2, 0.3])},
    )

    sum_squares = sum(Fraction(value) ** 2 for value in (0.1, 0.2, 0.3))
    with localcontext() as context:
        context.prec = 50
        expected = float((Decimal(sum_squares.numerator) / Decimal(sum_squares.denominator)).sqrt())
    # The log-space reconstruction is 1 ULP high for this input.
    assert report.tensors[0].reduced_precision_error == expected


@pytest.mark.parametrize("dump", ["dump_tensor_set", "compare_implementations"])
def test_artifact_path_that_is_a_file_is_rejected(tmp_path, dump):
    target = tmp_path / "artifact"
    target.write_text("not a directory")

    with pytest.raises(FileExistsError, match="not a directory"):
        if dump == "dump_tensor_set":
            dump_tensor_set(target, {"y": np.array([1.0])})
        else:
            compare_implementations(
                reference=lambda: {"y": np.array([1.0])},
                reduced_precision_reference=lambda: {"y": np.array([1.1])},
                candidate=lambda: {"y": np.array([1.05])},
                inputs={},
                artifact_directory=target,
            )


def test_verified_load_rejects_opened_inode_outside_root(tmp_path):
    outside = dump_tensor_set(tmp_path / "outside", {"y": np.array([1.0])})
    outside_file = outside / "tensors" / "00000.npy"
    root = tmp_path / "root"
    root.mkdir()
    # Simulates a directory component swapped for a symlink after the caller's check.
    (root / "tensors").symlink_to(outside / "tensors", target_is_directory=True)
    sha256 = kernel_comparison_module._sha256_file(outside_file)

    with pytest.raises(ComparisonContractError, match="escapes its directory"):
        kernel_comparison_module._load_verified_tensor(root / "tensors" / "00000.npy", sha256, root.resolve())


def test_artifact_extension_dtype_is_trusted_manifest_metadata(tmp_path):
    artifact_dir = dump_tensor_set(
        tmp_path / "artifact",
        {"y": np.array([1.0], dtype=ml_dtypes.float8_e4m3)},
    )
    manifest_path = artifact_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tensors"][0]["dtype"] = "float8_e4m3fn"
    manifest_path.write_text(json.dumps(manifest))

    # Same-size extension relabels are undetectable without an external manifest
    # trust anchor; the documented contract is that the manifest dtype is trusted.
    with load_tensor_set(artifact_dir) as loaded:
        assert loaded.outputs["y"].dtype == np.dtype(ml_dtypes.float8_e4m3fn)


@pytest.mark.parametrize(
    ("baseline", "expected_reason"),
    [
        (1e-6, ComparisonReason.ZERO_BASELINE_MATCH),
        (float(np.nextafter(1e-6, np.inf)), ComparisonReason.WITHIN_THRESHOLD),
    ],
)
def test_zero_baseline_tolerance_boundary_is_inclusive_and_exact(baseline, expected_reason):
    error = np.array([baseline], dtype=np.float64)
    report = compare_tensor_sets(
        reference={"y": np.zeros(1, dtype=np.float64)},
        reduced_precision_reference={"y": error},
        candidate={"y": error},
        config=ComparisonConfig(zero_baseline_tolerance=1e-6),
    )

    assert report.tensors[0].reason == expected_reason


def test_zero_baseline_reported_errors_stay_on_verdict_side_of_tolerance():
    tolerance = 1e-6
    report = compare_tensor_sets(
        reference={"y": np.zeros(2, dtype=np.float64)},
        reduced_precision_reference={"y": np.array([tolerance, 0.0])},
        candidate={"y": np.array([tolerance, 1e-14])},
        config=ComparisonConfig(zero_baseline_tolerance=tolerance),
    )

    result = report.tensors[0]
    assert result.reason == ComparisonReason.ZERO_BASELINE_MISMATCH
    assert result.reduced_precision_error <= tolerance
    assert result.candidate_error > tolerance


def test_ratio_path_reports_baseline_above_tolerance():
    tolerance = 1e-6
    report = compare_tensor_sets(
        reference={"y": np.zeros(2, dtype=np.float64)},
        reduced_precision_reference={"y": np.array([tolerance, 1e-14])},
        candidate={"y": np.array([tolerance, 1e-14])},
        config=ComparisonConfig(zero_baseline_tolerance=tolerance),
    )

    result = report.tensors[0]
    assert result.reason == ComparisonReason.WITHIN_THRESHOLD
    assert result.reduced_precision_error > tolerance


def test_extended_precision_overflow_does_not_raise_with_tolerance():
    huge = np.full(2, np.finfo(np.longdouble).max, dtype=np.longdouble)
    with np.errstate(all="raise"):
        report = compare_tensor_sets(
            reference={"y": np.zeros(2, dtype=np.longdouble)},
            reduced_precision_reference={"y": huge},
            candidate={"y": huge},
            config=ComparisonConfig(zero_baseline_tolerance=1e-6),
        )

    assert report.tensors[0].reason == ComparisonReason.WITHIN_THRESHOLD
    assert report.tensors[0].reduced_precision_error == float("inf")


def test_baseline_below_float64_range_is_reported_nonzero_on_ratio_path():
    tiny = np.array([np.finfo(np.longdouble).smallest_subnormal], dtype=np.longdouble)
    report = compare_tensor_sets(
        reference={"y": np.zeros(1, dtype=np.longdouble)},
        reduced_precision_reference={"y": tiny},
        candidate={"y": tiny},
    )

    result = report.tensors[0]
    assert result.reason == ComparisonReason.WITHIN_THRESHOLD
    assert result.reduced_precision_error > 0.0


def test_extended_ratio_overflow_falls_back_without_floating_point_errors():
    info = np.finfo(np.longdouble)
    with np.errstate(all="raise"):
        report = compare_tensor_sets(
            reference={"y": np.zeros(1, dtype=np.longdouble)},
            reduced_precision_reference={"y": np.array([info.smallest_subnormal], dtype=np.longdouble)},
            candidate={"y": np.array([info.max], dtype=np.longdouble)},
        )

    assert report.tensors[0].reason == ComparisonReason.RATIO_NOT_BELOW_THRESHOLD


def test_ordinary_comparison_succeeds_with_floating_point_errors_raised():
    reference, reduced, candidate = _three_runs(candidate_delta=0.05)
    with np.errstate(all="raise"):
        report = compare_tensor_sets(reference=reference, reduced_precision_reference=reduced, candidate=candidate)

    assert report.passed


def test_nonzero_candidate_error_below_float64_range_is_reported_nonzero():
    tiny = np.finfo(np.longdouble).smallest_subnormal
    report = compare_tensor_sets(
        reference={"y": np.zeros(1, dtype=np.longdouble)},
        reduced_precision_reference={"y": np.array([tiny], dtype=np.longdouble)},
        candidate={"y": np.array([2 * tiny], dtype=np.longdouble)},
    )

    result = report.tensors[0]
    assert result.reason == ComparisonReason.RATIO_NOT_BELOW_THRESHOLD
    assert result.candidate_error > 0.0
    assert result.reduced_precision_error > 0.0


def test_scaled_accumulation_underflow_is_benign_with_floating_point_errors_raised():
    info = np.finfo(np.longdouble)
    values = np.array([info.max, info.smallest_subnormal], dtype=np.longdouble)
    with np.errstate(all="raise"):
        report = compare_tensor_sets(
            reference={"y": np.zeros(2, dtype=np.longdouble)},
            reduced_precision_reference={"y": values},
            candidate={"y": values},
        )

    assert report.tensors[0].reason == ComparisonReason.WITHIN_THRESHOLD


def test_complex_modulus_overflow_is_scaled_by_component_magnitude():
    big = np.finfo(np.longdouble).max
    with np.errstate(all="raise"):
        report = compare_tensor_sets(
            reference={"z": np.zeros(1, dtype=np.clongdouble)},
            reduced_precision_reference={"z": np.array([complex(1.0, 0.0)], dtype=np.clongdouble)},
            candidate={"z": np.array([big + 1j * big], dtype=np.clongdouble)},
        )

    result = report.tensors[0]
    assert result.reason == ComparisonReason.RATIO_NOT_BELOW_THRESHOLD
    assert not report.passed


def test_log_ratio_underflow_is_benign_with_floating_point_errors_raised():
    info = np.finfo(np.longdouble)
    with np.errstate(all="raise"):
        report = compare_tensor_sets(
            reference={"y": np.zeros(1, dtype=np.longdouble)},
            reduced_precision_reference={"y": np.array([info.max], dtype=np.longdouble)},
            candidate={"y": np.array([info.smallest_subnormal], dtype=np.longdouble)},
        )

    assert report.tensors[0].ratio == 0.0
    assert report.passed
