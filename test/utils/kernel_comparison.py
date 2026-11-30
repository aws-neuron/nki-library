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
"""Compare NKI implementations against a precision-derived reference baseline.

The primary metric is::

    ||candidate - fp32_reference||_F
    --------------------------------
    ||reduced_precision_reference - fp32_reference||_F

Each floating or complex candidate tensor passes when its finite ratio is
strictly below ``1.1``. Integer and Boolean tensors must match exactly.
Implementations may expose final outputs and intermediate tensors in one
contract, or dump each run independently for later comparison.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Generic, Protocol, Self, TypeAlias, TypedDict, TypeVar, cast, runtime_checkable

import ml_dtypes
import numpy as np
import numpy.typing as npt

DEFAULT_FROBENIUS_RATIO_THRESHOLD = 1.1
DEFAULT_ZERO_BASELINE_TOLERANCE = 0.0
_ARTIFACT_SCHEMA_VERSION = 1
_ARTIFACT_FORMAT = "nki_kernel_comparison_tensor_set"
_REPORT_SCHEMA_VERSION = 1
_CHUNK_ELEMENTS = 1024 * 1024
# NumPy dtype kind for raw-byte (void) dtypes. Most ml_dtypes types, such as bfloat16 and
# float8_e4m3fn, report this kind, and np.save/np.load round-trips them as plain |V1/|V2.
_VOID_DTYPE_KIND = "V"

Array = npt.NDArray[Any]
PathLike = str | os.PathLike[str]


@runtime_checkable
class SupportsToNumpy(Protocol):
    """A tensor-like value that can expose a NumPy array."""

    def to_numpy(self) -> Array: ...


TensorValue: TypeAlias = npt.ArrayLike | SupportsToNumpy
TensorMapping: TypeAlias = Mapping[str, TensorValue]
TensorT_co = TypeVar("TensorT_co", bound=TensorValue, covariant=True)


class ComparisonContractError(ValueError):
    """Raised when compared implementations do not expose the same tensor contract."""


@dataclass(frozen=True)
class KernelOutputs(Generic[TensorT_co]):
    """Named final outputs and optional intermediate tensors from one run.

    Plain mappings returned by an implementation are treated as final outputs.
    A single tensor is assigned the name ``output`` and a sequence is assigned
    ``output_0``, ``output_1``, and so on.
    """

    outputs: Mapping[str, TensorT_co]
    intermediates: Mapping[str, TensorT_co] = field(default_factory=dict)

    def close(self) -> None:
        """Close all memory maps reachable from this tensor set."""
        _close_memory_maps(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()


class TensorSection(StrEnum):
    OUTPUTS = "outputs"
    INTERMEDIATES = "intermediates"


class RunRole(StrEnum):
    REFERENCE = "reference"
    REDUCED_PRECISION_REFERENCE = "reduced_precision_reference"
    CANDIDATE = "candidate"


class ComparisonType(StrEnum):
    """Comparison policy for each tensor in a tensor set."""

    DTYPE_AWARE = "dtype_aware"
    FROBENIUS_RATIO = "frobenius_ratio"
    EXACT = "exact"


class ComparisonReason(StrEnum):
    NON_FINITE_VALUES = "non_finite_values"
    EXACT_MISMATCH = "exact_mismatch"
    EXACT_MATCH = "exact_match"
    ZERO_BASELINE_MATCH = "zero_baseline_match"
    ZERO_BASELINE_MISMATCH = "zero_baseline_mismatch"
    WITHIN_THRESHOLD = "within_threshold"
    RATIO_NOT_BELOW_THRESHOLD = "ratio_not_below_threshold"


@dataclass(frozen=True)
class ComparisonConfig:
    """Numerical policy for a kernel comparison."""

    ratio_threshold: float = DEFAULT_FROBENIUS_RATIO_THRESHOLD
    zero_baseline_tolerance: float = DEFAULT_ZERO_BASELINE_TOLERANCE
    comparison_type: ComparisonType = ComparisonType.DTYPE_AWARE

    def __post_init__(self) -> None:
        if not isinstance(self.comparison_type, ComparisonType):
            raise TypeError("comparison_type must be a ComparisonType")
        if not math.isfinite(self.ratio_threshold) or self.ratio_threshold <= 0:
            raise ValueError("ratio_threshold must be finite and greater than zero")
        if not math.isfinite(self.zero_baseline_tolerance) or self.zero_baseline_tolerance < 0:
            raise ValueError("zero_baseline_tolerance must be finite and non-negative")


class _DtypePayload(TypedDict):
    reference: str
    reduced_precision_reference: str
    candidate: str


class _FrobeniusPayload(TypedDict):
    candidate_error: float | None
    reduced_precision_error: float | None
    ratio: float | None
    threshold: float


class _AbsoluteErrorPayload(TypedDict):
    max: float | None
    mean: float | None


class _NonfinitePayload(TypedDict):
    reference: int
    reduced_precision_reference: int
    candidate: int


class _TensorComparisonPayload(TypedDict):
    section: str
    name: str
    qualified_name: str
    shape: list[int]
    comparison: str
    dtypes: _DtypePayload
    frobenius: _FrobeniusPayload
    absolute_error: _AbsoluteErrorPayload
    nonfinite_count: _NonfinitePayload
    passed: bool
    reason: str


class _ComparisonConfigPayload(TypedDict):
    ratio_threshold: float
    zero_baseline_tolerance: float
    comparison_type: str


class _ComparisonSummaryPayload(TypedDict):
    tensor_count: int
    failed_tensor_count: int
    failed_tensors: list[str]


class _ComparisonReportPayload(TypedDict):
    schema_version: int
    metric: str
    formula: str
    comparison: str
    config: _ComparisonConfigPayload
    passed: bool
    summary: _ComparisonSummaryPayload
    tensors: list[_TensorComparisonPayload]


@dataclass(frozen=True)
class TensorComparison:
    """Comparison result for one named output or intermediate tensor."""

    section: TensorSection
    name: str
    shape: tuple[int, ...]
    reference_dtype: str
    reduced_precision_dtype: str
    candidate_dtype: str
    comparison: ComparisonType
    candidate_error: float
    reduced_precision_error: float
    ratio: float
    threshold: float
    max_abs_error: float
    mean_abs_error: float
    reference_nonfinite_count: int
    reduced_precision_nonfinite_count: int
    candidate_nonfinite_count: int
    passed: bool
    reason: ComparisonReason

    def __post_init__(self) -> None:
        if isinstance(self.section, str) and not isinstance(self.section, TensorSection):
            object.__setattr__(self, "section", TensorSection(self.section))
        if isinstance(self.comparison, str) and not isinstance(self.comparison, ComparisonType):
            object.__setattr__(self, "comparison", ComparisonType(self.comparison))
        if isinstance(self.reason, str) and not isinstance(self.reason, ComparisonReason):
            object.__setattr__(self, "reason", ComparisonReason(self.reason))

    @property
    def qualified_name(self) -> str:
        return f"{self.section}/{self.name}"

    def to_dict(self) -> _TensorComparisonPayload:
        """Return a strict-JSON-compatible representation."""
        return {
            "section": self.section.value,
            "name": self.name,
            "qualified_name": self.qualified_name,
            "shape": list(self.shape),
            "comparison": self.comparison.value,
            "dtypes": {
                "reference": self.reference_dtype,
                "reduced_precision_reference": self.reduced_precision_dtype,
                "candidate": self.candidate_dtype,
            },
            "frobenius": {
                "candidate_error": _finite_or_none(self.candidate_error),
                "reduced_precision_error": _finite_or_none(self.reduced_precision_error),
                "ratio": _finite_or_none(self.ratio),
                "threshold": self.threshold,
            },
            "absolute_error": {
                "max": _finite_or_none(self.max_abs_error),
                "mean": _finite_or_none(self.mean_abs_error),
            },
            "nonfinite_count": {
                "reference": self.reference_nonfinite_count,
                "reduced_precision_reference": self.reduced_precision_nonfinite_count,
                "candidate": self.candidate_nonfinite_count,
            },
            "passed": self.passed,
            "reason": self.reason.value,
        }


@dataclass(frozen=True)
class ComparisonReport:
    """Structured result for all outputs and intermediates in a comparison."""

    config: ComparisonConfig
    tensors: tuple[TensorComparison, ...]

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.tensors)

    @property
    def failed_tensors(self) -> tuple[str, ...]:
        return tuple(result.qualified_name for result in self.tensors if not result.passed)

    def to_dict(self) -> _ComparisonReportPayload:
        """Return the complete strict-JSON-compatible API contract."""
        return {
            "schema_version": _REPORT_SCHEMA_VERSION,
            "metric": "per_tensor_comparison",
            "formula": "see tensors[].comparison and tensors[].frobenius",
            "comparison": self.config.comparison_type.value,
            "config": {
                "ratio_threshold": self.config.ratio_threshold,
                "zero_baseline_tolerance": self.config.zero_baseline_tolerance,
                "comparison_type": self.config.comparison_type.value,
            },
            "passed": self.passed,
            "summary": {
                "tensor_count": len(self.tensors),
                "failed_tensor_count": len(self.failed_tensors),
                "failed_tensors": list(self.failed_tensors),
            },
            "tensors": [result.to_dict() for result in self.tensors],
        }

    def assert_passed(self) -> None:
        """Raise an actionable assertion when any tensor fails."""
        if self.passed:
            return
        failures = []
        for result in self.tensors:
            if result.passed:
                continue
            ratio = f"{result.ratio:.6g}" if math.isfinite(result.ratio) else "non-finite"
            failures.append(f"{result.qualified_name}: {result.reason} (ratio={ratio})")
        raise AssertionError("Kernel comparison failed: " + "; ".join(failures))


@dataclass(frozen=True)
class LoadedTensorSet(KernelOutputs[Array]):
    owns_memory_maps: bool = False

    @property
    def sections(self) -> tuple[tuple[TensorSection, Mapping[str, Array]], ...]:
        return (
            (TensorSection.OUTPUTS, self.outputs),
            (TensorSection.INTERMEDIATES, self.intermediates),
        )

    def close(self) -> None:
        """Close memory maps owned by a loaded artifact tensor set."""
        if self.owns_memory_maps:
            _close_memory_maps(self)


TensorSetInput: TypeAlias = KernelOutputs[TensorValue] | TensorMapping | Sequence[TensorValue] | TensorValue
Implementation: TypeAlias = Callable[..., TensorSetInput]


@dataclass(frozen=True)
class _ComparisonSection:
    section: TensorSection
    reference: Mapping[str, Array]
    reduced_precision_reference: Mapping[str, Array]
    candidate: Mapping[str, Array]


@dataclass(frozen=True)
class _ComparisonRuns:
    reference: LoadedTensorSet
    reduced_precision_reference: LoadedTensorSet
    candidate: LoadedTensorSet

    @property
    def sections(self) -> tuple[_ComparisonSection, _ComparisonSection]:
        return (
            _ComparisonSection(
                section=TensorSection.OUTPUTS,
                reference=self.reference.outputs,
                reduced_precision_reference=self.reduced_precision_reference.outputs,
                candidate=self.candidate.outputs,
            ),
            _ComparisonSection(
                section=TensorSection.INTERMEDIATES,
                reference=self.reference.intermediates,
                reduced_precision_reference=self.reduced_precision_reference.intermediates,
                candidate=self.candidate.intermediates,
            ),
        )


def compare_tensor_sets(
    *,
    reference: TensorSetInput,
    reduced_precision_reference: TensorSetInput,
    candidate: TensorSetInput,
    config: ComparisonConfig | None = None,
) -> ComparisonReport:
    """Compare already-materialized outputs from three equivalent runs.

    Args:
        reference: FP32 (or otherwise high-precision) reference outputs.
        reduced_precision_reference: The same reference computation using the
            precision policy expected from the candidate.
        candidate: NKI or other implementation outputs.
        config: Optional comparison policy.

    Returns:
        A report containing metrics and verdicts for every named final and
        intermediate tensor.

    Raises:
        ComparisonContractError: Tensor names or shapes differ between runs.
        TypeError: A tensor cannot be converted to a numeric NumPy array.
    """
    comparison_config = config or ComparisonConfig()
    runs = _ComparisonRuns(
        reference=normalize_outputs(reference),
        reduced_precision_reference=normalize_outputs(reduced_precision_reference),
        candidate=normalize_outputs(candidate),
    )
    _validate_contract(runs)
    results = []
    for section in runs.sections:
        for name in sorted(section.reference):
            results.append(
                _compare_tensor(
                    section=section.section,
                    name=name,
                    reference=section.reference[name],
                    reduced_precision_reference=section.reduced_precision_reference[name],
                    candidate=section.candidate[name],
                    config=comparison_config,
                )
            )
    return ComparisonReport(config=comparison_config, tensors=tuple(results))


def compare_implementations(
    *,
    reference: Implementation,
    reduced_precision_reference: Implementation,
    candidate: Implementation,
    inputs: Mapping[str, object],
    config: ComparisonConfig | None = None,
    copy_inputs: bool = True,
    artifact_directory: PathLike | None = None,
) -> ComparisonReport:
    """Run three implementations with equivalent inputs and compare their tensors.

    Implementations are called with ``implementation(**inputs)``. By default,
    each receives a deep copy so in-place mutation cannot influence later runs.
    Bind positional or implementation-specific configuration with
    ``functools.partial``.

    When ``artifact_directory`` is provided, all three tensor sets and the JSON
    report are written there in the same format accepted by
    :func:`compare_artifacts`.
    """
    implementations: tuple[tuple[RunRole, Implementation], ...] = (
        (RunRole.REFERENCE, reference),
        (RunRole.REDUCED_PRECISION_REFERENCE, reduced_precision_reference),
        (RunRole.CANDIDATE, candidate),
    )
    if artifact_directory is not None:
        root = Path(artifact_directory)
        _require_empty_directory(root)
        root.mkdir(parents=True, exist_ok=True)
        for run_role, implementation in implementations:
            with _run_implementation(implementation, inputs, copy_inputs) as outputs:
                dump_tensor_set(root / run_role.value, outputs)
        return compare_artifacts(
            reference_directory=root / RunRole.REFERENCE.value,
            reduced_precision_reference_directory=root / RunRole.REDUCED_PRECISION_REFERENCE.value,
            candidate_directory=root / RunRole.CANDIDATE.value,
            config=config,
            report_path=root / "comparison_report.json",
        )

    with ExitStack() as implementation_stack:
        runs = _ComparisonRuns(
            reference=implementation_stack.enter_context(_run_implementation(reference, inputs, copy_inputs)),
            reduced_precision_reference=implementation_stack.enter_context(
                _run_implementation(reduced_precision_reference, inputs, copy_inputs)
            ),
            candidate=implementation_stack.enter_context(_run_implementation(candidate, inputs, copy_inputs)),
        )
        return compare_tensor_sets(
            reference=runs.reference,
            reduced_precision_reference=runs.reduced_precision_reference,
            candidate=runs.candidate,
            config=config,
        )


def normalize_outputs(value: TensorSetInput) -> LoadedTensorSet:
    """Normalize supported forms; preserve ownership only for LoadedTensorSet."""
    if isinstance(value, LoadedTensorSet):
        return value
    if isinstance(value, KernelOutputs):
        outputs = value
    elif isinstance(value, Mapping):
        outputs = KernelOutputs(outputs=cast(TensorMapping, value))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, np.ndarray)):
        outputs = KernelOutputs(outputs={f"output_{index}": tensor for index, tensor in enumerate(value)})
    else:
        outputs = KernelOutputs(outputs={"output": value})

    return LoadedTensorSet(
        outputs=_normalize_section(TensorSection.OUTPUTS, outputs.outputs),
        intermediates=_normalize_section(TensorSection.INTERMEDIATES, outputs.intermediates),
    )


class _ArtifactTensorPayload(TypedDict):
    section: str
    name: str
    file: str
    shape: list[int]
    dtype: str
    sha256: str


class _ArtifactManifestPayload(TypedDict):
    schema_version: int
    format: str
    tensors: list[_ArtifactTensorPayload]


@dataclass(frozen=True)
class _ArtifactTensorEntry:
    section: TensorSection
    name: str
    file: Path
    shape: tuple[int, ...]
    dtype: str
    sha256: str

    @classmethod
    def from_json(cls, payload: object) -> _ArtifactTensorEntry:
        if not isinstance(payload, dict):
            raise ComparisonContractError("artifact tensor entries must be objects")
        section = payload.get("section")
        name = payload.get("name")
        file = payload.get("file")
        shape = payload.get("shape")
        dtype = payload.get("dtype")
        sha256 = payload.get("sha256")
        try:
            typed_section = TensorSection(section) if isinstance(section, str) else None
        except ValueError:
            typed_section = None
        if (
            typed_section is None
            or not isinstance(name, str)
            or not name
            or not isinstance(file, str)
            or not file
            or "\x00" in file
            or Path(file).is_absolute()
            or Path(file) == Path(".")
            or not isinstance(shape, list)
            or not all(type(dimension) is int and dimension >= 0 for dimension in shape)
            or not isinstance(dtype, str)
            or not isinstance(sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
        ):
            raise ComparisonContractError(f"invalid artifact tensor entry: {payload!r}")
        try:
            parsed_dtype = np.dtype(dtype)
        except (TypeError, ValueError) as error:
            raise ComparisonContractError(f"invalid artifact tensor dtype: {dtype!r}") from error
        if not _is_numeric_dtype(parsed_dtype):
            raise ComparisonContractError(f"artifact tensor dtype must be numeric: {dtype!r}")
        typed_dtype = str(parsed_dtype)
        return cls(
            section=typed_section,
            name=name,
            file=Path(file),
            shape=tuple(shape),
            dtype=typed_dtype,
            sha256=sha256,
        )

    def to_json(self) -> _ArtifactTensorPayload:
        return {
            "section": self.section.value,
            "name": self.name,
            "file": self.file.as_posix(),
            "shape": list(self.shape),
            "dtype": self.dtype,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class _ArtifactManifest:
    tensors: tuple[_ArtifactTensorEntry, ...]

    @classmethod
    def from_json(cls, payload: object) -> _ArtifactManifest:
        if not isinstance(payload, dict):
            raise ComparisonContractError("artifact manifest must be a JSON object")
        if payload.get("format") != _ARTIFACT_FORMAT:
            raise ComparisonContractError(f"unsupported artifact format: {payload.get('format')!r}")
        schema_version = payload.get("schema_version")
        if type(schema_version) is not int or schema_version != _ARTIFACT_SCHEMA_VERSION:
            raise ComparisonContractError(
                f"unsupported artifact schema version {schema_version!r}; expected {_ARTIFACT_SCHEMA_VERSION}"
            )
        tensors = payload.get("tensors")
        if not isinstance(tensors, list):
            raise ComparisonContractError("artifact manifest field 'tensors' must be a list")
        return cls(tensors=tuple(_ArtifactTensorEntry.from_json(tensor) for tensor in tensors))

    def to_json(self) -> _ArtifactManifestPayload:
        return {
            "schema_version": _ARTIFACT_SCHEMA_VERSION,
            "format": _ARTIFACT_FORMAT,
            "tensors": [tensor.to_json() for tensor in self.tensors],
        }


def _require_empty_directory(root: Path) -> None:
    if root.exists() and not root.is_dir():
        raise FileExistsError(f"artifact path is not a directory: {root}")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"artifact directory is not empty: {root}")


def dump_tensor_set(directory: PathLike, tensors: TensorSetInput) -> Path:
    """Dump one run's outputs to a portable, pickle-free artifact directory."""
    normalized = normalize_outputs(tensors)
    root = Path(directory)
    _require_empty_directory(root)
    root.mkdir(parents=True, exist_ok=True)
    tensor_root = root / "tensors"
    tensor_root.mkdir()

    entries: list[_ArtifactTensorEntry] = []
    index = 0
    for section, section_tensors in normalized.sections:
        for name in sorted(section_tensors):
            array = section_tensors[name]
            relative_file = Path("tensors") / f"{index:05d}.npy"
            tensor_path = root / relative_file
            np.save(tensor_path, array, allow_pickle=False)
            entries.append(
                _ArtifactTensorEntry(
                    section=section,
                    name=name,
                    file=relative_file,
                    shape=array.shape,
                    dtype=str(array.dtype),
                    sha256=_sha256_file(tensor_path),
                )
            )
            index += 1

    manifest = _ArtifactManifest(tensors=tuple(entries))
    _write_json(root / "manifest.json", manifest.to_json())
    return root


def load_tensor_set(directory: PathLike) -> LoadedTensorSet:
    """Load and validate an artifact created by :func:`dump_tensor_set`.

    Where descriptor-backed loading is available, returned tensors are
    memory-mapped. Call ``close()`` when finished or use the result as a context
    manager to release file descriptors promptly. On other platforms, loading
    falls back to ordinary arrays and ``close()`` is a no-op.
    """
    root = Path(directory)
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ComparisonContractError(f"cannot read artifact manifest {manifest_path}: {error}") from error

    manifest = _ArtifactManifest.from_json(manifest)
    return _load_tensor_entries(root, manifest.tensors)


def _load_tensor_entries(root: Path, entries: tuple[_ArtifactTensorEntry, ...]) -> LoadedTensorSet:
    root_resolved = root.resolve()
    sections: dict[TensorSection, dict[str, Array]] = {
        TensorSection.OUTPUTS: {},
        TensorSection.INTERMEDIATES: {},
    }
    with ExitStack() as loading_stack:
        for entry in entries:
            if entry.name in sections[entry.section]:
                raise ComparisonContractError(f"duplicate artifact tensor name: {entry.section}/{entry.name}")

            try:
                tensor_path = (root / entry.file).resolve()
            except (OSError, ValueError) as error:
                raise ComparisonContractError(f"invalid artifact tensor path: {entry.file}") from error
            if root_resolved not in tensor_path.parents:
                raise ComparisonContractError(f"artifact tensor path escapes its directory: {entry.file}")
            try:
                array = _load_verified_tensor(tensor_path, entry.sha256, root_resolved)
                loading_stack.callback(_close_memory_map, array)
                array = _restore_registered_dtype(array, entry.dtype)
            except ComparisonContractError:
                raise
            except (OSError, TypeError, ValueError) as error:
                raise ComparisonContractError(
                    f"cannot load artifact tensor {entry.section}/{entry.name}: {error}"
                ) from error

            if array.shape != entry.shape or str(array.dtype) != entry.dtype:
                raise ComparisonContractError(
                    f"artifact metadata mismatch for {entry.section}/{entry.name}: "
                    f"loaded shape={array.shape}, dtype={array.dtype}; "
                    f"manifest shape={entry.shape}, dtype={entry.dtype}"
                )
            sections[entry.section][entry.name] = array

        outputs = LoadedTensorSet(
            outputs=sections[TensorSection.OUTPUTS],
            intermediates=sections[TensorSection.INTERMEDIATES],
            owns_memory_maps=True,
        )
        loading_stack.pop_all()
        return outputs


def compare_artifacts(
    *,
    reference_directory: PathLike,
    reduced_precision_reference_directory: PathLike,
    candidate_directory: PathLike,
    config: ComparisonConfig | None = None,
    report_path: PathLike | None = None,
) -> ComparisonReport:
    """Load three independently produced tensor artifacts and compare them."""
    artifact_directories = (
        Path(reference_directory),
        Path(reduced_precision_reference_directory),
        Path(candidate_directory),
    )
    resolved_report = None
    if report_path is not None:
        resolved_report = Path(report_path).resolve()
        for artifact_directory in artifact_directories:
            resolved_artifact = artifact_directory.resolve()
            if resolved_report == resolved_artifact or resolved_artifact in resolved_report.parents:
                raise ComparisonContractError(f"report path must be outside source artifact directories: {report_path}")
    with ExitStack() as artifact_stack:
        reference = artifact_stack.enter_context(load_tensor_set(reference_directory))
        reduced_precision_reference = artifact_stack.enter_context(
            load_tensor_set(reduced_precision_reference_directory)
        )
        candidate = artifact_stack.enter_context(load_tensor_set(candidate_directory))
        report = compare_tensor_sets(
            reference=reference,
            reduced_precision_reference=reduced_precision_reference,
            candidate=candidate,
            config=config,
        )
    if resolved_report is not None:
        write_report(resolved_report, report)
    return report


def write_report(path: PathLike, report: ComparisonReport) -> Path:
    """Write a comparison report as strict JSON (never NaN or Infinity)."""
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(report_path, report.to_dict())
    return report_path


def _run_implementation(
    implementation: Implementation, inputs: Mapping[str, object], copy_inputs: bool
) -> LoadedTensorSet:
    run_inputs = deepcopy(dict(inputs)) if copy_inputs else dict(inputs)
    return normalize_outputs(implementation(**run_inputs))


def _normalize_section(section: TensorSection, tensors: TensorMapping) -> dict[str, Array]:
    if not isinstance(tensors, Mapping):
        raise TypeError(f"{section} must be a mapping of tensor name to value")
    normalized = {}
    for name, value in tensors.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"{section} tensor names must be non-empty strings")
        normalized[name] = _as_numeric_array(value, f"{section}/{name}")
    return normalized


def _as_numeric_array(value: TensorValue, label: str) -> Array:
    if isinstance(value, SupportsToNumpy):
        value = value.to_numpy()
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} is not NumPy-compatible; convert it to a numeric NumPy array: {error}") from error
    if array.dtype.hasobject or not _is_numeric_dtype(array.dtype):
        raise TypeError(f"{label} must have a numeric dtype, got {array.dtype}")
    return array


def _is_numeric_dtype(dtype: np.dtype[Any]) -> bool:
    return (
        np.issubdtype(dtype, np.number)
        or np.issubdtype(dtype, np.bool_)
        or _supports_dtype_info(ml_dtypes.finfo, dtype)
        or _supports_dtype_info(ml_dtypes.iinfo, dtype)
    )


def _is_inexact_dtype(dtype: np.dtype[Any]) -> bool:
    return np.issubdtype(dtype, np.inexact) or _supports_dtype_info(ml_dtypes.finfo, dtype)


def _supports_dtype_info(info: Callable[[Any], Any], dtype: np.dtype[Any]) -> bool:
    try:
        info(dtype)
    except (TypeError, ValueError):
        return False
    return True


def _restore_registered_dtype(array: Array, expected_dtype_name: str) -> Array:
    expected_dtype = np.dtype(expected_dtype_name)
    if array.dtype == expected_dtype:
        return array
    if (
        array.dtype.kind == _VOID_DTYPE_KIND
        and expected_dtype.kind == _VOID_DTYPE_KIND
        and array.dtype.itemsize == expected_dtype.itemsize
        and _is_numeric_dtype(expected_dtype)
    ):
        return array.view(expected_dtype)
    return array


def _validate_contract(runs: _ComparisonRuns) -> None:
    tensor_count = len(runs.reference.outputs) + len(runs.reference.intermediates)
    if tensor_count == 0:
        raise ComparisonContractError("comparison contract must contain at least one output or intermediate tensor")
    for section in runs.sections:
        expected_names = set(section.reference)
        actual_runs = (
            (RunRole.REDUCED_PRECISION_REFERENCE, section.reduced_precision_reference),
            (RunRole.CANDIDATE, section.candidate),
        )
        for run_role, actual_tensors in actual_runs:
            actual_names = set(actual_tensors)
            if actual_names != expected_names:
                missing = sorted(expected_names - actual_names)
                extra = sorted(actual_names - expected_names)
                raise ComparisonContractError(
                    f"{run_role.value} {section.section.value} do not match reference; missing={missing}, extra={extra}"
                )

        for name in sorted(expected_names):
            shapes = {
                RunRole.REFERENCE.value: section.reference[name].shape,
                RunRole.REDUCED_PRECISION_REFERENCE.value: section.reduced_precision_reference[name].shape,
                RunRole.CANDIDATE.value: section.candidate[name].shape,
            }
            if len(set(shapes.values())) != 1:
                raise ComparisonContractError(f"shape mismatch for {section.section.value}/{name}: {shapes}")


def _resolve_comparison_type(arrays: tuple[Array, Array, Array], requested: ComparisonType) -> ComparisonType:
    inexact_dtypes = tuple(_is_inexact_dtype(array.dtype) for array in arrays)
    if requested is ComparisonType.FROBENIUS_RATIO:
        if not all(inexact_dtypes):
            dtypes = tuple(str(array.dtype) for array in arrays)
            raise ComparisonContractError(
                f"frobenius_ratio requires three floating or complex tensors, got dtypes={dtypes}"
            )
        return requested
    if requested is ComparisonType.EXACT:
        dtypes = {array.dtype for array in arrays}
        if len(dtypes) != 1:
            raise ComparisonContractError(f"exact comparison requires matching dtypes, got {sorted(map(str, dtypes))}")
        return requested
    if all(inexact_dtypes):
        return ComparisonType.FROBENIUS_RATIO
    if any(inexact_dtypes):
        dtypes = tuple(str(array.dtype) for array in arrays)
        raise ComparisonContractError(
            f"dtype_aware comparison requires all tensors to be inexact or all to be discrete, got {dtypes}"
        )
    dtypes = {array.dtype for array in arrays}
    if len(dtypes) != 1:
        raise ComparisonContractError(
            f"dtype_aware exact comparison requires matching dtypes, got {sorted(map(str, dtypes))}"
        )
    return ComparisonType.EXACT


def _compare_tensor(
    *,
    section: TensorSection,
    name: str,
    reference: Array,
    reduced_precision_reference: Array,
    candidate: Array,
    config: ComparisonConfig,
) -> TensorComparison:
    arrays = (reference, reduced_precision_reference, candidate)
    # Any NaN/inf in any run fails the tensor (NON_FINITE_VALUES), even at matching positions,
    # because inf - inf = nan leaves the error undefined. A mostly-inf reference therefore
    # cannot pass against a finite candidate on its agreeing finite entries.
    reference_nonfinite, reduced_precision_nonfinite, candidate_nonfinite = (
        _count_nonfinite(array) for array in arrays
    )
    comparison = _resolve_comparison_type(arrays, config.comparison_type)
    use_frobenius_ratio = comparison is ComparisonType.FROBENIUS_RATIO

    if not use_frobenius_ratio:
        candidate_mismatches = _count_mismatches(candidate, reference)
        reduced_precision_mismatches = _count_mismatches(reduced_precision_reference, reference)
        all_finite = reference_nonfinite == reduced_precision_nonfinite == candidate_nonfinite == 0
        passed = all_finite and candidate_mismatches == 0 and reduced_precision_mismatches == 0
        candidate_error = float(candidate_mismatches)
        reduced_precision_error = float(reduced_precision_mismatches)
        ratio = 0.0 if passed else float("inf")
        max_abs_error = 0.0 if passed else float("inf")
        mean_abs_error = 0.0 if passed else float("inf")
        if not all_finite:
            reason = ComparisonReason.NON_FINITE_VALUES
        elif candidate_mismatches or reduced_precision_mismatches:
            reason = ComparisonReason.EXACT_MISMATCH
        else:
            reason = ComparisonReason.EXACT_MATCH
    elif reference_nonfinite or reduced_precision_nonfinite or candidate_nonfinite:
        candidate_error = float("inf")
        reduced_precision_error = float("inf")
        ratio = float("inf")
        max_abs_error = float("inf")
        mean_abs_error = float("inf")
        passed = False
        reason = ComparisonReason.NON_FINITE_VALUES
    else:
        candidate_metrics = _difference_metrics(candidate, reference)
        reduced_precision_metrics = _difference_metrics(reduced_precision_reference, reference)
        candidate_error = candidate_metrics.norm
        reduced_precision_error = reduced_precision_metrics.norm
        max_abs_error = candidate_metrics.max_abs
        mean_abs_error = candidate_metrics.mean_abs

        if _within_zero_tolerance(reduced_precision_metrics, config.zero_baseline_tolerance):
            if _within_zero_tolerance(candidate_metrics, config.zero_baseline_tolerance):
                ratio = 0.0
                passed = True
                reason = ComparisonReason.ZERO_BASELINE_MATCH
            else:
                candidate_error = _above_tolerance(candidate_error, config.zero_baseline_tolerance)
                ratio = float("inf")
                passed = False
                reason = ComparisonReason.ZERO_BASELINE_MISMATCH
        else:
            reduced_precision_error = _above_tolerance(reduced_precision_error, config.zero_baseline_tolerance)
            ratio, passed = _ratio_and_verdict(
                candidate_metrics,
                reduced_precision_metrics,
                config.ratio_threshold,
            )
            reason = ComparisonReason.WITHIN_THRESHOLD if passed else ComparisonReason.RATIO_NOT_BELOW_THRESHOLD

    return TensorComparison(
        section=section,
        name=name,
        shape=reference.shape,
        reference_dtype=str(reference.dtype),
        reduced_precision_dtype=str(reduced_precision_reference.dtype),
        candidate_dtype=str(candidate.dtype),
        comparison=comparison,
        candidate_error=candidate_error,
        reduced_precision_error=reduced_precision_error,
        ratio=ratio,
        threshold=config.ratio_threshold,
        max_abs_error=max_abs_error,
        mean_abs_error=mean_abs_error,
        reference_nonfinite_count=reference_nonfinite,
        reduced_precision_nonfinite_count=reduced_precision_nonfinite,
        candidate_nonfinite_count=candidate_nonfinite,
        passed=passed,
        reason=reason,
    )


@dataclass(frozen=True)
class _DifferenceMetrics:
    norm: float
    log_norm: float
    scale: np.longdouble
    max_abs: float
    mean_abs: float
    sum_squares_scaled: np.longdouble

    @property
    def is_zero(self) -> bool:
        return self.sum_squares_scaled == 0.0


def _chunk_slices(size: int):
    for start in range(0, size, _CHUNK_ELEMENTS):
        yield slice(start, min(start + _CHUNK_ELEMENTS, size))


def _count_nonfinite(array: Array) -> int:
    return sum(int(np.count_nonzero(~np.isfinite(array.flat[chunk]))) for chunk in _chunk_slices(array.size))


def _count_mismatches(actual: Array, reference: Array) -> int:
    return sum(
        int(np.count_nonzero(actual.flat[chunk] != reference.flat[chunk])) for chunk in _chunk_slices(actual.size)
    )


def _component_magnitude(values: Array) -> Array:
    # The complex modulus can overflow for finite values; any positive per-element
    # scale works, so use the largest component magnitude.
    if np.iscomplexobj(values):
        return np.maximum(np.abs(values.real), np.abs(values.imag))
    return np.abs(values)


# Scaled accumulation intentionally flushes negligible terms toward zero.
@np.errstate(under="ignore")
def _difference_metrics(actual: Array, reference: Array) -> _DifferenceMetrics:
    comparison_dtype = _difference_dtype((actual, reference))
    scale = np.longdouble(0.0)
    max_difference_scaled = np.longdouble(0.0)
    sum_squares_scaled = np.longdouble(0.0)
    sum_abs_scaled = np.longdouble(0.0)
    for chunk in _chunk_slices(actual.size):
        actual_chunk = np.asarray(actual.flat[chunk], dtype=comparison_dtype)
        reference_chunk = np.asarray(reference.flat[chunk], dtype=comparison_dtype)
        element_scale = np.maximum(_component_magnitude(actual_chunk), _component_magnitude(reference_chunk))
        if not element_scale.size:
            continue

        nonzero_values = element_scale != 0.0
        actual_scaled = np.zeros_like(actual_chunk)
        reference_scaled = np.zeros_like(reference_chunk)
        np.divide(actual_chunk, element_scale, out=actual_scaled, where=nonzero_values)
        np.divide(reference_chunk, element_scale, out=reference_scaled, where=nonzero_values)
        normalized_difference = np.abs(actual_scaled - reference_scaled)
        nonzero_differences = normalized_difference != 0.0
        if not np.any(nonzero_differences):
            continue
        chunk_scale = np.max(element_scale[nonzero_differences])

        if chunk_scale > scale:
            scale_ratio = scale / chunk_scale
            max_difference_scaled *= scale_ratio
            sum_squares_scaled *= scale_ratio * scale_ratio
            sum_abs_scaled *= scale_ratio
            scale = chunk_scale

        scaled_difference = np.zeros_like(element_scale)
        scaled_difference[nonzero_differences] = (element_scale[nonzero_differences] / scale) * normalized_difference[
            nonzero_differences
        ]
        max_difference_scaled = max(max_difference_scaled, np.max(scaled_difference))
        sum_squares_scaled += np.sum(scaled_difference * scaled_difference, dtype=np.longdouble)
        sum_abs_scaled += np.sum(scaled_difference, dtype=np.longdouble)

    if sum_squares_scaled == 0.0:
        return _DifferenceMetrics(
            norm=0.0,
            log_norm=float("-inf"),
            scale=np.longdouble(0.0),
            max_abs=0.0,
            mean_abs=0.0,
            sum_squares_scaled=np.longdouble(0.0),
        )

    log_norm = float(np.log(scale) + np.log(np.sqrt(sum_squares_scaled)))
    with np.errstate(over="ignore"):
        direct_norm = np.longdouble(scale) * np.sqrt(sum_squares_scaled)
    if np.isfinite(direct_norm) and direct_norm <= np.finfo(np.float64).max:
        norm = float(direct_norm)
    else:
        norm = _value_from_log(log_norm)
    if norm == 0.0:
        # A nonzero difference below float64 range must not serialize as zero.
        norm = math.ulp(0.0)
    max_abs = _scaled_value(scale, max_difference_scaled)
    mean_abs = _scaled_value(scale, sum_abs_scaled / actual.size)
    return _DifferenceMetrics(
        norm=norm,
        log_norm=log_norm,
        scale=scale,
        max_abs=max_abs,
        mean_abs=mean_abs,
        sum_squares_scaled=sum_squares_scaled,
    )


def _difference_dtype(arrays: tuple[Array, ...]):
    return np.clongdouble if any(np.issubdtype(array.dtype, np.complexfloating) for array in arrays) else np.longdouble


def _scaled_value(scale, multiplier) -> float:
    if multiplier == 0.0:
        return 0.0
    return _value_from_log(float(np.log(scale) + np.log(multiplier)))


def _within_zero_tolerance(metrics: _DifferenceMetrics, tolerance: float) -> bool:
    if metrics.is_zero:
        return True
    if tolerance <= 0.0:
        return False
    # Compare in extended precision: float-rounded logs can tie for norms one ULP apart.
    with np.errstate(over="ignore"):
        norm = metrics.scale * np.sqrt(metrics.sum_squares_scaled)
    # A norm that overflows extended precision exceeds every finite tolerance.
    return bool(np.isfinite(norm) and norm <= np.longdouble(tolerance))


def _above_tolerance(error: float, tolerance: float) -> float:
    # Keep a reported error that rounds onto the inclusive boundary on the
    # same side as the extended-precision verdict.
    return math.nextafter(tolerance, math.inf) if error <= tolerance else error


def _ratio_and_verdict(
    candidate: _DifferenceMetrics,
    reduced_precision: _DifferenceMetrics,
    threshold: float,
) -> tuple[float, bool]:
    if candidate.is_zero:
        return 0.0, True

    threshold_extended = np.longdouble(str(threshold))
    # Out-of-range intermediates fall back to the log-space ratio below.
    with np.errstate(all="ignore"):
        extended_ratio = (candidate.scale / reduced_precision.scale) * np.sqrt(
            candidate.sum_squares_scaled / reduced_precision.sum_squares_scaled
        )
    if np.isfinite(extended_ratio) and extended_ratio > 0.0:
        passed = extended_ratio < threshold_extended
        ratio = float(extended_ratio)
    else:
        log_ratio = candidate.log_norm - reduced_precision.log_norm
        passed = log_ratio < float(np.log(threshold_extended))
        ratio = _value_from_log(log_ratio)

    # Keep the finite JSON representation on the same side of the strict
    # boundary when the exact extended value rounds onto or across it.
    if passed and ratio >= threshold:
        ratio = math.nextafter(threshold, 0.0)
    elif not passed and ratio < threshold:
        ratio = threshold
    return ratio, bool(passed)


def _value_from_log(log_value: float) -> float:
    if log_value == float("-inf"):
        return 0.0
    if log_value > math.log(np.finfo(np.float64).max):
        return float("inf")
    if log_value < math.log(math.ulp(0.0)):
        return 0.0
    return math.exp(log_value)


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _find_memory_map(array: TensorValue):
    current = array
    visited: set[int] = set()
    while isinstance(current, np.ndarray) and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, np.memmap):
            memory_map = getattr(current, "_mmap", None)
            if memory_map is not None:
                return memory_map
        current = current.base
    return None


def _close_memory_map(array: TensorValue) -> None:
    memory_map = _find_memory_map(array)
    if memory_map is not None and not memory_map.closed:
        memory_map.close()


def _close_memory_maps(outputs: KernelOutputs | LoadedTensorSet) -> None:
    closed_maps: set[int] = set()
    for section in (outputs.outputs, outputs.intermediates):
        for array in section.values():
            memory_map = _find_memory_map(array)
            if memory_map is None:
                continue
            map_id = id(memory_map)
            if map_id not in closed_maps and not memory_map.closed:
                memory_map.close()
                closed_maps.add(map_id)


def _load_verified_tensor(path: Path, expected_sha256: str, root: Path | None = None) -> Array:
    with path.open("rb") as file:
        descriptor_path = Path(f"/proc/self/fd/{file.fileno()}")
        # The caller's resolved-path check can race with a symlink swapped into a
        # directory component, so re-check containment on the inode actually opened.
        if root is not None and descriptor_path.exists():
            opened_path = Path(os.path.realpath(descriptor_path))
            if root not in opened_path.parents:
                raise ComparisonContractError(f"artifact tensor path escapes its directory: {path.name}")
        actual_sha256 = _sha256_stream(file)
        if actual_sha256 != expected_sha256:
            raise ComparisonContractError(f"artifact tensor hash mismatch for {path.name}")
        file.seek(0)
        # NumPy requires a path for mmap_mode. Reopening the original path after
        # hashing could map a replacement file, so this runtime descriptor path
        # maps the exact inode that was verified without copying tensor bytes.
        if descriptor_path.exists():
            loaded = np.load(descriptor_path, allow_pickle=False, mmap_mode="r")
        else:
            loaded = np.load(file, allow_pickle=False)
    if not isinstance(loaded, np.ndarray):
        loaded.close()
        raise ComparisonContractError(f"artifact tensor file {path.name} must contain one ndarray")
    return loaded


def _sha256_stream(file) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return _sha256_stream(file)


def _write_json(path: Path, payload: _ArtifactManifestPayload | _ComparisonReportPayload) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, sort_keys=True, allow_nan=False)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
