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

"""Device tests of grouped_mm_2d_3d and grouped_mm_2d_2d against per-expert torch matmuls: every kernel the plan
picks (flat block, tile and chunked; per-expert), routings with empty, unassigned and single experts, transposed
weights, both LNC configurations, plans without DMA transposes, and rejected calls."""

from typing import Any, final

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
import numpy.typing as npt
import pytest
import torch
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.experimental.grouped_mm._plan import (
    DMA_TRANSPOSE,
    SBUF_FMAX_BYTES,
)
from nkilib.experimental.grouped_mm.grouped_mm import (
    _zero_rows_past,
    grouped_mm_2d_2d,
    grouped_mm_2d_2d_output_shape,
    grouped_mm_2d_2d_supported,
    grouped_mm_2d_3d,
    grouped_mm_2d_3d_supported,
)
from nkilib.experimental.grouped_mm.grouped_mm_torch import (
    grouped_mm_2d_2d_torch_ref,
    grouped_mm_2d_3d_torch_ref,
)
from typing_extensions import override

from test.integration.nkilib.experimental.grouped_mm.grouped_mm_cases import (
    FAST_2D_2D,
    FAST_2D_3D,
    FAST_2D_3D_PE,
    FULL_2D_2D,
    FULL_2D_3D,
    FULL_ONLY_2D_2D,
    FULL_ONLY_2D_3D,
    KEEP_FAST_2D_2D,
    KEEP_FAST_2D_3D,
    REJECTED,
    TRN2_FAST_2D_2D,
    TRN2_FAST_2D_3D,
    TRN3_FAST_2D_3D,
    ZERO_FILL,
)
from test.utils.common_dataclasses import CompilerArgs, CustomValidator, CustomValidatorWithOutputTensorData, Platforms
from test.utils.pytest_test_metadata import pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_framework import UnitTestFramework, torch_ref_wrapper

DTYPES = {"bfloat16": nl.bfloat16, "float16": np.float16, "float32": np.float32}


def make_offs(rows: int, num_experts: int, routing: str, seed: int = 7) -> np.ndarray:
    """[E] int32 cumulative expert end offsets over ``rows`` rows.

    ``unassigned`` leaves the last rows to no expert, ``middle_empty`` gives the middle experts no rows and
    ``one_expert`` puts every row on one expert.
    """
    rng = np.random.default_rng(seed)
    if routing == "balanced":
        counts = np.full(num_experts, rows // num_experts)
        counts[-1] += rows - counts.sum()
    elif routing == "imbalanced":
        weights = rng.pareto(1.0, num_experts) + 1e-3
        counts = np.floor(weights / weights.sum() * rows).astype(np.int64)
        counts[np.argmax(counts)] += rows - counts.sum()
    elif routing == "random":
        cuts = np.sort(rng.integers(0, rows + 1, num_experts - 1))
        counts = np.diff(np.concatenate([[0], cuts, [rows]]))
    elif routing == "unassigned":
        cuts = np.sort(rng.integers(0, rows - rows // 4 + 1, num_experts))
        counts = np.diff(np.concatenate([[0], cuts]))
    elif routing == "middle_empty":
        counts = np.zeros(num_experts, dtype=np.int64)
        counts[0] = rows // 2
        counts[-1] = rows - counts[0]
    else:
        counts = np.zeros(num_experts, dtype=np.int64)
        counts[num_experts // 2] = rows
    return np.cumsum(counts).astype(np.int32)


@nki.jit
def _sbuf_fmax_probe(x: nl.NkiTensor, expected: int) -> nl.NkiTensor:
    """Copy ``x``; tracing fails unless the device's usable SBUF is ``expected`` bytes per partition."""
    kernel_assert(
        nl.tile_size.sbuf_fmax_bytes == expected, f"sbuf_fmax_bytes {nl.tile_size.sbuf_fmax_bytes} != {expected}"
    )
    tile = nl.ndarray(x.shape, x.dtype, nl.sbuf)
    out = nl.ndarray(x.shape, x.dtype, nl.shared_hbm)
    nisa.dma_copy(tile, x)
    nisa.dma_copy(out, tile)
    return out


def _sbuf_fmax_probe_torch_ref(x: torch.Tensor, expected: int) -> dict[str, torch.Tensor]:
    return {"out": x}


@nki.jit
def _zero_fill_probe(prefill: nl.NkiTensor, offs: nl.NkiTensor) -> nl.NkiTensor:
    """``prefill`` [R, F] with rows ``offs[E - 1]:`` zeroed by grouped_mm_2d_3d's fill. Each program copies its
    column slice through SBUF, so the output holds ``prefill`` before the fill on any target."""
    rows, cols = prefill.shape
    width = cols // nl.num_programs(0)
    col0 = nl.program_id(0) * width
    out = nl.ndarray(prefill.shape, prefill.dtype, nl.shared_hbm)
    for r0 in range(0, rows, 128):
        n = min(128, rows - r0)
        tile = nl.ndarray((128, width), prefill.dtype, nl.sbuf)
        nisa.dma_copy(tile.ap([[width, n], [1, width]]), prefill.ap([[cols, n], [1, width]], r0 * cols + col0))
        nisa.dma_copy(out.ap([[cols, n], [1, width]], r0 * cols + col0), tile.ap([[width, n], [1, width]]))
    _zero_rows_past(out, offs)
    return out


def _zero_fill_probe_torch_ref(prefill: torch.Tensor, offs: torch.Tensor) -> dict[str, torch.Tensor]:
    out = prefill.clone()
    out[int(offs[-1]) :] = 0
    return {"out": out}


def _rand(shape: tuple[int, ...], dtype: str, rng: np.random.Generator) -> np.ndarray:
    return (rng.standard_normal(shape) * 0.5).astype(np.float32).astype(DTYPES[dtype])


def _close_validator(golden: np.ndarray, rows: slice, dtype: str) -> type[CustomValidator]:
    """Compares ``output[rows]`` with ``golden``: allclose at a tolerance scaled to the golden's magnitude. Rows
    outside ``rows`` are not compared."""
    out_dtype = DTYPES[dtype]
    tol = 1e-3 if dtype == "float32" else 2e-2

    class Validator(CustomValidator):
        @override
        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            got = np.frombuffer(np.asarray(inference_output).tobytes(), dtype=out_dtype).astype(np.float32)
            got = got.reshape(-1, *golden.shape[1:])[rows]
            scale = max(float(np.abs(golden).max()), 1.0)
            if not np.allclose(got, golden, rtol=tol, atol=tol * scale):
                err = np.abs(got - golden)
                worst = np.unravel_index(np.argmax(err), err.shape)
                self._print_with_log(f"max error {err.max():.4g} at {worst} (tolerance {tol * scale:.4g})")
                return False
            return True

    return Validator


def run_2d_3d_test(
    test_manager: Orchestrator,
    platform_target: Platforms,
    rows: int,
    d: int,
    d2: int,
    num_experts: int,
    routing: str,
    dtype: str = "bfloat16",
    lnc: int = 2,
    b_transposed: bool = False,
    is_negative_test: bool = False,
    zero_unassigned_rows: bool = True,
    dma_transpose: bool = DMA_TRANSPOSE,
) -> None:
    rng = np.random.default_rng(42)
    a = _rand((rows, d), dtype, rng)
    b = _rand((num_experts, d2, d) if b_transposed else (num_experts, d, d2), dtype, rng)
    offs = make_offs(rows, num_experts, routing)
    # Transposed weights load by DMA transpose, so no kernel takes them without.
    is_negative_test = is_negative_test or (b_transposed and not dma_transpose)
    supported, reason = grouped_mm_2d_3d_supported(
        a.shape, b.shape, num_experts, dtype, platform_target, lnc, b_transposed, dma_transpose
    )
    assert supported != is_negative_test, f"host check disagrees with the test: {supported=} {reason=}"
    # With the fill, every row is compared, the unassigned ones against zero.
    assigned = rows if zero_unassigned_rows else int(offs[-1])

    def comparator(golden, output_tensors):
        expected = np.asarray(golden["out"], dtype=np.float32)[:assigned]
        validator = _close_validator(expected, slice(0, assigned), dtype)
        return {"out": CustomValidatorWithOutputTensorData(validator, output_tensors["out"])}

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=grouped_mm_2d_3d,
        torch_ref=torch_ref_wrapper(grouped_mm_2d_3d_torch_ref),
        kernel_input_generator=lambda _: {
            "a": a,
            "b": b,
            "offs": offs,
            "b_transposed": b_transposed,
            "dma_transpose": dma_transpose,
            "zero_unassigned_rows": zero_unassigned_rows,
        },
        output_tensor_descriptor=lambda _: {"out": np.zeros((rows, d2), dtype=a.dtype)},
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        is_negative_test=is_negative_test,
        custom_comparator=None if is_negative_test else comparator,
    )


def run_2d_2d_test(
    test_manager: Orchestrator,
    platform_target: Platforms,
    rows: int,
    d1: int,
    d2: int,
    num_experts: int,
    routing: str,
    dtype: str = "bfloat16",
    lnc: int = 2,
    is_negative_test: bool = False,
) -> None:
    rng = np.random.default_rng(42)
    a = _rand((rows, d1), dtype, rng)
    b = _rand((rows, d2), dtype, rng)
    offs = make_offs(rows, num_experts, routing)
    supported, reason = grouped_mm_2d_2d_supported(a.shape, b.shape, num_experts, dtype, platform_target, lnc)
    assert supported != is_negative_test, f"host check disagrees with the test: {supported=} {reason=}"
    out_shape = (
        (num_experts, d1, d2)
        if is_negative_test
        else grouped_mm_2d_2d_output_shape(a.shape, b.shape, num_experts, dtype, platform_target, lnc)
    )

    def comparator(golden, output_tensors):
        expected = np.asarray(golden["out"], dtype=np.float32)
        validator = _close_validator(expected, slice(0, num_experts), dtype)
        return {"out": CustomValidatorWithOutputTensorData(validator, output_tensors["out"])}

    framework = UnitTestFramework(
        test_manager=test_manager,
        kernel_entry=grouped_mm_2d_2d,
        torch_ref=torch_ref_wrapper(grouped_mm_2d_2d_torch_ref),
        kernel_input_generator=lambda _: {"a": a, "b": b, "offs": offs},
        output_tensor_descriptor=lambda _: {"out": np.zeros(out_shape, dtype=a.dtype)},
    )
    framework.run_test(
        test_config=None,
        compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
        is_negative_test=is_negative_test,
        custom_comparator=None if is_negative_test else comparator,
    )


def _fast_2d_3d_params() -> list[Any]:
    params = []
    for case in FAST_2D_3D:
        if case in FULL_ONLY_2D_3D:
            params.append(case)
            continue
        trn2 = {"cases": [{"platform_target": Platforms.TRN2}]} if case in TRN2_FAST_2D_3D else {}
        if case in TRN3_FAST_2D_3D:
            trn2 = {"cases": [{"platform_target": Platforms.TRN3_A0}]}
        marks = [pytest.mark.fast(**trn2)]
        if case in KEEP_FAST_2D_3D:
            marks.append(pytest.mark.keep_fast(reason=KEEP_FAST_2D_3D[case], **trn2))
        params.append(pytest.param(*case, marks=marks))
    return params


def _fast_2d_2d_params() -> list[Any]:
    params = []
    for case in FAST_2D_2D:
        if case in FULL_ONLY_2D_2D:
            params.append(case)
            continue
        marks = [
            pytest.mark.fast(cases=[{"platform_target": Platforms.TRN2}])
            if case in TRN2_FAST_2D_2D
            else pytest.mark.fast
        ]
        if case in KEEP_FAST_2D_2D:
            marks.append(pytest.mark.keep_fast(reason=KEEP_FAST_2D_2D[case]))
        params.append(pytest.param(*case, marks=marks))
    return params


@pytest_test_metadata(name="GroupedMm", pytest_marks=["grouped_mm", "moe"])
@final
class TestGroupedMm:
    """grouped_mm_2d_3d and grouped_mm_2d_2d against per-expert torch matmuls."""

    @pytest.mark.parametrize("rows, d, d2, num_experts, routing, dtype, lnc, b_transposed", _fast_2d_3d_params())
    def test_grouped_mm_2d_3d_cases(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        rows: int,
        d: int,
        d2: int,
        num_experts: int,
        routing: str,
        dtype: str,
        lnc: int,
        b_transposed: bool,
    ) -> None:
        run_2d_3d_test(
            test_manager, platform_target, rows, d, d2, num_experts, routing, dtype, lnc, b_transposed=b_transposed
        )

    @pytest.mark.parametrize("rows, d, d2, num_experts, routing, dtype, lnc, b_transposed", FULL_2D_3D)
    def test_grouped_mm_2d_3d(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        rows: int,
        d: int,
        d2: int,
        num_experts: int,
        routing: str,
        dtype: str,
        lnc: int,
        b_transposed: bool,
    ) -> None:
        run_2d_3d_test(
            test_manager, platform_target, rows, d, d2, num_experts, routing, dtype, lnc, b_transposed=b_transposed
        )

    @pytest.mark.parametrize("rows, d1, d2, num_experts, routing, dtype, lnc", _fast_2d_2d_params())
    def test_grouped_mm_2d_2d_cases(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        rows: int,
        d1: int,
        d2: int,
        num_experts: int,
        routing: str,
        dtype: str,
        lnc: int,
    ) -> None:
        run_2d_2d_test(test_manager, platform_target, rows, d1, d2, num_experts, routing, dtype, lnc)

    @pytest.mark.parametrize("rows, d1, d2, num_experts, routing, dtype, lnc", FULL_2D_2D)
    def test_grouped_mm_2d_2d(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        rows: int,
        d1: int,
        d2: int,
        num_experts: int,
        routing: str,
        dtype: str,
        lnc: int,
    ) -> None:
        run_2d_2d_test(test_manager, platform_target, rows, d1, d2, num_experts, routing, dtype, lnc)

    @pytest.mark.fast(cases=[{"platform_target": Platforms.TRN3_A0}])
    @pytest.mark.keep_fast(
        reason="only fast rows that plan trn3 tile and block items without DMA transposes, and reject transposed "
        "weights for want of them",
        cases=[{"platform_target": Platforms.TRN3_A0}],
    )
    @pytest.mark.parametrize("rows, d, d2, num_experts, routing, dtype, lnc, b_transposed", FAST_2D_3D_PE)
    def test_grouped_mm_2d_3d_pe_transposes(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        rows: int,
        d: int,
        d2: int,
        num_experts: int,
        routing: str,
        dtype: str,
        lnc: int,
        b_transposed: bool,
    ) -> None:
        """dma_transpose=False: the kernel and the host check plan without DMA transposes and agree."""
        run_2d_3d_test(
            test_manager,
            platform_target,
            rows,
            d,
            d2,
            num_experts,
            routing,
            dtype,
            lnc,
            b_transposed=b_transposed,
            dma_transpose=False,
        )

    @pytest.mark.fast
    @pytest.mark.keep_fast(
        reason="only test whose unassigned output rows hold NaN before the zero fill on hardware as well as in the "
        "simulator, so it fails on both if the fill leaves a row unwritten"
    )
    @pytest.mark.parametrize("rows, cols, num_experts, routing, lnc", ZERO_FILL)
    def test_grouped_mm_2d_3d_zero_fill(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        rows: int,
        cols: int,
        num_experts: int,
        routing: str,
        lnc: int,
    ) -> None:
        """The zero fill writes zeros to every unassigned row of an output that holds NaN, and nothing else."""
        prefill = np.full((rows, cols), np.nan, dtype=np.float32).astype(DTYPES["bfloat16"])
        offs = make_offs(rows, num_experts, routing)
        last = int(offs[-1])

        class Validator(CustomValidator):
            @override
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                got = np.frombuffer(np.asarray(inference_output).tobytes(), dtype=DTYPES["bfloat16"])
                got = got.astype(np.float32).reshape(rows, cols)
                kept, zeroed = np.isnan(got[:last]).all(), not np.any(got[last:])
                if not (kept and zeroed):
                    self._print_with_log(f"rows below {last} all NaN: {kept}; rows from {last} all zero: {zeroed}")
                return bool(kept and zeroed)

        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_zero_fill_probe,
            torch_ref=torch_ref_wrapper(_zero_fill_probe_torch_ref),
            kernel_input_generator=lambda _: {"prefill": prefill, "offs": offs},
            output_tensor_descriptor=lambda _: {"out": np.zeros_like(prefill)},
        )
        framework.run_test(
            test_config=None,
            compiler_args=CompilerArgs(platform_target=platform_target, logical_nc_config=lnc),
            custom_comparator=lambda _golden, outputs: {
                "out": CustomValidatorWithOutputTensorData(Validator, outputs["out"])
            },
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("rows, d, d2, num_experts", [(2048, 512, 1024, 8), (1024, 128, 32768, 4)])
    def test_grouped_mm_2d_3d_zero_fill_off(
        self, test_manager: Orchestrator, platform_target: Platforms, rows: int, d: int, d2: int, num_experts: int
    ) -> None:
        """With zero_unassigned_rows=False the expert rows are unchanged; the unassigned rows are not compared."""
        run_2d_3d_test(
            test_manager, platform_target, rows, d, d2, num_experts, "unassigned", zero_unassigned_rows=False
        )

    @pytest.mark.fast
    def test_grouped_mm_sbuf_table(self, test_manager: Orchestrator, platform_target: Platforms) -> None:
        """The usable SBUF the host checks plan with is the device's, which the kernels plan with when tracing."""
        family = str(platform_target).split("_")[0]
        x = np.arange(128 * 4, dtype=np.float32).reshape(128, 4)
        framework = UnitTestFramework(
            test_manager=test_manager,
            kernel_entry=_sbuf_fmax_probe,
            torch_ref=torch_ref_wrapper(_sbuf_fmax_probe_torch_ref),
            kernel_input_generator=lambda _: {"x": x, "expected": SBUF_FMAX_BYTES[family]},
            output_tensor_descriptor=lambda _: {"out": np.zeros_like(x)},
        )
        framework.run_test(test_config=None, compiler_args=CompilerArgs(platform_target=platform_target))

    @pytest.mark.fast
    @pytest.mark.parametrize("kernel, rows, d, d2, num_experts, lnc", REJECTED)
    def test_grouped_mm_rejected(
        self,
        test_manager: Orchestrator,
        platform_target: Platforms,
        kernel: str,
        rows: int,
        d: int,
        d2: int,
        num_experts: int,
        lnc: int,
    ) -> None:
        run = run_2d_3d_test if kernel == "2d_3d" else run_2d_2d_test
        run(test_manager, platform_target, rows, d, d2, num_experts, "random", lnc=lnc, is_negative_test=True)
