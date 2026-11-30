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

"""Validators for random_normal_dynamic_partitionable against its reference and pinned XLA:CPU values.

The golden is ``random_normal_dynamic_partitionable_torch_ref``: the threefry2x32 words are exact uint32 arithmetic,
so every random word is checked (a wrong word moves its normal by order 1), and the float32 tail is the kernel's own
algorithm in numpy, compared within ``F32_ATOL``, which covers the ULP-level rounding differences of the device tail.
Pinned XLA:CPU values (``jax_random_normal_pinned.json``, see ``make_pinned_goldens.py``) anchor the kernel to JAX
itself: bit for bit in bfloat16, within ``F32_ATOL`` in float32. Outputs up to ``FULL_COMPARE_MAX`` elements are
compared whole, with the golden from the framework's torch_ref run (``make_comparator``); larger ones on sampled rows
(``make_sampled_validation_args``).
"""

import json
import pathlib
from typing import Any, Callable

import numpy as np
import numpy.typing as npt
import torch
from nkilib.experimental.jax_random.jax_random_normal_torch import (
    BF16,
    random_normal_dynamic_partitionable_torch_ref,
)

from test.utils.common_dataclasses import CustomValidator, CustomValidatorWithOutputTensorData, ValidationArgs

F32_ATOL = 4e-6
# Up to this many elements the whole output is compared; above it, sampled rows.
FULL_COMPARE_MAX = 1 << 24
_PINNED = json.loads(pathlib.Path(__file__).with_name("jax_random_normal_pinned.json").read_text())


def _sample_row_ranges(n_rows: int) -> list[tuple[int, int]]:
    """The first and last row block and one row of every 64th row block, as sorted disjoint [start, stop) ranges."""
    ranges = sorted({(0, 128), (n_rows - 128, n_rows)} | {(b + 77, b + 78) for b in range(0, n_rows, 128 * 64)})
    merged: list[tuple[int, int]] = []
    for start, stop in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return merged


class _Checker:
    """Compares rows of a [n_rows, n_cols] kernel output with the golden and the pinned XLA:CPU values that fall in
    the block whose element (r, c) is element ``offset + r * row_stride + c`` of the full tensor."""

    def __init__(self, key: tuple[int, int], n_rows: int, n_cols: int, dtype: str, offset: int, row_stride: int | None):
        self.n_rows, self.n_cols, self.dtype = n_rows, n_cols, dtype
        self.out_np = BF16 if dtype == "bfloat16" else np.float32
        stride = n_cols if row_stride is None else row_stride
        pinned = _PINNED["keys"][f"{key[0]:08x}_{key[1]:08x}"][f"{dtype}_bits"]
        local, pinned_sel = [], []
        for i, g in enumerate(_PINNED["indices"]):
            r, c = divmod(g - offset, stride)
            if g >= offset and r < n_rows and c < n_cols:
                local.append(r * n_cols + c)
                pinned_sel.append(i)
        self.pinned_pos = np.array(local, dtype=np.int64)
        self.pinned_bits = np.array(
            [pinned[i] for i in pinned_sel], dtype=np.uint16 if dtype == "bfloat16" else np.uint32
        )

    def output(self, inference_output: npt.NDArray[Any]) -> np.ndarray:
        return np.frombuffer(np.asarray(inference_output).tobytes(), dtype=self.out_np).reshape(self.n_rows, -1)

    def check(self, log: Callable[[str], None], out: np.ndarray, rows: np.ndarray, golden: np.ndarray) -> bool:
        """``golden`` holds the reference values of ``out[rows]``, in ``dtype`` or float32."""
        got, ref = out[rows], np.asarray(golden).astype(self.out_np).reshape(len(rows), self.n_cols)
        ok = True
        if self.dtype == "bfloat16":
            bad = np.count_nonzero(got.view(np.uint16) != ref.view(np.uint16))
            if bad:
                log(f"{bad} of {got.size} bfloat16 values differ from the reference")
                ok = False
        else:
            err = np.abs(got.astype(np.float64) - ref.astype(np.float64))
            if not np.all(err <= F32_ATOL):
                log(f"max error {np.nanmax(err):.3e} at row {rows[np.nanargmax(err) // self.n_cols]}")
                ok = False
        got_pinned = out.reshape(-1)[self.pinned_pos]
        if self.dtype == "bfloat16":
            bad = np.count_nonzero(got_pinned.view(np.uint16) != self.pinned_bits)
        else:
            err = np.abs(got_pinned.astype(np.float64) - self.pinned_bits.view(np.float32))
            bad = np.count_nonzero(~(err <= F32_ATOL))
        if bad:
            log(f"{bad} of {len(self.pinned_pos)} pinned XLA:CPU values differ")
            ok = False
        return ok


def make_comparator(
    key: tuple[int, int], n_rows: int, n_cols: int, dtype: str, offset: int = 0, row_stride: int | None = None
) -> Callable:
    """custom_comparator comparing the whole output with the torch_ref golden and the pinned XLA:CPU values."""
    checker = _Checker(key=key, n_rows=n_rows, n_cols=n_cols, dtype=dtype, offset=offset, row_stride=row_stride)

    def comparator(golden_dict: dict[str, np.ndarray], output_tensors: dict[str, np.ndarray]) -> dict:
        golden = golden_dict["out"]

        class _Validator(CustomValidator):
            def validate(self, inference_output: npt.NDArray[Any]) -> bool:
                out = checker.output(inference_output)
                return checker.check(log=self._print_with_log, out=out, rows=np.arange(n_rows), golden=golden)

        return {"out": CustomValidatorWithOutputTensorData(validator=_Validator, output_ndarray=output_tensors["out"])}

    return comparator


def make_sampled_validation_args(
    key: tuple[int, int], n_rows: int, n_cols: int, dtype: str, offset: int = 0, row_stride: int | None = None
) -> ValidationArgs:
    """ValidationArgs for outputs too large for a host golden: sampled rows against torch_ref runs on those rows
    alone, and the pinned XLA:CPU values."""
    checker = _Checker(key=key, n_rows=n_rows, n_cols=n_cols, dtype=dtype, offset=offset, row_stride=row_stride)
    stride = n_cols if row_stride is None else row_stride
    ranges = _sample_row_ranges(n_rows)

    class _Validator(CustomValidator):
        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            out = checker.output(inference_output)
            rows, golden = [], []
            for start, stop in ranges:
                first = offset + start * stride
                ref = random_normal_dynamic_partitionable_torch_ref(
                    key=torch.tensor(key, dtype=torch.int64),
                    n_rows=stop - start,
                    n_cols=n_cols,
                    dtype=dtype,
                    offset=torch.tensor([first >> 32, first & 0xFFFFFFFF], dtype=torch.int64),
                    row_stride=stride,
                )["out"]
                rows.append(np.arange(start, stop))
                golden.append(ref.float().numpy())
            return checker.check(
                log=self._print_with_log, out=out, rows=np.concatenate(rows), golden=np.concatenate(golden)
            )

    return ValidationArgs(
        golden_output={
            "out": CustomValidatorWithOutputTensorData(
                validator=_Validator, output_ndarray=np.zeros((n_rows, n_cols), dtype=checker.out_np)
            )
        }
    )
