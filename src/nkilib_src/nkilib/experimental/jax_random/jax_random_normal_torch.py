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

"""Reference for random_normal_dynamic_partitionable: exact threefry2x32 words for 64-bit counters in numpy, and the
kernel's float32 / bfloat16 tail (XLA ErfInv32 with a Kahan log1p).

Every random word is exact. bfloat16 values equal XLA:CPU's jax.random.normal bit for bit; float32 values differ
from it only by the rounding of the erf_inv tail.
"""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import torch

BF16 = ml_dtypes.bfloat16
_ROT = ((13, 15, 26, 6), (17, 29, 16, 24))
_M32 = np.uint64(0xFFFFFFFF)
_F32 = np.float32
_LO = struct.unpack("<f", struct.pack("<I", 0xBF7FFFFF))[0]
_W1 = (2.81022636e-08, 3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087, -0.00125372503,
       -0.00417768164, 0.246640727, 1.50140941)  # fmt: skip
_W2 = (-0.000200214257, 0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773, -0.0076224613,
       0.00943887047, 1.00167406, 2.83297682)  # fmt: skip


def threefry_words(key: tuple[int, int], index: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint32]:
    """XOR of threefry2x32's two output words for the 64-bit counters ``index`` (JAX's partitionable layout)."""
    k0, k1 = np.uint32(key[0]), np.uint32(key[1])
    ks = (k0, k1, np.uint32(k0 ^ k1 ^ np.uint32(0x1BD11BDA)))
    with np.errstate(over="ignore"):
        x0 = ((index >> np.uint64(32)).astype(np.uint32) + ks[0]).astype(np.uint32)
        x1 = ((index & _M32).astype(np.uint32) + ks[1]).astype(np.uint32)
        for block in range(5):
            for r in _ROT[block % 2]:
                x0 = (x0 + x1).astype(np.uint32)
                x1 = ((x1 << np.uint32(r)) | (x1 >> np.uint32(32 - r))) ^ x0
            x0 = (x0 + ks[(block + 1) % 3]).astype(np.uint32)
            x1 = (x1 + ks[(block + 2) % 3] + np.uint32(block + 1)).astype(np.uint32)
    return x0 ^ x1


def _horner(w: npt.NDArray[np.float32], coeffs: tuple[float, ...]) -> npt.NDArray[np.float32]:
    p = np.full_like(w, _F32(coeffs[0]))
    for c in coeffs[1:]:
        p = (p * w + _F32(c)).astype(_F32)
    return p


def _erf_inv_f32(u: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """XLA ErfInv32 (Giles) with the kernel's Kahan log1p, in float32."""
    y = -(u * u).astype(_F32)
    onep = (y + _F32(1)).astype(_F32)
    d = (onep - _F32(1)).astype(_F32)
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.log(onep).astype(_F32)
        exact = (d == 0).astype(_F32)
        ratio = ((y * log) * (_F32(1) / (d + exact * (_F32(1) - d)))).astype(_F32)
    w = -(ratio + exact * (y - ratio)).astype(_F32)
    central = _horner((w - _F32(2.5)).astype(_F32), _W1)
    tail = _horner((np.sqrt(w) - _F32(3)).astype(_F32), _W2)
    return (np.where(w < 5, central, tail).astype(_F32) * u).astype(_F32)


def normal_from_words(words: npt.NDArray[np.uint32], dtype: str) -> np.ndarray:
    """The normal of each random word, as the kernel computes it, in ``dtype`` ("float32" or "bfloat16")."""
    if dtype == "bfloat16":
        u = (((words & np.uint32(0xFE)) << np.uint32(15)) | np.uint32(0x3F800000)).view(_F32) - _F32(1)
        u = np.maximum((u * _F32(2.0) + _F32(-0.99609375)).astype(_F32), _F32(-0.99609375))
        ei = _erf_inv_f32(u).astype(BF16).astype(_F32)
        return (ei * _F32(1.4140625)).astype(BF16)
    u = ((words >> np.uint32(9)) | np.uint32(0x3F800000)).view(_F32) - _F32(1)
    u = np.maximum((u * _F32(_F32(1) - _F32(_LO)) + _F32(_LO)).astype(_F32), _F32(_LO))
    return (_erf_inv_f32(u) * _F32(math.sqrt(2.0))).astype(_F32)


def random_normal_dynamic_partitionable_torch_ref(
    key: torch.Tensor,
    n_rows: int,
    n_cols: int,
    tile_cols: int = 4096,
    buffer_degree: int = 1,
    dtype: str = "float32",
    offset: torch.Tensor | None = None,
    row_stride: int | None = None,
) -> dict[str, torch.Tensor]:
    """
    Reference for random_normal_dynamic_partitionable: element (r, c) is the normal of the threefry word at counter
    ``offset + r * row_stride + c``.

    Args:
        key (torch.Tensor): uint32[2] key data.
        n_rows (int): Rows.
        n_cols (int): Columns.
        tile_cols (int): Accepted for signature parity with the kernel.
        buffer_degree (int): Accepted for signature parity with the kernel.
        dtype (str): "float32" or "bfloat16".
        offset (torch.Tensor | None): uint32[2] (high, low) words of the first element's flat index, or None for 0.
        row_stride (int | None): The full tensor's row length; defaults to ``n_cols``.

    Returns:
        dict[str, torch.Tensor]: "out" [n_rows, n_cols] in ``dtype``.
    """
    import torch  # here, so the numpy model imports without torch (make_pinned_goldens.py runs under jax)

    # Device uint32 inputs arrive as int32 tensors; mask back to the uint32 words.
    k0, k1 = (int(v) & 0xFFFFFFFF for v in key.reshape(-1).tolist())
    start = 0
    if offset is not None:
        hi, lo = (int(v) & 0xFFFFFFFF for v in offset.reshape(-1).tolist())
        start = (hi << 32) | lo
    stride = n_cols if row_stride is None else row_stride
    rows = np.uint64(start) + np.arange(n_rows, dtype=np.uint64) * np.uint64(stride)
    index = (rows[:, None] + np.arange(n_cols, dtype=np.uint64)).reshape(-1)
    values = normal_from_words(threefry_words((k0, k1), index), dtype).reshape(n_rows, n_cols)
    if dtype == "bfloat16":
        return {"out": torch.from_numpy(values.view(np.uint16).astype(np.int16)).view(torch.bfloat16)}
    return {"out": torch.from_numpy(values)}
