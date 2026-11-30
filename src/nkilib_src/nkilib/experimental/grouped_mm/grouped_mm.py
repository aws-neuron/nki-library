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

"""Grouped (ragged) matrix multiplication over contiguous expert row ranges that the on-device ``offs`` gives, so a
new routing neither recompiles nor needs a host transfer. Each entry picks a flat-schedule (``_flat.py``) or
per-expert (``_ragged.py``) kernel at trace time and shards the output over one program per logical NeuronCore."""

from typing import Any

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ._flat import Scalar, grouped_mm_flat_2d_2d, grouped_mm_flat_2d_3d
from ._plan import (
    DMA_TRANSPOSE,
    LOG_TILE,
    MAX_ROWS_2D_3D,
    TILE,
    Plan2d2d,
    Plan2d3d,
    Target,
    plan_2d_2d,
    plan_2d_3d,
)
from ._ragged import grouped_mm_ragged_2d_2d, grouped_mm_ragged_2d_3d

_DTYPES = (nl.bfloat16, nl.float16, nl.float32)
# Columns of the zero tile the unassigned-row fill stores from.
_ZERO_CHUNK = 4096
_PLATFORMS = ("trn2", "trn3")
_PRE_TRN3 = ("trn1", "trn2")
_ITEMSIZE = {"bfloat16": 2, "float16": 2, "float32": 4}


@nki.jit
def grouped_mm_2d_3d(
    a: nl.NkiTensor,
    b: nl.NkiTensor,
    offs: nl.NkiTensor,
    b_transposed: bool = False,
    dma_transpose: bool = DMA_TRANSPOSE,
    zero_unassigned_rows: bool = True,
) -> nl.NkiTensor:
    """
    Multiply each expert's token rows by that expert's matrix: ``out[i] = a[i] @ b[e]`` for row ``i`` of expert ``e``.

    Forward pass and token gradient of a mixture-of-experts layer. Takes R < 2**24, E <= 65535, F divisible by the
    program count and each expert's D x F matrix below 2**31 elements: the flat kernel takes R >= 128, E <= 1024 and
    rows of ``a`` up to 64 KiB; the per-expert kernel (E >= 2, ``b`` not transposed) the other calls that fit SBUF.

    Dimensions:
        R: token rows, D: contraction, F: output columns, E: experts.

    Args:
        a (nl.NkiTensor): [R, D], bf16, fp16 or fp32 token rows, grouped by expert.
        b (nl.NkiTensor): [E, D, F] expert matrices in a's dtype, or [E, F, D] if ``b_transposed``.
        offs (nl.NkiTensor): [E] int32 cumulative expert end offsets, nondecreasing, ``offs[E - 1] <= R``.
        b_transposed (bool): ``b`` holds each expert as [F, D], as for the token gradient; the kernel reads it by
            DMA transpose. Supported for 2-byte dtypes with ``F`` a multiple of 16 times the program count.
        dma_transpose (bool): Allow DMA transposes. Defaults to False when the compiler lowers DMA transposes to PE
            transposes (``NKI_DMA_TRANSPOSE_AS_PE_TRANSPOSE=true``), else True.
        zero_unassigned_rows (bool): Write zeros to rows ``offs[E - 1]:``, which belong to no expert. Without it
            they are left unwritten, which callers whose semantics leave those rows undefined can choose.

    Returns:
        nl.NkiTensor: [R, F] in a's dtype.

    Notes:
        - No kernel takes a dtype other than bf16, fp16 or fp32, E outside [1, 65535], R outside [1, 2**24), ``F``
          not divisible by the program count, or an expert's D x F matrix of 2**31 elements or more.
        - The flat kernel needs R >= 128, E <= 1024, R and D below 2**23 and rows of ``a`` up to 64 KiB; with
          ``b_transposed`` also 2-byte elements, ``dma_transpose`` and ``F`` a multiple of 16 times the program count.
          The per-expert kernel needs E >= 2 and ``b`` not transposed. So a call with fewer than 128 rows runs on the
          per-expert kernel only, and is rejected with one expert or with ``b_transposed``; a call that fits neither
          kernel's SBUF is rejected too.
        - Accumulates in fp32.
        - ``grouped_mm_2d_3d_supported`` reports whether a call is accepted, and why not, without tracing.
    """
    plan = _plan_2d_3d(a=a, b=b, offs=offs, b_transposed=b_transposed, dma_transpose=dma_transpose)
    if plan.kernel == "ragged":
        out = grouped_mm_ragged_2d_3d(a=a, b=b, offs=offs)
    else:
        out = grouped_mm_flat_2d_3d(a=a, b=b, offs=offs, plan=plan, w_t=b_transposed)
    if zero_unassigned_rows:
        _zero_rows_past(out, offs)
    return out


@nki.jit
def grouped_mm_2d_2d(a: nl.NkiTensor, b: nl.NkiTensor, offs: nl.NkiTensor) -> nl.NkiTensor:
    """
    Sum each expert's outer products over its token rows: ``out[e] = a[rows_e].T @ b[rows_e]``.

    Weight gradient of a mixture-of-experts layer. Takes T >= 128, E <= 65535 and each expert's D1 x D2 result below
    2**31 elements: the flat kernel takes 2-byte dtypes with T >= 1024, E <= 1024 and T, D1, D2 below 2**23; the
    per-expert kernel (E >= 2, D2 divisible by the program count) the other calls that fit SBUF.

    Dimensions:
        T: token rows (the contraction), D1: output rows, D2: output columns, E: experts.

    Args:
        a (nl.NkiTensor): [T, D1], bf16, fp16 or fp32 token rows, grouped by expert.
        b (nl.NkiTensor): [T, D2] token rows in a's dtype.
        offs (nl.NkiTensor): [E] int32 cumulative expert end offsets, nondecreasing, ``offs[E - 1] <= T``.

    Returns:
        nl.NkiTensor: [E + 1, D1, D2] in a's dtype when the flat kernel runs, whose slot ``E`` is scratch, else
        [E, D1, D2]. ``grouped_mm_2d_2d_output_shape`` returns which. An expert with no rows gets zeros. The flat
        kernel's groups of 1024 rows each store their running sum, the expert's last group into the expert and the
        others into slot ``E``, so no group branches on device; an expert of n groups writes D1 x D2 n times.

    Notes:
        - No kernel takes a dtype other than bf16, fp16 or fp32, E outside [1, 65535], T < 128, or an expert's
          D1 x D2 result of 2**31 elements or more.
        - The flat kernel needs a 2-byte dtype, T >= 1024, E <= 1024, T, D1 and D2 below 2**23, and even per-core
          output widths. The per-expert kernel needs E >= 2 and D2 divisible by the program count. So one expert
          needs the flat kernel, with T >= 1024 and a 2-byte dtype: fp32 with one expert is always rejected. A call
          that fits neither kernel's SBUF is rejected too.
        - Accumulates in fp32.
        - ``grouped_mm_2d_2d_supported`` reports whether a call is accepted, and why not, without tracing.
    """
    plan = _plan_2d_2d(a=a, b=b, offs=offs)
    if plan.kernel == "ragged":
        return grouped_mm_ragged_2d_2d(a=a, b=b, offs=offs)
    return grouped_mm_flat_2d_2d(a=a, b=b, offs=offs, plan=plan)


def grouped_mm_2d_3d_supported(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    num_experts: int,
    dtype: Any,
    platform: str = "trn2",
    lnc: int = 1,
    b_transposed: bool = False,
    dma_transpose: bool = DMA_TRANSPOSE,
) -> tuple[bool, str]:
    """
    Host-side check of whether ``grouped_mm_2d_3d`` accepts a call, without tracing the kernel.

    Args:
        a_shape (tuple[int, ...]): Shape of ``a``.
        b_shape (tuple[int, ...]): Shape of ``b``.
        num_experts (int): Length of ``offs``.
        dtype (Any): Element dtype of ``a`` and ``b`` as a string, numpy, torch or NKI dtype.
        platform (str): Target platform name, e.g. "trn2" or "trn3".
        lnc (int): Launch grid size: logical NeuronCores per program grid.
        b_transposed (bool): As in ``grouped_mm_2d_3d``.
        dma_transpose (bool): As in ``grouped_mm_2d_3d``.

    Returns:
        (bool, str): (True, "") when supported, else (False, reason).
    """
    target, reason = _host_target(platform=platform, lnc=lnc, dma_transpose=dma_transpose)
    itemsize = _ITEMSIZE.get(_dtype_name(dtype))
    if reason:
        return False, reason
    if itemsize is None:
        return False, f"dtype {_dtype_name(dtype)} is not bfloat16, float16 or float32"
    if len(a_shape) != 2 or len(b_shape) != 3:
        return False, f"a must be 2D and b 3D: {a_shape=} {b_shape=}"
    (r, d), (e, *wd) = a_shape, b_shape
    d_b, f = (wd[1], wd[0]) if b_transposed else (wd[0], wd[1])
    if d_b != d or e != num_experts:
        return False, f"shape mismatch: {a_shape=} {b_shape=} {num_experts=} {b_transposed=}"
    plan, reason = plan_2d_3d(r=r, d=d, d2=f, g=e, itemsize=itemsize, target=target, b_transposed=b_transposed)
    return plan is not None, reason


def grouped_mm_2d_2d_supported(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    num_experts: int,
    dtype: Any,
    platform: str = "trn2",
    lnc: int = 1,
) -> tuple[bool, str]:
    """
    Host-side check of whether ``grouped_mm_2d_2d`` accepts a call, without tracing the kernel.

    Args:
        a_shape (tuple[int, ...]): Shape of ``a``.
        b_shape (tuple[int, ...]): Shape of ``b``.
        num_experts (int): Length of ``offs``.
        dtype (Any): Element dtype of ``a`` and ``b`` as a string, numpy, torch or NKI dtype.
        platform (str): Target platform name, e.g. "trn2" or "trn3".
        lnc (int): Launch grid size: logical NeuronCores per program grid.

    Returns:
        (bool, str): (True, "") when supported, else (False, reason).
    """
    plan, reason = _host_plan_2d_2d(
        a_shape=a_shape, b_shape=b_shape, num_experts=num_experts, dtype=dtype, platform=platform, lnc=lnc
    )
    return plan is not None, reason


def grouped_mm_2d_2d_output_shape(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    num_experts: int,
    dtype: Any,
    platform: str = "trn2",
    lnc: int = 1,
) -> tuple[int, int, int]:
    """
    Shape of ``grouped_mm_2d_2d``'s result for a supported call: [E + 1, D1, D2] when the flat kernel runs, whose
    slot ``E`` is scratch, else [E, D1, D2].

    Args:
        a_shape (tuple[int, ...]): Shape of ``a``.
        b_shape (tuple[int, ...]): Shape of ``b``.
        num_experts (int): Length of ``offs``.
        dtype (Any): Element dtype of ``a`` and ``b`` as a string, numpy, torch or NKI dtype.
        platform (str): Target platform name, e.g. "trn2" or "trn3".
        lnc (int): Launch grid size: logical NeuronCores per program grid.

    Returns:
        tuple[int, int, int]: The result shape.

    Raises:
        ValueError: The call is not supported; the message is ``grouped_mm_2d_2d_supported``'s reason.
    """
    plan, reason = _host_plan_2d_2d(
        a_shape=a_shape, b_shape=b_shape, num_experts=num_experts, dtype=dtype, platform=platform, lnc=lnc
    )
    if plan is None:
        raise ValueError(reason)
    return (num_experts + (plan.kernel == "flat"), a_shape[1], b_shape[1])


def _host_plan_2d_2d(
    a_shape: tuple[int, ...], b_shape: tuple[int, ...], num_experts: int, dtype: Any, platform: str, lnc: int
) -> tuple[Plan2d2d | None, str]:
    target, reason = _host_target(platform=platform, lnc=lnc)
    itemsize = _ITEMSIZE.get(_dtype_name(dtype))
    if reason:
        return None, reason
    if itemsize is None:
        return None, f"dtype {_dtype_name(dtype)} is not bfloat16, float16 or float32"
    if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[0] != b_shape[0]:
        return None, f"a and b must be 2D with equal row counts: {a_shape=} {b_shape=}"
    return plan_2d_2d(t=a_shape[0], d1=a_shape[1], d2=b_shape[1], g=num_experts, itemsize=itemsize, target=target)


def _host_target(platform: str, lnc: int, dma_transpose: bool = DMA_TRANSPOSE) -> tuple[Target, str]:
    family = str(getattr(platform, "value", platform)).split("_")[0]
    target = Target(lnc=max(lnc, 1), trn3=family not in _PRE_TRN3, dma_transpose=dma_transpose)
    if family not in _PLATFORMS:
        return target, f"platform {platform!r} is not one of {sorted(_PLATFORMS)}"
    if lnc < 1:
        return target, f"{lnc=} must be at least 1"
    return target, ""


def _zero_rows_past(out: nl.NkiTensor, offs: nl.NkiTensor) -> None:
    """Write zeros to rows ``offs[E - 1]:`` of ``out`` [R, F], this program's column slice of them.

    The row count is read on device: whole 128-row tiles in a loop, then the remaining rows in one count-limited
    store, which a loop of 0 or 1 iterations skips when there are none. The kernels write no row past
    ``offs[E - 1]``, so these stores do not overlap theirs. The zero tile is set once, before the loops: the compiler
    orders instructions before a fori_loop ahead of those in its body.
    """
    rows, cols = out.shape
    num_experts = offs.shape[0]
    num_progs = nl.num_programs(0)
    kernel_assert(rows < MAX_ROWS_2D_3D, f"{rows=} must be below {MAX_ROWS_2D_3D} for the fp32 row arithmetic")
    width = cols // num_progs
    col0 = nl.program_id(0) * width
    chunk = min(width, _ZERO_CHUNK)

    # [last, tail tiles, remaining rows, 1 if any remain] as int32 on one partition.
    vals = nl.ndarray((1, 4), nl.int32, nl.sbuf)
    nisa.dma_copy(vals.ap([[4, 1], [1, 1]], 0), offs.ap([[num_experts, 1], [1, 1]], num_experts - 1))
    tail = nl.ndarray((1, 1), nl.int32, nl.sbuf)
    nisa.tensor_scalar(tail, vals.ap([[4, 1], [1, 1]], 0), nl.multiply, -1, op1=nl.add, operand1=rows)
    nisa.tensor_scalar(tail, tail, nl.maximum, 0)
    nisa.tensor_scalar(vals.ap([[4, 1], [1, 1]], 1), tail, nl.right_shift, LOG_TILE)
    nisa.tensor_scalar(vals.ap([[4, 1], [1, 1]], 2), tail, nl.bitwise_and, TILE - 1)
    nisa.tensor_scalar(vals.ap([[4, 1], [1, 1]], 3), vals.ap([[4, 1], [1, 1]], 2), nl.add, TILE - 1)
    nisa.tensor_scalar(vals.ap([[4, 1], [1, 1]], 3), vals.ap([[4, 1], [1, 1]], 3), nl.right_shift, LOG_TILE)
    last = nisa.scalar_load(vals.ap([[4, 1], [1, 1]], 0))
    full_tiles = nisa.scalar_load(vals.ap([[4, 1], [1, 1]], 1))
    has_rest = nisa.scalar_load(vals.ap([[4, 1], [1, 1]], 3))

    zeros = nl.ndarray((TILE, chunk), out.dtype, nl.sbuf)
    nisa.memset(zeros, 0)

    def full_tile(i: Scalar) -> None:
        for c0 in range(0, width, chunk):
            w = min(chunk, width - c0)
            nisa.dma_copy(
                out.ap([[cols, TILE], [1, w]], col0 + c0, scalar_offset=last + i * TILE, indirect_dim=0),
                zeros.ap([[chunk, TILE], [1, w]]),
            )

    def rest(_i: Scalar) -> None:
        count = nisa.register_alloc()
        nisa.register_load(count, vals.ap([[4, 1], [1, 1]], 2))
        base = last + full_tiles * TILE
        for c0 in range(0, width, chunk):
            w = min(chunk, width - c0)
            nisa.dma_copy(
                out.ap([[cols, count], [1, w]], col0 + c0, scalar_offset=base, indirect_dim=0),
                zeros.ap([[chunk, count], [1, w]]),
            )

    if rows >= TILE:
        nl.fori_loop(0, full_tiles, full_tile)
    nl.fori_loop(0, has_rest, rest)


def _dtype_name(dtype: Any) -> str:
    """Bare dtype name ("float32") of a string, numpy, torch or NKI dtype."""
    if isinstance(dtype, type):
        return dtype.__name__
    name = getattr(dtype, "name", None)
    return name if isinstance(name, str) else str(dtype).split(".")[-1]


def _trn3() -> bool:
    version = nisa.get_nc_version()
    kernel_assert(version != nisa.nc_version.gen2, f"grouped_mm runs on trn2 and later: {version=}")
    return version != nisa.nc_version.gen3


def _check_operands(a: nl.NkiTensor, b: nl.NkiTensor, offs: nl.NkiTensor) -> int:
    kernel_assert(a.dtype == b.dtype and a.dtype in _DTYPES, f"a and b must share a bf16/fp16/fp32 dtype: {a.dtype=}")
    kernel_assert(len(a.shape) == 2, f"a must be 2D: {a.shape=}")
    kernel_assert(len(offs.shape) == 1 and offs.dtype == nl.int32, f"offs must be 1D int32: {offs.shape=}")
    return 2 if a.dtype in (nl.bfloat16, nl.float16) else 4


def _plan_2d_3d(
    a: nl.NkiTensor, b: nl.NkiTensor, offs: nl.NkiTensor, b_transposed: bool, dma_transpose: bool
) -> Plan2d3d:
    itemsize = _check_operands(a=a, b=b, offs=offs)
    kernel_assert(len(b.shape) == 3, f"b must be 3D: {b.shape=}")
    r, d = a.shape
    e, d_b, f = (b.shape[0], b.shape[2], b.shape[1]) if b_transposed else b.shape
    kernel_assert(d_b == d and e == offs.shape[0], f"shape mismatch: {a.shape=} {b.shape=} {offs.shape=}")
    target = Target(
        lnc=nl.num_programs(0), trn3=_trn3(), dma_transpose=dma_transpose, sbuf_bytes=nl.tile_size.sbuf_fmax_bytes
    )
    plan, reason = plan_2d_3d(r=r, d=d, d2=f, g=e, itemsize=itemsize, target=target, b_transposed=b_transposed)
    kernel_assert(plan is not None, f"grouped_mm_2d_3d does not take {a.shape=} {b.shape=}: {reason}")
    return plan


def _plan_2d_2d(a: nl.NkiTensor, b: nl.NkiTensor, offs: nl.NkiTensor) -> Plan2d2d:
    itemsize = _check_operands(a=a, b=b, offs=offs)
    kernel_assert(len(b.shape) == 2 and b.shape[0] == a.shape[0], f"shape mismatch: {a.shape=} {b.shape=}")
    t, d1 = a.shape
    target = Target(lnc=nl.num_programs(0), trn3=_trn3(), sbuf_bytes=nl.tile_size.sbuf_fmax_bytes)
    plan, reason = plan_2d_2d(t=t, d1=d1, d2=b.shape[1], g=offs.shape[0], itemsize=itemsize, target=target)
    kernel_assert(plan is not None, f"grouped_mm_2d_2d does not take {a.shape=} {b.shape=}: {reason}")
    return plan
