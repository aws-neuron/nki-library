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

"""torch.nn.functional.interpolate on trn2 by static polyphase blends or banded matmuls, without gathers."""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from ._interpolate_planner import (
    BAND_W_OUT,
    DTYPE_BYTES,
    P_MAX,
    TRN2_SBUF_BYTES,
    AxisPlan,
    BandAxis,
    BandPlan,
    Epilogue,
    KronPlan,
    Plan,
    Tile,
    VolumePlan,
    dge_pieces,
    dtype_name,
    plan_backward,
    plan_call,
    plan_copy,
    plan_fused_call,
)

# ScalarE's time per element relative to VectorE's for copies: fp32 and 16-bit
_SCALAR_COST = {4: 1.0, 2: 2.5}
_BIAS_COLUMNS = 2  # per-partition bias columns in rotation across tiles
# the epilogue's activations as Scalar Engine functions
_ACT_OPS = {
    "none": nl.copy,
    "relu": nl.relu,
    "sigmoid": nl.sigmoid,
    "tanh": nl.tanh,
    "silu": nl.silu,
    "gelu": nl.gelu,
}


@nki.jit
def interpolate(
    input: nl.NkiTensor,
    size: Optional[int | tuple[int, ...]] = None,
    scale_factor: Optional[float | tuple[float, ...]] = None,
    mode: str = "nearest",
    align_corners: Optional[bool] = None,
    recompute_scale_factor: Optional[bool] = None,
    antialias: bool = False,
    out_scale: float = 1.0,
    bias: Optional[nl.NkiTensor] = None,
    activation: str = "none",
    out: Optional[nl.NkiTensor] = None,
    out_channel_offset: int = 0,
) -> nl.NkiTensor:
    """
    Resize input as torch.nn.functional.interpolate, for 3-D (linear, nearest, area), 4-D (bilinear, bicubic,
    lanczos, nearest, area) and 5-D (trilinear, nearest, area) input.

    Supported range: any N and C; H, W, Ho, Wo from 1 to 2^24 - 1. Axes whose resize has a period of at most 16
    outputs (integer up-scales 1-16x, integer down-scales, rational scales p/q with p <= 16, and the sizes and
    align_corners=True resizes whose float32 scale is such a fraction) take the polyphase path, at most 2048 unrolled
    steps (128 rows of (N, C, H) by one column chunk each) per program. Any other resize takes the banded Tensor
    Engine path, as long as each output reads at most 128 inputs per axis (down-scales up to about 64x for linear,
    area windows of at most 128) and a program has at most 8192 matmuls. Validated on trn2 from 1 x 1 to
    2160 x 3840 inputs and up to 16000 columns, and benchmarked on 32 x 32 to 3840 x 2160 maps (2.0-23x faster than
    torch-neuronx's lowering).

    Resize coordinates depend only on shapes and options, so the planner computes PyTorch's taps and float32
    weights for every output index of each axis and finds their period: p consecutive outputs whose taps repeat,
    shifted by q inputs, for the next p (an integer up-scale s has p = s, q = 1; a down-scale d has p = 1, q = d;
    1.5x has p = 3, q = 2). Each of the p output phases is then a fixed blend of statically shifted input rows (H)
    or columns (W), so the kernel needs no gathers and no matrices. Rows of the flattened (N, C, H) space go on the
    partitions, several consecutive periods of rows per partition, loaded as whole-row DMAs together with the
    neighbouring rows the taps need (clamped at each channel's first and last row; hardware-DGE descriptors, so
    GpSimd stays idle). Each phase blends strided views on the Scalar Engine (the second tap's
    product) and the Vector Engine (the first tap's fused multiply-add): one pass into an fp32 intermediate, the
    other into the output tile, in the order the planner's cost model picks. Phases interleave in SBUF, so every
    partition stores its output rows as contiguous runs; a 16-bit output's last pass writes fp32 and is rounded
    once by a contiguous copy. Nearest copies its single tap with stride-0 (broadcast) access patterns instead.
    Edge outputs, whose taps PyTorch clamps, read the replicated edge rows and columns; the planner checks that
    this equals PyTorch's taps at every output (nearest exactly, linear within PyTorch's own float32 coordinate
    rounding) and rejects the call otherwise. With LNC=2 the two programs take halves of the steps; a program
    without steps (a call of one step) allocates nothing, and makes the same shared constants as the other program.

    An axis without such a period (37 -> 100, align_corners=True 64 -> 128, an adaptive area window) makes the call
    take the banded path instead: out = MH^T x MW per plane on the Tensor Engine in fp32, with PyTorch's float32
    operators built on the host while tracing and kept in SBUF as blocks of at most 128 inputs by 128 (H) or 512 (W)
    outputs, so the work stays proportional to the taps instead of to the axis length. Small planes share each load,
    store and matmul (side by side in the stationary, against a block-diagonal operator). A periodic call also takes
    the banded path when the planner's time model puts it well below the polyphase path (bicubic 2x, whose four taps
    per phase cost the engines more than the matmuls).

    Input planes of at most 128 elements (8 x 8 maps, 3-D rows of up to 128) can take the small-plane path, when its
    time model is lower: out[m, :] = x[m, :] K with the whole-plane operator K = kron(MH^T, MW^T) [H W, Ho Wo]
    resident in SBUF, planes on the output partitions. Each tile of 128 planes is one load, one Tensor Engine
    transpose and one fp32 matmul per 512 output columns, and each plane's output is one contiguous store.

    antialias=True (bilinear, bicubic, lanczos) uses PyTorch's antialiased rows (_aa_row: the filter widened by the
    down-scale factor, renormalized at the edges) on the same paths: bilinear up-scales are periodic (polyphase);
    down-scales, and bicubic and lanczos up-scales, whose edge windows renormalize, are banded. lanczos
    (antialias=True only, as in torch) is Pillow's LANCZOS: a Lanczos-3 windowed sinc of 6 taps.

    5-D input [N, C, D, H, W] runs as two separable stages: the (H, W) resize of N C D planes and the D resize of
    N C planes of D rows by H W columns, in the order that keeps the intermediate smaller. The intermediate is fp32 in
    shared HBM (one rounding of the output, as for 4-D); at LNC=2 both programs write their halves of it and meet at a
    core barrier before either reads it. An identity stage is dropped.

    Fused epilogue (3-D and 4-D input): out = activation(out_scale * resized + bias[c]) is applied to each output tile
    in SBUF before its store, so a following scale, per-channel bias or activation costs no HBM round trip. On the
    polyphase path it replaces a 16-bit output's rounding copy (or adds one pass over an fp32 or nearest tile), split
    between the Scalar Engine (activation with the tile's per-partition bias column) and the Vector Engine (scale,
    bias and relu as tensor_scalar ops); on the banded path it is the PSUM eviction. With out given, the result is
    written into channels out_channel_offset .. + C of out (a torch.cat of resized maps without the copy) and out is
    returned; its other channels are left as they are.

    Dimensions:
        N: Batch size
        C: Channels
        H, W: Input height and width (H = 1 for 3-D input)
        Ho, Wo: Output height and width

    Args:
        input (nl.NkiTensor): [N, C, H, W], [N, C, W] or [N, C, D, H, W], float32, bfloat16 or float16.
        size (Optional[int | tuple[int, ...]]): Output size, an int or one int per spatial axis (exclusive with
            scale_factor).
        scale_factor (Optional[float | tuple[float, ...]]): A float or one float per spatial axis.
        mode (str): "nearest", "nearest-exact", "bilinear" (4-D), "bicubic" (4-D), "lanczos" (4-D, with
            antialias=True), "linear" (3-D), "trilinear" (5-D) or "area".
        align_corners (Optional[bool]): As torch, for the linear modes only (None means False); lanczos refuses True.
        recompute_scale_factor (Optional[bool]): As torch: True computes the coordinates from the output size.
        antialias (bool): As torch, for bilinear, bicubic and lanczos: the separable antialias filters (triangle,
            cubic with A = -0.5, or Lanczos-3) widened by the down-scale factor, normalized at the edges.
        out_scale (float): Factor of the resized values (1.0: none).
        bias (Optional[nl.NkiTensor]): [C] per-channel bias added after out_scale, float32 or input's dtype.
        activation (str): "none", "relu", "sigmoid", "tanh", "silu" or "gelu" (erf), applied last.
        out (Optional[nl.NkiTensor]): [N, total, Ho, Wo] (or [N, total, Wo]) in input's dtype to write channels
            out_channel_offset .. + C of; None allocates the output.
        out_channel_offset (int): First channel of out written (0 without out).

    Returns:
        output (nl.NkiTensor): [N, C, Ho, Wo] (or [N, C, Wo], [N, C, Do, Ho, Wo]) in input's dtype; out when given.

    Pseudocode:
        if an axis has no period of at most 16 outputs:                                  # banded path
            for plane m, H chunk, W chunk: out[m] = (x[m]^T MH_block)^T MW_block           # two fp32 matmuls
            return
        for each axis: taps[r] = [(offset, weight)] of output phase r, period p outputs / q inputs
        for step (tile of 128 (plane, row block) units, column chunk) of this program:
            rows = input rows q*k + offset of the block's periods, clamped to the plane   # whole-row DMAs
            pad the chunk's edge columns by replication                                   # on-chip copies
            mid[p*k + r, :] = sum over taps of weight * rows[q*k + offset, :]             # H pass (or W first)
            out[:, p*j + r] = sum over taps of weight * mid[:, q*j + offset]              # W pass
            out = activation(out_scale * out + bias[channel of each partition])           # when fused
            store out rows into out's channel slice                                       # contiguous runs
    """
    kernel_assert(nisa.get_nc_version() == nisa.nc_version.gen3, "interpolate supports trn2 (NeuronCore-v3) only")
    dt_name = dtype_name(input.dtype)
    kernel_assert(dt_name != "", f"input dtype must be float32, bfloat16 or float16, got {input.dtype}")
    _, n_prgs, prg_id = get_verified_program_sharding_info("interpolate", (0, 1))
    bias_shape = None
    if bias is not None:
        bias_shape = tuple(bias.shape)
        kernel_assert(
            dtype_name(bias.dtype) != "", f"bias dtype must be float32, bfloat16 or float16, got {bias.dtype}"
        )
    out_shape = None
    if out is not None:
        out_shape = tuple(out.shape)
        kernel_assert(dtype_name(out.dtype) == dt_name, f"out dtype {out.dtype} must be input's {input.dtype}")
    plan, epilogue, reason = plan_fused_call(
        tuple(input.shape),
        size,
        scale_factor,
        mode,
        align_corners,
        recompute_scale_factor,
        antialias,
        DTYPE_BYTES[dt_name],
        nl.tile_size.sbuf_fmax_bytes,
        n_prgs,
        out_scale,
        bias_shape,
        activation,
        out_shape,
        out_channel_offset,
    )
    kernel_assert(plan is not None, f"interpolate: {reason}")
    if plan.volumetric:
        return _volume(input, plan, n_prgs, prg_id)
    output = out
    if output is None:
        alloc_shape = (plan.N, plan.C, plan.Ho, plan.Wo)
        if len(input.shape) == 3:
            alloc_shape = (plan.N, plan.C, plan.Wo)
        output = nl.ndarray(alloc_shape, dtype=input.dtype, buffer=nl.shared_hbm)
    _run_plan(input, output, plan, n_prgs, prg_id, epilogue, bias)
    return output


@nki.jit
def interpolate_backward(
    grad_output: nl.NkiTensor,
    input_size: tuple,
    size: Optional[int | tuple[int, ...]] = None,
    scale_factor: Optional[float | tuple[float, ...]] = None,
    mode: str = "nearest",
    align_corners: Optional[bool] = None,
    recompute_scale_factor: Optional[bool] = None,
    antialias: bool = False,
) -> nl.NkiTensor:
    """
    The gradient of interpolate with respect to its input: grad_input for grad_output of the forward call
    F.interpolate(input of input_size, size, scale_factor, mode, align_corners, recompute_scale_factor).

    Supported range: every mode interpolate supports, any N and C, sizes below 2^24, each input index read by
    outputs spanning at most 128 per axis (up-scales up to about 32x for bicubic, 64x for linear), at most 8192
    matmuls per program on the banded path. trn2 only.

    The backward of a resize is its transpose, also a static operator: grad_input[m] = MH grad_output[m] MW^T, with
    the transposed rows (for each input index, the outputs that read it and their float32 weights). It runs on one of
    interpolate's paths, chosen by the same time models. A forward period of p outputs per q inputs transposes to q
    outputs per p inputs, so the polyphase path takes the backward when both transposed axes match that period at
    every index with clamped taps (nearest and area integer scales, bilinear 2x and rational down-scales; not
    bilinear 4x, whose clamped edge outputs pile onto input 0). The banded path takes any other backward, and the
    small-plane path takes gradients of at most 128 elements per plane (an adaptive pool to 7 x 7). There is no
    scatter: every input gathers its outputs' gradients. 5-D input runs the forward call's two separable stages in
    reverse order, each as its backward, through an fp32 shared-HBM intermediate (a core barrier between them at
    LNC=2), in the order that keeps the intermediate smaller.

    Dimensions:
        N: Batch size
        C: Channels
        D, H, W: Input depth (5-D only), height and width of the forward call (H = 1 for 3-D)
        Do, Ho, Wo: Its output depth, height and width

    Args:
        grad_output (nl.NkiTensor): [N, C, Ho, Wo], [N, C, Wo] or [N, C, Do, Ho, Wo], float32, bfloat16 or float16.
        input_size (tuple): The forward input's shape, (N, C, H, W), (N, C, W) or (N, C, D, H, W).
        size (Optional[int | tuple[int, ...]]): As the forward call.
        scale_factor (Optional[float | tuple[float, ...]]): As the forward call.
        mode (str): As the forward call.
        align_corners (Optional[bool]): As the forward call.
        recompute_scale_factor (Optional[bool]): As the forward call.
        antialias (bool): As the forward call.

    Returns:
        grad_input (nl.NkiTensor): [N, C, H, W] (or [N, C, W], [N, C, D, H, W]) in grad_output's dtype.

    Pseudocode:
        MH^T, MW^T = transposed PyTorch operators of the forward call
        if both transposed axes have a period of at most 16 outputs: interpolate's polyphase steps with their taps
        else: for plane m, H chunk, W chunk: grad_input[m] = (grad_output[m]^T MH^T_block)^T MW^T_block
    """
    kernel_assert(nisa.get_nc_version() == nisa.nc_version.gen3, "interpolate supports trn2 (NeuronCore-v3) only")
    dt_name = dtype_name(grad_output.dtype)
    kernel_assert(dt_name != "", f"grad_output dtype must be float32, bfloat16 or float16, got {grad_output.dtype}")
    _, n_prgs, prg_id = get_verified_program_sharding_info("interpolate_backward", (0, 1))
    plan, reason = plan_backward(
        tuple(input_size),
        tuple(grad_output.shape),
        size,
        scale_factor,
        mode,
        align_corners,
        recompute_scale_factor,
        DTYPE_BYTES[dt_name],
        nl.tile_size.sbuf_fmax_bytes,
        n_prgs,
        antialias,
    )
    kernel_assert(plan is not None, f"interpolate_backward: {reason}")
    if plan.volumetric:
        return _volume(grad_output, plan, n_prgs, prg_id)
    grad_input = nl.ndarray(tuple(input_size), dtype=grad_output.dtype, buffer=nl.shared_hbm)
    _run_plan(grad_output, grad_input, plan, n_prgs, prg_id)
    return grad_input


def interpolate_supported(
    input_shape: tuple[int, ...],
    size: Optional[int | tuple[int, ...]] = None,
    scale_factor: Optional[float | tuple[float, ...]] = None,
    mode: str = "nearest",
    align_corners: Optional[bool] = None,
    recompute_scale_factor: Optional[bool] = None,
    dtype: str = "float32",
    platform: str = "trn2",
    antialias: bool = False,
    out_scale: float = 1.0,
    bias_shape: Optional[tuple[int, ...]] = None,
    activation: str = "none",
    out_shape: Optional[tuple[int, ...]] = None,
    out_channel_offset: int = 0,
    lnc: int = 2,
) -> tuple[bool, str]:
    """
    Whether interpolate accepts a call, decided on the host without tracing the kernel: the checks interpolate makes
    while tracing (options, shapes, each axis's period or band, SBUF fit and the unroll budgets), so that a
    framework can route the call to the kernel or keep its own lowering. True does not say that the kernel is the
    faster choice.

    Args:
        input_shape (tuple[int, ...]): [N, C, H, W] or [N, C, W].
        size (Optional[int | tuple[int, ...]]): As F.interpolate.
        scale_factor (Optional[float | tuple[float, ...]]): As F.interpolate.
        mode (str): As F.interpolate.
        align_corners (Optional[bool]): As F.interpolate.
        recompute_scale_factor (Optional[bool]): As F.interpolate.
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        platform (str): The Neuron platform ("trn1", "trn2", "trn3"). interpolate runs on trn2 only.
        antialias (bool): As F.interpolate (bilinear, bicubic and lanczos only; lanczos needs it).
        out_scale (float): As interpolate.
        bias_shape (Optional[tuple[int, ...]]): The bias's shape, None without a bias.
        activation (str): As interpolate.
        out_shape (Optional[tuple[int, ...]]): The out tensor's shape, None without one.
        out_channel_offset (int): As interpolate.
        lnc (int): Programs the call is split between (1 or 2); the unroll budget is per program.

    Returns:
        tuple[bool, str]: (supported, the reason when not).
    """
    if platform != "trn2":
        return False, f"platform {platform} is not supported (trn2 only)"
    if dtype not in DTYPE_BYTES:
        return False, f"dtype {dtype} is not supported (float32, bfloat16, float16)"
    if bias_shape is not None:
        bias_shape = tuple(int(d) for d in bias_shape)
    if out_shape is not None:
        out_shape = tuple(int(d) for d in out_shape)
    plan, _, reason = plan_fused_call(
        tuple(int(d) for d in input_shape),
        size,
        scale_factor,
        mode,
        align_corners,
        recompute_scale_factor,
        antialias,
        DTYPE_BYTES[dtype],
        TRN2_SBUF_BYTES,
        max(1, int(lnc)),
        out_scale,
        bias_shape,
        activation,
        out_shape,
        int(out_channel_offset),
    )
    return plan is not None, reason


def interpolate_backward_supported(
    input_shape: tuple[int, ...],
    size: Optional[int | tuple[int, ...]] = None,
    scale_factor: Optional[float | tuple[float, ...]] = None,
    mode: str = "nearest",
    align_corners: Optional[bool] = None,
    recompute_scale_factor: Optional[bool] = None,
    dtype: str = "float32",
    platform: str = "trn2",
    antialias: bool = False,
    lnc: int = 2,
) -> tuple[bool, str]:
    """
    Whether interpolate_backward accepts the backward of a forward call, decided on the host without tracing: the
    checks it makes while tracing (options, each axis's transposed band, SBUF fit and the unroll budget).

    Args:
        input_shape (tuple[int, ...]): The forward input's shape, [N, C, H, W], [N, C, W] or [N, C, D, H, W].
        size (Optional[int | tuple[int, ...]]): As F.interpolate.
        scale_factor (Optional[float | tuple[float, ...]]): As F.interpolate.
        mode (str): As F.interpolate.
        align_corners (Optional[bool]): As F.interpolate.
        recompute_scale_factor (Optional[bool]): As F.interpolate.
        dtype (str): The gradient's dtype name: "float32", "bfloat16" or "float16".
        platform (str): The Neuron platform; trn2 only.
        antialias (bool): As F.interpolate.
        lnc (int): Programs the call is split between (1 or 2).

    Returns:
        tuple[bool, str]: (supported, the reason when not).
    """
    if platform != "trn2":
        return False, f"platform {platform} is not supported (trn2 only)"
    if dtype not in DTYPE_BYTES:
        return False, f"dtype {dtype} is not supported (float32, bfloat16, float16)"
    shape = tuple(int(d) for d in input_shape)
    plan, reason = plan_call(
        shape,
        size,
        scale_factor,
        mode,
        align_corners,
        recompute_scale_factor,
        antialias,
        DTYPE_BYTES[dtype],
        TRN2_SBUF_BYTES,
        max(1, int(lnc)),
    )
    if plan is None:
        return False, reason
    if plan.volumetric:
        grad_shape = plan.out_shape
    elif len(shape) == 3:
        grad_shape = (plan.N, plan.C, plan.Wo)
    else:
        grad_shape = (plan.N, plan.C, plan.Ho, plan.Wo)
    plan, reason = plan_backward(
        shape,
        grad_shape,
        size,
        scale_factor,
        mode,
        align_corners,
        recompute_scale_factor,
        DTYPE_BYTES[dtype],
        TRN2_SBUF_BYTES,
        max(1, int(lnc)),
        antialias,
    )
    return plan is not None, reason


# ----------------------------------------------------------------------------------------------------------------
# device code


def _run_plan(
    src: nl.NkiTensor,
    dst: nl.NkiTensor,
    plan,
    n_prgs: int,
    prg_id: int,
    epi: Optional[Epilogue] = None,
    bias: Optional[nl.NkiTensor] = None,
):
    """
    Run a 2-D plan (Plan or BandPlan) of plan.N * plan.C planes from src [.., H, W] to dst [.., Ho, Wo] (any shapes
    with those elements; their dtypes may differ, as a 5-D call's fp32 intermediate does), with the epilogue epi:
    dst then has N * epi.total_channels planes, of which the call writes its channel slice.
    """
    N, C, H, W = plan.N, plan.C, plan.H, plan.W
    M = N * C
    if epi is None:
        epi = Epilogue(1.0, False, "none", C, 0)
    if plan.banded and plan.kron:
        _kron(
            src.reshape((M, H * W)),
            dst.reshape((N * epi.total_channels, plan.Ho * plan.Wo)),
            plan,
            n_prgs,
            prg_id,
            src.dtype,
            dst.dtype,
            epi,
            bias,
        )
        return
    if plan.banded:
        _banded(
            src.reshape((M, H, W)),
            dst.reshape((N * epi.total_channels, plan.Ho, plan.Wo)),
            plan,
            n_prgs,
            prg_id,
            src.dtype,
            dst.dtype,
            epi,
            bias,
        )
        return
    x = src.reshape((M * H, W))
    y = dst.reshape((N * epi.total_channels * plan.Ho, plan.Wo))
    if plan.copy:
        _copy_planes(x.reshape((M, H * W)), dst.reshape((N * epi.total_channels, H * W)), plan, n_prgs, prg_id, epi)
        return
    # this program's share of the (tile, column chunk) steps: a contiguous, balanced range
    total = len(plan.tiles) * len(plan.chunks)
    per = div_ceil(total, n_prgs)
    step_start = min(total, per * prg_id)
    step_end = min(total, step_start + per)
    if step_start == step_end:
        return  # no steps for this program (fewer steps than programs), so no buffers either
    sets = _alloc_sets(plan, src.dtype, dst.dtype)
    cols = []
    if epi.has_bias:
        for _ in range(_BIAS_COLUMNS):
            cols.append(_BiasColumn(bias.dtype))
    col = None
    col_key = -1
    col_count = 0
    for step in range(step_start, step_end):
        tile_idx, chunk_idx = divmod(step, len(plan.chunks))
        tile = plan.tiles[tile_idx]
        chunk_start, chunk_periods = plan.chunks[chunk_idx]
        bufs = sets[(step - step_start) % len(sets)]
        if epi.has_bias and (step == step_start or chunk_idx == 0):
            # the tile's per-partition bias column, rebuilt only when its channels change
            key = tile_idx
            if plan.block_major:
                key = tile.groups[0].plane_start % C
            if key != col_key:
                col = cols[col_count % len(cols)]
                col_count = col_count + 1
                col_key = key
                _fill_bias_column(bias, plan, tile, col)
        c_lo, c_hi = _load_tile(x, plan, tile, chunk_start, chunk_periods, bufs)
        _pad_columns(plan, tile.parts, chunk_periods, bufs, c_lo, c_hi)
        eng = _Engines(plan.elem_bytes)
        if plan.nearest:
            _nearest_pass(plan, tile.parts, chunk_periods, bufs, eng)
        else:
            _linear_passes(plan, tile.parts, chunk_periods, bufs, eng, epi, col)
        if epi.compute and (plan.nearest or bufs.tmp is None):
            rows = plan.h_axis.p * plan.G
            out_cols = plan.w_axis.p * chunk_periods
            view = bufs.out[0 : tile.parts, 0:rows, 0:out_cols]
            _epilogue_pass(eng, epi, view, view, col, tile.parts, rows, out_cols)
        _store_tile(y, plan, tile, chunk_start, chunk_periods, bufs, epi)


def _copy_planes(x: nl.NkiTensor, y: nl.NkiTensor, plan: Plan, n_prgs: int, prg_id: int, epi: Epilogue):
    """
    Both axes identity and no epilogue to compute: x [M, H W] into planes of y [N total, H W] by DMA, split between
    the programs by planes (by rows when the slice is the whole output: one contiguous copy).
    """
    M = plan.N * plan.C
    if epi.total_channels == plan.C:
        x = x.reshape((M * plan.H, plan.W))
        y = y.reshape((M * plan.H, plan.W))
        M = M * plan.H
    per = div_ceil(M, n_prgs)
    start = min(M, per * prg_id)
    end = min(M, start + per)
    if start < end:
        runs = [(start, end - start)]
        if epi.total_channels != plan.C:
            runs = epi.plane_runs(start, end - start, plan.C)
        for run_idx in range(len(runs)):
            first, count = runs[run_idx]
            out_first = first
            if epi.total_channels != plan.C:
                out_first = epi.out_plane(first, plan.C)
            nisa.dma_copy(
                dst=y[out_first : out_first + count, :],
                src=x[first : first + count, :],
                dge_mode=nisa.dge_mode.hwdge,
            )


class _BiasColumn(nl.NKIObject):
    """A tile's per-partition bias (fp32 for the epilogue; raw in a 16-bit bias's dtype before widening)."""

    def __init__(self, dt: nki.dtype):
        self.f32 = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        self.raw = self.f32
        self.widen = dt != nl.float32
        if self.widen:
            self.raw = nl.ndarray((P_MAX, 1), dtype=dt, buffer=nl.sbuf)


def _fill_bias_column(bias: nl.NkiTensor, plan: Plan, tile: Tile, col: _BiasColumn):
    """
    col[i] = bias[channel of partition i] for the tile's partitions. Block-major: partition i holds plane
    plane_start + i (modulo M when blocks share the tile, and M is a multiple of C), so _fill_channel_column.
    Plane-major: each run of groups of one plane is a single channel, one stride-0 DMA.
    """
    C = plan.C
    parts = tile.parts
    if plan.block_major:
        _fill_channel_column(bias, C, tile.groups[0].plane_start, parts, col)
        return
    groups = tile.groups
    group_idx = 0
    for _ in range(len(groups)):
        if group_idx < len(groups):
            g = groups[group_idx]
            count = g.part_count
            later = group_idx + 1
            for _ in range(len(groups)):
                if later < len(groups) and groups[later].plane_start == g.plane_start:
                    count = count + groups[later].part_count
                    later = later + 1
            nisa.dma_copy(
                dst=col.raw[g.part_start : g.part_start + count, 0:1],
                src=bias.ap(pattern=[[0, count], [1, 1]], offset=g.plane_start % C),
                dge_mode=nisa.dge_mode.hwdge,
            )
            group_idx = later
    if col.widen:
        nisa.tensor_copy(dst=col.f32[0:parts, 0:1], src=col.raw[0:parts, 0:1], engine=nisa.engine.vector)


class _Set(nl.NKIObject):
    """One buffer set: input window, fp32 intermediate (both linear passes), output tile, fp32 temp (16-bit out)."""

    def __init__(self, inp: nl.NkiTensor, mid: Optional[nl.NkiTensor], out: nl.NkiTensor, tmp: Optional[nl.NkiTensor]):
        self.inp = inp
        self.mid = mid
        self.out = out
        self.tmp = tmp


def _alloc_sets(plan: Plan, dt: nki.dtype, out_dt: nki.dtype) -> list:
    """
    plan.nbuf buffer sets. The input windows are zeroed once (on the Vector Engine) only when some block has fewer
    periods than G: its window rows past the plane are computed and discarded, and must stay finite. Otherwise every
    window row is written by a DMA before each use, and a memset would only delay the first load.
    """
    partial = False
    for tile_idx in range(len(plan.tiles)):
        groups = plan.tiles[tile_idx].groups
        for group_idx in range(len(groups)):
            if groups[group_idx].period_count < plan.G:
                partial = True
    G = plan.G
    Gw = plan.Gw
    in_rows = plan.rows_in(G)
    in_cols = plan.cols_in(Gw)
    out_rows = plan.h_axis.p * G
    out_cols = plan.w_axis.p * Gw
    sets = []
    for _ in range(plan.nbuf):
        inp = nl.ndarray((P_MAX, in_rows, in_cols), dtype=dt, buffer=nl.sbuf)
        if partial:
            nisa.memset(dst=inp, value=0.0, engine=nisa.engine.vector)
        mid = None
        tmp = None
        if not plan.nearest and not plan.h_axis.identity and not plan.w_axis.identity:
            if plan.order == "hw":
                mid = nl.ndarray((P_MAX, out_rows, in_cols), dtype=nl.float32, buffer=nl.sbuf)
            else:
                mid = nl.ndarray((P_MAX, in_rows, out_cols), dtype=nl.float32, buffer=nl.sbuf)
        if not plan.nearest and plan.elem_bytes != 4:
            tmp = nl.ndarray((P_MAX, out_rows, out_cols), dtype=nl.float32, buffer=nl.sbuf)
        out = nl.ndarray((P_MAX, out_rows, out_cols), dtype=out_dt, buffer=nl.sbuf)
        sets.append(_Set(inp, mid, out, tmp))
    return sets


def _load_tile(x: nl.NkiTensor, plan: Plan, tile: Tile, chunk_start: int, chunk_periods: int, bufs: _Set):
    """
    DMA the tile's input rows into bufs.inp: per group the rows its periods need as whole-row runs (the window's
    rows inside the plane in one DMA, then each clamped row of the plane's first or last row), columns of the
    chunk's window inside the input. Returns the window columns [c_lo, c_hi] that hold input columns. The source
    patterns are .ap(): consecutive partitions' windows overlap (a window spans more rows than its partition stride),
    which a tensor view cannot express. Every DMA has hardware-DGE descriptors (static ones cost the host a copy of
    their buffers on every call; GpSimd builds none), cut by dge_pieces so that it spreads over the DMA engines.
    """
    h_axis = plan.h_axis
    w_axis = plan.w_axis
    H = plan.H
    W = plan.W
    in_cols = plan.cols_in(chunk_periods)
    col_origin = w_axis.q * chunk_start + w_axis.lo  # input column of window column 0
    c_lo = max(0, -col_origin)
    c_hi = min(in_cols - 1, W - 1 - col_origin)
    ncols = c_hi - c_lo + 1
    inp = bufs.inp
    for group_idx in range(len(tile.groups)):
        g = tile.groups[group_idx]
        part_stride = g.plane_step * H * W + g.period_step * h_axis.q * W
        pieces = dge_pieces(g.part_count)
        for piece_idx in range(len(pieces)):
            first, count = pieces[piece_idx]
            ps = g.part_start + first
            base = g.plane_start * H * W + col_origin + c_lo + first * part_stride
            if plan.selected:
                rows_per_period = h_axis.hi - h_axis.lo + 1
                nisa.dma_copy(
                    dst=inp[ps : ps + count, 0 : g.period_count * rows_per_period, c_lo : c_hi + 1].reshape_dim(
                        1, (g.period_count, rows_per_period)
                    ),
                    src=x.ap(
                        pattern=[
                            [part_stride, count],
                            [h_axis.q * W, g.period_count],
                            [W, rows_per_period],
                            [1, ncols],
                        ],
                        offset=base + (h_axis.q * g.period_start + h_axis.lo) * W,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
            else:
                row_origin = h_axis.q * g.period_start + h_axis.lo  # input row of window row 0
                nrows = h_axis.q * (g.period_count - 1) + h_axis.hi - h_axis.lo + 1
                row_lo = max(0, -row_origin)
                row_hi = min(nrows - 1, H - 1 - row_origin)
                nisa.dma_copy(
                    dst=inp[ps : ps + count, row_lo : row_hi + 1, c_lo : c_hi + 1],
                    src=x.ap(
                        pattern=[[part_stride, count], [W, row_hi - row_lo + 1], [1, ncols]],
                        offset=base + (row_origin + row_lo) * W,
                    ),
                    dge_mode=nisa.dge_mode.hwdge,
                )
                for j in range(row_lo):
                    nisa.dma_copy(
                        dst=inp[ps : ps + count, j : j + 1, c_lo : c_hi + 1],
                        src=x.ap(pattern=[[part_stride, count], [W, 1], [1, ncols]], offset=base),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
                for j in range(row_hi + 1, nrows):
                    nisa.dma_copy(
                        dst=inp[ps : ps + count, j : j + 1, c_lo : c_hi + 1],
                        src=x.ap(pattern=[[part_stride, count], [W, 1], [1, ncols]], offset=base + (H - 1) * W),
                        dge_mode=nisa.dge_mode.hwdge,
                    )
    return c_lo, c_hi


def _pad_columns(plan: Plan, parts: int, chunk_periods: int, bufs: _Set, c_lo: int, c_hi: int):
    """Replicate the plane's first and last columns into the window columns outside the input (on-chip copies)."""
    in_cols = plan.cols_in(chunk_periods)
    in_rows = plan.rows_in(plan.G)
    inp = bufs.inp
    if c_lo > 0:
        nisa.tensor_copy(
            dst=inp[0:parts, 0:in_rows, 0:c_lo],
            src=inp[0:parts, 0:in_rows, c_lo : c_lo + 1].broadcast(2, c_lo),
            engine=nisa.engine.vector,
        )
    if c_hi < in_cols - 1:
        n = in_cols - 1 - c_hi
        nisa.tensor_copy(
            dst=inp[0:parts, 0:in_rows, c_hi + 1 : in_cols],
            src=inp[0:parts, 0:in_rows, c_hi : c_hi + 1].broadcast(2, n),
            engine=nisa.engine.scalar,
        )


class _Engines(nl.NKIObject):
    """Element loads of the Vector and Scalar Engines in one step, for placing copies (GpSimd stays idle)."""

    def __init__(self, elem_bytes: int):
        self.vec = 0.0
        self.act = 0.0
        self.act_cost = _SCALAR_COST[elem_bytes]

    def copy(self, dst: nl.NkiTensor, src: nl.NkiTensor, n: int):
        """A copy on the engine that finishes it first."""
        if self.act + self.act_cost * n < self.vec + n:
            self.act = self.act + self.act_cost * n
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.scalar)
        else:
            self.vec = self.vec + n
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)

    def scale(self, dst: nl.NkiTensor, src: nl.NkiTensor, w: float, n: int):
        """dst = w * src on the Scalar Engine."""
        self.act = self.act + n
        nisa.activation(dst=dst, op=nl.copy, data=src, scale=w)

    def fma(self, dst: nl.NkiTensor, src: nl.NkiTensor, w: float, acc: nl.NkiTensor, n: int):
        """dst = w * src + acc on the Vector Engine."""
        self.vec = self.vec + n
        nisa.scalar_tensor_tensor(dst=dst, data=src, op0=nl.multiply, operand0=w, op1=nl.add, operand1=acc)


def _strided(t: nl.NkiTensor, dim: int, start: int, step: int, n: int) -> nl.NkiTensor:
    """n elements of dim from start with step."""
    return t.slice(dim=dim, start=start, end=start + step * (n - 1) + 1, step=step)


def _blend(eng: _Engines, dst: nl.NkiTensor, taps: list, srcs: list, n: int):
    """
    dst = sum over t of taps[t] weight * srcs[t] (n elements per partition). Two taps: the second's product on the
    Scalar Engine into dst, then the first's fused multiply-add on the Vector Engine, in place.
    """
    if len(taps) == 1:
        w = taps[0][1]
        if w == 1.0:
            eng.copy(dst, srcs[0], n)
        else:
            eng.scale(dst, srcs[0], w, n)
        return
    last = len(taps) - 1
    eng.scale(dst, srcs[last], taps[last][1], n)
    for tap_idx in range(last - 1, -1, -1):
        eng.fma(dst, srcs[tap_idx], taps[tap_idx][1], dst, n)


def _h_pass(plan: Plan, parts: int, src: nl.NkiTensor, dst: nl.NkiTensor, cols: int, eng: _Engines):
    """H pass: dst[:, p k + r, 0:cols] = blend of src rows row_step * k + offset - lo (phase r of every period)."""
    h_axis = plan.h_axis
    G = plan.G
    step = plan.row_step()
    dv = dst[0:parts, 0 : h_axis.p * G, 0:cols].reshape_dim(1, (G, h_axis.p))
    for phase in range(h_axis.p):
        taps = h_axis.taps[phase]
        srcs = []
        for tap_idx in range(len(taps)):
            srcs.append(_strided(src[0:parts, :, 0:cols], 1, taps[tap_idx][0] - h_axis.lo, step, G))
        _blend(eng, dv.select(2, phase), taps, srcs, G * cols)


def _w_pass(plan: Plan, parts: int, src: nl.NkiTensor, rows: int, dst: nl.NkiTensor, chunk_periods: int, eng: _Engines):
    """W pass: dst[:, 0:rows, p j + r] = blend of src columns q j + offset - lo."""
    w_axis = plan.w_axis
    dv = dst[0:parts, 0:rows, 0 : w_axis.p * chunk_periods].reshape_dim(2, (chunk_periods, w_axis.p))
    for phase in range(w_axis.p):
        taps = w_axis.taps[phase]
        srcs = []
        for tap_idx in range(len(taps)):
            srcs.append(_strided(src[0:parts, 0:rows, :], 2, taps[tap_idx][0] - w_axis.lo, w_axis.q, chunk_periods))
        _blend(eng, dv.select(3, phase), taps, srcs, rows * chunk_periods)


def _linear_passes(
    plan: Plan, parts: int, chunk_periods: int, bufs: _Set, eng: _Engines, epi: Epilogue, col: Optional[_BiasColumn]
):
    """
    The linear modes' passes (an identity axis has none), through bufs.mid when both run. A 16-bit output's last
    pass writes the fp32 bufs.tmp, then one contiguous copy rounds it into bufs.out: strided 16-bit writes run
    several times slower than fp32 ones on both engines. A computing epilogue is that copy.
    """
    h_axis = plan.h_axis
    w_axis = plan.w_axis
    G = plan.G
    in_cols = plan.cols_in(chunk_periods)
    in_rows = plan.rows_in(G)
    out_rows = h_axis.p * G
    out_cols = w_axis.p * chunk_periods
    last = bufs.out
    if bufs.tmp is not None:
        last = bufs.tmp
    if w_axis.identity:
        _h_pass(plan, parts, bufs.inp, last, in_cols, eng)
    elif h_axis.identity:
        _w_pass(plan, parts, bufs.inp, in_rows, last, chunk_periods, eng)
    elif plan.order == "hw":
        _h_pass(plan, parts, bufs.inp, bufs.mid, in_cols, eng)
        _w_pass(plan, parts, bufs.mid, out_rows, last, chunk_periods, eng)
    else:
        _w_pass(plan, parts, bufs.inp, in_rows, bufs.mid, chunk_periods, eng)
        _h_pass(plan, parts, bufs.mid, last, out_cols, eng)
    if bufs.tmp is not None and epi.compute:
        _epilogue_pass(
            eng,
            epi,
            bufs.out[0:parts, 0:out_rows, 0:out_cols],
            bufs.tmp[0:parts, 0:out_rows, 0:out_cols],
            col,
            parts,
            out_rows,
            out_cols,
        )
    elif bufs.tmp is not None:
        _split_copy(
            eng,
            bufs.out[0:parts, 0:out_rows, 0:out_cols],
            bufs.tmp[0:parts, 0:out_rows, 0:out_cols],
            out_rows,
            out_cols,
        )


def _split_copy(eng: _Engines, dst: nl.NkiTensor, src: nl.NkiTensor, rows: int, cols: int):
    """dst = src over [parts, rows, cols], split by rows between the engines in proportion to their speeds."""
    cut = _vector_rows(eng, rows)
    eng.copy(dst.slice(dim=1, start=0, end=cut, step=1), src.slice(dim=1, start=0, end=cut, step=1), cut * cols)
    if cut < rows:
        eng.copy(
            dst.slice(dim=1, start=cut, end=rows, step=1),
            src.slice(dim=1, start=cut, end=rows, step=1),
            (rows - cut) * cols,
        )


def _vector_rows(eng: _Engines, rows: int) -> int:
    """
    Rows of a copy split between the engines that go to the Vector Engine: in proportion to the two engines' copy
    speeds, the Scalar Engine taking at least one row of two or more; all rows of a single-row copy.
    """
    if rows < 2:
        return rows
    scalar_rows = int(rows / (1.0 + eng.act_cost))
    if scalar_rows < 1:
        scalar_rows = 1
    return rows - scalar_rows


def _fill_channel_column(bias: nl.NkiTensor, C: int, first_plane: int, parts: int, col: _BiasColumn):
    """
    col[i] = bias[(first_plane + i) % C] for partitions i < parts: one or two DMAs of consecutive channels, then
    doubling copies of whole periods of C channels between partitions.
    """
    raw = col.raw
    b2 = bias.reshape((C, 1))
    key = first_plane % C
    first = min(parts, C - key)
    nisa.dma_copy(dst=raw[0:first, 0:1], src=b2[key : key + first, 0:1], dge_mode=nisa.dge_mode.hwdge)
    filled = first
    if filled < parts:
        second = min(parts - filled, C)
        nisa.dma_copy(dst=raw[filled : filled + second, 0:1], src=b2[0:second, 0:1], dge_mode=nisa.dge_mode.hwdge)
        filled = filled + second
    for _ in range(P_MAX):
        if filled < parts:
            span = (filled // C) * C
            n = min(parts - filled, span)
            nisa.dma_copy(
                dst=raw[filled : filled + n, 0:1],
                src=raw[filled - span : filled - span + n, 0:1],
                dge_mode=nisa.dge_mode.hwdge,
            )
            filled = filled + n
    if col.widen:
        nisa.tensor_copy(dst=col.f32[0:parts, 0:1], src=raw[0:parts, 0:1], engine=nisa.engine.vector)


def _vector_ops(epi: Epilogue, bias_col: Optional[nl.NkiTensor]) -> list:
    """
    The epilogue as at most two Vector Engine tensor_scalar ops [(op, operand)] (scale, bias, relu), or [] when it
    needs the Scalar Engine's activation table.
    """
    ops = []
    if epi.out_scale != 1.0:
        ops.append((nl.multiply, epi.out_scale))
    if epi.has_bias:
        ops.append((nl.add, bias_col))
    if epi.activation == "relu":
        ops.append((nl.maximum, 0.0))
    elif epi.activation != "none":
        return []
    if len(ops) > 2:
        return []
    return ops


def _epilogue_pass(
    eng: _Engines,
    epi: Epilogue,
    dst: nl.NkiTensor,
    src: nl.NkiTensor,
    col: Optional[_BiasColumn],
    parts: int,
    rows: int,
    cols: int,
):
    """
    dst = activation(out_scale * src + bias column) over [parts, rows, cols]: on the Scalar Engine, with rows split to
    the Vector Engine (tensor_scalar) in proportion to their speeds when the epilogue has no table activation.
    """
    bias_col = None
    if col is not None:
        bias_col = col.f32[0:parts, 0:1]
    ops = _vector_ops(epi, bias_col)
    cut = 0
    if len(ops) > 0:
        cut = _vector_rows(eng, rows)
    if cut > 0:
        vec_dst = dst.slice(dim=1, start=0, end=cut, step=1)
        vec_src = src.slice(dim=1, start=0, end=cut, step=1)
        eng.vec = eng.vec + cut * cols
        if len(ops) == 1:
            nisa.tensor_scalar(dst=vec_dst, data=vec_src, op0=ops[0][0], operand0=ops[0][1])
        else:
            nisa.tensor_scalar(
                dst=vec_dst, data=vec_src, op0=ops[0][0], operand0=ops[0][1], op1=ops[1][0], operand1=ops[1][1]
            )
    if cut < rows:
        eng.act = eng.act + (rows - cut) * cols
        nisa.activation(
            dst=dst.slice(dim=1, start=cut, end=rows, step=1),
            op=_ACT_OPS[epi.activation],
            data=src.slice(dim=1, start=cut, end=rows, step=1),
            bias=bias_col,
            scale=epi.out_scale,
        )


def _volume(input: nl.NkiTensor, plan: VolumePlan, n_prgs: int, prg_id: int) -> nl.NkiTensor:
    """
    A 5-D call: its stages in order, the first writing an fp32 intermediate in shared HBM when there are two (both
    programs write their halves, then meet at a core barrier before either reads it); no stage is a copy.
    """
    output = nl.ndarray(plan.out_shape, dtype=input.dtype, buffer=nl.shared_hbm)
    if plan.copy:
        N, C, D, H, W = plan.shape
        _run_plan(input, output, plan_copy(N * C * D, H, W, DTYPE_BYTES[dtype_name(input.dtype)]), n_prgs, prg_id)
        return output
    mid = None
    if len(plan.mid_shape) == 3:
        mid = nl.ndarray(plan.mid_shape, dtype=nl.float32, buffer=nl.shared_hbm)
    for stage_idx in range(len(plan.stages)):
        stage = plan.stages[stage_idx]
        src = input
        if stage.src == "mid":
            src = mid
        dst = output
        if stage.dst == "mid":
            dst = mid
        _run_plan(src, dst, stage.plan, n_prgs, prg_id)
        if stage.dst == "mid" and n_prgs > 1:
            nisa.core_barrier(data=mid, cores=(0, 1))
    return output


def _nearest_pass(plan: Plan, parts: int, chunk_periods: int, bufs: _Set, eng: _Engines):
    """
    Nearest: one copy per (H phase, W phase) group of equal source offsets, the phases of a group written at once
    through a stride-0 (broadcast) source; the largest copy split by rows between the engines.
    """
    h_axis = plan.h_axis
    w_axis = plan.w_axis
    G = plan.G
    step = plan.row_step()
    out = (
        bufs.out[0:parts, 0 : h_axis.p * G, 0 : w_axis.p * chunk_periods]
        .reshape_dim(1, (G, h_axis.p))
        .reshape_dim(3, (chunk_periods, w_axis.p))
    )
    # runs of consecutive phases with one source offset
    h_runs = _phase_runs(h_axis)
    w_runs = _phase_runs(w_axis)
    n_ops = len(h_runs) * len(w_runs)
    for h_run_idx in range(len(h_runs)):
        h_phase, h_count, h_offset = h_runs[h_run_idx]
        for w_run_idx in range(len(w_runs)):
            w_phase, w_count, w_offset = w_runs[w_run_idx]
            # the only copy: split by rows between the engines, in proportion to their speeds
            cuts = [0, G]
            if n_ops == 1 and G >= 2:
                cuts = [0, _vector_rows(eng, G), G]
            for cut_idx in range(len(cuts) - 1):
                period_lo = cuts[cut_idx]
                period_hi = cuts[cut_idx + 1]
                period_count = period_hi - period_lo
                src = bufs.inp[0:parts, :, :]
                src = _strided(src, 1, h_offset - h_axis.lo + step * period_lo, step, period_count)
                src = _strided(src, 2, w_offset - w_axis.lo, w_axis.q, chunk_periods)
                src = src.expand_dim(2).broadcast(2, h_count).expand_dim(4).broadcast(4, w_count)
                dst = out.slice(dim=1, start=period_lo, end=period_hi, step=1)
                dst = dst.slice(dim=2, start=h_phase, end=h_phase + h_count, step=1).slice(
                    dim=4, start=w_phase, end=w_phase + w_count, step=1
                )
                eng.copy(dst, src, period_count * h_count * chunk_periods * w_count)


def _phase_runs(ax: AxisPlan) -> list:
    """Runs of consecutive phases of a single-tap axis with the same offset: [(first phase, count, offset)]."""
    runs = []
    phase = 0
    for _ in range(ax.p):
        if phase < ax.p:
            offset = ax.taps[phase][0][0]
            count = 1
            for later in range(phase + 1, ax.p):
                if count == later - phase and ax.taps[later][0][0] == offset:
                    count = count + 1
            runs.append((phase, count, offset))
            phase = phase + count
    return runs


def _store_tile(
    y: nl.NkiTensor, plan: Plan, tile: Tile, chunk_start: int, chunk_periods: int, bufs: _Set, epi: Epilogue
):
    """
    Store each group's valid output rows of the chunk as contiguous runs, into the epilogue's channel slice of y (a
    block-major group is cut where its planes cross a batch). The partition stride of a plane-major group steps within
    one plane (period_step periods of rows), which a tensor view cannot express, hence .ap(). Hardware-DGE
    descriptors, cut by dge_pieces as the loads' (see _load_tile).
    """
    h_axis = plan.h_axis
    w_axis = plan.w_axis
    C = plan.C
    Ho = plan.Ho
    Wo = plan.Wo
    col_start = w_axis.p * chunk_start
    col_count = min(w_axis.p * chunk_periods, Wo - col_start)
    for group_idx in range(len(tile.groups)):
        g = tile.groups[group_idx]
        row_start = h_axis.p * g.period_start
        row_count = min(h_axis.p * g.period_count, Ho - row_start)
        part_stride = g.plane_step * Ho * Wo + g.period_step * h_axis.p * Wo
        runs = [(g.plane_start, g.part_count)]
        if g.plane_step == 1:
            runs = epi.plane_runs(g.plane_start, g.part_count, C)
        for run_idx in range(len(runs)):
            plane, run_count = runs[run_idx]
            pieces = dge_pieces(run_count)
            for piece_idx in range(len(pieces)):
                first, count = pieces[piece_idx]
                part = g.part_start + plane - g.plane_start + first
                nisa.dma_copy(
                    dst=y.ap(
                        pattern=[[part_stride, count], [Wo, row_count], [1, col_count]],
                        offset=epi.out_plane(plane, C) * Ho * Wo + row_start * Wo + col_start + first * part_stride,
                    ),
                    src=bufs.out[part : part + count, 0:row_count, 0:col_count],
                    dge_mode=nisa.dge_mode.hwdge,
                )


# ----------------------------------------------------------------------------------------------------------------
# banded Tensor Engine path (axes without a short period)


def _band_matrix(axis: BandAxis, width: int, pack: int = 1) -> np.ndarray:
    """
    The axis's operator as resident blocks [P_MAX, chunks, width] (float32, built on the host while tracing): block c
    holds rows first_input .. + inputs of chunk c on its partitions and the chunk's outputs on its free axis, repeated
    pack times along the diagonal (copy k on rows k * inputs .. and columns k * outputs ..).
    """
    m = np.zeros((P_MAX, len(axis.chunks), width), dtype=np.float32)
    for chunk_idx in range(len(axis.chunks)):
        o_start, o_count, i_start, i_count = axis.chunks[chunk_idx]
        for copy_idx in range(pack):
            for out_idx in range(o_start, o_start + o_count):
                idx, wts = axis.rows[out_idx]
                for tap_idx in range(len(idx)):
                    row = copy_idx * i_count + idx[tap_idx] - i_start
                    m[row, chunk_idx, copy_idx * o_count + out_idx - o_start] += wts[tap_idx]
    return m


def _channel_runs(plane: int, count: int, C: int) -> list:
    """[(index from plane, planes)]: planes plane .. + count - 1 cut where their channels wrap from C - 1 to 0."""
    runs = []
    start = 0
    for _ in range(count):
        if start < count:
            n = min(count - start, C - (plane + start) % C)
            runs.append((start, n))
            start = start + n
    return runs


def _band_evict(
    epi: Epilogue,
    dst: nl.NkiTensor,
    src: nl.NkiTensor,
    table: Optional[nl.NkiTensor],
    rows: int,
    plane: int,
    count: int,
    cols: int,
    C: int,
):
    """
    dst [rows, count, cols] = the epilogue of src [rows, count, cols] (PSUM) for planes plane .. + count - 1: a Vector
    Engine copy without one; a Scalar Engine activation over all planes without a bias; with a bias, the Vector
    Engine's fused scale and add of the table's broadcast channel columns, or one activation per plane (its bias
    column) when there is an activation too.
    """
    if not epi.compute:
        nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)
    elif not epi.has_bias:
        nisa.activation(dst=dst, op=_ACT_OPS[epi.activation], data=src, scale=epi.out_scale)
    elif epi.activation == "none":
        runs = _channel_runs(plane, count, C)
        for run_idx in range(len(runs)):
            j, n = runs[run_idx]
            c = (plane + j) % C
            nisa.scalar_tensor_tensor(
                dst=dst[0:rows, j : j + n, 0:cols],
                data=src[0:rows, j : j + n, 0:cols],
                op0=nl.multiply,
                operand0=epi.out_scale,
                op1=nl.add,
                operand1=table[0:rows, c : c + n].expand_dim(2).broadcast(2, cols),
            )
    else:
        for j in range(count):
            c = (plane + j) % C
            nisa.activation(
                dst=dst[0:rows, j, 0:cols],
                op=_ACT_OPS[epi.activation],
                data=src[0:rows, j, 0:cols],
                bias=table[0:rows, c : c + 1],
                scale=epi.out_scale,
            )


def _bias_table(bias: nl.NkiTensor, C: int) -> nl.NkiTensor:
    """[P_MAX, C] fp32 with every partition holding bias (one partition-broadcast DMA, widened when 16-bit)."""
    table = nl.ndarray((P_MAX, C), dtype=nl.float32, buffer=nl.sbuf)
    raw = table
    if bias.dtype != nl.float32:
        raw = nl.ndarray((P_MAX, C), dtype=bias.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=raw, src=bias.ap(pattern=[[0, P_MAX], [1, C]], offset=0), dge_mode=nisa.dge_mode.hwdge)
    if bias.dtype != nl.float32:
        nisa.tensor_copy(dst=table, src=raw, engine=nisa.engine.vector)
    return table


def _banded(
    x: nl.NkiTensor,
    y: nl.NkiTensor,
    plan: BandPlan,
    n_prgs: int,
    prg_id: int,
    dt: nki.dtype,
    out_dt: nki.dtype,
    epi: Optional[Epilogue] = None,
    bias: Optional[nl.NkiTensor] = None,
):
    """
    out[m] = MH^T x[m] MW for this program's planes m of x [M, H, W], on the Tensor Engine in fp32: per H chunk (at
    most P_MAX outputs whose inputs span at most P_MAX rows) and W chunk (at most 512 outputs over at most P_MAX
    columns), T = x[rows, cols]^T MH_block ([cols, H outputs], stationary x) and out = T^T MW_block ([H outputs, W
    outputs], stationary T). Each H chunk of planes_per_load planes is one input DMA and one output DMA (one per batch
    of a channel slice); the operators stay resident in SBUF. The epilogue is the PSUM eviction of out (see
    _band_evict); when it takes the Scalar Engine, T's eviction moves to the Vector Engine.
    """
    C = plan.C
    M = plan.N * C
    h = plan.h
    per_load = plan.planes_per_load
    # this program's (plane group, H chunk) steps: a contiguous, balanced range of all programs' steps
    groups = div_ceil(M, per_load)
    total = groups * len(h.chunks)
    per = div_ceil(total, n_prgs)
    step_start = min(total, per * prg_id)
    step_end = min(total, step_start + per)
    w = plan.w
    # every program makes the call's shared constants, in the same order: the programs share them by their order
    mh_operator = nl.shared_constant(_band_matrix(h, P_MAX))
    mw_operator = nl.shared_constant(_band_matrix(w, BAND_W_OUT, plan.pack))
    if step_start == step_end:
        return  # no steps for this program (fewer steps than programs), so no buffers either
    if epi is None:
        epi = Epilogue(1.0, False, "none", C, 0)
    table = None
    if epi.has_bias:
        table = _bias_table(bias, C)
    t_on_vector = epi.compute and not (epi.has_bias and epi.activation == "none")
    W = plan.W
    Wo = plan.Wo
    mh = nl.ndarray((P_MAX, len(h.chunks), P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    mw = nl.ndarray((P_MAX, len(w.chunks), BAND_W_OUT), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=mh, src=mh_operator, dge_mode=nisa.dge_mode.hwdge)
    nisa.dma_copy(dst=mw, src=mw_operator, dge_mode=nisa.dge_mode.hwdge)
    for step in range(step_start, step_end):
        group_idx, h_chunk = divmod(step, len(h.chunks))
        plane_start = group_idx * per_load
        planes = min(per_load, M - plane_start)
        ho_start, ho_count, h_start, h_count = h.chunks[h_chunk]
        rows = nl.ndarray((P_MAX, per_load, W), dtype=dt, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=rows[0:h_count, 0:planes, 0:W],
            src=x[plane_start : plane_start + planes, h_start : h_start + h_count, 0:W].permute((1, 0, 2)),
            dge_mode=nisa.dge_mode.hwdge,
        )
        rows32 = rows
        if dt != nl.float32:
            # fp32 matmuls (the operators' weights need fp32): widen the input on the Vector Engine
            rows32 = nl.ndarray((P_MAX, per_load, W), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=rows32[0:h_count, 0:planes, 0:W], src=rows[0:h_count, 0:planes, 0:W], engine=nisa.engine.vector
            )
        out = nl.ndarray((P_MAX, per_load, Wo), dtype=out_dt, buffer=nl.sbuf)
        if plan.pack > 1:
            # one W chunk: pack planes per matmul pair, side by side in the first stationary ([H rows, pack * W]),
            # their transposes stacked on partitions, the second moving operator block-diagonal
            for pack_start in range(0, planes, plan.pack):
                count = min(plan.pack, planes - pack_start)
                t_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=t_psum[0 : count * W, 0:ho_count],
                    stationary=rows32[0:h_count, pack_start : pack_start + count, 0:W].flatten_dims(1, 2),
                    moving=mh[0:h_count, h_chunk, 0:ho_count],
                )
                t_sb = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
                _evict_t(t_sb[0 : count * W, 0:ho_count], t_psum[0 : count * W, 0:ho_count], t_on_vector)
                o_psum = nl.ndarray((P_MAX, BAND_W_OUT), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(
                    dst=o_psum[0:ho_count, 0 : count * Wo],
                    stationary=t_sb[0 : count * W, 0:ho_count],
                    moving=mw[0 : count * W, 0, 0 : count * Wo],
                )
                _band_evict(
                    epi,
                    out[0:ho_count, pack_start : pack_start + count, 0:Wo],
                    o_psum[0:ho_count, 0 : count * Wo].reshape_dim(1, (count, Wo)),
                    table,
                    ho_count,
                    plane_start + pack_start,
                    count,
                    Wo,
                    C,
                )
        else:
            for plane in range(planes):
                for w_chunk in range(len(w.chunks)):
                    wo_start, wo_count, w_start, w_count = w.chunks[w_chunk]
                    t_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=t_psum[0:w_count, 0:ho_count],
                        stationary=rows32[0:h_count, plane, w_start : w_start + w_count],
                        moving=mh[0:h_count, h_chunk, 0:ho_count],
                    )
                    t_sb = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
                    _evict_t(t_sb[0:w_count, 0:ho_count], t_psum[0:w_count, 0:ho_count], t_on_vector)
                    o_psum = nl.ndarray((P_MAX, BAND_W_OUT), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=o_psum[0:ho_count, 0:wo_count],
                        stationary=t_sb[0:w_count, 0:ho_count],
                        moving=mw[0:w_count, w_chunk, 0:wo_count],
                    )
                    _band_evict(
                        epi,
                        out[0:ho_count, plane : plane + 1, wo_start : wo_start + wo_count],
                        o_psum[0:ho_count, 0:wo_count].reshape_dim(1, (1, wo_count)),
                        table,
                        ho_count,
                        plane_start + plane,
                        1,
                        wo_count,
                        C,
                    )
        runs = epi.plane_runs(plane_start, planes, C)
        for run_idx in range(len(runs)):
            first, count = runs[run_idx]
            out_first = epi.out_plane(first, C)
            nisa.dma_copy(
                dst=y[out_first : out_first + count, ho_start : ho_start + ho_count, 0:Wo].permute((1, 0, 2)),
                src=out[0:ho_count, first - plane_start : first - plane_start + count, 0:Wo],
                dge_mode=nisa.dge_mode.hwdge,
            )


def _evict_t(dst: nl.NkiTensor, src: nl.NkiTensor, on_vector: bool):
    """The banded first pass's PSUM eviction: on the Scalar Engine, or the Vector Engine when the epilogue takes it."""
    if on_vector:
        nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector)
    else:
        nisa.activation(dst=dst, op=nl.copy, data=src)


# ----------------------------------------------------------------------------------------------------------------
# small-plane Tensor Engine path (input planes of at most P_MAX elements)


def _kron_matrix(plan: KronPlan) -> np.ndarray:
    """
    The whole-plane operator K [H W, Ho Wo] (float32, built on the host while tracing): K[h W + w, ho Wo + wo] =
    MH[ho, h] MW[wo, w] from the plan's PyTorch operator rows.
    """
    mh = np.zeros((plan.Ho, plan.H), dtype=np.float64)
    mw = np.zeros((plan.Wo, plan.W), dtype=np.float64)
    for out_idx in range(plan.Ho):
        idx, wts = plan.h.rows[out_idx]
        for tap_idx in range(len(idx)):
            mh[out_idx, idx[tap_idx]] += wts[tap_idx]
    for out_idx in range(plan.Wo):
        idx, wts = plan.w.rows[out_idx]
        for tap_idx in range(len(idx)):
            mw[out_idx, idx[tap_idx]] += wts[tap_idx]
    return np.kron(mh.astype(np.float32), mw.astype(np.float32)).T.astype(np.float32)


def _kron(
    x: nl.NkiTensor,
    y: nl.NkiTensor,
    plan: KronPlan,
    n_prgs: int,
    prg_id: int,
    dt: nki.dtype,
    out_dt: nki.dtype,
    epi: Epilogue,
    bias: Optional[nl.NkiTensor],
):
    """
    out[m, :] = x[m, :] K for this program's planes m of x [M, H W] into planes of y [N total, Ho Wo]: per tile of
    P_MAX planes one contiguous load, a Tensor Engine transpose (against a resident identity) to [H W, planes], then
    per chunk of BAND_W_OUT output columns one fp32 matmul against the resident K, evicted (with the epilogue, its bias
    a per-partition column) alternately on the Vector and Scalar Engines; one store per run of output planes.
    """
    C = plan.C
    M = plan.N * C
    HW = plan.H * plan.W
    HoWo = plan.Ho * plan.Wo
    tiles = div_ceil(M, P_MAX)
    per = div_ceil(tiles, n_prgs)
    tile_start = min(tiles, per * prg_id)
    tile_end = min(tiles, tile_start + per)
    # every program makes the call's shared constants, in the same order: the programs share them by their order
    k_operator = nl.shared_constant(_kron_matrix(plan))
    identity = nl.shared_constant(np.eye(P_MAX, dtype=np.float32))
    if tile_start == tile_end:
        return  # no tiles for this program (fewer tiles than programs), so no buffers either
    kmat = nl.ndarray((P_MAX, HoWo), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=kmat[0:HW, 0:HoWo], src=k_operator, dge_mode=nisa.dge_mode.hwdge)
    ident = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ident, src=identity, dge_mode=nisa.dge_mode.hwdge)
    cols = []
    if epi.has_bias:
        for _ in range(_BIAS_COLUMNS):
            cols.append(_BiasColumn(bias.dtype))
    for tile_idx in range(tile_start, tile_end):
        plane_start = tile_idx * P_MAX
        planes = min(P_MAX, M - plane_start)
        rows = nl.ndarray((P_MAX, HW), dtype=dt, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=rows[0:planes, 0:HW], src=x[plane_start : plane_start + planes, 0:HW], dge_mode=nisa.dge_mode.hwdge
        )
        rows32 = rows
        if dt != nl.float32:
            rows32 = nl.ndarray((P_MAX, HW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=rows32[0:planes, 0:HW], src=rows[0:planes, 0:HW], engine=nisa.engine.vector)
        t_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=t_psum[0:HW, 0:planes], stationary=rows32[0:planes, 0:HW], moving=ident[0:planes, 0:planes])
        xt = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xt[0:HW, 0:planes], op=nl.copy, data=t_psum[0:HW, 0:planes])
        col = None
        if epi.has_bias:
            col = cols[(tile_idx - tile_start) % len(cols)]
            _fill_channel_column(bias, C, plane_start, planes, col)
        out = nl.ndarray((P_MAX, HoWo), dtype=out_dt, buffer=nl.sbuf)
        eng = _Engines(plan.elem_bytes)
        for col_start in range(0, HoWo, BAND_W_OUT):
            n = min(BAND_W_OUT, HoWo - col_start)
            o_psum = nl.ndarray((P_MAX, BAND_W_OUT), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=o_psum[0:planes, 0:n], stationary=xt[0:HW, 0:planes], moving=kmat[0:HW, col_start : col_start + n]
            )
            dst = out[0:planes, col_start : col_start + n]
            src = o_psum[0:planes, 0:n]
            if epi.compute:
                _epilogue_pass(eng, epi, dst.expand_dim(1), src.expand_dim(1), col, planes, 1, n)
            else:
                eng.copy(dst, src, n)
        runs = epi.plane_runs(plane_start, planes, C)
        for run_idx in range(len(runs)):
            first, count = runs[run_idx]
            out_first = epi.out_plane(first, C)
            nisa.dma_copy(
                dst=y[out_first : out_first + count, 0:HoWo],
                src=out[first - plane_start : first - plane_start + count, 0:HoWo],
                dge_mode=nisa.dge_mode.hwdge,
            )
