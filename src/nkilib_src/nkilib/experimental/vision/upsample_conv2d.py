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

"""A nearest 2x upsample followed by a 3 x 3 convolution on trn2, without building the upsampled input."""

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import get_verified_program_sharding_info
from ._upsample_conv2d_planner import (
    BAND_BUFS,
    DTYPE_BYTES,
    FOLD_ROWS,
    OUT_BUFS,
    P_MAX,
    PSUM_BANK_COLS,
    Band,
    Group,
    UpsampleConvPlan,
    dtype_name,
    folded_tap,
    plan_call,
    support,
)


@nki.jit
def upsample_conv2d(input: nl.NkiTensor, weight: nl.NkiTensor, bias: nl.NkiTensor | None = None) -> nl.NkiTensor:
    """
    F.conv2d(F.interpolate(input, scale_factor=2, mode="nearest"), weight, bias, padding=1) for a 3 x 3 kernel,
    without building the upsampled input: the upsampler of U-Net and VAE decoders. Nearest and nearest-exact
    interpolation are the same at scale 2.

    Supported range: any N, C_in, C_out, H and W whose planned buffers fit SBUF (upsample_conv2d_supported decides;
    C_in up to about 1500 for 16-bit inputs of moderate width), W up to 16383, fewer than 2^31 input and output
    elements, at most 2^17 unrolled matmuls. trn2 only. The kernel runs as one program on one NeuronCore (LNC=1)
    and asserts that.

    Each output phase (py, px), the output pixels (2 i + py, 2 j + px), is a 2 x 2 convolution of the zero-padded
    low-resolution input with weights summed from the 3 x 3 kernel (see _upsample_conv2d_planner): 16 folded taps
    instead of 9 taps on 4x the pixels, 2.25x fewer multiply-adds. The kernel folds the weights on chip: each
    128 x 128 channel chunk of the weight is one contiguous DMA, its 9 taps are transposed on the Tensor Engine, and
    the folded taps are summed in fp32 on the Vector Engine and rounded to the input dtype once. The input streams
    in bands of rows: one DMA per 128 input channels writes a band into a buffer with zero halo columns (and zero
    halo rows at the image's edges). Each PSUM group (whole padded rows of at most 512 columns, or a segment of one
    row) accumulates its 4 folded taps x input channel tiles as flat-shift matmuls in fp32 (the tap's weights
    stationary, a shifted slice of the band moving), and one Scalar Engine instruction adds the bias, rounds and
    writes the phase's pixels into the output band at stride 2. Each output band is one DMA of whole rows per 128
    output channels.

    Dimensions:
        N: Batch
        C_in, C_out: Input and output channels
        H, W: Input height and width

    Args:
        input (nl.NkiTensor): [N, C_in, H, W], float32, bfloat16 or float16.
        weight (nl.NkiTensor): [C_out, C_in, 3, 3] (torch.nn.Conv2d's layout), input's dtype.
        bias (nl.NkiTensor | None): [C_out], float32, bfloat16 or float16; None for no bias.

    Returns:
        output (nl.NkiTensor): [N, C_out, 2 H, 2 W] in input's dtype.

    Pseudocode:
        wf[py, px, u, v] = sum of weight[:, :, kh, kw] over kh in FOLD_ROWS[py][u], kw in FOLD_ROWS[px][v]  # fp32
        for n, band of rows i0 .. i1 - 1:
            xp = input[n, :, i0 - 1 .. i1, :], a zero column at each side, zero rows outside the image  # 1 DMA
            for output channel tile, PSUM group of rows i, phase (py, px):
                acc = sum over u, v, input channel tile of wf[py, px, u, v] @ xp[:, i + py + u, j + px + v]
                out_band[:, 2 i + py, 2 j + px] = acc + bias                                     # stride 2
            output[n, :, 2 i0 .. 2 i1 - 1, :] = out_band                                        # 1 DMA
    """
    kernel_assert(nisa.get_nc_version() == nisa.nc_version.gen3, "upsample_conv2d supports trn2 (NeuronCore-v3) only")
    dt_name = dtype_name(input.dtype)
    kernel_assert(dt_name != "", f"input dtype must be float32, bfloat16 or float16, got {input.dtype}")
    kernel_assert(dtype_name(weight.dtype) == dt_name, f"weight dtype {weight.dtype} must be input's {input.dtype}")
    bias_shape = None
    if bias is not None:
        bias_shape = tuple(bias.shape)
        kernel_assert(
            dtype_name(bias.dtype) != "", f"bias dtype must be float32, bfloat16 or float16, got {bias.dtype}"
        )
    _, n_prgs, _ = get_verified_program_sharding_info("upsample_conv2d", (0, 1))
    kernel_assert(n_prgs == 1, f"upsample_conv2d runs as one program on one NeuronCore (LNC=1); got {n_prgs} programs")
    plan, out_shape, reason = plan_call(
        tuple(input.shape), tuple(weight.shape), bias_shape, DTYPE_BYTES[dt_name], nl.tile_size.sbuf_fmax_bytes
    )
    kernel_assert(plan is not None, f"upsample_conv2d: {reason}")
    output = nl.ndarray(out_shape, dtype=input.dtype, buffer=nl.shared_hbm)
    _run(input, weight, bias, output, plan)
    return output


def upsample_conv2d_supported(
    input_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    bias_shape: tuple[int, ...] | None = None,
    dtype: str = "float32",
    platform: str = "trn2",
) -> tuple[bool, str]:
    """
    Whether upsample_conv2d accepts a call, decided on the host without tracing the kernel (the checks the kernel
    makes while tracing), so that a framework can route the call to the kernel or keep its own lowering.

    Args:
        input_shape (tuple[int, ...]): [N, C_in, H, W].
        weight_shape (tuple[int, ...]): [C_out, C_in, 3, 3].
        bias_shape (tuple[int, ...] | None): [C_out], or None without a bias.
        dtype (str): The input's dtype name: "float32", "bfloat16" or "float16".
        platform (str): The Neuron platform ("trn1", "trn2", "trn3"); trn2 only.

    Returns:
        tuple[bool, str]: (supported, the reason when not).
    """
    return support(input_shape, weight_shape, bias_shape, dtype, platform)


# ----------------------------------------------------------------------------------------------------------------
# device code


def _run(
    input: nl.NkiTensor, weight: nl.NkiTensor, bias: nl.NkiTensor | None, output: nl.NkiTensor, plan: UpsampleConvPlan
):
    """
    Per block of output channel tiles: fold its weights, then per (image, band) load the band and compute and store
    each output channel tile. Band and output buffers rotate, so that a band loads and an output band stores while
    another computes.
    """
    dt = input.dtype
    N, C_in, H, W = plan.N, plan.C_in, plan.H, plan.W
    x = input.reshape((N * C_in * H * W,))
    y = output.reshape((N * plan.C_out * 4 * H * W,))
    bias_cols = _load_bias(bias, plan)
    bands = _band_buffers(plan, dt)
    outs = []
    for _ in range(OUT_BUFS):
        outs.append(nl.ndarray((P_MAX, 2 * plan.R, 2 * W), dtype=dt, buffer=nl.sbuf))
    step = 0
    out_step = 0
    for block_idx in range(len(plan.co_blocks)):
        first, tiles = plan.co_blocks[block_idx]
        wt = _fold_weights(weight, plan, first, tiles, dt)
        for n in range(N):
            for band_idx in range(len(plan.bands)):
                band = plan.bands[band_idx]
                xb = bands[step % BAND_BUFS]
                step = step + 1
                _load_band(x, xb, plan, n, band)
                for local in range(tiles):
                    ot = outs[out_step % OUT_BUFS]
                    out_step = out_step + 1
                    _band_tile(plan, xb, wt, local, first + local, band, ot, bias_cols)
                    _store(y, ot, plan, n, band, first + local)


def _load_bias(bias: nl.NkiTensor | None, plan: UpsampleConvPlan) -> nl.NkiTensor:
    """The bias as fp32 columns [128, n_co] (output channel 128 m + p on partition p of column m), zeros without one."""
    cols = nl.ndarray((P_MAX, plan.n_co), dtype=nl.float32, buffer=nl.sbuf)
    if bias is None:
        nisa.memset(dst=cols[0:P_MAX, 0 : plan.n_co], value=0.0)
        return cols
    staged = cols
    if bias.dtype != nl.float32:
        staged = nl.ndarray((P_MAX, plan.n_co), dtype=bias.dtype, buffer=nl.sbuf)
    b2 = bias.reshape((plan.C_out, 1))
    for m in range(plan.n_co):
        o0 = m * P_MAX
        ob = min(P_MAX, plan.C_out - o0)
        nisa.dma_copy(dst=staged[0:ob, m : m + 1], src=b2[o0 : o0 + ob, 0:1], dge_mode=nisa.dge_mode.hwdge)
        if bias.dtype != nl.float32:
            nisa.tensor_copy(dst=cols[0:ob, m : m + 1], src=staged[0:ob, m : m + 1], engine=nisa.engine.vector)
    return cols


def _band_buffers(plan: UpsampleConvPlan, dt: nki.dtype) -> list:
    """BAND_BUFS sets of n_ci band tiles [128, R + 2, Wp] (rows i0 - 1 .. i0 + R, padded columns), halo columns zeroed."""
    sets = []
    for _ in range(BAND_BUFS):
        tiles = []
        for _ in range(plan.n_ci):
            t = nl.ndarray((P_MAX, plan.R + 2, plan.Wp), dtype=dt, buffer=nl.sbuf)
            nisa.memset(dst=t[0:P_MAX, 0 : plan.R + 2, 0:1], value=0.0)
            nisa.memset(dst=t[0:P_MAX, 0 : plan.R + 2, plan.W + 1 : plan.W + 2], value=0.0)
            tiles.append(t)
        sets.append(tiles)
    return sets


def _load_band(x: nl.NkiTensor, tiles: list, plan: UpsampleConvPlan, n: int, band: Band):
    """
    Rows band.start - 1 .. band.start + band.rows of image n into the band tiles' rows 0 .. band.rows + 1, columns
    1 .. W: one DMA per input channel tile, of whole rows in HBM. Rows outside the image are zeroed.
    """
    H, W, C_in = plan.H, plan.W, plan.C_in
    lo = max(band.start - 1, 0)
    hi = min(band.start + band.rows + 1, H)
    first_row = lo - (band.start - 1)
    for j in range(plan.n_ci):
        c0 = j * P_MAX
        cs = min(P_MAX, C_in - c0)
        t = tiles[j]
        if band.start == 0:
            nisa.memset(dst=t[0:cs, 0, 0 : plan.Wp], value=0.0)
        if band.start + band.rows == H:
            nisa.memset(dst=t[0:cs, band.rows + 1, 0 : plan.Wp], value=0.0)
        src = x.ap(pattern=[[H * W, cs], [W, hi - lo], [1, W]], offset=((n * C_in + c0) * H + lo) * W)
        nisa.dma_copy(dst=t[0:cs, first_row : first_row + hi - lo, 1 : W + 1], src=src, dge_mode=nisa.dge_mode.hwdge)


def _fold_weights(weight: nl.NkiTensor, plan: UpsampleConvPlan, first: int, tiles: int, dt: nki.dtype) -> list:
    """
    The folded weights of output channel tiles first .. first + tiles - 1 as the matmuls' stationary tiles: per input
    channel tile j, wt[j] [128, 16, 128 tiles] (input channels on the partitions, folded tap t, output channel). Per
    (output tile, input tile) chunk: one DMA of the chunk (output channels on the partitions, C 9 contiguous), the
    9 taps transposed on the Tensor Engine and copied to fp32, the column pairs kw 0 + 1 and kw 1 + 2 of each kernel
    row summed, and each folded tap copied from one or summed from two of those on the Scalar and Vector Engines (at
    most 4 weights summed in fp32, rounded to the input dtype once).
    """
    C_in, C_out = plan.C_in, plan.C_out
    wflat = weight.reshape((C_out, C_in * 9))
    wt = []
    for j in range(plan.n_ci):
        wt.append(nl.ndarray((P_MAX, 16, tiles * P_MAX), dtype=dt, buffer=nl.sbuf))
    for local in range(tiles):
        o0 = (first + local) * P_MAX
        ob = min(P_MAX, C_out - o0)
        for j in range(plan.n_ci):
            c0 = j * P_MAX
            cb = min(P_MAX, C_in - c0)
            raw = nl.ndarray((P_MAX, 9 * P_MAX), dtype=dt, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=raw[0:ob, 0 : cb * 9], src=wflat[o0 : o0 + ob, c0 * 9 : (c0 + cb) * 9], dge_mode=nisa.dge_mode.hwdge
            )
            rv = raw[0:ob, 0 : cb * 9].reshape_dim(1, (cb, 9))
            # kernel tap k = 3 kh + kw transposed to [cb, ob]: 4 taps per PSUM bank, each bank copied to fp32 in SBUF
            # (exact) by one Scalar Engine instruction, since a Vector Engine add reads at most one PSUM operand
            transposed = nl.ndarray((P_MAX, 9, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
            for bank_idx in range(3):
                count = min(4, 9 - 4 * bank_idx)
                bank = nl.ndarray((P_MAX, 4 * P_MAX), dtype=dt, buffer=nl.psum)
                for q in range(count):
                    nisa.nc_transpose(
                        dst=bank[0:cb, q * P_MAX : q * P_MAX + ob],
                        data=rv[0:ob, 0:cb, 4 * bank_idx + q],
                        engine=nisa.engine.tensor,
                    )
                nisa.activation(
                    dst=transposed[0:cb, 4 * bank_idx : 4 * bank_idx + count, 0:ob],
                    op=nl.copy,
                    data=bank[0:cb, 0 : count * P_MAX].reshape_dim(1, (count, P_MAX)).slice(2, 0, ob),
                )
            taps = []
            for k in range(9):
                taps.append(transposed[0:cb, k, 0:ob])
            pairs = nl.ndarray((P_MAX, 6, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
            for kh in range(3):
                nisa.tensor_tensor(
                    dst=pairs[0:cb, 2 * kh, 0:ob],
                    data1=taps[3 * kh],
                    data2=taps[3 * kh + 1],
                    op=nl.add,
                    engine=nisa.engine.vector,
                )
                nisa.tensor_tensor(
                    dst=pairs[0:cb, 2 * kh + 1, 0:ob],
                    data1=taps[3 * kh + 1],
                    data2=taps[3 * kh + 2],
                    op=nl.add,
                    engine=nisa.engine.vector,
                )
            for t in range(16):
                py, px, u, v = folded_tap(t)
                rows = FOLD_ROWS[py][u]
                dst = wt[j][0:cb, t, local * P_MAX : local * P_MAX + ob]
                first_src = _row_taps(taps, pairs, rows[0], px, v, cb, ob)
                if len(rows) == 1:
                    nisa.activation(dst=dst, op=nl.copy, data=first_src)
                else:
                    second_src = _row_taps(taps, pairs, rows[1], px, v, cb, ob)
                    nisa.tensor_tensor(dst=dst, data1=first_src, data2=second_src, op=nl.add, engine=nisa.engine.vector)
    return wt


def _row_taps(taps: list, pairs: nl.NkiTensor, kh: int, px: int, v: int, cb: int, ob: int) -> nl.NkiTensor:
    """Kernel row kh's taps folded for column phase px and column tap v: kw 0, kw 1 + 2, kw 0 + 1 or kw 2."""
    kw_set = FOLD_ROWS[px][v]
    if len(kw_set) == 1:
        return taps[3 * kh + kw_set[0]]
    if kw_set[0] == 0:
        return pairs[0:cb, 2 * kh, 0:ob]
    return pairs[0:cb, 2 * kh + 1, 0:ob]


def _band_tile(
    plan: UpsampleConvPlan,
    xb: list,
    wt: list,
    local: int,
    m: int,
    band: Band,
    ot: nl.NkiTensor,
    bias_cols: nl.NkiTensor,
):
    """
    Output channel tile m (local within its block) of a band into ot [128, 2 R, 2 W]: per PSUM group and phase, the
    4 folded taps x input channel tiles as matmuls accumulating in one fp32 PSUM bank, then the evacuation.
    Whole-row groups read the band flat: the matmul for padded row offset (py + u, px + v) moves the slice starting
    at (row + py + u) Wp + px + v, so PSUM column r Wp + j is output pixel (row + r, j) of the phase for j < W (the
    other two columns of each padded row are not read).
    """
    Wp = plan.Wp
    ms = min(P_MAX, plan.C_out - m * P_MAX)
    wo = local * P_MAX
    flats = []
    if plan.group_rows >= 1:
        for j in range(plan.n_ci):
            flats.append(xb[j].reshape((P_MAX, (plan.R + 2) * Wp)))
    for g_idx in range(len(band.groups)):
        g = band.groups[g_idx]
        n = g.cols
        if g.whole_rows:
            n = g.rows * Wp - 2
        for phase in range(4):
            py, px = divmod(phase, 2)
            ps = nl.ndarray((P_MAX, PSUM_BANK_COLS), dtype=nl.float32, buffer=nl.psum)
            acc = 0
            for uv in range(4):
                u, v = divmod(uv, 2)
                t = 4 * phase + uv
                for j in range(plan.n_ci):
                    cs = min(P_MAX, plan.C_in - j * P_MAX)
                    if g.whole_rows:
                        s = (g.row + py + u) * Wp + px + v
                        moving = flats[j][0:cs, s : s + n]
                    else:
                        c = g.col + px + v
                        moving = xb[j][0:cs, g.row + py + u, c : c + n]
                    nisa.nc_matmul(
                        dst=ps[0:ms, 0:n],
                        stationary=wt[j][0:cs, t, wo : wo + ms],
                        moving=moving,
                        accumulate=(acc > 0),
                    )
                    acc = acc + 1
            _evacuate(plan, ps, ot, g, py, px, ms, bias_cols[0:ms, m : m + 1])


def _evacuate(
    plan: UpsampleConvPlan,
    ps: nl.NkiTensor,
    ot: nl.NkiTensor,
    g: Group,
    py: int,
    px: int,
    ms: int,
    bias_col: nl.NkiTensor,
):
    """PSUM group g of phase (py, px) plus the bias into the output band ot at rows 2 i + py, columns 2 j + px."""
    W = plan.W
    if g.whole_rows:
        src = ps[0:ms, 0 : g.rows * plan.Wp].reshape_dim(1, (g.rows, plan.Wp)).slice(2, 0, W)
        r0 = 2 * g.row + py
        dst = (
            ot[0:ms, 0 : 2 * plan.R, 0 : 2 * W]
            .slice(1, r0, r0 + 2 * (g.rows - 1) + 1, 2)
            .slice(2, px, px + 2 * (W - 1) + 1, 2)
        )
    else:
        src = ps[0:ms, 0 : g.cols]
        c0 = 2 * g.col + px
        dst = ot[0:ms, 2 * g.row + py, 0 : 2 * W].slice(1, c0, c0 + 2 * (g.cols - 1) + 1, 2)
    nisa.activation(dst=dst, op=nl.copy, data=src, bias=bias_col, scale=1.0)


def _store(y: nl.NkiTensor, ot: nl.NkiTensor, plan: UpsampleConvPlan, n: int, band: Band, m: int):
    """Output channel tile m of a band: one DMA of 2 band.rows whole output rows per partition."""
    H, W = plan.H, plan.W
    mo = m * P_MAX
    ms = min(P_MAX, plan.C_out - mo)
    rows = 2 * band.rows
    dst = y.ap(
        pattern=[[4 * H * W, ms], [2 * W, rows], [1, 2 * W]],
        offset=((n * plan.C_out + mo) * 2 * H + 2 * band.start) * 2 * W,
    )
    nisa.dma_copy(dst=dst, src=ot[0:ms, 0:rows, 0 : 2 * W], dge_mode=nisa.dge_mode.hwdge)
