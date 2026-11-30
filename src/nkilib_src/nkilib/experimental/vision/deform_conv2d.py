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

"""Deformable convolution (torchvision.ops.deform_conv2d, torchvision::deform_conv2d; DCNv1 and DCNv2) on trn2: each
output pixel's kernel taps sampled bilinearly with batched indirect DMA gathers from a scratch of 2 x 2
neighbourhoods, then multiplied by the weights on the Tensor Engine."""

from typing import Optional

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.allocator import sizeinbytes
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from .grid_sample import (
    _DTYPE_BYTES,
    _GRID_SAMPLE_NKI_SUPPORTED,
    _MAX_EXACT,
    _MAX_PIXELS,
    _MAX_SCRATCH_BYTES,
    _P_MAX,
    _SBUF_SHARE,
    _SUPPORTED_TARGETS,
    _TRN2_SBUF_BYTES,
    _floor,
    _target_supported,
)

_MAX_CHANNELS = 512  # input and output channels, at most (blocks of 128)
_MAX_TAPS = 64  # kernel taps kh kw, at most: the offsets' 2 kh kw channels transpose in one block of 128
_TAP_SETS = 3  # tile sets of one (channel block, tap) step in flight: the gathers run two steps ahead
_MAX_COLS = 4  # blocks of 128 output pixels per unit, at most (the matmul's moving tile is 512 pixels)
_UNROLL_UNITS = 16  # units per batch (and program) that run unrolled; beyond, a device loop over pairs of them
_PSUM_FP32 = 512  # fp32 elements per partition of one PSUM bank


@nki.jit
def deform_conv2d(
    input: nl.NkiTensor,
    offset: nl.NkiTensor,
    weight: nl.NkiTensor,
    bias: nl.NkiTensor | None = None,
    mask: nl.NkiTensor | None = None,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_h: int = 0,
    pad_w: int = 0,
    dilation_h: int = 1,
    dilation_w: int = 1,
) -> nl.NkiTensor:
    """
    Deformable convolution as torchvision.ops.deform_conv2d (torchvision::deform_conv2d) with one offset group and
    one weight group: DCNv1, and DCNv2 with a mask.

    The input is first rewritten into an HBM scratch per block of 128 channels whose entry (r, s) holds the 2 x 2
    neighbourhood of pixel (r - 1, s - 1) of the zero-padded input, channels last (the Tensor Engine transposes the
    input rows). Output pixels go 128 x cols at a time, pixel u0 + m 128 + p on partition p: their offsets and mask
    are loaded channel-major and transposed on the Tensor Engine; each kernel tap (i, j) samples at
    y = (ho stride_h - pad_h) + i dilation_h + dy and x = (wo stride_w - pad_w) + j dilation_w + dx, as torchvision
    adds them, clamped to [-1, size] (outside it the sample is zero, as torchvision's), and one batched indirect DMA
    gather per tap and block of 128 pixels fetches its neighbourhood. The four taps are weighted hy hx, hy lx, ly hx,
    ly lx times the mask and added in torchvision's order (the mask multiplies the weights rather than the sum), the
    columns transposed channel-major on the Tensor Engine, and the weights [Cout, C kh kw] multiply them there (fp32
    accumulation in PSUM); the bias is added on the way out of PSUM.

    The units are software-pipelined over two tile sets; past 16 units per batch and program a device loop runs them
    two per iteration in the same order, their pixel numbers computed from an SBUF counter. With LNC=2 both programs
    build halves of one shared scratch and meet at a core barrier, then each takes half of every batch's units.

    Dimensions:
        N: Batch size
        C: Input channels (at most 512)
        H, W: Input height and width
        Cout: Output channels (at most 512)
        kh, kw: Kernel size (kh kw at most 64)
        Ho, Wo: Output height and width

    Args:
        input (nl.NkiTensor): [N, C, H, W], float32, bfloat16 or float16.
        offset (nl.NkiTensor): [N, 2 kh kw, Ho, Wo], the (dy, dx) of each kernel tap, the input's dtype.
        weight (nl.NkiTensor): [Cout, C, kh, kw], the input's dtype.
        bias (nl.NkiTensor | None): [Cout], the input's dtype, or None.
        mask (nl.NkiTensor | None): [N, kh kw, Ho, Wo], DCNv2's modulation, the input's dtype, or None.
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w (int): As the convolution's.

    Returns:
        output (nl.NkiTensor): [N, Cout, Ho, Wo] in input's dtype.

    Pseudocode:
        scratch[n, r, s] = 2 x 2 neighbourhood of zero-padded input[n] at (r - 1, s - 1), channels last
        for unit of 128 x cols output pixels (one per partition and column):
            y, x = base + tap position + offset, per tap; inside = y in (-1, H), x in (-1, W); clamp to [-1, size]
            rows[tap] = gather(scratch, (floor(y) + 1) (W + 2) + floor(x) + 1)
            cols[c, tap, pixel] = transpose(sum of the 4 taps times hy hx ... times mask)
            out[:, pixels] = weight @ cols + bias
    """
    _validate_deform_conv2d_inputs(
        input, offset, weight, bias, mask, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w
    )
    N, C, H, W = input.shape
    Cout, _, kh, kw = weight.shape
    Ho, Wo = offset.shape[2], offset.shape[3]
    dt = input.dtype
    eb = sizeinbytes(dt)
    budget = nl.tile_size.sbuf_fmax_bytes
    plan = _plan_deform_conv2d(C, Cout, kh * kw, Ho * Wo, eb, budget)
    hs, ws = H + 2, W + 2
    kernel_assert(
        N * hs * ws < _MAX_EXACT,
        f"deform_conv2d: input {N} x {H} x {W}: a scratch of {N * hs * ws} entries is past fp32 index arithmetic (2^24)",
    )
    kernel_assert(
        N * hs * ws * 4 * C * eb <= _MAX_SCRATCH_BYTES and N * C * H * W < _MAX_PIXELS,
        f"deform_conv2d: input {N} x {C} x {H} x {W}: its scratch would pass 2 GiB",
    )
    kernel_assert(
        N * Cout * Ho * Wo < _MAX_PIXELS and N * 2 * kh * kw * Ho * Wo < _MAX_PIXELS,
        f"deform_conv2d: output {N} x {Cout} x {Ho} x {Wo} has 2^31 elements or more",
    )
    kernel_assert(
        _deform_conv2d_sbuf_bytes(plan, eb) <= _SBUF_SHARE * budget,
        f"deform_conv2d: C = {C} channels do not fit in SBUF",
    )
    output = nl.ndarray((N, Cout, Ho, Wo), dtype=dt, buffer=nl.shared_hbm)
    _, n_prgs, prg_id = get_verified_program_sharding_info("deform_conv2d", (0, 1))
    kind = nl.private_hbm
    if n_prgs > 1:
        kind = nl.shared_hbm
    scratches = []
    for c0 in range(0, C, _P_MAX):
        cb = min(_P_MAX, C - c0)
        scratches.append(nl.ndarray((N * hs * ws, 4 * cb), dtype=dt, buffer=kind, name=f"dcn_scratch{c0}"))
    _build_dcn(input, scratches, n_prgs, prg_id)
    if n_prgs > 1:
        for sc in scratches:
            nisa.core_barrier(sc, (0, 1))
    conv = (stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, kh, kw)
    ctx = _CtxDcn(input, offset, mask, scratches, output, plan, conv)
    wt, bt = _load_weights(ctx, weight, bias)
    consts = _dcn_consts(ctx)
    T = Ho * Wo
    U = _P_MAX * plan.cols
    n_units = div_ceil(T, U)
    cnt = div_ceil(n_units, n_prgs)
    first = min(cnt * prg_id, n_units - cnt)
    sets = [_unit_tiles_dcn(plan, dt), _unit_tiles_dcn(plan, dt)]
    ctr = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    for n in range(N):
        _dcn_batch(ctx, (wt, bt, consts, sets, ctr), n, first, cnt, n_units)
    return output


def deform_conv2d_supported(
    input_shape: tuple[int, ...],
    offset_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    dtype: str,
    platform_target: str,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    dilation: tuple[int, int] = (1, 1),
    has_mask: bool = False,
    mask_shape: Optional[tuple[int, ...]] = None,
    has_bias: bool = False,
) -> bool:
    """
    Whether deform_conv2d accepts a call, decided on the host without tracing the kernel: the checks it makes while
    tracing, so that a caller can route torchvision::deform_conv2d calls to the kernel or keep its own implementation.
    True does not say that the kernel is the faster choice.

    True when the platform is trn2, the installed nki is 0.7.0 or later, input is [N, C, H, W], weight
    [Cout, C, kh, kw] (one weight group) and offset [N, 2 kh kw, Ho, Wo] (one offset group) with Ho and Wo the
    convolution's output size, mask (if any) [N, kh kw, Ho, Wo], no empty dimension, C and Cout at most 512, kh kw at
    most 64, the dtype float32, bfloat16 or float16 for every tensor, and the call fits the kernel's limits: fewer
    than 2^24 scratch entries, a scratch of at most 2 GiB, fewer than 2^31 output elements, and its tiles in SBUF.

    Args:
        input_shape (tuple[int, ...]): [N, C, H, W].
        offset_shape (tuple[int, ...]): [N, 2 kh kw, Ho, Wo].
        weight_shape (tuple[int, ...]): [Cout, C, kh, kw].
        dtype (str): The dtype name of every tensor: "float32", "bfloat16" or "float16".
        platform_target (str): The Neuron platform the call compiles for ("trn1", "trn2", "trn3"). deform_conv2d
            compiles for trn2 and trn3 and has run on trn2 only: only trn2 is reported (grid_sample's
            _SUPPORTED_TARGETS).
        stride, padding, dilation (tuple[int, int]): As the convolution's (positive stride and dilation).
        has_mask (bool): Whether a mask is passed.
        mask_shape (Optional[tuple[int, ...]]): The mask's shape when has_mask.
        has_bias (bool): Whether a bias is passed (its shape is [Cout]).

    Returns:
        bool: Whether deform_conv2d accepts the call.
    """
    if platform_target not in _SUPPORTED_TARGETS or not _GRID_SAMPLE_NKI_SUPPORTED or dtype not in _DTYPE_BYTES:
        return False
    if len(input_shape) != 4 or len(offset_shape) != 4 or len(weight_shape) != 4:
        return False
    N, C, H, W = (int(d) for d in input_shape)
    Cout, Cw, kh, kw = (int(d) for d in weight_shape)
    sh, sw = (int(v) for v in stride)
    ph, pw = (int(v) for v in padding)
    dh, dw = (int(v) for v in dilation)
    if min(N, C, H, W, Cout, kh, kw, sh, sw, dh, dw) < 1 or min(ph, pw) < 0 or Cw != C:
        return False
    Ho = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    Wo = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if Ho < 1 or Wo < 1 or tuple(int(d) for d in offset_shape) != (N, 2 * kh * kw, Ho, Wo):
        return False
    if has_mask and (mask_shape is None or tuple(int(d) for d in mask_shape) != (N, kh * kw, Ho, Wo)):
        return False
    if C > _MAX_CHANNELS or Cout > _MAX_CHANNELS or kh * kw > _MAX_TAPS:
        return False
    eb = _DTYPE_BYTES[dtype]
    plan = _plan_deform_conv2d(C, Cout, kh * kw, Ho * Wo, eb, _TRN2_SBUF_BYTES)
    hs, ws = H + 2, W + 2
    return (
        N * hs * ws < _MAX_EXACT
        and N * hs * ws * 4 * C * eb <= _MAX_SCRATCH_BYTES
        and N * C * H * W < _MAX_PIXELS
        and N * Cout * Ho * Wo < _MAX_PIXELS
        and N * 2 * kh * kw * Ho * Wo < _MAX_PIXELS
        and _deform_conv2d_sbuf_bytes(plan, eb) <= _SBUF_SHARE * _TRN2_SBUF_BYTES
    )


class _PlanDcn(nl.NKIObject):
    """Tiling of one deform_conv2d call (see _plan_deform_conv2d)."""

    def __init__(self, C: int, Cout: int, K: int, cols: int):
        self.C = C
        self.Cout = Cout
        self.K = K  # kernel taps kh kw
        self.cb = min(C, _P_MAX)  # channels per block of the scratch, the gathers and the matmul's contraction
        self.nblk = div_ceil(C, _P_MAX)
        self.oblk = div_ceil(Cout, _P_MAX)
        self.cols = cols  # blocks of 128 output pixels per unit


def _plan_deform_conv2d(C: int, Cout: int, K: int, T: int, eb: int, sbuf_bytes: int = _TRN2_SBUF_BYTES) -> _PlanDcn:
    """
    Tiling of deform_conv2d (T output pixels per batch): units of up to _MAX_COLS blocks of 128 pixels (512 pixels: the
    matmul's moving tile and the PSUM bank of its output), no more than the output has, fewer while the call does not
    fit SBUF.
    """
    plan = _PlanDcn(C, Cout, K, max(1, min(_MAX_COLS, div_ceil(T, _P_MAX))))
    while plan.cols > 1 and _deform_conv2d_sbuf_bytes(plan, eb) > _SBUF_SHARE * sbuf_bytes:
        plan = _PlanDcn(C, Cout, K, plan.cols // 2)
    return plan


def _deform_conv2d_sbuf_bytes(plan: _PlanDcn, eb: int) -> int:
    """
    Estimated SBUF bytes per partition of deform_conv2d: two unit tile sets (_TAP_SETS sets of one tap's gathered rows
    and, for 16-bit inputs, their fp32 products, blended columns and channel-major copy; the raw offsets and mask, both
    layouts' coordinate tiles, the entries, the pixel numbers, the output tiles), the transposed weights and their
    load tile, the bias, the constants and the device loop's pixel counter, and the scratch build's tiles.
    """
    cols, K, cb, nblk, oblk = plan.cols, plan.K, plan.cb, plan.nblk, plan.oblk
    rows = cols * 4 * cb * eb
    if eb < 4:
        rows = rows + cols * 4 * cb * 4
    tap = rows + cols * cb * 4 + cols * _P_MAX * eb
    unit = _TAP_SETS * tap + _P_MAX * cols * eb
    unit = unit + 2 * _COORD_COLS * cols * K * 4 + K * cols * 4 + 2 * cols * 4 + oblk * _P_MAX * cols * eb
    weights = nblk * K * plan.Cout * eb + plan.C * K * eb + oblk * (4 + eb)
    consts = (2 * K + 2 * cols) * 4 + 2 * cols * 4 + 4
    build = 2 * 2 * _PSUM_FP32 * eb + _P_MAX * eb
    return 2 * unit + weights + consts + build


class _CtxDcn(nl.NKIObject):
    """The tensors and options every unit of a call shares."""

    def __init__(
        self,
        input: nl.NkiTensor,
        offset: nl.NkiTensor,
        mask: nl.NkiTensor | None,
        scratches: list,
        output: nl.NkiTensor,
        plan: _PlanDcn,
        conv: tuple,
    ):
        self.input = input
        self.offset = offset
        self.mask = mask
        self.scratches = scratches  # one per block of 128 channels, [N (H + 2) (W + 2), 4 x the block's channels]
        self.output = output
        self.plan = plan
        self.conv = conv  # (stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, kh, kw)


def _validate_deform_conv2d_inputs(
    input: nl.NkiTensor,
    offset: nl.NkiTensor,
    weight: nl.NkiTensor,
    bias: nl.NkiTensor | None,
    mask: nl.NkiTensor | None,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
):
    """Validate shapes, dtypes and options of deform_conv2d."""
    kernel_assert(_target_supported(), "deform_conv2d supports trn2 and trn3 (NeuronCore-v3 and v4) only")
    kernel_assert(
        _GRID_SAMPLE_NKI_SUPPORTED,
        f"deform_conv2d needs nki 0.7.0 or later (Neuron SDK 2.33), got {nki.__version__}: earlier releases reject "
        "its batched indirect DMA gathers",
    )
    kernel_assert(len(input.shape) == 4, f"input must be [N, C, H, W], got {input.shape}")
    kernel_assert(len(weight.shape) == 4, f"weight must be [Cout, C, kh, kw], got {weight.shape}")
    N, C, H, W = input.shape
    Cout, Cw, kh, kw = weight.shape
    kernel_assert(Cw == C, f"weight {weight.shape} must have the input's {C} channels (one weight group)")
    kernel_assert(
        min(stride_h, stride_w, dilation_h, dilation_w) >= 1 and min(pad_h, pad_w) >= 0,
        "stride and dilation must be positive and padding non-negative",
    )
    Ho = (H + 2 * pad_h - dilation_h * (kh - 1) - 1) // stride_h + 1
    Wo = (W + 2 * pad_w - dilation_w * (kw - 1) - 1) // stride_w + 1
    kernel_assert(Ho >= 1 and Wo >= 1, f"deform_conv2d: input {H} x {W} is smaller than the kernel")
    kernel_assert(
        tuple(offset.shape) == (N, 2 * kh * kw, Ho, Wo),
        f"offset must be [N, 2 kh kw, Ho, Wo] = {(N, 2 * kh * kw, Ho, Wo)} (one offset group), got {offset.shape}",
    )
    if mask is not None:
        kernel_assert(
            tuple(mask.shape) == (N, kh * kw, Ho, Wo),
            f"mask must be [N, kh kw, Ho, Wo] = {(N, kh * kw, Ho, Wo)}, got {mask.shape}",
        )
    if bias is not None:
        kernel_assert(tuple(bias.shape) == (Cout,), f"bias must be [{Cout}], got {bias.shape}")
    kernel_assert(
        C <= _MAX_CHANNELS and Cout <= _MAX_CHANNELS,
        f"deform_conv2d: at most {_MAX_CHANNELS} input and output channels, got {C} and {Cout}",
    )
    kernel_assert(kh * kw <= _MAX_TAPS, f"deform_conv2d: at most {_MAX_TAPS} kernel taps, got {kh} x {kw}")
    kernel_assert(
        input.dtype == nl.float32 or input.dtype == nl.bfloat16 or input.dtype == nl.float16,
        f"input dtype must be float32, bfloat16 or float16, got {input.dtype}",
    )
    for name, t in (("offset", offset), ("weight", weight), ("bias", bias), ("mask", mask)):
        if t is not None:
            kernel_assert(t.dtype == input.dtype, f"{name} dtype {t.dtype} must match input dtype {input.dtype}")


def _build_dcn(input: nl.NkiTensor, scratches: list, n_prgs: int, prg_id: int):
    """
    The scratches, one per block of up to 128 channels (cb): entry (r, s) of batch n holds tap t = 2 dy + dx = padded
    pixel (r + dy, s + dx) at t cb .., the padded image P[i, j] = input[n, :, i - 1, j - 1], zero outside the input
    (entries r in [0, H + 2), s in [0, W + 2)). The input goes in blocks of R rows by up to 128 columns
    (_build_dcn_block): loaded channel-planar, each row transposed on the Tensor Engine into one PSUM bank, copied, and
    stored four times, once per tap. The taps outside the image are zeroed from a zero tile (_build_dcn_zero). The row
    blocks are split between the n_prgs programs (the scratches are shared; the caller places a core barrier); every
    program writes the zeros.
    """
    N, C, H, W = input.shape
    dt = input.dtype
    inp = input.reshape((N * C * H * W, 1))
    zero = nl.ndarray((_P_MAX, _P_MAX), dtype=dt, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    sets = []
    for s in range(2):
        ld = nl.ndarray((_P_MAX, _PSUM_FP32), dtype=dt, buffer=nl.sbuf)
        ent = nl.ndarray((_P_MAX, _PSUM_FP32), dtype=dt, buffer=nl.sbuf)
        sets.append((ld, ent))
    k = 0
    for j in range(len(scratches)):
        c0 = j * _P_MAX
        cb = min(_P_MAX, C - c0)
        sc = scratches[j].reshape((N * (H + 2) * (W + 2) * 4 * cb, 1))
        nx0 = min(_P_MAX, W)
        R = max(1, min(H, _PSUM_FP32 // max(cb, nx0)))
        blocks = []
        for y0 in range(0, H, R):
            for x0 in range(0, W, _P_MAX):
                blocks.append((y0, min(R, H - y0), x0, min(_P_MAX, W - x0)))
        cnt = div_ceil(len(blocks), n_prgs)
        first = min(cnt * prg_id, len(blocks) - cnt)
        for n in range(N):
            _build_dcn_zero(sc, zero, n, H, W, cb)
            for b in range(first, first + cnt):
                _build_dcn_block(inp, sc, sets[k % 2], n, C, H, W, c0, cb, blocks[b])
                k = k + 1


def _build_dcn_zero(sc: nl.NkiTensor, zero: nl.NkiTensor, n: int, H: int, W: int, cb: int):
    """Zero the taps of batch n's entries that read padded pixels outside the image: per tap (dy, dx) the entry rows
    r with r + dy outside [1, H] (every entry) and, in the other rows, the entry columns s with s + dx outside
    [1, W]."""
    hs, ws = H + 2, W + 2
    row = 4 * cb
    for dy in range(2):
        for dx in range(2):
            t = 2 * dy + dx
            for r in ((0, H + 1), (H, H + 1))[dy]:
                for s0 in range(0, ws, _P_MAX):
                    n_s = min(_P_MAX, ws - s0)
                    nisa.dma_copy(
                        dst=sc.ap(pattern=[[row, n_s], [1, cb]], offset=((n * hs + r) * ws + s0) * row + t * cb),
                        src=zero[0:n_s, 0:cb],
                        dge_mode=nisa.dge_mode.hwdge,
                    )
            for s in ((0, W + 1), (W, W + 1))[dx]:
                for r0 in range(1 - dy, H + 1 - dy, _P_MAX):
                    n_r = min(_P_MAX, H + 1 - dy - r0)
                    nisa.dma_copy(
                        dst=sc.ap(pattern=[[ws * row, n_r], [1, cb]], offset=((n * hs + r0) * ws + s) * row + t * cb),
                        src=zero[0:n_r, 0:cb],
                        dge_mode=nisa.dge_mode.hwdge,
                    )


def _build_dcn_block(
    inp: nl.NkiTensor, sc: nl.NkiTensor, tset: tuple, n: int, C: int, H: int, W: int, c0: int, cb: int, blk: tuple
):
    """
    Input rows y0 .. y0 + R - 1, columns x0 .. x0 + nx - 1 of channel block c0 .. c0 + cb - 1: load them
    channel-planar [cb, R, nx], transpose each row into one PSUM bank [nx, R, cb], copy it into SBUF, and store it as
    tap t = 2 dy + dx of entries (y + 1 - dy, x + 1 - dx) (one DMA per tap: pixels on the partitions, rows and channels
    in the access pattern).
    """
    y0, R, x0, nx = blk
    ld, ent = tset
    dt = ld.dtype
    hs, ws = H + 2, W + 2
    row = 4 * cb
    nisa.dma_copy(
        dst=ld[0:cb, 0 : R * nx].reshape_dim(1, (R, nx)),
        src=inp.ap(pattern=[[H * W, cb], [W, R], [1, nx]], offset=((n * C + c0) * H + y0) * W + x0),
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.sync,
    )
    ps = nl.ndarray((_P_MAX, _PSUM_FP32), dtype=dt, buffer=nl.psum)
    for r in range(R):
        nisa.nc_transpose(
            dst=ps[0:nx, r * cb : (r + 1) * cb], data=ld[0:cb, r * nx : (r + 1) * nx], engine=nisa.engine.tensor
        )
    nisa.tensor_copy(dst=ent[0:nx, 0 : R * cb], src=ps[0:nx, 0 : R * cb], engine=nisa.engine.scalar)
    for dy in range(2):
        for dx in range(2):
            t = 2 * dy + dx
            nisa.dma_copy(
                dst=sc.ap(
                    pattern=[[row, nx], [ws * row, R], [1, cb]],
                    offset=((n * hs + y0 + 1 - dy) * ws + x0 + 1 - dx) * row + t * cb,
                ),
                src=ent[0:nx, 0 : R * cb].reshape_dim(1, (R, cb)),
                dge_mode=nisa.dge_mode.hwdge,
                engine=(nisa.engine.sync, nisa.engine.scalar)[t % 2],
            )


def _load_weights(ctx: _CtxDcn, weight: nl.NkiTensor, bias: nl.NkiTensor | None) -> tuple:
    """
    The weights as the matmul's stationary tiles: wt[j] [cb, K, Cout] (channel block j on the partitions), from
    weight [Cout, C kh kw] loaded 128 output channels at a time and transposed per tap on the Tensor Engine; and the
    bias as fp32 columns [128, oblk] (output channel o 128 + p on partition p of column o), or None.
    """
    plan = ctx.plan
    C, Cout, K = plan.C, plan.Cout, plan.K
    dt = ctx.input.dtype
    wflat = weight.reshape((Cout, C * K))
    wt = []
    for j in range(plan.nblk):
        wt.append(nl.ndarray((_P_MAX, K * Cout), dtype=dt, buffer=nl.sbuf))
    wl = nl.ndarray((_P_MAX, C * K), dtype=dt, buffer=nl.sbuf)
    for o in range(plan.oblk):
        o0 = o * _P_MAX
        ob = min(_P_MAX, Cout - o0)
        nisa.dma_copy(dst=wl[0:ob, 0 : C * K], src=wflat[o0 : o0 + ob, 0 : C * K], dge_mode=nisa.dge_mode.hwdge)
        wv = wl[0:ob, 0 : C * K].reshape_dim(1, (C, K))
        for j in range(plan.nblk):
            c0 = j * _P_MAX
            cb = min(_P_MAX, C - c0)
            for k in range(K):
                ps = nl.ndarray((_P_MAX, _P_MAX), dtype=dt, buffer=nl.psum)
                nisa.nc_transpose(dst=ps[0:cb, 0:ob], data=wv[0:ob, c0 : c0 + cb, k], engine=nisa.engine.tensor)
                nisa.tensor_copy(
                    dst=wt[j][0:cb, k * Cout + o0 : k * Cout + o0 + ob], src=ps[0:cb, 0:ob], engine=nisa.engine.vector
                )
    bt = None
    if bias is not None:
        bt = nl.ndarray((_P_MAX, plan.oblk), dtype=nl.float32, buffer=nl.sbuf)
        b16 = None
        if dt != nl.float32:
            b16 = nl.ndarray((_P_MAX, plan.oblk), dtype=dt, buffer=nl.sbuf)
        bflat = bias.reshape((Cout, 1))
        for o in range(plan.oblk):
            o0 = o * _P_MAX
            ob = min(_P_MAX, Cout - o0)
            if b16 is None:
                nisa.dma_copy(dst=bt[0:ob, o : o + 1], src=bflat[o0 : o0 + ob, 0:1], dge_mode=nisa.dge_mode.hwdge)
            else:
                nisa.dma_copy(dst=b16[0:ob, o : o + 1], src=bflat[o0 : o0 + ob, 0:1], dge_mode=nisa.dge_mode.hwdge)
                nisa.tensor_copy(dst=bt[0:ob, o : o + 1], src=b16[0:ob, o : o + 1], engine=nisa.engine.vector)
    return wt, bt


def _dcn_consts(ctx: _CtxDcn) -> nl.NkiTensor:
    """Constants [128, 2 K + 2 cols]: each tap's row and column displacement i dilation_h and j dilation_w (K each,
    the same on every partition), and a unit's pixel numbers in the index layout (m 128 + p, cols) and in the sample
    layout (p cols + j, cols)."""
    plan = ctx.plan
    sh, sw, ph, pw, dh, dw, kh, kw = ctx.conv
    K, cols = plan.K, plan.cols
    t = nl.ndarray((_P_MAX, 2 * K + 2 * cols), dtype=nl.float32, buffer=nl.sbuf)
    for k in range(K):
        nisa.memset(dst=t[0:_P_MAX, k : k + 1], value=float((k // kw) * dh))
        nisa.memset(dst=t[0:_P_MAX, K + k : K + k + 1], value=float((k % kw) * dw))
    pi = nl.ndarray((_P_MAX, 2 * cols), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=pi[0:_P_MAX, 0:cols], pattern=[[_P_MAX, cols]], offset=0, channel_multiplier=1)
    nisa.iota(dst=pi[0:_P_MAX, cols : 2 * cols], pattern=[[1, cols]], offset=0, channel_multiplier=cols)
    nisa.tensor_copy(dst=t[0:_P_MAX, 2 * K : 2 * K + 2 * cols], src=pi, engine=nisa.engine.vector)
    return t


def _unit_tiles_dcn(plan: _PlanDcn, dt: nki.dtype) -> dict:
    """
    One unit tile set: _TAP_SETS sets of one (channel block, tap)'s gathered rows [cols, 4, cb] (and their fp32
    products for 16-bit inputs; fp32 rows are multiplied in place), blended columns [cols, cb] and channel-major copy
    [cb, 128 cols]; the offsets and mask channel-major [3 K, 128 cols]; per layout the coordinate tiles (see
    _coord_views); the entries; the pixel numbers of both layouts; the output tiles.
    """
    cols, K, cb = plan.cols, plan.K, plan.cb
    u = {"rows": [], "prod": [], "val": [], "colT": []}
    for b in range(_TAP_SETS):
        r = nl.ndarray((_P_MAX, cols * 4 * cb), dtype=dt, buffer=nl.sbuf)
        u["rows"].append(r)
        p = r
        if dt != nl.float32:
            p = nl.ndarray((_P_MAX, cols * 4 * cb), dtype=nl.float32, buffer=nl.sbuf)
        u["prod"].append(p)
        u["val"].append(nl.ndarray((_P_MAX, cols * cb), dtype=nl.float32, buffer=nl.sbuf))
        u["colT"].append(nl.ndarray((_P_MAX, cols * _P_MAX), dtype=dt, buffer=nl.sbuf))
    u["raw"] = nl.ndarray((_P_MAX, _P_MAX * cols), dtype=dt, buffer=nl.sbuf)
    u["ci"] = nl.ndarray((_P_MAX, _COORD_COLS * cols * K), dtype=nl.float32, buffer=nl.sbuf)
    u["cs"] = nl.ndarray((_P_MAX, _COORD_COLS * cols * K), dtype=nl.float32, buffer=nl.sbuf)
    u["vidx"] = nl.ndarray((_P_MAX, K * cols), dtype=nl.uint32, buffer=nl.sbuf)
    u["pix"] = nl.ndarray((_P_MAX, 2 * cols), dtype=nl.float32, buffer=nl.sbuf)
    u["out"] = []
    for o in range(plan.oblk):
        u["out"].append(nl.ndarray((_P_MAX, _P_MAX * cols), dtype=dt, buffer=nl.sbuf))
    return u


def _dcn_batch(ctx: _CtxDcn, sh: tuple, n: int, first: int, cnt: int, n_units: int):
    """
    Units first .. first + cnt - 1 of batch n (unit u at pixel min(u U, T - U), U = 128 cols; a batch of fewer than U
    pixels runs one unit whose pixels past T repeat the last one), software-pipelined over the D = 2 tile sets: unit
    j + 1's stage A (loads, coordinates) is issued before unit j's stage B (gathers, blend, matmuls, store). Past
    _UNROLL_UNITS a device loop runs D units per iteration in the same order, their DMAs at the static positions plus
    the loop index times the D U pixels of one iteration, their pixel numbers from an SBUF counter of those pixels.
    The loop's stage As stop before the last unit (which may start before its place, at T - U); the units after the
    loop run unrolled, the first of them with its stage A issued by the loop.
    """
    plan = ctx.plan
    Ho, Wo = ctx.offset.shape[2], ctx.offset.shape[3]
    T = Ho * Wo
    U = _P_MAX * plan.cols
    wt, bt, consts, sets, ctr = sh
    D = min(len(sets), cnt)
    starts = []
    for u in range(first, first + cnt):
        starts.append(max(0, min(u * U, T - U)))
    for j in range(D - 1):
        _dcn_pix(plan, consts, sets[j], starts[j], T, None)
        _dcn_stage_a(ctx, consts, sets[j], n, starts[j], None)
    n_loop = 0
    if cnt > _UNROLL_UNITS:
        n_loop = cnt // D - 1
    if n_loop > 0:
        nisa.memset(dst=ctr, value=0.0)

        def body(i):
            dyn = i * (D * U)
            for r in range(D):
                t = sets[(r + D - 1) % D]
                _dcn_pix(plan, consts, t, starts[r + D - 1], T, ctr)
                _dcn_stage_a(ctx, consts, t, n, starts[r + D - 1], dyn)
                _dcn_stage_b(ctx, wt, bt, sets[r % D], n, starts[r], dyn)
            nisa.tensor_scalar(dst=ctr, data=ctr, op0=nl.add, operand0=float(D * U))

        nl.fori_loop(0, n_loop, body)
    for i in range(n_loop * D, cnt):
        j = i + D - 1
        if j < cnt:
            _dcn_pix(plan, consts, sets[j % D], starts[j], T, None)
            _dcn_stage_a(ctx, consts, sets[j % D], n, starts[j], None)
        _dcn_stage_b(ctx, wt, bt, sets[i % D], n, starts[i], None)


def _dcn_pix(plan: _PlanDcn, consts: nl.NkiTensor, t: dict, start: int, T: int, ctr: nl.NkiTensor | None):
    """A unit's pixel numbers from start in both layouts (index: m 128 + p; sample: p cols + j): unrolled (ctr None),
    the last pixel repeated past T; in the device loop, plus the counter ctr [128, 1] of the loop's pixels (its units
    end before T)."""
    K, cols = plan.K, plan.cols
    if ctr is None:
        nisa.tensor_scalar(
            dst=t["pix"],
            data=consts[0:_P_MAX, 2 * K : 2 * K + 2 * cols],
            op0=nl.add,
            operand0=float(start),
            op1=nl.minimum,
            operand1=float(T - 1),
        )
    else:
        nisa.tensor_scalar(
            dst=t["pix"],
            data=consts[0:_P_MAX, 2 * K : 2 * K + 2 * cols],
            op0=nl.add,
            operand0=ctr[0:_P_MAX, 0:1],
            op1=nl.add,
            operand1=float(start),
        )


_COORD_COLS = 16  # fp32 columns per (pixel slot, tap) of a layout's coordinate tile (see _coord_views)


def _coord_views(c: nl.NkiTensor, cols: int, K: int) -> tuple:
    """Views of a layout's coordinate tile [128, 16 L], L = K cols values each in the order [tap, slot]: the offsets
    [slot, tap, 2] (2 L), the mask [slot, tap] (L), y and x (L each), validity (L), the floors of y and x (2 L), their
    fractions (2 L), a working tile (2 L), the tap weights [tap, slot, 4] (4 L), and the base rows and columns of the
    slots' pixels (4 cols)."""
    L = cols * K
    off = c[0:_P_MAX, 0 : 2 * L]
    m = c[0:_P_MAX, 2 * L : 3 * L]
    yx = c[0:_P_MAX, 3 * L : 5 * L]
    v = c[0:_P_MAX, 5 * L : 6 * L]
    fl = c[0:_P_MAX, 6 * L : 8 * L]
    fr = c[0:_P_MAX, 8 * L : 10 * L]
    tmp = c[0:_P_MAX, 10 * L : 12 * L]
    w = c[0:_P_MAX, 12 * L : 16 * L]
    return off, m, yx, v, fl, fr, tmp, w


def _dcn_stage_a(ctx: _CtxDcn, consts: nl.NkiTensor, t: dict, n: int, start: int, dyn):
    """
    A unit's offsets and mask (one load each, channel-major), transposed on the Tensor Engine into the index layout
    (pixel m 128 + p on partition p, per block of 128 pixels) and the sample layout (pixel p cols + j on partition p,
    per slot j: a strided column set); the index layout's scratch entries (the gathers' indices) and the sample
    layout's tap weights (_dcn_coords).
    """
    plan = ctx.plan
    cols, K = plan.cols, plan.K
    N = ctx.input.shape[0]
    Ho, Wo = ctx.offset.shape[2], ctx.offset.shape[3]
    T = Ho * Wo
    U = _P_MAX * cols
    npx = min(U, T)
    raw = t["raw"]
    if npx < U:
        nisa.memset(dst=raw[0 : 3 * K, 0:U], value=0.0)
    offf = ctx.offset.reshape((N * 2 * K * T, 1))
    nisa.dma_copy(
        dst=raw[0 : 2 * K, 0:npx],
        src=offf.ap(pattern=[[T, 2 * K], [1, npx]], offset=n * 2 * K * T + start, scalar_offset=dyn),
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.sync,
    )
    nch = 2 * K
    if ctx.mask is not None:
        nch = 3 * K
        mf = ctx.mask.reshape((N * K * T, 1))
        nisa.dma_copy(
            dst=raw[2 * K : 3 * K, 0:npx],
            src=mf.ap(pattern=[[T, K], [1, npx]], offset=n * K * T + start, scalar_offset=dyn),
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.scalar,
        )
    # each block's PSUM columns start 4-byte aligned (16-bit tiles: an even column)
    npad = nch + nch % 2
    for lay in ("ci", "cs"):
        off, m, _, _, _, _, _, _ = _coord_views(t[lay], cols, K)
        ps = nl.ndarray((_P_MAX, cols * npad), dtype=raw.dtype, buffer=nl.psum)
        for mm in range(cols):
            src = raw[0:nch, mm * _P_MAX : (mm + 1) * _P_MAX]
            if lay == "cs":
                src = raw[0:nch, 0:U].slice(dim=1, start=mm, end=U, step=cols)
            nisa.nc_transpose(dst=ps[0:_P_MAX, mm * npad : mm * npad + nch], data=src, engine=nisa.engine.tensor)
        psv = ps[0:_P_MAX, 0 : cols * npad].reshape_dim(1, (cols, npad))
        nisa.tensor_copy(
            dst=off.reshape_dim(1, (cols, 2 * K)),
            src=psv.slice(dim=2, start=0, end=2 * K, step=1),
            engine=nisa.engine.scalar,
        )
        if ctx.mask is not None:
            nisa.tensor_copy(
                dst=m.reshape_dim(1, (cols, K)),
                src=psv.slice(dim=2, start=2 * K, end=3 * K, step=1),
                engine=nisa.engine.scalar,
            )
        _dcn_coords(ctx, consts, t, n, lay)


def _dcn_coords(ctx: _CtxDcn, consts: nl.NkiTensor, t: dict, n: int, lay: str):
    """
    One layout's samples [128, tap, slot] (lay "ci": the index layout, pixel numbers t["pix"][:, 0:cols]; "cs": the
    sample layout, t["pix"][:, cols:]): ho = floor((pix + 1/2) / Wo), wo = pix - ho Wo; y = ((ho stride_h - pad_h) +
    i dilation_h) + dy and x likewise (torchvision's operations; the first two terms are integers). Index layout: y
    and x clamped to [-1, H] and [-1, W], their floors, and the scratch entries
    n (H + 2)(W + 2) + (y0 + 1)(W + 2) + x0 + 1 into t["vidx"]. Sample layout: inside = y in (-1, H) and x in (-1, W)
    (times the mask), the fractions of the clamped coordinates, and the tap weights hy hx, hy lx, ly hx, ly lx times
    the validity.
    """
    plan = ctx.plan
    cols, K = plan.cols, plan.K
    N, C, H, W = ctx.input.shape
    Wo = ctx.offset.shape[3]
    sh, sw, ph, pw, dh, dw, kh, kw = ctx.conv
    off, m, yx, v, fl, fr, tmp, w = _coord_views(t[lay], cols, K)
    L = cols * K
    pix = t["pix"][0:_P_MAX, 0:cols]
    if lay == "cs":
        pix = t["pix"][0:_P_MAX, cols : 2 * cols]
    # the slots' output rows and columns, then their base rows and columns ho stride_h - pad_h, wo stride_w - pad_w
    ho = tmp[0:_P_MAX, 0:cols]
    wo = tmp[0:_P_MAX, cols : 2 * cols]
    nisa.tensor_scalar(dst=ho, data=pix, op0=nl.add, operand0=0.5, op1=nl.multiply, operand1=1.0 / Wo)
    _floor(ho, ho, fr[0:_P_MAX, 0:cols])
    nisa.scalar_tensor_tensor(dst=wo, data=ho, op0=nl.multiply, operand0=-float(Wo), op1=nl.add, operand1=pix)
    by = fr[0:_P_MAX, 0:cols]
    bx = fr[0:_P_MAX, cols : 2 * cols]
    nisa.tensor_scalar(dst=by, data=ho, op0=nl.multiply, operand0=float(sh), op1=nl.add, operand1=-float(ph))
    nisa.tensor_scalar(dst=bx, data=wo, op0=nl.multiply, operand0=float(sw), op1=nl.add, operand1=-float(pw))
    offv = off.reshape_dim(1, (cols, K, 2))
    for a in range(2):
        b = (by, bx)[a]
        dst = yx[0:_P_MAX, a * L : (a + 1) * L].reshape_dim(1, (K, cols))
        nisa.tensor_tensor(
            dst=dst,
            data1=b.expand_dim(1).broadcast(1, K),
            data2=consts[0:_P_MAX, a * K : (a + 1) * K].expand_dim(2).broadcast(2, cols),
            op=nl.add,
        )
        nisa.tensor_tensor(dst=dst, data1=dst, data2=offv.select(3, a).permute((0, 2, 1)), op=nl.add)
    y = yx[0:_P_MAX, 0:L]
    x = yx[0:_P_MAX, L : 2 * L]
    if lay == "cs":
        # validity on the unclamped coordinates: y in (-1, H), x in (-1, W); times the mask
        nisa.tensor_scalar(dst=v, data=y, op0=nl.greater, operand0=-1.0)
        nisa.scalar_tensor_tensor(dst=v, data=y, op0=nl.less, operand0=float(H), op1=nl.multiply, operand1=v)
        nisa.scalar_tensor_tensor(dst=v, data=x, op0=nl.greater, operand0=-1.0, op1=nl.multiply, operand1=v)
        nisa.scalar_tensor_tensor(dst=v, data=x, op0=nl.less, operand0=float(W), op1=nl.multiply, operand1=v)
        if ctx.mask is not None:
            nisa.tensor_tensor(
                dst=v.reshape_dim(1, (K, cols)),
                data1=v.reshape_dim(1, (K, cols)),
                data2=m.reshape_dim(1, (cols, K)).permute((0, 2, 1)),
                op=nl.multiply,
            )
    nisa.tensor_scalar(dst=y, data=y, op0=nl.maximum, operand0=-1.0, op1=nl.minimum, operand1=float(H))
    nisa.tensor_scalar(dst=x, data=x, op0=nl.maximum, operand0=-1.0, op1=nl.minimum, operand1=float(W))
    _floor(fl, yx, tmp)
    if lay == "ci":
        ws = W + 2
        e = tmp[0:_P_MAX, 0:L]
        nisa.scalar_tensor_tensor(
            dst=e,
            data=fl[0:_P_MAX, 0:L],
            op0=nl.multiply,
            operand0=float(ws),
            op1=nl.add,
            operand1=fl[0:_P_MAX, L : 2 * L],
        )
        nisa.tensor_scalar(dst=t["vidx"], data=e, op0=nl.add, operand0=float((n * (H + 2) + 1) * ws + 1))
        return
    nisa.tensor_tensor(dst=fr, data1=yx, data2=fl, op=nl.subtract)
    # tap weights [tap, slot, (dy, dx)]: (1 - f, f) per axis, the y axis times the validity
    hi = fr
    lo = tmp
    nisa.tensor_scalar(dst=lo, data=hi, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
    nisa.tensor_tensor(dst=lo[0:_P_MAX, 0:L], data1=lo[0:_P_MAX, 0:L], data2=v, op=nl.multiply)
    nisa.tensor_tensor(dst=hi[0:_P_MAX, 0:L], data1=hi[0:_P_MAX, 0:L], data2=v, op=nl.multiply)
    w4 = w.reshape_dim(1, (L, 2, 2))
    for dy in range(2):
        wy = (lo, hi)[dy][0:_P_MAX, 0:L]
        for dx in range(2):
            wx = (lo, hi)[dx][0:_P_MAX, L : 2 * L]
            nisa.tensor_tensor(dst=w4.select(2, dy).select(2, dx), data1=wy, data2=wx, op=nl.multiply)


def _dcn_stage_b(ctx: _CtxDcn, wt: list, bt: nl.NkiTensor | None, t: dict, n: int, start: int, dyn):
    """
    A unit's gathers, columns and output, one (channel block, tap) at a time over _TAP_SETS tile sets (the gather of
    step s + _TAP_SETS - 1 issued before step s's blend): one batched indirect gather (cols entries per partition from
    the index layout's entries, landing in the sample layout), the taps times their weights (one multiply), the four
    products added in torchvision's order (three adds), each slot's [128 pixels, cb] transposed channel-major on the
    Tensor Engine into one PSUM bank and copied out [cb, 128 cols], and per block of 128 output channels one matmul
    accumulating it into that block's PSUM bank [Cout, slot, 128]. Then the bias added on the way out of PSUM (the
    pixels back in order) and the store.
    """
    plan = ctx.plan
    cols, K = plan.cols, plan.K
    Ho, Wo = ctx.offset.shape[2], ctx.offset.shape[3]
    T = Ho * Wo
    U = _P_MAX * cols
    _, _, _, _, _, _, _, w = _coord_views(t["cs"], cols, K)
    outs = []
    for o in range(plan.oblk):
        outs.append(nl.ndarray((_P_MAX, _PSUM_FP32), dtype=nl.float32, buffer=nl.psum))
    steps = []
    for j in range(plan.nblk):
        for k in range(K):
            steps.append((j, k))
    D = _TAP_SETS
    for s in range(min(D - 1, len(steps))):
        _dcn_gather(ctx, t, steps[s], s % D)
    for s in range(len(steps)):
        if s + D - 1 < len(steps):
            _dcn_gather(ctx, t, steps[s + D - 1], (s + D - 1) % D)
        j, k = steps[s]
        b = s % D
        cb = min(_P_MAX, plan.C - j * _P_MAX)
        row = 4 * cb
        prod = t["prod"][b][0:_P_MAX, 0 : cols * row]
        wk = w[0:_P_MAX, k * cols * 4 : (k + 1) * cols * 4]
        nisa.tensor_tensor(
            dst=prod.reshape_dim(1, (cols * 4, cb)),
            data1=t["rows"][b][0:_P_MAX, 0 : cols * row].reshape_dim(1, (cols * 4, cb)),
            data2=wk.expand_dim(2).broadcast(2, cb),
            op=nl.multiply,
        )
        pv = prod.reshape_dim(1, (cols, 4, cb))
        val = t["val"][b][0:_P_MAX, 0 : cols * cb].reshape_dim(1, (cols, cb))
        nisa.tensor_tensor(dst=val, data1=pv.select(2, 0), data2=pv.select(2, 1), op=nl.add)
        nisa.tensor_tensor(dst=val, data1=val, data2=pv.select(2, 2), op=nl.add)
        nisa.tensor_tensor(dst=val, data1=val, data2=pv.select(2, 3), op=nl.add)
        ps = nl.ndarray((_P_MAX, _PSUM_FP32), dtype=nl.float32, buffer=nl.psum)
        for jj in range(cols):
            nisa.nc_transpose(
                dst=ps[0:cb, jj * _P_MAX : (jj + 1) * _P_MAX],
                data=t["val"][b][0:_P_MAX, jj * cb : (jj + 1) * cb],
                engine=nisa.engine.tensor,
            )
        colT = t["colT"][b]
        nisa.tensor_copy(dst=colT[0:cb, 0:U], src=ps[0:cb, 0:U], engine=(nisa.engine.scalar, nisa.engine.vector)[s % 2])
        for o in range(plan.oblk):
            o0 = o * _P_MAX
            ob = min(_P_MAX, plan.Cout - o0)
            nisa.nc_matmul(
                dst=outs[o][0:ob, 0:U],
                stationary=wt[j][0:cb, k * plan.Cout + o0 : k * plan.Cout + o0 + ob],
                moving=colT[0:cb, 0:U],
                accumulate=s > 0,
            )
    outf = ctx.output.reshape((ctx.output.shape[0] * plan.Cout * T, 1))
    npx = min(U, T)
    for o in range(plan.oblk):
        o0 = o * _P_MAX
        ob = min(_P_MAX, plan.Cout - o0)
        ot = t["out"][o]
        # PSUM column jj 128 + p holds pixel p cols + jj
        dst = ot[0:ob, 0:U].reshape_dim(1, (_P_MAX, cols)).permute((0, 2, 1))
        src = outs[o][0:ob, 0:U].reshape_dim(1, (cols, _P_MAX))
        if bt is None:
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.scalar)
        else:
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.add, operand0=bt[0:ob, o : o + 1])
        nisa.dma_copy(
            dst=outf.ap(pattern=[[T, ob], [1, npx]], offset=(n * plan.Cout + o0) * T + start, scalar_offset=dyn),
            src=ot[0:ob, 0:npx],
            dge_mode=nisa.dge_mode.hwdge,
        )


def _dcn_gather(ctx: _CtxDcn, t: dict, step: tuple, b: int):
    """The batched indirect gather of one (channel block, tap) of a unit into tap set b: cols scratch entries per
    partition (the index layout's entries of the tap), landing in the sample layout."""
    plan = ctx.plan
    j, k = step
    cols = plan.cols
    cb = min(_P_MAX, plan.C - j * _P_MAX)
    row = 4 * cb
    nisa.dma_copy(
        dst=t["rows"][b][0:_P_MAX, 0 : cols * row],
        src=ctx.scratches[j].ap(
            pattern=[[row, _P_MAX * cols], [1, row]],
            offset=0,
            vector_offset=t["vidx"][0:_P_MAX, k * cols : (k + 1) * cols],
            indirect_dim=0,
        ),
        dge_mode=nisa.dge_mode.swdge,
    )
