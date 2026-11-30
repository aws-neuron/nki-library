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

"""Adaptive LayerNorm + Quantization kernel for NKI.

Fuses an optional gated residual add, a (Layer|RMS|no-)normalization along the last dimension, a
per-hidden modulation and an optional FP8 row quantization into one launch.
"""

import math
from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl

from ...core.utils.common_types import DtypeMode, NormType, QuantizationType
from ...core.utils.kernel_assert import kernel_assert
from ...core.utils.kernel_helpers import (
    div_ceil,
    get_program_sharding_info,
    get_verified_program_sharding_info,
    is_launched_as_spmd,
)
from .adaln_quant_constants import (
    AdaLNQuantConstants,
    build_adaln_quant_constants,
)
from .adaln_quant_tile_info import (
    AdaLNQuantTileInfo,
    build_adaln_quant_tile_info,
)

# lower_bound at or below this value disables the ROW clip (same threshold as rmsnorm_quant).
_LOWER_BOUND_DISABLED_MAX = 1e-6


@dataclass(frozen=True)
class AdaLNQuantKernelArgs(nl.NKIObject):
    """Adaptive LayerNorm Quantization kernel arguments.

    Args:
        norm_type (NormType): Normalization type [LAYER_NORM, RMS_NORM, NO_NORM].
        quantization_type (QuantizationType): Quantization type [NONE, ROW].
        eps (float): Epsilon value for numerical stability.
        lower_bound (float): Non-negative clip bound for ROW quant input/scale. Values at or below
            ``_LOWER_BOUND_DISABLED_MAX`` (1e-6), including the default 0, disable the clip.
    """

    norm_type: NormType = NormType.LAYER_NORM
    quantization_type: QuantizationType = QuantizationType.NONE
    eps: float = 1e-6
    lower_bound: float = 0.0

    def __post_init__(self):
        kernel_assert(
            self.norm_type in (NormType.LAYER_NORM, NormType.RMS_NORM, NormType.NO_NORM),
            f"{self.norm_type.name} normalization is not supported",
        )
        kernel_assert(
            self.quantization_type in (QuantizationType.NONE, QuantizationType.ROW),
            f"{self.quantization_type.name} quantization is not supported",
        )
        kernel_assert(
            self.lower_bound >= 0,
            f"Lower bound must be non-negative but got {self.lower_bound}",
        )
        kernel_assert(self.eps >= 0, f"Epsilon must be non-negative but got {self.eps}")

    def is_row_quant(self) -> bool:
        return self.quantization_type == QuantizationType.ROW


@nki.jit
def adaln_quant_kernel(
    hidden: nl.NkiTensor,
    kargs: AdaLNQuantKernelArgs,
    mul: nl.NkiTensor = None,
    add: nl.NkiTensor = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    residual: nl.NkiTensor = None,
    gate: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """Fused (Layer|RMS)Norm + modulation + optional FP8 ROW quantization along the last dim.

    The diffusion-model analog of ``rmsnorm_quant``: adds mean-subtracted LayerNorm
    (``elementwise_affine=False``) and a unified per-hidden modulation ``y = norm(x) * mul + add``.
    Intended for DiT-style transformer blocks with H <= 16384 (MAX_H), e.g. Wan2.2 at H = 5120;
    the outer (token) dimension is tiled by 128 and has no upper bound beyond MAX_S.

    Dimensions:
        OD: Outer dimension (product of all but the last dim, i.e. tokens).
        H:  Hidden dimension (last dim, the reduction / processing dimension).

    Args:
        hidden (nl.NkiTensor): ``[..., H]`` input hidden states on HBM (>= 2 dims). When
            ``residual`` is given this is the sub-layer output being gated and added.
        kargs (AdaLNQuantKernelArgs): Kernel configuration.
        mul (nl.NkiTensor): ``[H]`` or ``[1, H]`` multiplicative modulation (gamma, or 1+scale).
            ``None`` skips the multiply.
        add (nl.NkiTensor): ``[H]`` or ``[1, H]`` additive modulation (beta, or shift). ``None``
            skips the add.
        dtype_mode (DtypeMode): FP8 E4M3 dtype selection for ROW quant output.
            ``NON_OCP`` -> ``nl.float8_e4m3`` (max 240); ``OCP`` -> ``nl.float8_e4m3fn`` (max 448).
        residual (nl.NkiTensor): ``[..., H]`` residual added to ``gate * hidden`` before the norm.
            ``None`` disables the fused add (plain ``Norm(hidden)`` semantics, single return value).
        gate (nl.NkiTensor): ``[H]`` or ``[1, H]`` multiplier applied to ``hidden`` before the
            residual add, or ``None`` (plain add). Ignored when ``residual`` is ``None``.

    Returns:
        nl.NkiTensor: when ``residual`` is ``None``, the modulated output — ``[..., H + 4]`` FP8 for
            ROW quant (last 4 fp8 per row reinterpret to the fp32 dequant scale), else ``[..., H]``
            in the input dtype. When ``residual`` is given, ``(residual_out, modulated)`` where
            ``residual_out`` is the ``[..., H]`` ``residual + gate * hidden`` in the input dtype (never quantized).

    Notes:
        - The modulation covers both flavors used by Wan2.2's DiT:
            * plain affine LayerNorm (cross-attention norm2): ``mul = gamma``, ``add = beta``;
            * adaptive LayerNorm (AdaLN — norm1 / norm3 / norm_out): ``mul = 1 + scale``,
              ``add = shift``, where ``scale`` / ``shift`` come from the timestep embedding.
        - ``mul`` and ``add`` are per-hidden vectors shared across all rows of the tensor, so the
          kernel processes a single "batch" of modulation at a time (the AdaLN scale/shift differ
          per batch element in the model; the caller loops over the batch dimension).
        - ``QuantizationType.NONE`` emits the normalized tensor in the input dtype (norm-only
          fusion). ``QuantizationType.ROW`` emits per-row FP8 with the fp32 dequant scale appended
          as 4 fp8 elements (the ``H + 4`` packed layout).
        - ``QuantizationType.MX`` output is not supported and is rejected by
          ``AdaLNQuantKernelArgs``. An MX path (``nisa.quantize_mx`` + swizzle transpose, as in
          ``rmsnorm_mx_prefill``) is left as a follow-up: it requires on-device validation and has
          no activation consumer today (Wan2.2 quantizes activations with ROW, MX being the
          *weight* layout).
        - LNC2 shards the outer (token) dimension across programs; rows are independent.

    Pseudocode:
        Per row ``x`` of the collapsed ``[OD, H]`` view::

            x    = residual + gate * hidden   # fused gated residual add (identity when residual=None)
            xhat = LayerNorm(x)               # or RMSNorm(x), or x when NO_NORM
            y    = xhat * mul + add           # mul / add broadcast over rows (per-hidden vectors)
                                              # RMSNorm computes (x * mul) * rsqrt(E[x^2] + eps)
            out  = Quantize(y)                # NONE -> y (input dtype); ROW -> per-row FP8 (+ scale tail)
    """
    # Either no sharding (grid_ndim == 0) or 1D SPMD sharding on the outer dimension.
    get_verified_program_sharding_info("adaln_quant", (0, 1))

    tensor_proc_shape = _collapse_shape_major_dimensions(hidden.shape)
    tile_info = build_adaln_quant_tile_info(tensor_proc_shape)
    constants = build_adaln_quant_constants(
        tile_info, kargs.eps, tensor_proc_shape, dtype_mode=dtype_mode, input_dtype=hidden.dtype
    )

    _validate_kernel_input(hidden, mul, add, constants, residual, gate)

    if kargs.is_row_quant():
        out_tensor_shape = tuple(list(hidden.shape)[:-1] + [hidden.shape[-1] + constants.dequant_scale_size])
        out_dtype = constants.quant_data_type
    else:
        out_tensor_shape = hidden.shape
        out_dtype = hidden.dtype

    out_tensor_proc_shape = _collapse_shape_major_dimensions(out_tensor_shape)
    out_tensor_hbm = nl.ndarray(out_tensor_shape, dtype=out_dtype, buffer=nl.shared_hbm)

    # Fused gated residual add: the un-normalized ``residual + gate * hidden`` sum is stored to its
    # own HBM output (input dtype) (the block's carried residual) alongside the normalized/quantized output.
    residual_out_hbm = (
        nl.ndarray(residual.shape, dtype=residual.dtype, buffer=nl.shared_hbm) if residual != None else None
    )

    in_tensor_hbm_view = hidden.reshape(tensor_proc_shape)
    out_tensor_hbm_view = out_tensor_hbm.reshape(out_tensor_proc_shape)

    residual_hbm_view = residual_out_hbm_view = None
    if residual != None:
        residual_hbm_view = residual.reshape(tensor_proc_shape)
        residual_out_hbm_view = residual_out_hbm.reshape(tensor_proc_shape)

    if is_launched_as_spmd():
        _adaln_quant_sharded_kernel(
            kargs,
            in_tensor_hbm=in_tensor_hbm_view,
            mul_hbm=mul,
            add_hbm=add,
            out_tensor_hbm=out_tensor_hbm_view,
            dtype_mode=dtype_mode,
            residual_hbm=residual_hbm_view,
            gate=gate,
            residual_out_hbm=residual_out_hbm_view,
        )
    else:
        _adaln_quant_single_core_kernel(
            kargs,
            tile_info,
            constants,
            in_tensor_hbm=in_tensor_hbm_view,
            mul_hbm=mul,
            add_hbm=add,
            out_tensor_hbm=out_tensor_hbm_view,
            residual_hbm=residual_hbm_view,
            gate_hbm=gate,
            residual_out_hbm=residual_out_hbm_view,
        )

    if residual != None:
        return residual_out_hbm, out_tensor_hbm
    return out_tensor_hbm


def _collapse_shape_major_dimensions(shape: tuple[int, ...]) -> tuple[int, int]:
    """Collapse all dimensions except the last into a single outer dimension."""
    return (math.prod(shape[:-1]), shape[-1])


def _validate_kernel_input(
    hidden: nl.NkiTensor,
    mul: nl.NkiTensor,
    add: nl.NkiTensor,
    constants: AdaLNQuantConstants,
    residual: nl.NkiTensor = None,
    gate: nl.NkiTensor = None,
) -> None:
    """Validate kernel inputs (shapes and supported ranges)."""
    kernel_assert(
        len(hidden.shape) >= 2,
        f"Rank of hidden must be at least 2 but got {len(hidden.shape)}",
    )
    kernel_assert(
        constants.proc_dim_size <= constants.MAX_H,
        f"Hidden dimension {constants.proc_dim_size} exceeds maximum {constants.MAX_H}",
    )
    kernel_assert(
        constants.outer_dim_size <= constants.MAX_S,
        f"Outer (token) dimension {constants.outer_dim_size} exceeds maximum {constants.MAX_S}",
    )
    if is_launched_as_spmd():
        _, num_shards, _ = get_program_sharding_info()
        kernel_assert(
            constants.outer_dim_size >= num_shards,
            f"Outer dimension of size {constants.outer_dim_size} is too small to distribute among {num_shards} programs",
        )

    # gate is a per-hidden vector like mul/add; residual is a full [..., H] tensor matching hidden.
    for name, vec in (("mul", mul), ("add", add), ("gate", gate)):
        if vec != None:
            # mul/add feed a same-dtype PE broadcast against the compute (hidden) dtype; the gate may
            # also be fp32, which keeps the gated product in fp32.
            allowed_dtypes = (hidden.dtype, nl.float32) if name == "gate" else (hidden.dtype,)
            kernel_assert(
                vec.dtype in allowed_dtypes,
                f"{name} dtype {vec.dtype} must be one of {allowed_dtypes} for hidden dtype {hidden.dtype}",
            )
            kernel_assert(
                len(vec.shape) == 1 or len(vec.shape) == 2,
                f"Rank of {name} must be 1 or 2 but got {len(vec.shape)}",
            )
            kernel_assert(
                vec.shape[-1] == constants.proc_dim_size,
                f"{name} vector length must equal {constants.proc_dim_size} but got {vec.shape[-1]}",
            )
            if len(vec.shape) == 2:
                kernel_assert(
                    vec.shape[0] <= 1,
                    f"{name} first dimension {vec.shape[0]} must be at most 1",
                )

    if gate != None:
        kernel_assert(
            residual != None,
            "gate requires residual (gate scales the sub-layer output before the residual add)",
        )
    if residual != None:
        kernel_assert(
            residual.shape == hidden.shape,
            f"residual shape {residual.shape} must match hidden shape {hidden.shape}",
        )
        kernel_assert(
            residual.dtype == hidden.dtype,
            f"residual dtype {residual.dtype} must match hidden dtype {hidden.dtype}",
        )


def _load_input_tensor_tile(
    constants: AdaLNQuantConstants,
    in_tensor_hbm: nl.NkiTensor,
    outer_offset: int,
    num_p: int,
    out_tile_sbuf: nl.NkiTensor,
) -> None:
    """Load ``num_p`` rows starting at ``outer_offset`` from HBM into SBUF (handles a ragged last tile)."""
    nisa.dma_copy(
        dst=out_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        src=in_tensor_hbm[outer_offset : outer_offset + num_p, 0 : constants.proc_dim_size],
    )


# bn_stats processes up to 512 free elements per call and emits 6 partial stats; bn_aggr folds the
# per-tile stats into [mean, var]. Matches the QKV-CTE / MLP-CTE LayerNorm pattern.
_BN_STATS_TILE_SIZE = nl.tile_size.bn_stats_fmax
_BN_STATS_DST_SIZE = 6


def _normalize_tile(
    kargs: AdaLNQuantKernelArgs,
    tile_info: AdaLNQuantTileInfo,
    constants: AdaLNQuantConstants,
    num_p: int,
    tile_sbuf: nl.NkiTensor,
    scratch_sbuf: nl.NkiTensor,
    stat_b_sbuf: nl.NkiTensor,
    bc_mul_sbuf: nl.NkiTensor = None,
) -> None:
    """Normalize a tile (LayerNorm or RMSNorm) in place along the free (hidden) dim.

    LayerNorm: ``xhat = (x - mean) * rsqrt(var + eps)`` with a numerically stable ``mean`` / ``var``
    from ``bn_stats`` + ``bn_aggr`` (matches eager ``F.layer_norm``).
    RMSNorm:   ``xhat = x * rsqrt(E[x^2] + eps)``. When ``bc_mul_sbuf`` is given, the RMSNorm path
    also applies the ``* mul`` modulation, deferring the per-token scale:
    ``(x * mul) * rsqrt(E[x^2] + eps)``. The Vector engine computes ``x * mul`` while the Scalar
    engine reduces ``x^2``, then applies the scale in one full-row pass. LayerNorm ignores
    ``bc_mul_sbuf``: its statistics run on the Vector engine, so there is nothing to overlap.

    ``tile_sbuf`` holds the compute-dtype input and receives the normalized result (times ``mul``
    when ``bc_mul_sbuf`` is given). The mean/var reduction itself stays fp32 via ``bn_stats`` +
    ``bn_aggr`` regardless of the tile dtype.

    Args:
        scratch_sbuf (nl.NkiTensor): ``[ODT, H]`` full-width scratch (RMSNorm reduction dst, or the
            ``bn_stats`` output for LayerNorm).
        stat_b_sbuf (nl.NkiTensor): ``[ODT, 1]`` per-partition scalar scratch (RMSNorm ``inv_rms``).
        bc_mul_sbuf (nl.NkiTensor): ``[pmax, H]`` pre-broadcast ``mul`` (RMSNorm only), or ``None``.
    """
    proc = constants.proc_dim_size

    if kargs.norm_type == NormType.RMS_NORM:
        scale_src_sbuf = tile_sbuf
        if bc_mul_sbuf != None:
            # z = x * mul, issued before the reduction so the Vector engine overlaps the Scalar-engine
            # sum of squares, which still reads x from tile_sbuf.
            scale_src_sbuf = nl.ndarray(
                (tile_info.outer_dim_tile.tile_size, proc), dtype=constants.compute_data_type, buffer=nl.sbuf
            )
            for proc_tile_num in range(tile_info.proc_dim_tile.tile_count):
                proc_offset = tile_info.proc_dim_tile.tile_size * proc_tile_num
                num_f = tile_info.proc_dim_tile.get_tile_bound(proc_tile_num)
                nisa.tensor_tensor(
                    dst=scale_src_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                    data1=tile_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                    data2=bc_mul_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                    op=nl.multiply,
                    engine=nisa.vector_engine,
                )
        # sum of squares over the free dim -> stat_b.
        nisa.activation_reduce(
            dst=scratch_sbuf[0:num_p, 0:proc],
            op=nl.square,
            data=tile_sbuf[0:num_p, 0:proc],
            reduce_op=nl.add,
            reduce_res=stat_b_sbuf[0:num_p, 0:1],
            scale=1.0,
        )
        # inv_rms = rsqrt(sum_sq / H + eps).
        nisa.activation(
            dst=stat_b_sbuf[0:num_p, 0:1],
            op=nl.rsqrt,
            data=stat_b_sbuf[0:num_p, 0:1],
            bias=constants.eps_bias_sbuf[0:num_p, 0:1],
            scale=constants.inv_proc_dim,
        )
        # xhat = x * inv_rms, or (x * mul) * inv_rms, as one full-row op (in the compute dtype).
        nisa.tensor_scalar(
            dst=tile_sbuf[0:num_p, 0:proc],
            data=scale_src_sbuf[0:num_p, 0:proc],
            op0=nl.multiply,
            operand0=stat_b_sbuf[0:num_p, 0:1],
        )
        return

    # LayerNorm via bn_stats + bn_aggr (stable, matches F.layer_norm); one-pass E[x^2] - mean^2 loses
    # precision to cancellation once the per-token mean is large.
    num_bn_tiles = div_ceil(proc, _BN_STATS_TILE_SIZE)
    bn_aggr_sbuf = nl.ndarray((tile_info.outer_dim_tile.tile_size, 2), dtype=nl.float32, buffer=nl.sbuf)
    for bn_tile_idx in range(num_bn_tiles):
        bn_offset = bn_tile_idx * _BN_STATS_TILE_SIZE
        bn_size = min(_BN_STATS_TILE_SIZE, proc - bn_offset)
        dst_offset = bn_tile_idx * _BN_STATS_DST_SIZE
        nisa.bn_stats(
            dst=scratch_sbuf[0:num_p, dst_offset : dst_offset + _BN_STATS_DST_SIZE],
            data=tile_sbuf[0:num_p, bn_offset : bn_offset + bn_size],
        )
    # Aggregate the per-tile stats into [mean, var].
    nisa.bn_aggr(
        dst=bn_aggr_sbuf[0:num_p, 0:2],
        data=scratch_sbuf[0:num_p, 0 : num_bn_tiles * _BN_STATS_DST_SIZE],
    )
    # inv_std = rsqrt(var + eps)  (bn_aggr_sbuf[:, 1]).
    nisa.activation(
        dst=bn_aggr_sbuf[0:num_p, 1:2],
        op=nl.rsqrt,
        data=bn_aggr_sbuf[0:num_p, 1:2],
        bias=constants.eps_bias_sbuf[0:num_p, 0:1],
        scale=1.0,
    )
    # xhat = (x - mean) * inv_std  (in the compute dtype).
    nisa.tensor_scalar(
        dst=tile_sbuf[0:num_p, 0:proc],
        data=tile_sbuf[0:num_p, 0:proc],
        op0=nl.subtract,
        operand0=bn_aggr_sbuf[0:num_p, 0:1],
        op1=nl.multiply,
        operand1=bn_aggr_sbuf[0:num_p, 1:2],
    )


def _broadcast_vector_full(
    tile_info: AdaLNQuantTileInfo,
    constants: AdaLNQuantConstants,
    vec_sbuf: nl.NkiTensor,
    bc_sbuf: nl.NkiTensor,
    ones_sbuf: nl.NkiTensor = None,
) -> None:
    """Broadcast one ``[1, H]`` vector across all ``pmax`` partitions into ``bc_sbuf`` ``[pmax, H]``.

    The broadcast is loop-invariant across the outer (token) tiles — it depends only on the modulation
    vector and the ones matmul stationary — so the caller runs this once and every token tile reuses
    ``bc_sbuf`` with a plain ``tensor_tensor``, instead of re-running the PE ones-matmul per tile (the
    per-free-tile ``rmsnorm_quant`` gamma idiom, but hoisted). The ``[1, num_f]`` slice broadcasts to
    ``[pmax, num_f]`` via a ones-matmul (one PSUM bank), copied into ``bc_sbuf``; the PSUM holds the
    exact ``1.0 * vec`` values, so the copy to a compute-dtype ``bc_sbuf`` is lossless.

    ``ones_sbuf`` overrides the matmul stationary (default: the compute-dtype ones); it must match
    ``vec_sbuf``'s dtype, as ``nc_matmul`` requires same-dtype operands.
    """
    ones_sbuf = ones_sbuf if ones_sbuf != None else constants.pe_broadcast_ones_sbuf
    pmax = tile_info.outer_dim_tile.tile_size
    for proc_tile_num in range(tile_info.proc_dim_tile.tile_count):
        proc_offset = tile_info.proc_dim_tile.tile_size * proc_tile_num
        num_f = tile_info.proc_dim_tile.get_tile_bound(proc_tile_num)
        bc_psum = nl.ndarray((pmax, tile_info.proc_dim_tile.tile_size), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=bc_psum[0:pmax, 0:num_f],
            stationary=ones_sbuf[0 : ones_sbuf.shape[0], 0:pmax],
            moving=vec_sbuf[0:1, proc_offset : proc_offset + num_f],
        )
        nisa.tensor_copy(
            dst=bc_sbuf[0:pmax, proc_offset : proc_offset + num_f],
            src=bc_psum[0:pmax, 0:num_f],
        )


def _modulate_tile(
    tile_info: AdaLNQuantTileInfo,
    constants: AdaLNQuantConstants,
    num_p: int,
    in_tile_sbuf: nl.NkiTensor,
    bc_mul_sbuf: nl.NkiTensor,
    bc_add_sbuf: nl.NkiTensor,
) -> None:
    """Apply ``x = x * mul + add`` in place using the pre-broadcast ``[pmax, H]`` modulation tiles.

    ``bc_mul_sbuf`` / ``bc_add_sbuf`` are the per-hidden vectors already broadcast across partitions
    (see :func:`_broadcast_vector_full`), so each free tile is a plain ``tensor_tensor`` with no PE
    matmul on the per-token-tile critical path. ``mul`` and ``add`` are both per-free vectors, so
    neither fits the ``[P, 1]`` ``operand0`` slot of ``scalar_tensor_tensor``; multiply and add stay
    two ops.
    """
    for proc_tile_num in range(tile_info.proc_dim_tile.tile_count):
        proc_offset = tile_info.proc_dim_tile.tile_size * proc_tile_num
        num_f = tile_info.proc_dim_tile.get_tile_bound(proc_tile_num)
        if bc_mul_sbuf != None:
            nisa.tensor_tensor(
                dst=in_tile_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                data1=in_tile_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                data2=bc_mul_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                op=nl.multiply,
            )
        if bc_add_sbuf != None:
            nisa.tensor_tensor(
                dst=in_tile_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                data1=in_tile_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                data2=bc_add_sbuf[0:num_p, proc_offset : proc_offset + num_f],
                op=nl.add,
            )


def _row_quantize_tile(
    kargs: AdaLNQuantKernelArgs,
    constants: AdaLNQuantConstants,
    num_p: int,
    in_tile_sbuf: nl.NkiTensor,
    out_tile_sbuf: nl.NkiTensor,
    out_dequant_scales_sbuf: nl.NkiTensor,
) -> None:
    """Per-row FP8 quantization with fp32 dequant scales (mirrors ``rmsnorm_quant``)."""
    proc = constants.proc_dim_size

    abs_tile_sbuf = nl.ndarray((num_p, proc), dtype=constants.compute_data_type, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(
        dst=abs_tile_sbuf[0:num_p, 0:proc],
        data=in_tile_sbuf[0:num_p, 0:proc],
        op0=nl.abs,
        operand0=0.0,
        reduce_op=nl.maximum,
        reduce_res=out_dequant_scales_sbuf[0:num_p, 0:1],
    )

    if kargs.lower_bound > _LOWER_BOUND_DISABLED_MAX:
        nisa.tensor_scalar(
            dst=out_dequant_scales_sbuf[0:num_p, 0:1],
            data=out_dequant_scales_sbuf[0:num_p, 0:1],
            op0=nl.minimum,
            operand0=kargs.lower_bound,
        )
        nisa.tensor_scalar(
            dst=in_tile_sbuf[0:num_p, 0:proc],
            data=in_tile_sbuf[0:num_p, 0:proc],
            op0=nl.minimum,
            operand0=kargs.lower_bound,
            op1=nl.maximum,
            operand1=-kargs.lower_bound,
        )

    # dequant_scale = amax / FP8_RANGE.
    nisa.activation(
        dst=out_dequant_scales_sbuf[0:num_p, 0:1],
        op=nl.copy,
        data=out_dequant_scales_sbuf[0:num_p, 0:1],
        scale=1 / constants.quant_data_type_range,
    )
    # Clamp for reciprocal stability.
    nisa.tensor_scalar(
        dst=out_dequant_scales_sbuf[0:num_p, 0:1],
        data=out_dequant_scales_sbuf[0:num_p, 0:1],
        op0=nl.maximum,
        operand0=constants.min_dequant_scale_value,
    )
    quant_scales_sbuf = nl.ndarray((num_p, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(
        dst=quant_scales_sbuf[0:num_p, 0:1],
        data=out_dequant_scales_sbuf[0:num_p, 0:1],
    )
    nisa.tensor_scalar(
        dst=out_tile_sbuf[0:num_p, 0:proc],
        data=in_tile_sbuf[0:num_p, 0:proc],
        op0=nl.multiply,
        operand0=quant_scales_sbuf[0:num_p, 0:1],
        engine=nisa.vector_engine,
    )


def _store_tile(
    kargs: AdaLNQuantKernelArgs,
    constants: AdaLNQuantConstants,
    outer_offset: int,
    num_p: int,
    out_data_sbuf: nl.NkiTensor,
    dequant_scales_sbuf: nl.NkiTensor,
    out_tensor_hbm: nl.NkiTensor,
) -> None:
    """Store ``num_p`` rows at ``outer_offset`` (and, for ROW quant, their dequant scale tail) to HBM."""
    proc = constants.proc_dim_size

    nisa.dma_copy(
        dst=out_tensor_hbm[outer_offset : outer_offset + num_p, 0:proc],
        src=out_data_sbuf[0:num_p, 0:proc],
    )
    if kargs.is_row_quant():
        nisa.dma_copy(
            dst=out_tensor_hbm[
                outer_offset : outer_offset + num_p,
                proc : proc + constants.dequant_scale_size,
            ],
            src=dequant_scales_sbuf.view(constants.quant_data_type)[0:num_p, :],
        )


def _fuse_gated_residual_tile(
    tile_info: AdaLNQuantTileInfo,
    constants: AdaLNQuantConstants,
    num_p: int,
    in_tile_sbuf: nl.NkiTensor,
    res_tile_sbuf: nl.NkiTensor,
    bc_gate_sbuf: nl.NkiTensor,
) -> None:
    """In place: ``in_tile = res_tile + gate * in_tile``, with the gated product kept in fp32.

    ``in_tile_sbuf`` enters holding the sub-layer output ``x`` and leaves holding the fused gated
    residual sum ``t = residual + gate * x`` (the block's carried residual). ``bc_gate_sbuf`` is the
    fp32 gate already broadcast across the partition (token) axis (see :func:`_broadcast_vector_full`);
    a plain (non-gated) residual add never reaches here, it is summed by ``dma_compute`` on load. The product accumulates in fp32 and rounds to the input dtype only at
    the add's store, so an fp32 gate matches the pre-fusion framework gated add
    (``attn_out.bf16 * gate.fp32`` in fp32).
    """
    proc = constants.proc_dim_size
    # gate * x into an fp32 accumulator so the product isn't rounded to bf16 before the add.
    fuse_sbuf = nl.ndarray((tile_info.outer_dim_tile.tile_size, proc), dtype=nl.float32, buffer=nl.sbuf)
    for proc_tile_num in range(tile_info.proc_dim_tile.tile_count):
        proc_offset = tile_info.proc_dim_tile.tile_size * proc_tile_num
        num_f = tile_info.proc_dim_tile.get_tile_bound(proc_tile_num)
        nisa.tensor_tensor(
            dst=fuse_sbuf[0:num_p, proc_offset : proc_offset + num_f],
            data1=in_tile_sbuf[0:num_p, proc_offset : proc_offset + num_f],
            data2=bc_gate_sbuf[0:num_p, proc_offset : proc_offset + num_f],
            op=nl.multiply,
        )
    nisa.tensor_tensor(
        dst=in_tile_sbuf[0:num_p, 0:proc],
        data1=fuse_sbuf[0:num_p, 0:proc],
        data2=res_tile_sbuf[0:num_p, 0:proc],
        op=nl.add,
    )


def _adaln_quant_single_core_kernel(
    kargs: AdaLNQuantKernelArgs,
    tile_info: AdaLNQuantTileInfo,
    constants: AdaLNQuantConstants,
    in_tensor_hbm: nl.NkiTensor,
    mul_hbm: nl.NkiTensor,
    add_hbm: nl.NkiTensor,
    out_tensor_hbm: nl.NkiTensor,
    residual_hbm: nl.NkiTensor = None,
    gate_hbm: nl.NkiTensor = None,
    residual_out_hbm: nl.NkiTensor = None,
) -> None:
    """Process every outer (token) tile: fuse gated residual add, normalize, modulate, quantize, store.

    When ``residual_hbm`` is given, each tile first computes ``t = residual + gate * hidden`` and
    stores that sum (input dtype) to ``residual_out_hbm`` before normalizing ``t`` for the main output.
    """
    proc = constants.proc_dim_size
    is_row = kargs.is_row_quant()

    # Per-hidden vectors load as resident [1, H] tiles; normalize + modulate run in the compute dtype
    # (rounded to FP8 / BF16 at the store), while mean/var stay fp32 (see `_normalize_tile`).
    mul_sbuf = add_sbuf = gate_sbuf = None
    if mul_hbm != None:
        mul_sbuf = nl.ndarray((1, proc), dtype=mul_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=mul_sbuf[0:1, 0:proc], src=mul_hbm.reshape((1, proc))[0:1, 0:proc])
    if add_hbm != None:
        add_sbuf = nl.ndarray((1, proc), dtype=add_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=add_sbuf[0:1, 0:proc], src=add_hbm.reshape((1, proc))[0:1, 0:proc])
    gate_ones_sbuf = None
    if gate_hbm != None:
        gate_sbuf = nl.ndarray((1, proc), dtype=gate_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gate_sbuf[0:1, 0:proc], src=gate_hbm.reshape((1, proc))[0:1, 0:proc])
        # ones matched to the gate dtype (nc_matmul needs same-dtype operands).
        gate_ones_sbuf = nl.ndarray((1, nl.tile_size.pmax), dtype=gate_hbm.dtype, buffer=nl.sbuf)
        nisa.memset(gate_ones_sbuf, value=1.0)

    # Broadcast loop-invariant mul/add (compute dtype, lossless 1.0*vec in PSUM) and gate (fp32) across
    # partitions once, so every token tile modulates with plain tensor_tensor ops.
    pmax = tile_info.outer_dim_tile.tile_size
    bc_mul_sbuf = bc_add_sbuf = bc_gate_sbuf = None
    if mul_sbuf != None:
        bc_mul_sbuf = nl.ndarray((pmax, proc), dtype=constants.compute_data_type, buffer=nl.sbuf)
        _broadcast_vector_full(tile_info, constants, vec_sbuf=mul_sbuf, bc_sbuf=bc_mul_sbuf)
    if add_sbuf != None:
        bc_add_sbuf = nl.ndarray((pmax, proc), dtype=constants.compute_data_type, buffer=nl.sbuf)
        _broadcast_vector_full(tile_info, constants, vec_sbuf=add_sbuf, bc_sbuf=bc_add_sbuf)
    if gate_sbuf != None:
        bc_gate_sbuf = nl.ndarray((pmax, proc), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_vector_full(tile_info, constants, vec_sbuf=gate_sbuf, bc_sbuf=bc_gate_sbuf, ones_sbuf=gate_ones_sbuf)

    # RMSNorm applies `* mul` inside the norm (deferring its per-token scale); LayerNorm and NO_NORM
    # apply it in `_modulate_tile`.
    mul_in_norm = kargs.norm_type == NormType.RMS_NORM and bc_mul_sbuf != None

    for outer_tile_num in range(tile_info.outer_dim_tile.tile_count):
        outer_offset = tile_info.outer_dim_tile.tile_size * outer_tile_num
        num_p = tile_info.outer_dim_tile.get_tile_bound(outer_tile_num)

        # Normalize + modulate run in place on in_tile_sbuf, in the compute (input) dtype.
        in_tile_sbuf = nl.ndarray(
            (tile_info.outer_dim_tile.tile_size, proc), dtype=constants.compute_data_type, buffer=nl.sbuf
        )
        plain_residual = residual_hbm != None and bc_gate_sbuf == None
        if plain_residual:
            # Plain residual: the DMA engine sums hidden + residual (fp32, cast to the input dtype) on
            # the way into SBUF, so the add never reaches the Vector engine.
            nisa.dma_compute(
                dst=in_tile_sbuf[0:num_p, 0:proc],
                srcs=[
                    in_tensor_hbm[outer_offset : outer_offset + num_p, 0:proc],
                    residual_hbm[outer_offset : outer_offset + num_p, 0:proc],
                ],
                reduce_op=nl.add,
            )
            nisa.dma_copy(
                dst=residual_out_hbm[outer_offset : outer_offset + num_p, 0:proc],
                src=in_tile_sbuf[0:num_p, 0:proc],
            )
        else:
            _load_input_tensor_tile(
                constants,
                in_tensor_hbm=in_tensor_hbm,
                outer_offset=outer_offset,
                num_p=num_p,
                out_tile_sbuf=in_tile_sbuf,
            )

        if residual_hbm != None and not plain_residual:
            # Gated residual: fuse t = residual + gate * hidden in place, then store t before the norm
            # overwrites in_tile_sbuf (in_tile and residual_out share the input dtype, so no copy needed).
            res_tile_sbuf = nl.ndarray(
                (tile_info.outer_dim_tile.tile_size, proc), dtype=constants.compute_data_type, buffer=nl.sbuf
            )
            _load_input_tensor_tile(
                constants,
                in_tensor_hbm=residual_hbm,
                outer_offset=outer_offset,
                num_p=num_p,
                out_tile_sbuf=res_tile_sbuf,
            )
            _fuse_gated_residual_tile(
                tile_info,
                constants,
                num_p=num_p,
                in_tile_sbuf=in_tile_sbuf,
                res_tile_sbuf=res_tile_sbuf,
                bc_gate_sbuf=bc_gate_sbuf,
            )
            nisa.dma_copy(
                dst=residual_out_hbm[outer_offset : outer_offset + num_p, 0:proc],
                src=in_tile_sbuf[0:num_p, 0:proc],
            )

        if kargs.norm_type != NormType.NO_NORM:
            # The reduction output (RMSNorm squares, LayerNorm bn_stats partials) goes to its own
            # fp32 scratch, so in_tile_sbuf keeps x until the final in-place scale.
            scratch_sbuf = nl.ndarray((tile_info.outer_dim_tile.tile_size, proc), dtype=nl.float32, buffer=nl.sbuf)
            stat_b_sbuf = nl.ndarray((tile_info.outer_dim_tile.tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
            _normalize_tile(
                kargs,
                tile_info,
                constants,
                num_p=num_p,
                tile_sbuf=in_tile_sbuf,
                scratch_sbuf=scratch_sbuf,
                stat_b_sbuf=stat_b_sbuf,
                bc_mul_sbuf=bc_mul_sbuf if mul_in_norm else None,
            )

        _modulate_tile(
            tile_info,
            constants,
            num_p=num_p,
            in_tile_sbuf=in_tile_sbuf,
            bc_mul_sbuf=None if mul_in_norm else bc_mul_sbuf,
            bc_add_sbuf=bc_add_sbuf,
        )

        if is_row:
            quant_tile_sbuf = nl.ndarray(
                (tile_info.outer_dim_tile.tile_size, proc), dtype=constants.quant_data_type, buffer=nl.sbuf
            )
            dequant_scales_sbuf = nl.ndarray((tile_info.outer_dim_tile.tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
            _row_quantize_tile(
                kargs,
                constants,
                num_p=num_p,
                in_tile_sbuf=in_tile_sbuf,
                out_tile_sbuf=quant_tile_sbuf,
                out_dequant_scales_sbuf=dequant_scales_sbuf,
            )
            _store_tile(
                kargs,
                constants,
                outer_offset=outer_offset,
                num_p=num_p,
                out_data_sbuf=quant_tile_sbuf,
                dequant_scales_sbuf=dequant_scales_sbuf,
                out_tensor_hbm=out_tensor_hbm,
            )
        else:
            # NO quant: the tile is already in the output (hidden) dtype, so store it directly.
            _store_tile(
                kargs,
                constants,
                outer_offset=outer_offset,
                num_p=num_p,
                out_data_sbuf=in_tile_sbuf,
                dequant_scales_sbuf=None,
                out_tensor_hbm=out_tensor_hbm,
            )


def _adaln_quant_sharded_kernel(
    kargs: AdaLNQuantKernelArgs,
    in_tensor_hbm: nl.NkiTensor,
    mul_hbm: nl.NkiTensor,
    add_hbm: nl.NkiTensor,
    out_tensor_hbm: nl.NkiTensor,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    residual_hbm: nl.NkiTensor = None,
    gate: nl.NkiTensor = None,
    residual_out_hbm: nl.NkiTensor = None,
) -> None:
    """1D SPMD sharding on the outer (token) dimension; each row is independent."""
    outer_dim, _ = in_tensor_hbm.shape
    _, num_shards, shard_id = get_program_sharding_info()
    nominal_shard_size = outer_dim // num_shards

    if shard_id == num_shards - 1:
        shard_size = outer_dim - nominal_shard_size * (num_shards - 1)
    else:
        shard_size = nominal_shard_size
    shard_offset = shard_id * nominal_shard_size

    outer_dim_idx = nl.ds(shard_offset, shard_size)
    in_shard_hbm = in_tensor_hbm[outer_dim_idx, :]
    out_shard_hbm = out_tensor_hbm[outer_dim_idx, :]
    # gate is a per-hidden [1, H] / [H] vector (shard-invariant); residual shards on the token axis.
    residual_shard_hbm = residual_hbm[outer_dim_idx, :] if residual_hbm != None else None
    residual_out_shard_hbm = residual_out_hbm[outer_dim_idx, :] if residual_out_hbm != None else None

    tensor_proc_shape = _collapse_shape_major_dimensions(in_shard_hbm.shape)
    tile_info = build_adaln_quant_tile_info(tensor_proc_shape)
    constants = build_adaln_quant_constants(
        tile_info, kargs.eps, tensor_proc_shape, dtype_mode=dtype_mode, input_dtype=in_shard_hbm.dtype
    )

    return _adaln_quant_single_core_kernel(
        kargs,
        tile_info,
        constants,
        in_tensor_hbm=in_shard_hbm,
        mul_hbm=mul_hbm,
        add_hbm=add_hbm,
        out_tensor_hbm=out_shard_hbm,
        residual_hbm=residual_shard_hbm,
        gate_hbm=gate,
        residual_out_hbm=residual_out_shard_hbm,
    )
