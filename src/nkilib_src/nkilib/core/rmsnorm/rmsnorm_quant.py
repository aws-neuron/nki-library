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

"""RMS Normalization and FP8 Quantization kernel for NKI.

Performs optional RMS normalization followed by FP8 quantization along the last dimension.
"""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl

from ..utils.common_types import DtypeMode, NormType, QuantizationType
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import (
    get_program_sharding_info,
    get_verified_program_sharding_info,
    is_launched_as_spmd,
    is_rms_normalization,
)
from .rmsnorm_quant_constants import (
    RMSNormQuantConstants,
    build_rms_norm_quant_constants,
)
from .rmsnorm_quant_tile_info import (
    RMSNormQuantTileInfo,
    build_rms_norm_quant_tile_info,
)

# Minimum number of 128-row tiles per core at which the write-only squared-values scratch is shared across
# tiles instead of allocated per tile. Measured on trn2 (LNC2, bf16 in, hidden 5376, STATIC and ROW fp8 out):
# sharing is -4..-6% at 8 tiles per core and -19% at 64, but +5% at 4 tiles, hence the threshold.
_SHARED_SQUARED_SCRATCH_MIN_TILES = 8

# Columns per normalize instruction. Each multiplies by the gamma rows that two 512-column matmuls broadcast into
# PSUM, which halves the Vector Engine instructions of 512-column chunks (fixed cost per instruction).
_NORMALIZE_CHUNK = 1024

# Columns of each copy of the gamma broadcast from PSUM to SBUF (four PSUM banks of fp32).
_GAMMA_BROADCAST_CHUNK = 2048

# Largest hidden size of _rmsnorm_quant_fast, which keeps two bf16 input tiles, the fp32 squares, the bf16 absolute
# values, two FP8 tiles and the bf16 gamma broadcast in SBUF (14 bytes per element and partition).
_FAST_PATH_MAX_H = 12288

# Largest hidden size of _rmsnorm_quant_fused_fast, which also keeps two residual tiles and the pre-norm gamma
# broadcast in SBUF (20 bytes per element and partition).
_FUSED_FAST_PATH_MAX_H = 8192

# The STATIC fast path keeps each tile's rsqrt next to its squares (see _tile_inverse_rms) for up to this many
# tiles per core and tiles times H, the range in which that was faster on the model configs.
_STATIC_ORDERED_RSQRT_MAX_TILES = 16
_STATIC_ORDERED_RSQRT_MAX_ELEMENTS = 16 * 5120

# Values of lower_bound at or below this are treated as no lower bound by has_lower_bound.
_LOWER_BOUND_MIN = 0.000001


@dataclass(frozen=True)
class RmsNormQuantKernelArgs(nl.NKIObject):
    """
    RMS Norm Quantization Kernel arguments.

    Args:
        lower_bound (float): Non-negative float for clipping input values and scale (row quant)
        norm_type (NormType): Normalization type [RMS_NORM, NO_NORM]
        quantization_type (QuantizationType): Quantization type [ROW, STATIC]
        eps (float): Epsilon value for numerical stability
    """

    lower_bound: float = 0.0
    norm_type: NormType = NormType.RMS_NORM
    quantization_type: QuantizationType = QuantizationType.ROW
    eps: float = 1e-6

    def __post_init__(self):
        kernel_assert(
            self.quantization_type in (QuantizationType.ROW, QuantizationType.STATIC),
            f"{self.quantization_type.name} quantization is not supported",
        )
        kernel_assert(
            self.norm_type == NormType.NO_NORM or self.norm_type == NormType.RMS_NORM,
            f"{self.norm_type.name} normalization is not supported",
        )
        kernel_assert(
            self.lower_bound >= 0,
            f"Lower bound must be positive but got {self.lower_bound}",
        )
        kernel_assert(self.eps >= 0, f"Epsilon must be positive but got {self.eps}")

    def needs_rms_normalization(self) -> bool:
        return is_rms_normalization(self.norm_type)

    def has_lower_bound(self) -> bool:
        return self.lower_bound != None and self.lower_bound > _LOWER_BOUND_MIN

    def is_row_quant(self) -> bool:
        return self.quantization_type == QuantizationType.ROW

    def is_static_quant(self) -> bool:
        return self.quantization_type == QuantizationType.STATIC


@nki.jit
def rmsnorm_quant_kernel(
    hidden: nl.NkiTensor,
    ln_w: nl.NkiTensor,
    kargs: RmsNormQuantKernelArgs,
    input_dequant_scale: nl.NkiTensor = None,
    pre_norm_gamma: nl.NkiTensor = None,
    residual: nl.NkiTensor = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
) -> nl.NkiTensor:
    """
    Perform optional RMS normalization followed by FP8 quantization along the last dimension.

    This kernel performs quantization down to 8 bits along the last dimension of the input tensor.
    For each last dimension vector, the maximum absolute value is found and used with the FP8 range
    to scale values. RMS normalization is optional and computed prior to quantization.

    When ``pre_norm_gamma`` is provided, a first RMSNorm is applied to ``hidden``
    before any residual add::

        hidden = RMSNorm(hidden, pre_norm_gamma, eps)

    When ``residual`` is provided, a residual add is performed (after the optional
    pre-norm) and the result is written back to HBM::

        residual_out = hidden + residual          # (or norm1 + residual when pre_norm_gamma is set)

    The two options can be used independently or together.  When both are set the
    full fused path is::

        norm1 = RMSNorm(hidden, pre_norm_gamma, eps)
        residual_out = norm1 + residual
        output = [optional RMSNorm(residual_out, ln_w, eps) ->] Quantize(...)

    Supports a hidden size (last dimension) of up to 16384 and up to 65536 rows: B <= 2 and
    S <= 32768 for 3D input.

    Dimensions:
        B: Batch size (first dimension of input)
        S: Sequence length (second dimension of input)
        H: Hidden dimension (last dimension, processing dimension)
        OD: Outer dimension (B * S when collapsed)
        PD: Processing dimension (H)

    Args:
        hidden (nl.NkiTensor): [B, S, H], Input hidden states tensor on HBM
        ln_w (nl.NkiTensor): [H] or [1, H], Gamma multiplicative bias vector for RMS norm
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        input_dequant_scale (nl.NkiTensor): [128, 1], Input dequantization scale for static quant
        pre_norm_gamma (nl.NkiTensor): [H] or [1, H], Optional gamma for a first RMSNorm applied
            to ``hidden`` before the residual add.  Can be used with or without ``residual``.
        residual (nl.NkiTensor): [B, S, H], Optional residual tensor on HBM.  Can be used
            with or without ``pre_norm_gamma``.
        dtype_mode (DtypeMode): Explicit FP8 E4M3 dtype selection for the quantized output.
            - ``DtypeMode.NON_OCP`` (default): ``nl.float8_e4m3`` (max=240).
            - ``DtypeMode.OCP``: ``nl.float8_e4m3fn`` (max=448). TRN3 only.
            - ``DtypeMode.AUTO``: ``nl.float8_e4m3fn`` on TRN3, ``nl.float8_e4m3``
              elsewhere.

    Returns:
        When ``residual`` is None (default path):
            output (nl.NkiTensor): [B, S, H+4] for row quant or [B, S, H] for static quant,
                Quantized output tensor on HBM. For row quant, last 4 elements per row
                store the fp32 dequantization scale as 4 fp8 values.
        When ``residual`` is provided (fused path):
            tuple of (quant_output, residual_output) where
                quant_output: same as above
                residual_output: [B, S, H], the post-residual-add result on HBM

    Notes:
        - Supports no specialization or 1D SPMD grid sharding
        - The autocast argument may NOT be respected properly
        - Input tensor must have at least 2 dimensions
        - For row quant: dequant scale stored as 4 fp8 values reinterpretable as fp32

    Pseudocode:
        # Reshape input to [OD, PD] where OD = B*S, PD = H
        for outer_tile_idx in range(num_outer_tiles):
            tile = load_tile(hidden, outer_tile_idx)
            if pre_norm_gamma != None:
                tile = rms_normalize(tile, pre_norm_gamma, eps)
            if residual != None:
                res_tile = load_tile(residual, outer_tile_idx)
                tile = tile + res_tile
                store_tile(residual_output, tile)
            if needs_rms_norm:
                tile = rms_normalize(tile, ln_w, eps)
            if row_quant:
                quant_tile, dequant_scale = row_quantize(tile)
            else:
                quant_tile = static_quantize(tile, input_scale)
            store_tile(output, quant_tile, dequant_scale)
    """
    has_pre_norm = pre_norm_gamma != None
    has_residual = residual != None
    if has_pre_norm:
        kernel_assert(has_residual, "pre_norm_gamma requires residual to be provided")
    if has_residual:
        kernel_assert(
            hidden.shape == residual.shape,
            f"hidden and residual must have the same shape, got {hidden.shape} vs {residual.shape}",
        )

    # Either we aren't sharding (grid_ndim == 0) or we can shard on a single dimension (grid_ndim == 1)
    get_verified_program_sharding_info("rmsnorm_quant", (0, 1))

    # We can handle any input by processing along its last dimension and reshaping to collapse all
    # other dimensions into one. We don't have to require inputs with shape [B, S, H] for example.
    tensor_proc_shape = _collapse_shape_major_dimensions(hidden.shape)
    # Build data structures with info that we need throughout the kernel
    tile_info = build_rms_norm_quant_tile_info(tensor_proc_shape)
    constants = build_rms_norm_quant_constants(
        tile_info=tile_info, eps=kargs.eps, processing_shape=tensor_proc_shape, dtype_mode=dtype_mode
    )

    _validate_kernel_input(
        hidden=hidden,
        ln_w=ln_w,
        input_scale=input_dequant_scale,
        kargs=kargs,
        constants=constants,
        pre_norm_gamma=pre_norm_gamma,
    )

    if kargs.is_row_quant():
        # Create the output tensor with the same shape as the input tensor but with the
        # innermost dimension extended to hold the dequantizing scale factors.
        out_tsr_shape = tuple(list(hidden.shape)[:-1] + [hidden.shape[-1] + constants.dequant_scale_size])
    elif kargs.is_static_quant():  # pragma: no branch - quant type is asserted ROW or STATIC in __post_init__; reaching this elif means not ROW, so it is always STATIC
        out_tsr_shape = hidden.shape
    out_tsr_proc_shape = _collapse_shape_major_dimensions(out_tsr_shape)
    out_tsr_hbm = nl.ndarray(out_tsr_shape, dtype=constants.quant_data_type, buffer=nl.shared_hbm)

    # Allocate residual output when residual is provided
    if has_residual:
        residual_out_hbm = nl.ndarray(hidden.shape, dtype=hidden.dtype, buffer=nl.shared_hbm)
        res_out_proc_shape = _collapse_shape_major_dimensions(hidden.shape)
        res_tsr_hbm_view = residual.reshape(tensor_proc_shape)
        res_out_hbm_view = residual_out_hbm.reshape(res_out_proc_shape)
    else:
        residual_out_hbm = None
        res_tsr_hbm_view = None
        res_out_hbm_view = None

    # Set the input and output shapes up based on an outer dimension and the dimension that we process along
    in_tsr_hbm_view = hidden.reshape(tensor_proc_shape)
    out_tsr_hbm_view = out_tsr_hbm.reshape(out_tsr_proc_shape)

    # Check if we were launched for SPMD and if so, call the code to do the appropriate sharding.
    # Otherwise, just do a single invocation of the kernel to process all the data.
    if is_launched_as_spmd():
        _rmsnorm_quant_sharded_kernel(
            kargs=kargs,
            in_tsr_hbm=in_tsr_hbm_view,
            rmsn_gamma_hbm=ln_w,
            in_sc_hbm=input_dequant_scale,
            out_tsr_hbm=out_tsr_hbm_view,
            pre_norm_gamma_hbm=pre_norm_gamma,
            res_tsr_hbm=res_tsr_hbm_view,
            res_out_hbm=res_out_hbm_view,
            dtype_mode=dtype_mode,
        )
    else:
        _rmsnorm_quant_single_core_kernel(
            kargs=kargs,
            tile_info=tile_info,
            constants=constants,
            in_tsr_hbm=in_tsr_hbm_view,
            rmsn_gamma_hbm=ln_w,
            in_sc_hbm=input_dequant_scale,
            out_tsr_hbm=out_tsr_hbm_view,
            pre_norm_gamma_hbm=pre_norm_gamma,
            res_tsr_hbm=res_tsr_hbm_view,
            res_out_hbm=res_out_hbm_view,
        )

    if has_residual:
        return out_tsr_hbm, residual_out_hbm
    return out_tsr_hbm


def _validate_kernel_input(
    hidden: nl.NkiTensor,
    ln_w: nl.NkiTensor,
    input_scale: nl.NkiTensor,
    kargs: RmsNormQuantKernelArgs,
    constants: RMSNormQuantConstants,
    pre_norm_gamma: nl.NkiTensor = None,
) -> None:
    """
    Validate all input parameters for the RMS norm quantization kernel.

    Args:
        hidden (nl.NkiTensor): Input hidden states tensor
        ln_w (nl.NkiTensor): Gamma multiplicative bias vector
        input_scale (nl.NkiTensor): Input dequantization scale for static quant
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        constants (RMSNormQuantConstants): Kernel constants
        pre_norm_gamma (nl.NkiTensor): Optional pre-norm gamma vector

    Notes:
        - Input tensor must have at least 2 dimensions
        - For static quant, input_scale must be provided with shape (128, 1)
        - For RMS norm, ln_w shape must be [H] or [1, H]
    """
    # We need at least 2 dimensions on the input.  If there are N dimensions, the outer dimensions are considered to be
    # the first N - 1 dimensions and the dimension we process on is the Nth dimension (i.e. the last dimension).
    kernel_assert(
        len(hidden.shape) >= 2,
        f"Rank of hidden must be at least 2 but got {len(hidden.shape)}",
    )

    if kargs.is_static_quant():
        kernel_assert(input_scale != None, "input_dequant_scale must be provided for static quantization")
        kernel_assert(
            input_scale.shape == (nl.tile_size.pmax, 1),
            f"static input dequant scale shape must be broadcasted to (128, 1) but got {input_scale.shape}",
        )

    if kargs.needs_rms_normalization():
        # The shape of the RMS norm gamma tensor needs to either be [N] or [1, N] where
        # N is the size of the processing dimension.
        kernel_assert(
            len(ln_w.shape) == 1 or len(ln_w.shape) == 2,
            f"Rank of ln_w must be 1 or 2 but got {len(ln_w.shape)}",
        )
        kernel_assert(
            ln_w.shape[-1] == constants.proc_dim_size,
            f"ln_w vector length must equal {constants.proc_dim_size} but got {ln_w.shape[-1]}",
        )

    # Validate hidden tensor dimensions
    # Check that input tensor has at least 3 dimensions for [B, S, H] layout
    if len(hidden.shape) >= 3:
        # Validate batch dimension
        kernel_assert(
            hidden.shape[0] <= constants.MAX_B,
            f"Batch dimension {hidden.shape[0]} exceeds maximum {constants.MAX_B}",
        )
        # Validate sequence length dimension
        kernel_assert(
            hidden.shape[1] <= constants.MAX_S,
            f"Sequence length {hidden.shape[1]} exceeds maximum {constants.MAX_S}",
        )
        # Validate hidden dimension
        kernel_assert(
            hidden.shape[2] <= constants.MAX_H,
            f"Hidden dimension {hidden.shape[2]} exceeds maximum {constants.MAX_H}",
        )
    elif (
        len(hidden.shape) == 2
    ):  # pragma: no branch - hidden rank is asserted >= 2 above; reaching this elif means rank < 3, so it is always exactly 2
        # For 2D inputs, validate as [outer_dim, processing_dim]
        # The outer dimension is the product of all dimensions except the last
        outer_dim_size = hidden.shape[0]
        processing_dim_size = hidden.shape[1]

        kernel_assert(
            processing_dim_size <= constants.MAX_H,
            f"Processing dimension {processing_dim_size} exceeds maximum {constants.MAX_H}",
        )

        max_outer_dim = constants.MAX_B * constants.MAX_S
        kernel_assert(
            outer_dim_size <= max_outer_dim,
            f"Outer dimension {outer_dim_size} exceeds maximum {max_outer_dim} (MAX_B * MAX_S)",
        )

    # Validate ln_w tensor dimensions when RMS normalization is needed
    if kargs.needs_rms_normalization():
        if len(ln_w.shape) == 2:
            kernel_assert(
                ln_w.shape[0] <= 1,
                f"ln_w first dimension {ln_w.shape[0]} must be at most 1",
            )
            kernel_assert(
                ln_w.shape[1] <= constants.MAX_H,
                f"ln_w last dimension {ln_w.shape[1]} exceeds maximum {constants.MAX_H}",
            )
        elif (
            len(ln_w.shape) == 1
        ):  # pragma: no branch - ln_w rank is asserted 1 or 2 above; reaching this elif means not 2, so it is always exactly 1
            kernel_assert(
                ln_w.shape[0] <= constants.MAX_H,
                f"ln_w dimension {ln_w.shape[0]} exceeds maximum {constants.MAX_H}",
            )

    # Validate pre_norm_gamma when provided
    if pre_norm_gamma != None:
        kernel_assert(
            len(pre_norm_gamma.shape) == 1 or len(pre_norm_gamma.shape) == 2,
            f"Rank of pre_norm_gamma must be 1 or 2 but got {len(pre_norm_gamma.shape)}",
        )
        kernel_assert(
            pre_norm_gamma.shape[-1] == constants.proc_dim_size,
            f"pre_norm_gamma vector length must equal {constants.proc_dim_size} but got {pre_norm_gamma.shape[-1]}",
        )


def _local_prod(x: tuple[int, ...]) -> int:
    """Return the product of all elements in the tuple."""
    result = x[0]
    for idx in range(len(x) - 1):
        result = result * x[idx + 1]
    return result


def _collapse_shape_major_dimensions(shape: tuple[int, ...]) -> tuple[int, int]:
    """
    Collapse all dimensions except the last into a single outer dimension.

    Multiplies all dimensions leading up to the last one together. The processing
    loop can traverse this resulting outer dimension and process each vector.
    """
    return (_local_prod(shape[:-1]), shape[-1])


def _load_and_invert_static_dequant_scale(
    in_scale_hbm: nl.NkiTensor,
    in_scale_sbuf: nl.NkiTensor,
) -> None:
    """
    Load input dequantization scale from HBM and compute its reciprocal.

    The reciprocal of the dequantization scale is the quantization scale.
    Input is a scalar value broadcasted to [128, 1] on HBM.

    Args:
        in_scale_hbm (nl.NkiTensor): [128, 1], Input dequant scale on HBM
        in_scale_sbuf (nl.NkiTensor): [128, 1], Output buffer in SBUF for quant scale
    """
    nisa.dma_copy(src=in_scale_hbm[: nl.tile_size.pmax, :1], dst=in_scale_sbuf[: nl.tile_size.pmax, :1])
    nisa.reciprocal(data=in_scale_sbuf[: nl.tile_size.pmax, :1], dst=in_scale_sbuf[: nl.tile_size.pmax, :1])


def _load_ahead_of_tiles(dst: nl.NkiTensor, src: nl.NkiTensor) -> None:
    """
    DMA a small tensor that the first tile needs (gamma, the static scale) through the Sync Engine's hardware DGE.

    The tile loads go through the GpSimd's software DGE, and the compiler issues several of them ahead; on the same
    queues a small load would wait for all of them.

    Args:
        dst (nl.NkiTensor): Destination in SBUF
        src (nl.NkiTensor): Source on HBM
    """
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _load_static_rsqrt_scale_and_bias(
    in_scale_hbm: nl.NkiTensor,
    constants: RMSNormQuantConstants,
    eps: float,
    ahead_of_tiles: bool = False,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Scale and bias of the RMS norm's rsqrt that fold the STATIC quant scale into the inverse RMS.

    rsqrt(sum_sq * dq^2 / PD + eps * dq^2) = rsqrt(sum_sq / PD + eps) / dq for the dequant scale dq > 0, so the
    rsqrt emits inverse_rms / dq and the normalized tile comes out already multiplied by the quant scale.

    Args:
        in_scale_hbm (nl.NkiTensor): [128, 1], Input dequant scale dq on HBM
        constants (RMSNormQuantConstants): Kernel constants
        eps (float): Epsilon of the RMS norm
        ahead_of_tiles (bool): Load dq through ``_load_ahead_of_tiles`` instead of the queue of the tile loads

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]: [128, 1] each, the rsqrt scale dq^2 / PD and bias eps * dq^2 in SBUF
    """
    dq_squared_sbuf = nl.ndarray((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    if ahead_of_tiles:
        _load_ahead_of_tiles(dst=dq_squared_sbuf[: nl.tile_size.pmax, :1], src=in_scale_hbm[: nl.tile_size.pmax, :1])
    else:
        nisa.dma_copy(src=in_scale_hbm[: nl.tile_size.pmax, :1], dst=dq_squared_sbuf[: nl.tile_size.pmax, :1])
    nisa.tensor_tensor(dst=dq_squared_sbuf, data1=dq_squared_sbuf, data2=dq_squared_sbuf, op=nl.multiply)
    rsqrt_scale_sbuf = nl.ndarray((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=rsqrt_scale_sbuf, data=dq_squared_sbuf, op0=nl.multiply, operand0=1 / constants.proc_dim_size
    )
    rsqrt_bias_sbuf = nl.ndarray((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rsqrt_bias_sbuf, data=dq_squared_sbuf, op0=nl.multiply, operand0=eps)
    return rsqrt_scale_sbuf, rsqrt_bias_sbuf


def _load_input_tensor_tile(
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    in_tsr_hbm: nl.NkiTensor,
    outer_dim_tile_num: int,
    output_tile_sbuf: nl.NkiTensor,
) -> None:
    """
    Load a single tile from the input tensor in HBM into SBUF.

    Handles the case where the outer dimension is not a multiple of the tile size.

    Args:
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        in_tsr_hbm (nl.NkiTensor): [OD, PD], Input tensor on HBM
        outer_dim_tile_num (int): Current outer dimension tile index
        output_tile_sbuf (nl.NkiTensor): [ODT, PD], Output buffer in SBUF

    Notes:
        - No special handling needed for processing dimension (not tiled when loading)
    """
    outer_dim_offset = tile_info.outer_dim_tile.tile_size * outer_dim_tile_num
    num_p = min(tile_info.outer_dim_tile.tile_size, constants.outer_dim_size - outer_dim_offset)

    nisa.dma_copy(
        dst=output_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        src=in_tsr_hbm[outer_dim_offset : outer_dim_offset + num_p, 0 : constants.proc_dim_size],
    )


def _store_tensor_tile_and_dequant_scales(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    dequant_scales_tile_sbuf: nl.NkiTensor,
    out_tsr_hbm: nl.NkiTensor,
) -> None:
    """
    Store computed tile and dequantization scales to output tensor in HBM.

    Each last dimension in the output tensor is structured as:
    -----------------------------------
    | ... Computed elements ... | DQS |
    -----------------------------------
    | ... Computed elements ... | DQS |
    -----------------------------------
    |              .                  |
                   .
    |              .                  |
    -----------------------------------
    | ... Computed elements ... | DQS |
    -----------------------------------
    where DQS is the dequantizing scale.

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Current outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Quantized tile in SBUF
        dequant_scales_tile_sbuf (nl.NkiTensor): [ODT, 1], Dequant scales in SBUF
        out_tsr_hbm (nl.NkiTensor): [OD, PDS], Output tensor on HBM

    Notes:
        - No special handling needed for processing dimension (not tiled when storing)
    """
    outer_dim_offset = tile_info.outer_dim_tile.tile_size * outer_dim_tile_num
    num_p = min(tile_info.outer_dim_tile.tile_size, constants.outer_dim_size - outer_dim_offset)

    # Store the quantized data
    nisa.dma_copy(
        dst=out_tsr_hbm[outer_dim_offset : outer_dim_offset + num_p, 0 : constants.proc_dim_size],
        src=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
    )

    if kargs.is_row_quant():
        # Store the dequantization weights
        nisa.dma_copy(
            dst=out_tsr_hbm[
                outer_dim_offset : outer_dim_offset + num_p,
                constants.proc_dim_size : constants.proc_dim_size + constants.dequant_scale_size,
            ],
            # Reinterpret the fp32 dequant scales (num_p, 1) as dequant_scale_size
            # fp8 values per row (num_p, dequant_scale_size).
            src=dequant_scales_tile_sbuf.view(constants.quant_data_type)[0:num_p, :],
        )


def _normalize_chunks(
    constants: RMSNormQuantConstants,
    num_p: int,
    in_tile_sbuf: nl.NkiTensor,
    gamma_loaded_sbuf: nl.NkiTensor,
    inverse_rms_scale_sbuf: nl.NkiTensor,
) -> None:
    """
    Multiply a tile in place by its inverse RMS and by gamma, ``_NORMALIZE_CHUNK`` columns per instruction.

    The PE broadcasts gamma to every partition into PSUM, 512 columns per matmul, because the Vector Engine
    reads its second operand from PSUM at the same rate as from SBUF and the tile stays in SBUF.

    Args:
        constants (RMSNormQuantConstants): Kernel constants
        num_p (int): Rows of the tile
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Tile in SBUF (modified in place)
        gamma_loaded_sbuf (nl.NkiTensor): [1, PD], Gamma in SBUF
        inverse_rms_scale_sbuf (nl.NkiTensor): [ODT, 1], Inverse RMS of each row
    """
    chunk = _NORMALIZE_CHUNK
    matmul_cols = nl.tile_size.gemm_moving_fmax
    for c_lo in range(0, constants.proc_dim_size, chunk):
        c_size = min(chunk, constants.proc_dim_size - c_lo)
        broadcasted_gamma_psum = nl.ndarray(shape=(num_p, chunk), dtype=nl.float32, buffer=nl.psum)
        for m_lo in range(0, c_size, matmul_cols):
            m_size = min(matmul_cols, c_size - m_lo)
            nisa.nc_matmul(
                dst=broadcasted_gamma_psum[0:num_p, m_lo : m_lo + m_size],
                stationary=constants.pe_broadcast_ones_vector_sbuf[
                    0 : constants.pe_broadcast_ones_vector_sbuf.shape[0], 0:num_p
                ],
                moving=gamma_loaded_sbuf[0:1, c_lo + m_lo : c_lo + m_lo + m_size],
            )
        nisa.scalar_tensor_tensor(
            dst=in_tile_sbuf[0:num_p, c_lo : c_lo + c_size],
            data=in_tile_sbuf[0:num_p, c_lo : c_lo + c_size],
            op0=nl.multiply,
            operand0=inverse_rms_scale_sbuf[0:num_p, 0:1],
            op1=nl.multiply,
            operand1=broadcasted_gamma_psum[0:num_p, 0:c_size],
        )


def _rms_normalize_tile(
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    gamma_hbm: nl.NkiTensor,
    squared_in_tsr_sbuf: nl.NkiTensor,
    inverse_rms_scale_sbuf: nl.NkiTensor,
    rsqrt_scale_sbuf: nl.NkiTensor = None,
    rsqrt_bias_sbuf: nl.NkiTensor = None,
) -> None:
    """
    Compute RMS normalization along the last dimension for a tile.

    Args:
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Current outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Input tile in SBUF (modified in place)
        gamma_hbm (nl.NkiTensor): [1, PD], Gamma values on HBM
        squared_in_tsr_sbuf (nl.NkiTensor): [ODT, PD], Scratch buffer for squared values
        inverse_rms_scale_sbuf (nl.NkiTensor): [ODT, 1], Buffer for inverse RMS scale
        rsqrt_scale_sbuf (nl.NkiTensor): [128, 1], Optional rsqrt scale per row instead of 1 / PD
        rsqrt_bias_sbuf (nl.NkiTensor): [128, 1], Rsqrt bias per row instead of eps, with rsqrt_scale_sbuf

    Notes:
        - Computation is stored in place in in_tile_sbuf
        - Uses PE to broadcast gamma across partition dimension
    """
    # Alias these to cut down on the verbosity in the code
    outer_dim_tile_size = tile_info.outer_dim_tile.tile_size
    outer_dim_offset = tile_info.outer_dim_tile.tile_size * outer_dim_tile_num
    num_p = min(outer_dim_tile_size, constants.outer_dim_size - outer_dim_offset)

    gamma_loaded_sbuf = nl.ndarray((gamma_hbm.shape[0], gamma_hbm.shape[1]), gamma_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=gamma_loaded_sbuf[0 : gamma_hbm.shape[0], 0 : gamma_hbm.shape[1]],
        src=gamma_hbm[0 : gamma_hbm.shape[0], 0 : gamma_hbm.shape[1]],
    )

    # Find the sum of the squares of all elements in the processing dimension.
    # NOTE: squared_in_tsr_sbuf stores each element squared. We don't use that data but must provide storage.
    nisa.activation_reduce(
        dst=squared_in_tsr_sbuf[0:num_p, 0 : constants.proc_dim_size],
        op=nl.square,
        data=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        reduce_op=nl.add,
        reduce_res=inverse_rms_scale_sbuf[0:num_p, 0:1],
        bias=constants.outer_dim_tile_zero_bias_vector_sbuf[0:num_p, 0:1],
        scale=1.0,
    )
    # Calculate the reciprocal of the RMS, adding epsilon for numerical stability.
    # Store the result back in inverse_rms_scale_sbuf.
    if rsqrt_scale_sbuf != None:
        nisa.activation(
            dst=inverse_rms_scale_sbuf[0:num_p, 0:1],
            op=nl.rsqrt,
            data=inverse_rms_scale_sbuf[0:num_p, 0:1],
            bias=rsqrt_bias_sbuf[0:num_p, 0:1],
            scale=rsqrt_scale_sbuf[0:num_p, 0:1],
        )
    else:
        nisa.activation(
            dst=inverse_rms_scale_sbuf[0:num_p, 0:1],
            op=nl.rsqrt,
            data=inverse_rms_scale_sbuf[0:num_p, 0:1],
            bias=constants.rmsn_eps_bias_sbuf[0:num_p, 0:1],
            scale=1 / constants.proc_dim_size,
        )

    _normalize_chunks(
        constants=constants,
        num_p=num_p,
        in_tile_sbuf=in_tile_sbuf,
        gamma_loaded_sbuf=gamma_loaded_sbuf,
        inverse_rms_scale_sbuf=inverse_rms_scale_sbuf,
    )


def _row_quantize_tile(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    out_tile_sbuf: nl.NkiTensor,
    out_dequant_scales_sbuf: nl.NkiTensor,
) -> None:
    """
    Compute row quantization and dequantization scales along the last dimension.

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Current outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Input tile in SBUF
        out_tile_sbuf (nl.NkiTensor): [ODT, PD], Output quantized tile in SBUF
        out_dequant_scales_sbuf (nl.NkiTensor): [ODT, 1], Output dequant scales in SBUF
    """
    # Alias these to cut down on the verbosity in the code
    outer_dim_tile_size = tile_info.outer_dim_tile.tile_size
    outer_dim_offset = tile_info.outer_dim_tile.tile_size * outer_dim_tile_num
    num_p = min(outer_dim_tile_size, constants.outer_dim_size - outer_dim_offset)

    # abs_tile_sbuf stores the absolute values of the tile being processed.
    # We don't end up using these values but need a place to store them.
    # out_dequant_scales_sbuf stores the max absolute value reduced over the processing dimension.
    abs_tile_sbuf = nl.ndarray(
        (num_p, constants.proc_dim_size),
        dtype=constants.compute_data_type,
        buffer=nl.sbuf,
    )
    nisa.tensor_scalar_reduce(
        dst=abs_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        data=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        op0=nl.abs,
        operand0=0.0,
        reduce_op=nl.maximum,
        reduce_res=out_dequant_scales_sbuf[0:num_p, 0:1],
    )

    if kargs.has_lower_bound():
        # Clip out_dequant_scales_sbuf to the range [0, lower_bound].
        nisa.tensor_scalar(
            dst=out_dequant_scales_sbuf[0:num_p, 0:1],
            data=out_dequant_scales_sbuf[0:num_p, 0:1],
            op0=nl.minimum,
            operand0=kargs.lower_bound,
        )

        # Clip the tile being processed in range [-lower_bound, lower_bound].
        nisa.tensor_scalar(
            dst=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
            data=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
            op0=nl.minimum,
            operand0=kargs.lower_bound,
            op1=nl.maximum,
            operand1=-kargs.lower_bound,
        )

    # Compute absolute maximum / _FP8_RANGE along each processing dimension to get the dequantization scales.
    nisa.activation(
        dst=out_dequant_scales_sbuf[0:num_p, 0:1],
        op=nl.copy,
        data=out_dequant_scales_sbuf[0:num_p, 0:1],
        scale=1 / constants.quant_data_type_range,
        bias=constants.outer_dim_tile_zero_bias_vector_sbuf[0:num_p, 0:1],
    )

    # Clamp out_dequant_scales_sbuf to _MIN_DEQUANT_SCALE_VAL for numerical stability reasons.  Basically, it keeps tiny
    # values from exploding in size when we take the reciprocal of them.
    nisa.tensor_scalar(
        dst=out_dequant_scales_sbuf[0:num_p, 0:1],
        data=out_dequant_scales_sbuf[0:num_p, 0:1],
        op0=nl.maximum,
        operand0=constants.min_dequant_scale_value,
    )

    # Get the reciprocol of our dequantization scales to get the quantization scales
    quant_scales_sbuf = nl.ndarray((num_p, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(
        dst=quant_scales_sbuf[0:num_p, 0:1],
        data=out_dequant_scales_sbuf[0:num_p, 0:1],
    )

    # Apply quantization scales to get the quantized result.
    nisa.tensor_scalar(
        dst=out_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        data=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        op0=nl.multiply,
        operand0=quant_scales_sbuf[0:num_p, 0:1],
        engine=nisa.vector_engine,
    )


def _static_quantize_tile(
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    in_static_quant_scales_sbuf: nl.NkiTensor,
    out_tile_sbuf: nl.NkiTensor,
    scale_folded: bool = False,
) -> None:
    """
    Compute static quantization for a tile using pre-computed scale.

    Args:
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Current outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Input tile in SBUF
        in_static_quant_scales_sbuf (nl.NkiTensor): [128, 1], Static quant scale in SBUF (unused if scale_folded)
        out_tile_sbuf (nl.NkiTensor): [ODT, PD], Output quantized tile in SBUF
        scale_folded (bool): The tile already carries the quant scale (folded into the RMS norm), only clip it
    """
    # Alias these to cut down on the verbosity in the code
    outer_dim_tile_size = tile_info.outer_dim_tile.tile_size
    outer_dim_offset = tile_info.outer_dim_tile.tile_size * outer_dim_tile_num
    num_p = min(outer_dim_tile_size, constants.outer_dim_size - outer_dim_offset)

    if not scale_folded:
        nisa.tensor_scalar(
            dst=in_tile_sbuf[:num_p, : constants.proc_dim_size],
            data=in_tile_sbuf[:num_p, : constants.proc_dim_size],
            op0=nl.multiply,
            operand0=in_static_quant_scales_sbuf[:num_p, :1],
            op1=nl.add,
            operand1=constants.outer_dim_tile_zero_bias_vector_sbuf[:num_p, :1],
        )
    nisa.tensor_scalar(
        dst=out_tile_sbuf[:num_p, : constants.proc_dim_size],
        data=in_tile_sbuf[:num_p, : constants.proc_dim_size],
        op0=nl.minimum,
        operand0=constants.quant_data_type_range,
        op1=nl.maximum,
        operand1=-constants.quant_data_type_range,
    )


def _quantize_tile(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    in_static_quant_scales_sbuf: nl.NkiTensor,
    out_tile_sbuf: nl.NkiTensor,
    out_row_dequant_scales_sbuf: nl.NkiTensor,
    scale_folded: bool = False,
) -> None:
    """
    Dispatch to row or static quantization based on kernel arguments.

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Current outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Input tile in SBUF
        in_static_quant_scales_sbuf (nl.NkiTensor): [128, 1], Static quant scale (or None)
        out_tile_sbuf (nl.NkiTensor): [ODT, PD], Output quantized tile in SBUF
        out_row_dequant_scales_sbuf (nl.NkiTensor): [ODT, 1], Row dequant scales (or None)
        scale_folded (bool): STATIC only: the tile already carries the quant scale
    """
    if kargs.is_row_quant():
        _row_quantize_tile(
            kargs=kargs,
            tile_info=tile_info,
            constants=constants,
            outer_dim_tile_num=outer_dim_tile_num,
            in_tile_sbuf=in_tile_sbuf,
            out_tile_sbuf=out_tile_sbuf,
            out_dequant_scales_sbuf=out_row_dequant_scales_sbuf,
        )
    elif kargs.is_static_quant():  # pragma: no branch - quant type is asserted ROW or STATIC in __post_init__; reaching this elif means not ROW, so it is always STATIC
        _static_quantize_tile(
            tile_info=tile_info,
            constants=constants,
            outer_dim_tile_num=outer_dim_tile_num,
            in_tile_sbuf=in_tile_sbuf,
            in_static_quant_scales_sbuf=in_static_quant_scales_sbuf,
            out_tile_sbuf=out_tile_sbuf,
            scale_folded=scale_folded,
        )


def _rmsnorm_quant_single_core_kernel(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    in_tsr_hbm: nl.NkiTensor,
    rmsn_gamma_hbm: nl.NkiTensor,
    in_sc_hbm: nl.NkiTensor,
    out_tsr_hbm: nl.NkiTensor,
    pre_norm_gamma_hbm: nl.NkiTensor = None,
    res_tsr_hbm: nl.NkiTensor = None,
    res_out_hbm: nl.NkiTensor = None,
) -> None:
    """
    Process all tiles along the outer dimension with optional RMS norm and quantization.

    When ``pre_norm_gamma_hbm`` and ``res_tsr_hbm`` are provided the tile loop becomes:
        tile = load(hidden); tile = RMSNorm(tile, pre_norm_gamma)
        res  = load(residual); tile = tile + res; store(residual_out, tile)
        tile = RMSNorm(tile, ln_w)  [if kargs.needs_rms_normalization()]
        tile = Quantize(tile); store(quant_out, tile)

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        in_tsr_hbm (nl.NkiTensor): [OD, PD], Input tensor on HBM
        rmsn_gamma_hbm (nl.NkiTensor): [1, PD] or [PD], RMS norm gamma on HBM
        in_sc_hbm (nl.NkiTensor): [128, 1], Static dequant scale on HBM (or None)
        out_tsr_hbm (nl.NkiTensor): [OD, PDS], Output tensor on HBM
        pre_norm_gamma_hbm (nl.NkiTensor): [1, PD] or [PD], Optional pre-norm gamma on HBM
        res_tsr_hbm (nl.NkiTensor): [OD, PD], Optional residual tensor on HBM
        res_out_hbm (nl.NkiTensor): [OD, PD], Optional residual output tensor on HBM
    """
    has_pre_norm = pre_norm_gamma_hbm != None
    has_residual = res_tsr_hbm != None

    if kargs.needs_rms_normalization():
        # Ensure the shape that the code requires
        rmsn_gamma_hbm_view = rmsn_gamma_hbm.reshape((1, constants.proc_dim_size))

    if has_pre_norm:
        pre_norm_gamma_hbm_view = pre_norm_gamma_hbm.reshape((1, constants.proc_dim_size))

    # The fast paths cover the RMS norm except ROW with a lower bound. One tile of STATIC, or of the fused residual
    # add, stays on the per-tile loop below, which was faster for it.
    num_tiles = tile_info.outer_dim_tile.tile_count
    fast_norm = kargs.needs_rms_normalization() and not (kargs.is_row_quant() and kargs.has_lower_bound())
    use_fused_fast = (
        fast_norm and res_tsr_hbm != None and constants.proc_dim_size <= _FUSED_FAST_PATH_MAX_H and num_tiles >= 2
    )
    use_fast = (
        fast_norm
        and pre_norm_gamma_hbm == None
        and res_tsr_hbm == None
        and constants.proc_dim_size <= _FAST_PATH_MAX_H
        and (kargs.is_row_quant() or num_tiles >= 2)
    )

    # STATIC with RMS norm folds the quant scale into the main norm's rsqrt (see _load_static_rsqrt_scale_and_bias),
    # so only STATIC without RMS norm multiplies by the inverted dequant scale.
    fold_static = kargs.is_static_quant() and kargs.needs_rms_normalization()
    static_quant_scale_sbuf = None
    rsqrt_scale_sbuf = None
    rsqrt_bias_sbuf = None
    if fold_static:
        # Only the fused per-tile loop keeps the load of dq on the tiles' queue (up to 1.2% faster for it).
        rsqrt_scale_sbuf, rsqrt_bias_sbuf = _load_static_rsqrt_scale_and_bias(
            in_scale_hbm=in_sc_hbm,
            constants=constants,
            eps=kargs.eps,
            ahead_of_tiles=res_tsr_hbm == None or use_fused_fast,
        )
    elif kargs.is_static_quant():
        static_quant_scale_sbuf = nl.ndarray((nl.tile_size.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        _load_and_invert_static_dequant_scale(in_sc_hbm, static_quant_scale_sbuf)

    if use_fused_fast:
        _rmsnorm_quant_fused_fast(
            kargs=kargs,
            tile_info=tile_info,
            constants=constants,
            in_tsr_hbm=in_tsr_hbm,
            rmsn_gamma_hbm=rmsn_gamma_hbm_view,
            out_tsr_hbm=out_tsr_hbm,
            pre_norm_gamma_hbm=pre_norm_gamma_hbm_view if has_pre_norm else None,
            res_tsr_hbm=res_tsr_hbm,
            res_out_hbm=res_out_hbm,
            rsqrt_scale_sbuf=rsqrt_scale_sbuf,
            rsqrt_bias_sbuf=rsqrt_bias_sbuf,
        )
        return

    if use_fast:
        _rmsnorm_quant_fast(
            kargs=kargs,
            tile_info=tile_info,
            constants=constants,
            in_tsr_hbm=in_tsr_hbm,
            rmsn_gamma_hbm=rmsn_gamma_hbm_view,
            out_tsr_hbm=out_tsr_hbm,
            rsqrt_scale_sbuf=rsqrt_scale_sbuf,
            rsqrt_bias_sbuf=rsqrt_bias_sbuf,
        )
        return

    # The squared-values scratch (write-only) is shared across tiles when there are enough tiles per core
    # to amortize it; see _SHARED_SQUARED_SCRATCH_MIN_TILES. The effect is empirical (compiler placement).
    needs_rms_scratch = kargs.needs_rms_normalization() or has_pre_norm
    share_squared_scratch = tile_info.outer_dim_tile.tile_count >= _SHARED_SQUARED_SCRATCH_MIN_TILES
    squared_in_tsr_sbuf = None

    # Loop over all the tiles in the outer dimension and process them one at a time
    for outer_tile_num in range(tile_info.outer_dim_tile.tile_count):
        # We need RMS norm scratch buffers when either the main norm or the pre-norm path is active
        if needs_rms_scratch:
            # Declare some allocations required throughout RMS norm calculations
            if not share_squared_scratch or outer_tile_num == 0:
                squared_in_tsr_sbuf = nl.ndarray(
                    (tile_info.outer_dim_tile.tile_size, constants.proc_dim_size),
                    dtype=nl.float32,
                    buffer=nl.sbuf,
                )
            inverse_rms_scale_sbuf = nl.ndarray(
                (tile_info.outer_dim_tile.tile_size, 1),
                dtype=nl.float32,
                buffer=nl.sbuf,
            )

        quant_tile_sbuf = nl.ndarray(
            (tile_info.outer_dim_tile.tile_size, constants.proc_dim_size),
            dtype=constants.quant_data_type,
            buffer=nl.sbuf,
        )

        in_tile_sbuf = nl.ndarray(
            (tile_info.outer_dim_tile.tile_size, constants.proc_dim_size),
            dtype=constants.compute_data_type,
            buffer=nl.sbuf,
        )
        if kargs.is_row_quant():
            row_dequant_scales_tile_sbuf = nl.ndarray(
                (tile_info.outer_dim_tile.tile_size, 1), dtype=nl.float32, buffer=nl.sbuf
            )
        else:
            row_dequant_scales_tile_sbuf = None

        _load_input_tensor_tile(
            tile_info=tile_info,
            constants=constants,
            in_tsr_hbm=in_tsr_hbm,
            outer_dim_tile_num=outer_tile_num,
            output_tile_sbuf=in_tile_sbuf,
        )

        # --- Optional pre-norm: RMSNorm(hidden, pre_norm_gamma) ---
        if has_pre_norm:
            _rms_normalize_tile(
                tile_info=tile_info,
                constants=constants,
                outer_dim_tile_num=outer_tile_num,
                in_tile_sbuf=in_tile_sbuf,
                gamma_hbm=pre_norm_gamma_hbm_view,
                squared_in_tsr_sbuf=squared_in_tsr_sbuf,
                inverse_rms_scale_sbuf=inverse_rms_scale_sbuf,
            )

        # --- Optional residual add ---
        if has_residual:
            outer_dim_offset = tile_info.outer_dim_tile.tile_size * outer_tile_num
            num_p = min(tile_info.outer_dim_tile.tile_size, constants.outer_dim_size - outer_dim_offset)

            res_tile_sbuf = nl.ndarray(
                (tile_info.outer_dim_tile.tile_size, constants.proc_dim_size),
                dtype=constants.compute_data_type,
                buffer=nl.sbuf,
            )
            _load_input_tensor_tile(
                tile_info=tile_info,
                constants=constants,
                in_tsr_hbm=res_tsr_hbm,
                outer_dim_tile_num=outer_tile_num,
                output_tile_sbuf=res_tile_sbuf,
            )

            nisa.tensor_tensor(
                dst=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
                data1=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
                data2=res_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
                op=nl.add,
            )

            nisa.dma_copy(
                dst=res_out_hbm[outer_dim_offset : outer_dim_offset + num_p, 0 : constants.proc_dim_size],
                src=in_tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
            )

        # --- Main RMSNorm (on the residual_out when fused, or on hidden when not) ---
        if kargs.needs_rms_normalization():
            _rms_normalize_tile(
                tile_info=tile_info,
                constants=constants,
                outer_dim_tile_num=outer_tile_num,
                in_tile_sbuf=in_tile_sbuf,
                gamma_hbm=rmsn_gamma_hbm_view,
                squared_in_tsr_sbuf=squared_in_tsr_sbuf,
                inverse_rms_scale_sbuf=inverse_rms_scale_sbuf,
                rsqrt_scale_sbuf=rsqrt_scale_sbuf,
                rsqrt_bias_sbuf=rsqrt_bias_sbuf,
            )

        _quantize_tile(
            kargs=kargs,
            tile_info=tile_info,
            constants=constants,
            outer_dim_tile_num=outer_tile_num,
            in_tile_sbuf=in_tile_sbuf,
            in_static_quant_scales_sbuf=static_quant_scale_sbuf,
            out_tile_sbuf=quant_tile_sbuf,
            out_row_dequant_scales_sbuf=row_dequant_scales_tile_sbuf,
            scale_folded=fold_static,
        )

        _store_tensor_tile_and_dequant_scales(
            kargs=kargs,
            tile_info=tile_info,
            constants=constants,
            outer_dim_tile_num=outer_tile_num,
            in_tile_sbuf=quant_tile_sbuf,
            dequant_scales_tile_sbuf=row_dequant_scales_tile_sbuf,
            out_tsr_hbm=out_tsr_hbm,
        )


def _broadcast_gamma_to_sbuf(
    constants: RMSNormQuantConstants,
    num_p: int,
    rmsn_gamma_hbm: nl.NkiTensor,
) -> nl.NkiTensor:
    """
    Gamma on each of the first ``num_p`` partitions in SBUF, for ``tensor_tensor`` multiplies of whole tiles.

    The PE broadcasts gamma into PSUM 512 columns per matmul, and the Vector Engine copies each
    ``_GAMMA_BROADCAST_CHUNK`` columns to SBUF: the Scalar Engine starts on the first tile's squares meanwhile.

    Args:
        constants (RMSNormQuantConstants): Kernel constants
        num_p (int): Partitions to fill
        rmsn_gamma_hbm (nl.NkiTensor): [1, PD], RMS norm gamma on HBM

    Returns:
        nl.NkiTensor: [num_p, PD], Gamma broadcast in SBUF, in gamma's dtype
    """
    proc_dim = constants.proc_dim_size
    gamma_row_sbuf = nl.ndarray((1, proc_dim), dtype=rmsn_gamma_hbm.dtype, buffer=nl.sbuf)
    _load_ahead_of_tiles(dst=gamma_row_sbuf[0:1, 0:proc_dim], src=rmsn_gamma_hbm[0:1, 0:proc_dim])
    gamma_sbuf = nl.ndarray((num_p, proc_dim), dtype=rmsn_gamma_hbm.dtype, buffer=nl.sbuf)
    chunk = _GAMMA_BROADCAST_CHUNK
    matmul_cols = nl.tile_size.gemm_moving_fmax
    for c_lo in range(0, proc_dim, chunk):
        c_size = min(chunk, proc_dim - c_lo)
        gamma_psum = nl.ndarray((num_p, chunk), dtype=nl.float32, buffer=nl.psum)
        for m_lo in range(0, c_size, matmul_cols):
            m_size = min(matmul_cols, c_size - m_lo)
            nisa.nc_matmul(
                dst=gamma_psum[0:num_p, m_lo : m_lo + m_size],
                stationary=constants.pe_broadcast_ones_vector_sbuf[0:1, 0:num_p],
                moving=gamma_row_sbuf[0:1, c_lo + m_lo : c_lo + m_lo + m_size],
            )
        nisa.tensor_copy(
            dst=gamma_sbuf[0:num_p, c_lo : c_lo + c_size],
            src=gamma_psum[0:num_p, 0:c_size],
            engine=nisa.vector_engine,
        )
    return gamma_sbuf


def _multiply_tile_by_gamma(
    constants: RMSNormQuantConstants,
    num_p: int,
    in_tile_sbuf: nl.NkiTensor,
    gamma_sbuf: nl.NkiTensor,
    gamma_row_sbuf: nl.NkiTensor,
) -> None:
    """
    Multiply a tile in place by gamma: in one ``tensor_tensor`` with gamma broadcast in SBUF, else (a single tile,
    where the broadcast would not pay off) ``_NORMALIZE_CHUNK`` columns per ``tensor_tensor`` with gamma broadcast
    into PSUM by the PE.

    Args:
        constants (RMSNormQuantConstants): Kernel constants
        num_p (int): Rows of the tile
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Tile in SBUF (modified in place)
        gamma_sbuf (nl.NkiTensor): [ODT, PD], Gamma broadcast in SBUF, or None
        gamma_row_sbuf (nl.NkiTensor): [1, PD], Gamma in SBUF, used when gamma_sbuf is None
    """
    proc_dim = constants.proc_dim_size
    if gamma_sbuf != None:
        nisa.tensor_tensor(
            dst=in_tile_sbuf[0:num_p, 0:proc_dim],
            data1=in_tile_sbuf[0:num_p, 0:proc_dim],
            data2=gamma_sbuf[0:num_p, 0:proc_dim],
            op=nl.multiply,
        )
        return
    chunk = _NORMALIZE_CHUNK
    matmul_cols = nl.tile_size.gemm_moving_fmax
    for c_lo in range(0, proc_dim, chunk):
        c_size = min(chunk, proc_dim - c_lo)
        gamma_psum = nl.ndarray((num_p, chunk), dtype=nl.float32, buffer=nl.psum)
        for m_lo in range(0, c_size, matmul_cols):
            m_size = min(matmul_cols, c_size - m_lo)
            nisa.nc_matmul(
                dst=gamma_psum[0:num_p, m_lo : m_lo + m_size],
                stationary=constants.pe_broadcast_ones_vector_sbuf[0:1, 0:num_p],
                moving=gamma_row_sbuf[0:1, c_lo + m_lo : c_lo + m_lo + m_size],
            )
        nisa.tensor_tensor(
            dst=in_tile_sbuf[0:num_p, c_lo : c_lo + c_size],
            data1=in_tile_sbuf[0:num_p, c_lo : c_lo + c_size],
            data2=gamma_psum[0:num_p, 0:c_size],
            op=nl.multiply,
        )


def _tile_inverse_rms(
    constants: RMSNormQuantConstants,
    num_p: int,
    tile_sbuf: nl.NkiTensor,
    squared_in_tsr_sbuf: nl.NkiTensor,
    rsqrt_scale_sbuf: nl.NkiTensor = None,
    rsqrt_bias_sbuf: nl.NkiTensor = None,
    sum_sbuf: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """
    Inverse RMS of each row of a tile in SBUF, on the Scalar Engine.

    With ``sum_sbuf``, the sum of squares and the rsqrt go through that buffer, shared by all tiles, and the result
    is copied out. The next tile's squares then have to wait for the copy, which keeps each tile's rsqrt next to
    its squares in the Scalar Engine queue instead of after the squares of all tiles.

    Args:
        constants (RMSNormQuantConstants): Kernel constants
        num_p (int): Rows of the tile
        tile_sbuf (nl.NkiTensor): [ODT, PD], Tile in SBUF
        squared_in_tsr_sbuf (nl.NkiTensor): [ODT, PD], Write-only scratch for the squared values
        rsqrt_scale_sbuf (nl.NkiTensor): [128, 1], Optional rsqrt scale per row instead of 1 / PD
        rsqrt_bias_sbuf (nl.NkiTensor): [128, 1], Rsqrt bias per row instead of eps, with rsqrt_scale_sbuf
        sum_sbuf (nl.NkiTensor): [ODT, 1], Optional buffer shared by all tiles for the sum and the rsqrt

    Returns:
        nl.NkiTensor: [ODT, 1], Inverse RMS (times the quant scale with the STATIC rsqrt scale and bias)
    """
    result_sbuf = nl.ndarray((tile_sbuf.shape[0], 1), dtype=nl.float32, buffer=nl.sbuf)
    inverse_rms_scale_sbuf = result_sbuf if sum_sbuf == None else sum_sbuf
    nisa.activation_reduce(
        dst=squared_in_tsr_sbuf[0:num_p, 0 : constants.proc_dim_size],
        op=nl.square,
        data=tile_sbuf[0:num_p, 0 : constants.proc_dim_size],
        reduce_op=nl.add,
        reduce_res=inverse_rms_scale_sbuf[0:num_p, 0:1],
        bias=constants.outer_dim_tile_zero_bias_vector_sbuf[0:num_p, 0:1],
        scale=1.0,
    )
    if rsqrt_scale_sbuf != None:
        nisa.activation(
            dst=inverse_rms_scale_sbuf[0:num_p, 0:1],
            op=nl.rsqrt,
            data=inverse_rms_scale_sbuf[0:num_p, 0:1],
            bias=rsqrt_bias_sbuf[0:num_p, 0:1],
            scale=rsqrt_scale_sbuf[0:num_p, 0:1],
        )
    else:
        nisa.activation(
            dst=inverse_rms_scale_sbuf[0:num_p, 0:1],
            op=nl.rsqrt,
            data=inverse_rms_scale_sbuf[0:num_p, 0:1],
            bias=constants.rmsn_eps_bias_sbuf[0:num_p, 0:1],
            scale=1 / constants.proc_dim_size,
        )
    if sum_sbuf != None:
        nisa.activation(
            dst=result_sbuf[0:num_p, 0:1],
            op=nl.copy,
            data=sum_sbuf[0:num_p, 0:1],
            bias=constants.outer_dim_tile_zero_bias_vector_sbuf[0:num_p, 0:1],
            scale=1.0,
        )
    return result_sbuf


def _load_tile_and_inverse_rms(
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    in_tsr_hbm: nl.NkiTensor,
    outer_dim_tile_num: int,
    squared_in_tsr_sbuf: nl.NkiTensor,
    rsqrt_scale_sbuf: nl.NkiTensor = None,
    rsqrt_bias_sbuf: nl.NkiTensor = None,
    sum_sbuf: nl.NkiTensor = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Load one tile and compute the inverse RMS of its rows on the Scalar Engine.

    Args:
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        in_tsr_hbm (nl.NkiTensor): [OD, PD], Input tensor on HBM
        outer_dim_tile_num (int): Outer dimension tile index
        squared_in_tsr_sbuf (nl.NkiTensor): [ODT, PD], Write-only scratch for the squared values
        rsqrt_scale_sbuf (nl.NkiTensor): [128, 1], Optional rsqrt scale per row instead of 1 / PD
        rsqrt_bias_sbuf (nl.NkiTensor): [128, 1], Rsqrt bias per row instead of eps, with rsqrt_scale_sbuf
        sum_sbuf (nl.NkiTensor): [ODT, 1], Optional buffer shared by all tiles (see _tile_inverse_rms)

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]: [ODT, PD] input tile and [ODT, 1] inverse RMS in SBUF
    """
    tile_size = tile_info.outer_dim_tile.tile_size
    num_p = min(tile_size, constants.outer_dim_size - tile_size * outer_dim_tile_num)
    in_tile_sbuf = nl.ndarray((tile_size, constants.proc_dim_size), dtype=constants.compute_data_type, buffer=nl.sbuf)
    _load_input_tensor_tile(
        tile_info=tile_info,
        constants=constants,
        in_tsr_hbm=in_tsr_hbm,
        outer_dim_tile_num=outer_dim_tile_num,
        output_tile_sbuf=in_tile_sbuf,
    )
    inverse_rms_scale_sbuf = _tile_inverse_rms(
        constants=constants,
        num_p=num_p,
        tile_sbuf=in_tile_sbuf,
        squared_in_tsr_sbuf=squared_in_tsr_sbuf,
        rsqrt_scale_sbuf=rsqrt_scale_sbuf,
        rsqrt_bias_sbuf=rsqrt_bias_sbuf,
        sum_sbuf=sum_sbuf,
    )
    return in_tile_sbuf, inverse_rms_scale_sbuf


def _gamma_row_quantize_store_tile(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    inverse_rms_scale_sbuf: nl.NkiTensor,
    gamma_sbuf: nl.NkiTensor,
    gamma_row_sbuf: nl.NkiTensor,
    abs_tile_sbuf: nl.NkiTensor,
    out_tsr_hbm: nl.NkiTensor,
    quant_on_scalar_engine: bool,
) -> None:
    """
    ROW-quantize one loaded tile of the RMS norm without multiplying it by its inverse RMS.

    With z = x * gamma, the normalized row is z * inverse_rms, its dequant scale
    dq = max(max|z| * inverse_rms / FP8_max, min_dequant_scale) and its FP8 values z * (inverse_rms / dq). So the
    Vector Engine multiplies the tile by gamma (``tensor_tensor``, gamma in SBUF) and takes max|z| without waiting
    for the sum of squares, and the per-row quant scale inverse_rms / dq goes into the FP8 multiply.

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Input tile in SBUF (modified in place)
        inverse_rms_scale_sbuf (nl.NkiTensor): [ODT, 1], Inverse RMS of each row
        gamma_sbuf (nl.NkiTensor): [ODT, PD], Gamma broadcast in SBUF, or None
        gamma_row_sbuf (nl.NkiTensor): [1, PD], Gamma in SBUF, used when gamma_sbuf is None
        abs_tile_sbuf (nl.NkiTensor): [ODT, PD], Write-only scratch for the absolute values
        out_tsr_hbm (nl.NkiTensor): [OD, PDS], Output tensor on HBM
        quant_on_scalar_engine (bool): Multiply into FP8 on the Scalar Engine instead of the Vector Engine
    """
    tile_size = tile_info.outer_dim_tile.tile_size
    num_p = min(tile_size, constants.outer_dim_size - tile_size * outer_dim_tile_num)
    proc_dim = constants.proc_dim_size
    _multiply_tile_by_gamma(
        constants=constants,
        num_p=num_p,
        in_tile_sbuf=in_tile_sbuf,
        gamma_sbuf=gamma_sbuf,
        gamma_row_sbuf=gamma_row_sbuf,
    )
    abs_max_sbuf = nl.ndarray((tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(
        dst=abs_tile_sbuf[0:num_p, 0:proc_dim],
        data=in_tile_sbuf[0:num_p, 0:proc_dim],
        op0=nl.abs,
        operand0=0.0,
        reduce_op=nl.maximum,
        reduce_res=abs_max_sbuf[0:num_p, 0:1],
    )
    dequant_scales_sbuf = nl.ndarray((tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=dequant_scales_sbuf[0:num_p, 0:1],
        data=abs_max_sbuf[0:num_p, 0:1],
        op0=nl.multiply,
        operand0=inverse_rms_scale_sbuf[0:num_p, 0:1],
        op1=nl.multiply,
        operand1=1 / constants.quant_data_type_range,
    )
    nisa.tensor_scalar(
        dst=dequant_scales_sbuf[0:num_p, 0:1],
        data=dequant_scales_sbuf[0:num_p, 0:1],
        op0=nl.maximum,
        operand0=constants.min_dequant_scale_value,
    )
    quant_scales_sbuf = nl.ndarray((tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=quant_scales_sbuf[0:num_p, 0:1], data=dequant_scales_sbuf[0:num_p, 0:1])
    nisa.tensor_tensor(
        dst=quant_scales_sbuf[0:num_p, 0:1],
        data1=quant_scales_sbuf[0:num_p, 0:1],
        data2=inverse_rms_scale_sbuf[0:num_p, 0:1],
        op=nl.multiply,
    )
    quant_tile_sbuf = nl.ndarray((tile_size, proc_dim), dtype=constants.quant_data_type, buffer=nl.sbuf)
    if quant_on_scalar_engine:
        nisa.activation(
            dst=quant_tile_sbuf[0:num_p, 0:proc_dim],
            op=nl.copy,
            data=in_tile_sbuf[0:num_p, 0:proc_dim],
            scale=quant_scales_sbuf[0:num_p, 0:1],
            bias=constants.outer_dim_tile_zero_bias_vector_sbuf[0:num_p, 0:1],
        )
    else:
        nisa.tensor_scalar(
            dst=quant_tile_sbuf[0:num_p, 0:proc_dim],
            data=in_tile_sbuf[0:num_p, 0:proc_dim],
            op0=nl.multiply,
            operand0=quant_scales_sbuf[0:num_p, 0:1],
            engine=nisa.vector_engine,
        )
    _store_tensor_tile_and_dequant_scales(
        kargs=kargs,
        tile_info=tile_info,
        constants=constants,
        outer_dim_tile_num=outer_dim_tile_num,
        in_tile_sbuf=quant_tile_sbuf,
        dequant_scales_tile_sbuf=dequant_scales_sbuf,
        out_tsr_hbm=out_tsr_hbm,
    )


def _gamma_static_quantize_store_tile(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    quant_inverse_rms_sbuf: nl.NkiTensor,
    gamma_sbuf: nl.NkiTensor,
    gamma_row_sbuf: nl.NkiTensor,
    out_tsr_hbm: nl.NkiTensor,
) -> None:
    """
    STATIC-quantize one loaded tile of the RMS norm: FP8 of clip(x * gamma * (inverse_rms / dq)).

    The Vector Engine multiplies the tile by gamma (``tensor_tensor``, gamma in SBUF) without waiting for the sum
    of squares, then by the per-row inverse_rms / dq with the upper clip in one ``tensor_scalar``, and applies the
    lower clip while casting to FP8.

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Input tile in SBUF (modified in place)
        quant_inverse_rms_sbuf (nl.NkiTensor): [ODT, 1], Inverse RMS of each row divided by the dequant scale
        gamma_sbuf (nl.NkiTensor): [ODT, PD], Gamma broadcast in SBUF, or None
        gamma_row_sbuf (nl.NkiTensor): [1, PD], Gamma in SBUF, used when gamma_sbuf is None
        out_tsr_hbm (nl.NkiTensor): [OD, PD], Output tensor on HBM
    """
    tile_size = tile_info.outer_dim_tile.tile_size
    num_p = min(tile_size, constants.outer_dim_size - tile_size * outer_dim_tile_num)
    proc_dim = constants.proc_dim_size
    _multiply_tile_by_gamma(
        constants=constants,
        num_p=num_p,
        in_tile_sbuf=in_tile_sbuf,
        gamma_sbuf=gamma_sbuf,
        gamma_row_sbuf=gamma_row_sbuf,
    )
    nisa.tensor_scalar(
        dst=in_tile_sbuf[0:num_p, 0:proc_dim],
        data=in_tile_sbuf[0:num_p, 0:proc_dim],
        op0=nl.multiply,
        operand0=quant_inverse_rms_sbuf[0:num_p, 0:1],
        op1=nl.minimum,
        operand1=constants.quant_data_type_range,
    )
    quant_tile_sbuf = nl.ndarray((tile_size, proc_dim), dtype=constants.quant_data_type, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=quant_tile_sbuf[0:num_p, 0:proc_dim],
        data=in_tile_sbuf[0:num_p, 0:proc_dim],
        op0=nl.maximum,
        operand0=-constants.quant_data_type_range,
    )
    _store_tensor_tile_and_dequant_scales(
        kargs=kargs,
        tile_info=tile_info,
        constants=constants,
        outer_dim_tile_num=outer_dim_tile_num,
        in_tile_sbuf=quant_tile_sbuf,
        dequant_scales_tile_sbuf=None,
        out_tsr_hbm=out_tsr_hbm,
    )


def _gamma_for_tiles(
    constants: RMSNormQuantConstants,
    num_p: int,
    num_tiles: int,
    gamma_hbm: nl.NkiTensor,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Gamma for ``_multiply_tile_by_gamma``: broadcast into SBUF once for several tiles, else only its row in SBUF,
    loaded on the queue of the single tile load, as there are no tile loads ahead of it.

    Args:
        constants (RMSNormQuantConstants): Kernel constants
        num_p (int): Partitions of the broadcast
        num_tiles (int): Tiles that use gamma
        gamma_hbm (nl.NkiTensor): [1, PD], Gamma on HBM

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor]: [num_p, PD] broadcast in SBUF or None, and [1, PD] row in SBUF or None
    """
    if num_tiles >= 2:
        return _broadcast_gamma_to_sbuf(constants=constants, num_p=num_p, rmsn_gamma_hbm=gamma_hbm), None
    gamma_row_sbuf = nl.ndarray((1, constants.proc_dim_size), dtype=gamma_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=gamma_row_sbuf[0:1, 0 : constants.proc_dim_size],
        src=gamma_hbm[0:1, 0 : constants.proc_dim_size],
    )
    return None, gamma_row_sbuf


def _rmsnorm_quant_fast(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    in_tsr_hbm: nl.NkiTensor,
    rmsn_gamma_hbm: nl.NkiTensor,
    out_tsr_hbm: nl.NkiTensor,
    rsqrt_scale_sbuf: nl.NkiTensor = None,
    rsqrt_bias_sbuf: nl.NkiTensor = None,
) -> None:
    """
    RMS norm with ROW or STATIC quant of every tile, with two tiles in flight and, for 2 or more tiles, gamma
    broadcast once into SBUF.

    Each tile is loaded and its sum of squares and inverse RMS computed (Scalar Engine) before the previous tile
    is quantized. The Vector Engine multiplies each tile by gamma without waiting for its inverse RMS, which only
    enters the per-row quant scale, so the two engines work on the same tile at the same time. ROW with several
    tiles does the FP8 multiply on the Scalar Engine, which then runs the next tile's squares and the current
    tile's FP8 multiply while the Vector Engine multiplies and reduces. STATIC with few tiles keeps each tile's
    rsqrt next to its squares (``_STATIC_ORDERED_RSQRT_MAX_TILES``).

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        in_tsr_hbm (nl.NkiTensor): [OD, PD], Input tensor on HBM
        rmsn_gamma_hbm (nl.NkiTensor): [1, PD], RMS norm gamma on HBM
        out_tsr_hbm (nl.NkiTensor): [OD, PDS], Output tensor on HBM
        rsqrt_scale_sbuf (nl.NkiTensor): [128, 1], STATIC: rsqrt scale that folds in the quant scale
        rsqrt_bias_sbuf (nl.NkiTensor): [128, 1], STATIC: rsqrt bias that folds in the quant scale
    """
    tile_size = tile_info.outer_dim_tile.tile_size
    num_tiles = tile_info.outer_dim_tile.tile_count
    num_p = min(tile_size, constants.outer_dim_size)
    gamma_sbuf, gamma_row_sbuf = _gamma_for_tiles(
        constants=constants, num_p=num_p, num_tiles=num_tiles, gamma_hbm=rmsn_gamma_hbm
    )
    squared_in_tsr_sbuf = nl.ndarray((tile_size, constants.proc_dim_size), dtype=nl.float32, buffer=nl.sbuf)
    abs_tile_sbuf = None
    if kargs.is_row_quant():
        abs_tile_sbuf = nl.ndarray(
            (tile_size, constants.proc_dim_size), dtype=constants.compute_data_type, buffer=nl.sbuf
        )

    sum_sbuf = None
    if (
        kargs.is_static_quant()
        and num_tiles <= _STATIC_ORDERED_RSQRT_MAX_TILES
        and num_tiles * constants.proc_dim_size <= _STATIC_ORDERED_RSQRT_MAX_ELEMENTS
    ):
        sum_sbuf = nl.ndarray((tile_size, 1), dtype=nl.float32, buffer=nl.sbuf)
    loaded = _load_tile_and_inverse_rms(
        tile_info=tile_info,
        constants=constants,
        in_tsr_hbm=in_tsr_hbm,
        outer_dim_tile_num=0,
        squared_in_tsr_sbuf=squared_in_tsr_sbuf,
        rsqrt_scale_sbuf=rsqrt_scale_sbuf,
        rsqrt_bias_sbuf=rsqrt_bias_sbuf,
        sum_sbuf=sum_sbuf,
    )
    for outer_tile_num in range(num_tiles):
        next_loaded = None
        if outer_tile_num + 1 < num_tiles:
            next_loaded = _load_tile_and_inverse_rms(
                tile_info=tile_info,
                constants=constants,
                in_tsr_hbm=in_tsr_hbm,
                outer_dim_tile_num=outer_tile_num + 1,
                squared_in_tsr_sbuf=squared_in_tsr_sbuf,
                rsqrt_scale_sbuf=rsqrt_scale_sbuf,
                rsqrt_bias_sbuf=rsqrt_bias_sbuf,
                sum_sbuf=sum_sbuf,
            )
        if kargs.is_row_quant():
            _gamma_row_quantize_store_tile(
                kargs=kargs,
                tile_info=tile_info,
                constants=constants,
                outer_dim_tile_num=outer_tile_num,
                in_tile_sbuf=loaded[0],
                inverse_rms_scale_sbuf=loaded[1],
                gamma_sbuf=gamma_sbuf,
                gamma_row_sbuf=gamma_row_sbuf,
                abs_tile_sbuf=abs_tile_sbuf,
                out_tsr_hbm=out_tsr_hbm,
                quant_on_scalar_engine=num_tiles >= 2,
            )
        else:
            _gamma_static_quantize_store_tile(
                kargs=kargs,
                tile_info=tile_info,
                constants=constants,
                outer_dim_tile_num=outer_tile_num,
                in_tile_sbuf=loaded[0],
                quant_inverse_rms_sbuf=loaded[1],
                gamma_sbuf=gamma_sbuf,
                gamma_row_sbuf=gamma_row_sbuf,
                out_tsr_hbm=out_tsr_hbm,
            )
        loaded = next_loaded


def _load_fused_tiles(
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    in_tsr_hbm: nl.NkiTensor,
    res_tsr_hbm: nl.NkiTensor,
    outer_dim_tile_num: int,
    squared_in_tsr_sbuf: nl.NkiTensor,
    has_pre_norm: bool,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Load one tile of the input and of the residual; with the pre-norm, also compute the input rows' inverse RMS.

    Args:
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        in_tsr_hbm (nl.NkiTensor): [OD, PD], Input tensor on HBM
        res_tsr_hbm (nl.NkiTensor): [OD, PD], Residual tensor on HBM
        outer_dim_tile_num (int): Outer dimension tile index
        squared_in_tsr_sbuf (nl.NkiTensor): [ODT, PD], Write-only scratch for the squared values
        has_pre_norm (bool): Whether the input gets the pre-norm before the residual add

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]: [ODT, PD] input and residual tiles, and the [ODT, 1]
            inverse RMS of the input rows (None without the pre-norm)
    """
    tile_size = tile_info.outer_dim_tile.tile_size
    num_p = min(tile_size, constants.outer_dim_size - tile_size * outer_dim_tile_num)
    in_tile_sbuf = nl.ndarray((tile_size, constants.proc_dim_size), dtype=constants.compute_data_type, buffer=nl.sbuf)
    res_tile_sbuf = nl.ndarray((tile_size, constants.proc_dim_size), dtype=constants.compute_data_type, buffer=nl.sbuf)
    _load_input_tensor_tile(
        tile_info=tile_info,
        constants=constants,
        in_tsr_hbm=in_tsr_hbm,
        outer_dim_tile_num=outer_dim_tile_num,
        output_tile_sbuf=in_tile_sbuf,
    )
    _load_input_tensor_tile(
        tile_info=tile_info,
        constants=constants,
        in_tsr_hbm=res_tsr_hbm,
        outer_dim_tile_num=outer_dim_tile_num,
        output_tile_sbuf=res_tile_sbuf,
    )
    pre_inverse_rms_sbuf = None
    if has_pre_norm:
        pre_inverse_rms_sbuf = _tile_inverse_rms(
            constants=constants, num_p=num_p, tile_sbuf=in_tile_sbuf, squared_in_tsr_sbuf=squared_in_tsr_sbuf
        )
    return in_tile_sbuf, res_tile_sbuf, pre_inverse_rms_sbuf


def _add_residual_and_store(
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    outer_dim_tile_num: int,
    in_tile_sbuf: nl.NkiTensor,
    res_tile_sbuf: nl.NkiTensor,
    pre_inverse_rms_sbuf: nl.NkiTensor,
    pre_gamma_sbuf: nl.NkiTensor,
    res_out_hbm: nl.NkiTensor,
) -> None:
    """
    in_tile = [RMSNorm(in_tile, pre_norm_gamma) +] residual, in place, and store it as the residual output.

    The pre-norm rounds x * inverse_rms * gamma to bf16 before the add, as the per-tile loop does, so the residual
    output is the same.

    Args:
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        outer_dim_tile_num (int): Outer dimension tile index
        in_tile_sbuf (nl.NkiTensor): [ODT, PD], Input tile in SBUF (modified in place)
        res_tile_sbuf (nl.NkiTensor): [ODT, PD], Residual tile in SBUF
        pre_inverse_rms_sbuf (nl.NkiTensor): [ODT, 1], Inverse RMS of the input rows, None without the pre-norm
        pre_gamma_sbuf (nl.NkiTensor): [ODT, PD], Pre-norm gamma broadcast in SBUF, None without the pre-norm
        res_out_hbm (nl.NkiTensor): [OD, PD], Residual output tensor on HBM
    """
    tile_size = tile_info.outer_dim_tile.tile_size
    outer_dim_offset = tile_size * outer_dim_tile_num
    num_p = min(tile_size, constants.outer_dim_size - outer_dim_offset)
    proc_dim = constants.proc_dim_size
    if pre_inverse_rms_sbuf != None:
        nisa.scalar_tensor_tensor(
            dst=in_tile_sbuf[0:num_p, 0:proc_dim],
            data=in_tile_sbuf[0:num_p, 0:proc_dim],
            op0=nl.multiply,
            operand0=pre_inverse_rms_sbuf[0:num_p, 0:1],
            op1=nl.multiply,
            operand1=pre_gamma_sbuf[0:num_p, 0:proc_dim],
        )
    nisa.tensor_tensor(
        dst=in_tile_sbuf[0:num_p, 0:proc_dim],
        data1=in_tile_sbuf[0:num_p, 0:proc_dim],
        data2=res_tile_sbuf[0:num_p, 0:proc_dim],
        op=nl.add,
    )
    nisa.dma_copy(
        dst=res_out_hbm[outer_dim_offset : outer_dim_offset + num_p, 0:proc_dim],
        src=in_tile_sbuf[0:num_p, 0:proc_dim],
    )


def _rmsnorm_quant_fused_fast(
    kargs: RmsNormQuantKernelArgs,
    tile_info: RMSNormQuantTileInfo,
    constants: RMSNormQuantConstants,
    in_tsr_hbm: nl.NkiTensor,
    rmsn_gamma_hbm: nl.NkiTensor,
    out_tsr_hbm: nl.NkiTensor,
    pre_norm_gamma_hbm: nl.NkiTensor,
    res_tsr_hbm: nl.NkiTensor,
    res_out_hbm: nl.NkiTensor,
    rsqrt_scale_sbuf: nl.NkiTensor = None,
    rsqrt_bias_sbuf: nl.NkiTensor = None,
) -> None:
    """
    Residual add (with the optional pre-norm), RMS norm and ROW or STATIC quant of 2 or more tiles, like
    ``_rmsnorm_quant_fast``: gammas broadcast once into SBUF, two tiles in flight, and the gamma multiplies on the
    Vector Engine without waiting for the inverse RMS.

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        tile_info (RMSNormQuantTileInfo): Tile configuration info
        constants (RMSNormQuantConstants): Kernel constants
        in_tsr_hbm (nl.NkiTensor): [OD, PD], Input tensor on HBM
        rmsn_gamma_hbm (nl.NkiTensor): [1, PD], RMS norm gamma on HBM
        out_tsr_hbm (nl.NkiTensor): [OD, PDS], Output tensor on HBM
        pre_norm_gamma_hbm (nl.NkiTensor): [1, PD], Pre-norm gamma on HBM, or None
        res_tsr_hbm (nl.NkiTensor): [OD, PD], Residual tensor on HBM
        res_out_hbm (nl.NkiTensor): [OD, PD], Residual output tensor on HBM
        rsqrt_scale_sbuf (nl.NkiTensor): [128, 1], STATIC: rsqrt scale that folds in the quant scale
        rsqrt_bias_sbuf (nl.NkiTensor): [128, 1], STATIC: rsqrt bias that folds in the quant scale
    """
    tile_size = tile_info.outer_dim_tile.tile_size
    num_tiles = tile_info.outer_dim_tile.tile_count
    num_p = min(tile_size, constants.outer_dim_size)
    has_pre_norm = pre_norm_gamma_hbm != None
    pre_gamma_sbuf = None
    if has_pre_norm:
        pre_gamma_sbuf = _broadcast_gamma_to_sbuf(constants=constants, num_p=num_p, rmsn_gamma_hbm=pre_norm_gamma_hbm)
    gamma_sbuf = _broadcast_gamma_to_sbuf(constants=constants, num_p=num_p, rmsn_gamma_hbm=rmsn_gamma_hbm)
    squared_in_tsr_sbuf = nl.ndarray((tile_size, constants.proc_dim_size), dtype=nl.float32, buffer=nl.sbuf)
    abs_tile_sbuf = None
    if kargs.is_row_quant():
        abs_tile_sbuf = nl.ndarray(
            (tile_size, constants.proc_dim_size), dtype=constants.compute_data_type, buffer=nl.sbuf
        )

    loaded = _load_fused_tiles(
        tile_info=tile_info,
        constants=constants,
        in_tsr_hbm=in_tsr_hbm,
        res_tsr_hbm=res_tsr_hbm,
        outer_dim_tile_num=0,
        squared_in_tsr_sbuf=squared_in_tsr_sbuf,
        has_pre_norm=has_pre_norm,
    )
    for outer_tile_num in range(num_tiles):
        next_loaded = None
        if outer_tile_num + 1 < num_tiles:
            next_loaded = _load_fused_tiles(
                tile_info=tile_info,
                constants=constants,
                in_tsr_hbm=in_tsr_hbm,
                res_tsr_hbm=res_tsr_hbm,
                outer_dim_tile_num=outer_tile_num + 1,
                squared_in_tsr_sbuf=squared_in_tsr_sbuf,
                has_pre_norm=has_pre_norm,
            )
        in_tile_sbuf = loaded[0]
        tile_rows = min(tile_size, constants.outer_dim_size - tile_size * outer_tile_num)
        _add_residual_and_store(
            tile_info=tile_info,
            constants=constants,
            outer_dim_tile_num=outer_tile_num,
            in_tile_sbuf=in_tile_sbuf,
            res_tile_sbuf=loaded[1],
            pre_inverse_rms_sbuf=loaded[2],
            pre_gamma_sbuf=pre_gamma_sbuf,
            res_out_hbm=res_out_hbm,
        )
        inverse_rms_scale_sbuf = _tile_inverse_rms(
            constants=constants,
            num_p=tile_rows,
            tile_sbuf=in_tile_sbuf,
            squared_in_tsr_sbuf=squared_in_tsr_sbuf,
            rsqrt_scale_sbuf=rsqrt_scale_sbuf,
            rsqrt_bias_sbuf=rsqrt_bias_sbuf,
        )
        if kargs.is_row_quant():
            _gamma_row_quantize_store_tile(
                kargs=kargs,
                tile_info=tile_info,
                constants=constants,
                outer_dim_tile_num=outer_tile_num,
                in_tile_sbuf=in_tile_sbuf,
                inverse_rms_scale_sbuf=inverse_rms_scale_sbuf,
                gamma_sbuf=gamma_sbuf,
                gamma_row_sbuf=None,
                abs_tile_sbuf=abs_tile_sbuf,
                out_tsr_hbm=out_tsr_hbm,
                quant_on_scalar_engine=True,
            )
        else:
            _gamma_static_quantize_store_tile(
                kargs=kargs,
                tile_info=tile_info,
                constants=constants,
                outer_dim_tile_num=outer_tile_num,
                in_tile_sbuf=in_tile_sbuf,
                quant_inverse_rms_sbuf=inverse_rms_scale_sbuf,
                gamma_sbuf=gamma_sbuf,
                gamma_row_sbuf=None,
                out_tsr_hbm=out_tsr_hbm,
            )
        loaded = next_loaded


def _rmsnorm_quant_sharded_kernel(
    kargs: RmsNormQuantKernelArgs,
    in_tsr_hbm: nl.NkiTensor,
    rmsn_gamma_hbm: nl.NkiTensor,
    in_sc_hbm: nl.NkiTensor,
    out_tsr_hbm: nl.NkiTensor,
    pre_norm_gamma_hbm: nl.NkiTensor = None,
    res_tsr_hbm: nl.NkiTensor = None,
    res_out_hbm: nl.NkiTensor = None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
) -> None:
    """
    Handle 1D SPMD sharding for the RMS norm quantization kernel.

    Shards along the outer dimension since each processing dimension vector can be
    processed independently. Calculates references to input/output tensors based on
    sharding and passes them to the single core kernel.

    Args:
        kargs (RmsNormQuantKernelArgs): Kernel configuration arguments
        in_tsr_hbm (nl.NkiTensor): [OD, PD], Input tensor on HBM
        rmsn_gamma_hbm (nl.NkiTensor): [1, PD] or [PD], RMS norm gamma on HBM
        in_sc_hbm (nl.NkiTensor): [128, 1], Static dequant scale on HBM (or None)
        out_tsr_hbm (nl.NkiTensor): [OD, PDS], Output tensor on HBM
        pre_norm_gamma_hbm (nl.NkiTensor): [1, PD] or [PD], Optional pre-norm gamma on HBM
        res_tsr_hbm (nl.NkiTensor): [OD, PD], Optional residual tensor on HBM
        res_out_hbm (nl.NkiTensor): [OD, PD], Optional residual output tensor on HBM

    Notes:
        - Supports 1D launch grid only (or no launch grid)
        - Allows outer dimensions not divisible by number of shards
    """
    has_residual = res_tsr_hbm != None

    outer_dim, _ = in_tsr_hbm.shape
    _, num_shards, shard_id = get_program_sharding_info()
    nominal_shard_size = outer_dim // num_shards

    kernel_assert(
        nominal_shard_size > 0,
        f"Outer dimension of size {outer_dim} is not big enough to distribute work among"
        f" {num_shards} programs. Reduce SPMD launch grid so each program gets at least one shard",
    )

    # Allow outer dimensions that are not a multiple of the number of shards.  For the last shard,
    # we have to calculate the remaining size for the shard.  Otherwise, it is just the
    # nominal size.
    if shard_id == num_shards - 1:
        shard_size = outer_dim - nominal_shard_size * (num_shards - 1)
    else:
        shard_size = nominal_shard_size
    shard_offset = shard_id * nominal_shard_size

    outer_dim_idx = nl.ds(shard_offset, shard_size)
    in_tile_shard_hbm = in_tsr_hbm[outer_dim_idx, :]
    out_tile_shard_hbm = out_tsr_hbm[outer_dim_idx, :]

    if has_residual:
        res_tile_shard_hbm = res_tsr_hbm[outer_dim_idx, :]
        res_out_shard_hbm = res_out_hbm[outer_dim_idx, :]
    else:
        res_tile_shard_hbm = None
        res_out_shard_hbm = None

    # Figure out the shape in terms of [outer dim, processing dim]
    tsr_proc_shape = _collapse_shape_major_dimensions(in_tile_shard_hbm.shape)
    # Build data structures with info that we need throughout the kernel
    tile_info = build_rms_norm_quant_tile_info(tsr_proc_shape)
    constants = build_rms_norm_quant_constants(
        tile_info=tile_info, eps=kargs.eps, processing_shape=tsr_proc_shape, dtype_mode=dtype_mode
    )

    return _rmsnorm_quant_single_core_kernel(
        kargs=kargs,
        tile_info=tile_info,
        constants=constants,
        in_tsr_hbm=in_tile_shard_hbm,
        rmsn_gamma_hbm=rmsn_gamma_hbm,
        in_sc_hbm=in_sc_hbm,
        out_tsr_hbm=out_tile_shard_hbm,
        pre_norm_gamma_hbm=pre_norm_gamma_hbm,
        res_tsr_hbm=res_tile_shard_hbm,
        res_out_hbm=res_out_shard_hbm,
    )
