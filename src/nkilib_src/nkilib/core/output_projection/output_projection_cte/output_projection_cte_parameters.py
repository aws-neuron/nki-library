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

"""Configuration parameters, constants, and tiling strategies for output projection CTE kernels."""

from dataclasses import dataclass

import nki.language as nl

from ...utils.common_types import DtypeMode, OProjAttentionLayout, QuantizationType
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil, resolve_fp8_e4m3_dtype
from ...utils.tile_info import TiledDimInfo

# Hardware constants, equal to nl.tile_size.pmax and nl.tile_size.psum_bank_fmax
P_MAX = 128
F_MAX = 512

# TRN3 MXFP4/8 quantization block dimensions
_q_height = 8  # Partitions per quantization block
_q_width = 4  # Free dimension elements per quantization block

# SBUF quadrant size (32 partitions per quadrant)
_SBUF_QUADRANT_SIZE = 32

# Maximum SBUF space (in bytes) allowed for weight tensors
_MAX_WEIGHT_SBUF_BYTES = 10 * 1024 * 1024  # 10MB

# Torch has no packed MXFP dtypes, so frameworks label x4-packed MX weights with a
# same-width integer dtype. Map those labels to the packed MX dtype.
_ALTERNATIVE_DTYPE_TO_MXFP = {
    nl.uint16: nl.float4_e2m1fn_x4,
    nl.uint32: nl.float8_e4m3fn_x4,
}

# Validation limits for testing
_MAX_VALIDATED_H_SIZE = 16384 + 4321
_MAX_VALIDATED_B_TIMES_S_SIZE = 128 * 1024
_MAX_VALIDATED_N_SIZE = 17


@dataclass
class QuantizationConfig(nl.NKIObject):
    """
    Configuration for quantization in output projection.

    Captures quantization parameters including scales, data types, and optimization flags.

    Args:
        is_enabled (bool): Whether quantization is enabled.
        input_scales (Optional[nl.NkiTensor]): Input quantization scales.
        weight_scales (Optional[nl.NkiTensor]): Weight quantization scales.
        quant_data_type (nl.DType | None): Quantized data type (e.g., nl.float8_e4m3).
        input_quantized (bool): Whether input is already quantized.
        input_data_type (nl.DType | None): Original input data type.
        weight_data_type (nl.DType | None): Original weight data type.
        use_double_row (bool): Whether to use double row matmul optimization.
        is_fp8_quantized (bool): Whether FP8 quantization is enabled.
        is_mxfp4_quantized (bool): Whether MX FP4 quantization is enabled.
        is_mxfp8_static_quantized: bool): Whether Static MX FP8 quantization is enabled
    Notes:
        - For STATIC quantization, both input_scales and weight_scales are required.
        - Double row optimization is enabled for STATIC quantization.
    """

    is_enabled: bool
    input_scales: nl.NkiTensor | None = None
    weight_scales: nl.NkiTensor | None = None
    quant_data_type: nl.DType | None = None
    input_quantized: bool = False
    input_data_type: nl.DType | None = None
    weight_data_type: nl.DType | None = None
    use_double_row: bool = False
    is_fp8_quantized: bool = False
    is_mxfp4_quantized: bool = False
    is_mxfp8_static_quantized: bool = False
    is_row_mxfp8_quantized: bool = False
    is_row_fp8_quantized: bool = False
    compact_weight_scales: bool = False


@dataclass
class PaddedTileInfo(nl.NKIObject):
    """
    D-tile info with padding support for MX quantization.

    nc_matmul_mx supports partition dim of 32, 64, 128 but not 96.
    When contraction_dim % 128 == 96, we pad to 128 by zero-filling.

    Args:
        tile_info (TiledDimInfo): Underlying tile info with padded dimensions.
        padding_size (int): Padding added to last tile (32 when needed, else 0).
    """

    tile_info: TiledDimInfo
    padding_size: int = 0

    def get_bounds(self, tile_idx: int) -> tuple[int, int]:
        """Returns (padded_size, actual_size) for the tile."""
        padded = self.tile_info.get_tile_bound(tile_idx)
        actual = padded - self.padding_size if tile_idx == self.tile_info.tile_count - 1 else padded
        return padded, actual

    def needs_padding(self, tile_idx: int) -> bool:
        """Returns True if this tile requires zero-padding."""
        return self.padding_size > 0 and tile_idx == self.tile_info.tile_count - 1

    def get_actual_dim_size(self) -> int:
        """Returns actual total dimension size (excludes padding)."""
        return self.tile_info.tiled_dim_size - self.padding_size


@dataclass
class TilingConfig(nl.NKIObject):
    """
    Tiling configuration for output projection CTE kernel.

    Contains dimension sizes, tiling parameters, and tile info objects for
    calculating actual tile sizes with boundary handling.

    Args:
        num_prgs (int): Number of logical cores (LNC).
        b_size (int): Batch size.
        n_size (int): Number of heads (after packing).
        d_size (int): Head dimension (after packing).
        s_size (int): Sequence length.
        h_size (int): Hidden dimension.
        h_sharded_size (int): Hidden dimension per shard.
        num_h_blocks_per_prg (int): Number of H blocks per program.
        group_size (int): Number of heads packed together (1 = no packing).
        s_tile (TiledDimInfo): Tile info for S dimension.
        h_tile (TiledDimInfo): Tile info for H dimension.
        d_tile (PaddedTileInfo): Tile info for D dimension with padding support.

    Notes:
        - n_size and d_size may differ from original due to head packing.
        - Last block may be smaller than block_size (handled by TiledDimInfo).
    """

    num_prgs: int
    b_size: int
    n_size: int
    d_size: int
    s_size: int
    h_size: int
    h_sharded_size: int
    num_h_blocks_per_prg: int
    group_size: int
    s_tile: TiledDimInfo
    h_tile: TiledDimInfo
    d_tile: PaddedTileInfo


def _get_dtype_size(dtype: nl.DType) -> int:
    """
    Return size in bytes for NKI dtype.

    Args:
        dtype: NKI data type.

    Returns:
        int: Size in bytes for the given dtype.
    """
    if dtype in (nl.float32, nl.float8_e4m3fn_x4):
        return 4
    if dtype in (nl.float16, nl.bfloat16, nl.float4_e2m1fn_x4):
        return 2
    if dtype in (nl.float8_e4m3, nl.float8_e4m3fn):
        return 1
    return 2


def _calculate_head_packing(n_size: int, d_size: int, partition_size: int) -> tuple[int, int, int]:
    """
    Optimize contraction dimension by folding N into D when D < partition_size,
    or folding D back into N when D > partition_size.

    Maximizes PE engine utilization by packing multiple heads into the partition dimension.
    When D exceeds partition_size, splits D across multiple virtual heads to bring it
    within hardware limits.

    Args:
        n_size (int): Number of heads.
        d_size (int): Head dimension size.
        partition_size (int): Hardware constraint (typically P_MAX=128).

    Returns:
        Tuple[int, int, int]: (new_n_size, new_d_size, group_size).

    Notes:
        - group_size indicates how many heads are packed together.
        - When D > partition_size, D is folded back into N by a fold_factor,
          and group_size is set to fold_factor to trigger attention reshape.
    """
    # When D > partition_size, fold D back into N to bring D within hardware limits.
    # Find the smallest fold_factor that evenly divides d_size and yields d_size/fold_factor <= partition_size.
    if d_size > partition_size:
        fold_factor = div_ceil(d_size, partition_size)
        while d_size % fold_factor != 0:
            fold_factor += 1
        n_size = n_size * fold_factor
        d_size = d_size // fold_factor
        kernel_assert(
            d_size <= partition_size,
            f"Failed to fold D={d_size * fold_factor} into N: d_size={d_size} still exceeds {partition_size}.",
        )
        return n_size, d_size, fold_factor

    group_size = n_size
    while (n_size % group_size) or (group_size * d_size) > partition_size:
        group_size -= 1
    kernel_assert(group_size > 0, f"group_size should be >= 1, got {group_size}.")

    new_n_size = n_size // group_size
    new_d_size = d_size * group_size
    return new_n_size, new_d_size, group_size


def _calculate_double_row_head_packing(
    n_size: int,
    d_size: int,
    h_size: int,
    is_fp8_quantized: bool,
) -> tuple[int, int, bool]:
    """
    Adjust N and D dimensions for double row matmul when N is odd.

    When using double row matmul with odd number of heads, splits head dimension
    to increase number of heads, making it even.

    Args:
        n_size (int): Number of heads.
        d_size (int): Head dimension size.
        h_size (int): Hidden dimension size.
        is_fp8_quantized (bool): Whether FP8 quantization is enabled.

    Returns:
        Tuple[int, int, bool]: (new_n_size, new_d_size, use_double_row).

    Notes:
        - Only applies for FP8 quantization.
        - If D is odd and N is odd, disables double row optimization.
    """
    use_double_row = is_fp8_quantized
    if is_fp8_quantized:
        # Double row matmul requires the weight free dimension (h_size / 2)
        # to be divisible by 16 for the BIR verifier access pattern constraint.
        if h_size % 32 != 0:
            use_double_row = False
        elif n_size % 2 != 0:
            if d_size % 2 == 0:
                n_size = n_size * 2
                d_size = d_size // 2
            else:
                use_double_row = False
    return n_size, d_size, use_double_row


def _calculate_h_block_size(
    n_size: int,
    d_size: int,
    h_sharded_size: int,
    weight_dtype: nl.DType,
    max_sbuf_bytes: int = _MAX_WEIGHT_SBUF_BYTES,
) -> tuple[int, int]:
    """
    Calculate H dimension tiling to fit weight tensors within SBUF budget.

    Weight tensor for a single h_block has shape [n_size][d_size, h_block_size].
    Total bytes = n_size * d_size * h_block_size * dtype_size.

    Args:
        n_size (int): Number of heads.
        d_size (int): Head dimension size.
        h_sharded_size (int): Size of H dimension for this shard.
        weight_dtype: Data type of weight tensor.
        max_sbuf_bytes (int): Maximum SBUF bytes allowed for weights.

    Returns:
        Tuple[int, int]: (h_block_size, num_h_blocks_per_prg).

    Notes:
        - h_block_size is aligned to F_MAX (512).
        - Last block may be smaller (handled by TiledDimInfo).
    """
    dtype_size = _get_dtype_size(weight_dtype)

    # Double row matmul requires the h_block_size (which becomes the stride for the
    # middle dimension in [d_size, 2, h_block_size] tensors) to be a multiple of 16.
    _H_ALIGNMENT = 16

    # If h_sharded_size fits in SBUF, use it directly (no blocking needed)
    aligned_h_sharded_size = (div_ceil(h_sharded_size, _H_ALIGNMENT)) * _H_ALIGNMENT
    full_sbuf_bytes = n_size * d_size * aligned_h_sharded_size * dtype_size
    if full_sbuf_bytes <= max_sbuf_bytes:
        return aligned_h_sharded_size, 1

    # Otherwise, calculate blocked size to fit within SBUF budget
    bytes_per_h_element = n_size * d_size * dtype_size
    max_h_block_size = max_sbuf_bytes // bytes_per_h_element
    max_h_block_size = (max_h_block_size // F_MAX) * F_MAX
    max_h_block_size = max(max_h_block_size, F_MAX)
    h_block_size = min(max_h_block_size, h_sharded_size)
    h_block_size = (h_block_size // F_MAX) * F_MAX
    h_block_size = max(h_block_size, F_MAX)
    num_h_blocks_per_prg = div_ceil(h_sharded_size, h_block_size)

    return h_block_size, num_h_blocks_per_prg


def build_tiling_config(
    b_size: int,
    n_size: int,
    d_size: int,
    s_size: int,
    h_size: int,
    n_prgs: int,
    quant_config: QuantizationConfig,
    weight_dtype: nl.DType = nl.bfloat16,
) -> TilingConfig:
    """
    Create TilingConfig with dimension sizes and tiling decisions.

    Handles head packing optimizations:
    1. Standard head packing: Folds N into D when D < P_MAX.
    2. Double row head packing: Adjusts N and D for FP8 to ensure N is even.

    Args:
        b_size (int): Batch size.
        n_size (int): Number of heads (original).
        d_size (int): Head dimension size (original).
        s_size (int): Sequence length.
        h_size (int): Hidden dimension size.
        n_prgs (int): Number of logical cores.
        quant_config (QuantizationConfig): Quantization configuration.
        weight_dtype: Data type of weight tensor.

    Returns:
        TilingConfig: Configuration with all tiling parameters.

    Notes:
        - n_size and d_size in config may differ from inputs due to head packing.
    """
    # Map the uint container label to its MX dtype so the SBUF byte-budget below sees
    # the true element width: _get_dtype_size has no uint32 case and would otherwise return 2.
    weight_dtype = _ALTERNATIVE_DTYPE_TO_MXFP.get(weight_dtype, weight_dtype)
    if (
        quant_config.is_mxfp4_quantized
        or quant_config.is_mxfp8_static_quantized
        or quant_config.is_row_mxfp8_quantized
        or quant_config.is_row_fp8_quantized
    ):
        group_size = 1
    else:
        n_size, d_size, group_size = _calculate_head_packing(n_size=n_size, d_size=d_size, partition_size=P_MAX)

    n_size, d_size, use_double_row = _calculate_double_row_head_packing(
        n_size=n_size,
        d_size=d_size,
        h_size=h_size,
        is_fp8_quantized=quant_config.is_fp8_quantized,
    )
    quant_config.use_double_row = use_double_row

    h_sharded_size = h_size // n_prgs
    h_block_size, num_h_blocks_per_prg = _calculate_h_block_size(
        n_size=n_size,
        d_size=d_size,
        h_sharded_size=h_sharded_size,
        weight_dtype=weight_dtype,
    )
    h_subtile_size = F_MAX

    d_tile = None
    if quant_config.is_mxfp4_quantized or quant_config.is_mxfp8_static_quantized or quant_config.is_row_mxfp8_quantized:
        """
        MX quantization D-tile padding logic.

        nc_matmul_mx supports partition dim of 32, 64, 128 but not 96.
        Pad to 128 when needed by zero-filling during load.

        contraction_dim represents the packed D dimension for nc_matmul_mx:
        - Pre-quantized: N * D_packed (d_size already divided by _q_width)
        - Online quant: N * D // _q_width (divide original D by _q_width)
        """
        if quant_config.input_quantized and quant_config.is_mxfp4_quantized:
            contraction_dim = n_size * d_size
        else:
            contraction_dim = n_size * d_size // _q_width
        padding_size = 32 if (contraction_dim % 128 == 96) else 0
        padded_dim = contraction_dim + padding_size

        h_subtile_size = F_MAX * 2
        d_tile = PaddedTileInfo(
            tile_info=TiledDimInfo.build(tiled_dim_size=padded_dim, tile_size=P_MAX),
            padding_size=padding_size,
        )

    s_tile = TiledDimInfo.build_with_subtiling(
        tiled_dim_size=s_size,
        tile_size=F_MAX,
        subtile_size=P_MAX,
    )

    h_tile = TiledDimInfo.build_with_subtiling(
        tiled_dim_size=h_sharded_size,
        tile_size=h_block_size,
        subtile_size=h_subtile_size,
    )

    return TilingConfig(
        num_prgs=n_prgs,
        b_size=b_size,
        n_size=n_size,
        d_size=d_size,
        s_size=s_size,
        h_size=h_size,
        h_sharded_size=h_sharded_size,
        num_h_blocks_per_prg=num_h_blocks_per_prg,
        group_size=group_size,
        s_tile=s_tile,
        h_tile=h_tile,
        d_tile=d_tile,
    )


def build_quantization_config(
    quantization_type: QuantizationType,
    input_scales: nl.NkiTensor | None,
    weight_scales: nl.NkiTensor | None,
    input_data_type: nl.DType | None,
    weight_data_type: nl.DType | None,
    dtype_mode: DtypeMode = DtypeMode.NON_OCP,
    compact_weight_scales: bool = False,
) -> QuantizationConfig:
    """
    Setup quantization configuration including scale loading and double row optimization.

    Args:
        quantization_type (QuantizationType): Type of quantization to use.
        input_scales (Optional[nl.NkiTensor]): Input quantization scales.
        weight_scales (Optional[nl.NkiTensor]): Weight quantization scales.
        input_data_type (nl.DType | None): Data type of input tensor.
        weight_data_type (nl.DType | None): Data type of weight tensor.
        dtype_mode (DtypeMode): Quantization dtype policy for STATIC/ROW.
            - ``DtypeMode.NON_OCP`` (default): ``nl.float8_e4m3`` (max=240).
            - ``DtypeMode.OCP``: ``nl.float8_e4m3fn`` (max=448). TRN3 only.
            - ``DtypeMode.AUTO``: ``nl.float8_e4m3fn`` on TRN3, else ``nl.float8_e4m3``.

    Returns:
        QuantizationConfig: Configuration with quantization parameters.

    Notes:
        - For STATIC quantization, both input_scales and weight_scales are required.
        - Double row optimization is enabled for STATIC quantization.
    """
    if quantization_type == QuantizationType.NONE:
        return QuantizationConfig(is_enabled=False)

    _fp8_e4m3_dtype = resolve_fp8_e4m3_dtype(dtype_mode)

    # Use the caller's concrete weight_data_type when available; resolve from
    # dtype_mode only for the opaque "float8e4" sentinel. Avoids EOCP001
    # mismatches when the caller passes nl.float8_e4m3 with dtype_mode=AUTO
    # on TRN3.
    if weight_data_type is not None and str(weight_data_type) == "float8e4":
        _resolved_e4m3_for_static_row = _fp8_e4m3_dtype
    elif weight_data_type in (nl.float8_e4m3, nl.float8_e4m3fn):
        _resolved_e4m3_for_static_row = weight_data_type
    else:
        _resolved_e4m3_for_static_row = _fp8_e4m3_dtype

    quant_data_type = None
    is_fp8_quantized = False
    is_mxfp4_quantized = False
    is_mxfp8_static_quantized = False
    is_row_mxfp8_quantized = False
    is_row_fp8_quantized = False
    input_quantized = False

    if quantization_type == QuantizationType.STATIC:
        quant_data_type = _resolved_e4m3_for_static_row
        is_fp8_quantized = True
    elif quantization_type == QuantizationType.MX:
        # Map the uint container label to the packed MX dtype so the fp8-vs-fp4 decision below
        # picks the right quant_data_type (which then drives the SBUF/PSUM allocations).
        packed_weight_dtype = _ALTERNATIVE_DTYPE_TO_MXFP.get(weight_data_type, weight_data_type)
        # block-128 compact scales pair with FP8 weights
        if compact_weight_scales or packed_weight_dtype == nl.float8_e4m3fn_x4:
            quant_data_type = nl.float8_e4m3fn_x4
        else:
            quant_data_type = nl.float4_e2m1fn_x4
        is_mxfp4_quantized = True
        # Pre-quantized MX input uses packed format (float8_e4m3fn_x4 or float4_e2m1fn_x4)
        packed_dtypes = (nl.float8_e4m3fn_x4, nl.float4_e2m1fn_x4)
        if input_data_type in packed_dtypes:
            input_quantized = True
    elif quantization_type == QuantizationType.STATIC_MX:
        quant_data_type = nl.float8_e4m3fn_x4
        is_mxfp8_static_quantized = True
    elif quantization_type == QuantizationType.ROW_MX:
        quant_data_type = nl.float8_e4m3fn_x4
        is_row_mxfp8_quantized = True
    elif (
        quantization_type == QuantizationType.ROW
    ):  # pragma: no branch - exhaustive: NONE returns early above; STATIC/MX/STATIC_MX/ROW_MX/ROW cover all remaining enum values, so ROW is always true when reached
        quant_data_type = _resolved_e4m3_for_static_row
        is_row_fp8_quantized = True

    return QuantizationConfig(
        is_enabled=True,
        input_scales=input_scales,
        weight_scales=weight_scales,
        quant_data_type=quant_data_type,
        input_quantized=input_quantized,
        input_data_type=input_data_type,
        weight_data_type=weight_data_type,
        use_double_row=False,
        is_fp8_quantized=is_fp8_quantized,
        is_mxfp4_quantized=is_mxfp4_quantized,
        is_mxfp8_static_quantized=is_mxfp8_static_quantized,
        is_row_mxfp8_quantized=is_row_mxfp8_quantized,
        is_row_fp8_quantized=is_row_fp8_quantized,
        compact_weight_scales=compact_weight_scales,
    )


def resolve_attention_layout(
    attention_layout: OProjAttentionLayout | None,
    quantization_type: QuantizationType,
) -> OProjAttentionLayout:
    """
    Resolve the attention layout, asserting that this quantization path supports it.

    Support by path:
        - ``QuantizationType.NONE``: every layout. BNdS loads D straight onto
          partitions; BSNd and BNSd absorb the transpose via ``nisa.dma_transpose`` on
          load, so the attention kernel need not emit a PE-transposed output.
        - ``QuantizationType.ROW``: BSNd only. It quantizes per token, so it loads S
          onto partitions and transposes on the PE after quantizing.
        - Every other quantized path: BNdS only.

    Args:
        attention_layout (Optional[OProjAttentionLayout]): Declared layout of
            ``attention``, or None to take the layout implied by ``quantization_type``.
        quantization_type (QuantizationType): Quantization type of this projection.

    Returns:
        OProjAttentionLayout: The layout the kernel will read ``attention`` as.

    Raises:
        AssertionError: If ``quantization_type`` does not support ``attention_layout``.
    """
    if quantization_type == QuantizationType.ROW:
        implied_layout = OProjAttentionLayout.BSNd
    else:
        implied_layout = OProjAttentionLayout.BNdS

    if attention_layout == None:
        return implied_layout

    if quantization_type == QuantizationType.NONE:
        # The float path is the only one that implements every layout.
        return attention_layout

    kernel_assert(
        attention_layout == implied_layout,
        f"quantization_type={quantization_type} only supports attention_layout={implied_layout}, "
        f"got {attention_layout}. Pass attention_layout=None to take the supported layout.",
    )
    return attention_layout


def unpack_attention_shape(
    attention: nl.NkiTensor,
    attention_layout: OProjAttentionLayout,
) -> tuple[int, int, int, int]:
    """
    Unpack attention's dimensions in the order the declared layout says they appear.

    Args:
        attention (nl.NkiTensor): Attention tensor in HBM.
        attention_layout (OProjAttentionLayout): Declared layout of ``attention``.

    Returns:
        Tuple[int, int, int, int]: (b_size, n_size, d_size, s_size), in that
        order regardless of layout.

    Raises:
        AssertionError: If ``attention`` is not 4-D.
    """
    kernel_assert(
        len(attention.shape) == 4,
        f"attention_layout={attention_layout} requires a 4D attention tensor, "
        f"got {len(attention.shape)}D with shape {attention.shape}.",
    )
    if attention_layout == OProjAttentionLayout.BSNd:
        b_size, s_size, n_size, d_size = attention.shape
    elif attention_layout == OProjAttentionLayout.BNSd:
        b_size, n_size, s_size, d_size = attention.shape
    else:
        b_size, n_size, d_size, s_size = attention.shape
    return b_size, n_size, d_size, s_size


def validate_output_projection_inputs(
    b_size: int,
    n_size: int,
    d_size: int,
    s_size: int,
    h_size: int,
    n_prgs: int,
    attention_dtype: nl.DType,
    weight_dtype: nl.DType,
    quantization_type: QuantizationType = QuantizationType.NONE,
    input_scales: nl.NkiTensor | None = None,
    weight_scales: nl.NkiTensor | None = None,
    compact_weight_scales: bool = False,
) -> None:
    """
    Validate input parameters for output projection CTE kernel.

    Checks dimension sizes, data types, and sharding constraints.

    Args:
        b_size (int): Batch size.
        n_size (int): Number of heads.
        d_size (int): Head dimension size.
        s_size (int): Sequence length.
        h_size (int): Hidden dimension size.
        n_prgs (int): Number of logical cores (LNC).
        attention_dtype: Data type of attention tensor.
        weight_dtype: Data type of weight tensor.
        quantization_type (QuantizationType): Type of quantization.
        input_scales (Optional[nl.NkiTensor]): Input quantization scales.
        weight_scales (Optional[nl.NkiTensor]): Weight quantization scales.

    Raises:
        AssertionError: If any validation check fails.

    Notes:
        - MAX_VALIDATED_B_TIMES_S_SIZE: 131072
        - MAX_VALIDATED_H_SIZE: 20705
        - MAX_VALIDATED_N_SIZE: 17
    """
    kernel_assert(
        b_size * s_size <= _MAX_VALIDATED_B_TIMES_S_SIZE,
        f"Product B * S must not exceed {_MAX_VALIDATED_B_TIMES_S_SIZE}. "
        f"Got B={b_size}, S={s_size}, B*S={b_size * s_size}",
    )

    # For non-MX paths, d_size > P_MAX is handled by folding D back into N in _calculate_head_packing.
    # MX paths handle d>128 via their own d_tile logic.
    # ROW quantization uses [B, S, N, D] layout and skips head packing, so d must be <= P_MAX.
    if quantization_type == QuantizationType.ROW:
        kernel_assert(
            d_size <= P_MAX,
            f"Head dimension D={d_size} exceeds {P_MAX}, which is not yet supported for ROW quantization.",
        )
    else:
        kernel_assert(
            d_size <= P_MAX or d_size % 2 == 0,
            f"Head dimension D={d_size} exceeds {P_MAX} and is odd, which is not supported. "
            f"Please pad D to an even value (e.g., {d_size + 1}).",
        )

    if quantization_type == QuantizationType.MX:
        n_d = n_size * d_size
        packed_dtypes = (nl.float8_e4m3fn_x4, nl.float4_e2m1fn_x4)
        kernel_assert(
            weight_dtype in packed_dtypes + tuple(_ALTERNATIVE_DTYPE_TO_MXFP),
            f"Weight type={weight_dtype} is not supported for MX quantization",
        )
        packed_weight_dtype = _ALTERNATIVE_DTYPE_TO_MXFP.get(weight_dtype, weight_dtype)
        if compact_weight_scales:
            kernel_assert(
                packed_weight_dtype == nl.float8_e4m3fn_x4,
                f"Weight type={weight_dtype} is not supported for MX quantization with compact_weight_scales. "
                f"compact scales pair with float8_e4m3fn_x4 weights.",
            )
        if attention_dtype not in packed_dtypes:
            kernel_assert(n_d >= P_MAX, f"N*D={n_d} must be >= {P_MAX} for MX quantization")
            kernel_assert(n_d % P_MAX == 0, f"N*D={n_d} must be a multiple of {P_MAX} for MX quantization")
        else:
            kernel_assert(
                n_d >= P_MAX // _q_width,
                f"N*D={n_d} must be >= {P_MAX // _q_width} for MX quantization when input is quantized",
            )
            kernel_assert(
                n_d % (P_MAX // _q_width) == 0,
                f"N*D={n_d} must be a multiple of {P_MAX // _q_width} for MX quantization",
            )

    if quantization_type == QuantizationType.STATIC_MX:
        n_d = n_size * d_size
        kernel_assert(
            weight_dtype == nl.float8_e4m3fn,
            f"Weight type={weight_dtype} is not supported for STATIC_MX quantization, expected float8_e4m3fn_x4",
        )
        kernel_assert(n_d >= P_MAX, f"N*D={n_d} must be >= {P_MAX} for STATIC_MX quantization")
        kernel_assert(n_d % P_MAX == 0, f"N*D={n_d} must be a multiple of {P_MAX} for STATIC_MX quantization")

    if quantization_type == QuantizationType.ROW_MX:
        n_d = n_size * d_size
        kernel_assert(
            weight_dtype == nl.float8_e4m3fn,
            f"Weight type={weight_dtype} is not supported for ROW_MX quantization, expected float8_e4m3fn",
        )
        kernel_assert(n_d >= P_MAX, f"N*D={n_d} must be >= {P_MAX} for ROW_MX quantization")
        kernel_assert(n_d % P_MAX == 0, f"N*D={n_d} must be a multiple of {P_MAX} for ROW_MX quantization")

    if quantization_type == QuantizationType.ROW:
        kernel_assert(
            weight_dtype in (nl.float8_e4m3, nl.float8_e4m3fn),
            f"Weight type={weight_dtype} is not supported for ROW quantization, "
            f"expected nl.float8_e4m3 or nl.float8_e4m3fn",
        )

    kernel_assert(
        h_size <= _MAX_VALIDATED_H_SIZE,
        f"Hidden dimension H must not exceed {_MAX_VALIDATED_H_SIZE}. Got H={h_size}",
    )

    kernel_assert(
        n_size <= _MAX_VALIDATED_N_SIZE or quantization_type.is_mx(),
        f"Number of heads N must not exceed {_MAX_VALIDATED_N_SIZE}. Got N={n_size}",
    )

    kernel_assert(
        h_size % n_prgs == 0,
        f"Hidden dimension H must be divisible by LNC. Got H={h_size}, LNC={n_prgs}, H % LNC = {h_size % n_prgs}",
    )

    # Scale validation for quantization types
    if quantization_type in (QuantizationType.STATIC, QuantizationType.STATIC_MX):
        kernel_assert(
            input_scales != None,
            f"input_scales is required for {quantization_type.name} quantization",
        )
        kernel_assert(
            weight_scales != None,
            f"weight_scales is required for {quantization_type.name} quantization",
        )
        kernel_assert(
            input_scales.shape == (P_MAX, 1),
            f"input_scales shape must be ({P_MAX}, 1) for {quantization_type.name} quantization. Got {input_scales.shape}",
        )
        kernel_assert(
            weight_scales.shape == (P_MAX, 1),
            f"weight_scales shape must be ({P_MAX}, 1) for {quantization_type.name} quantization. Got {weight_scales.shape}",
        )

    if quantization_type == QuantizationType.MX:
        kernel_assert(
            weight_scales != None,
            "weight_scales is required for MX quantization",
        )
        n_d = n_size * d_size
        packed_dtypes = (nl.float8_e4m3fn_x4, nl.float4_e2m1fn_x4)
        if compact_weight_scales:
            # block-128 compact format: one uint8 scale per 128x128
            # weight block. Used with on-device quantization of bf16 input.
            COMPACT_SCALE_BLOCK = 128
            kernel_assert(
                n_d % COMPACT_SCALE_BLOCK == 0,
                f"N*D={n_d} must be a multiple of {COMPACT_SCALE_BLOCK} for compact MX weight scales.",
            )
            kernel_assert(
                h_size % COMPACT_SCALE_BLOCK == 0,
                f"H={h_size} must be a multiple of {COMPACT_SCALE_BLOCK} for compact MX weight scales.",
            )
            kernel_assert(
                weight_scales.shape == (n_d // COMPACT_SCALE_BLOCK, h_size // COMPACT_SCALE_BLOCK),
                f"weight_scales shape must be ({n_d // COMPACT_SCALE_BLOCK}, {h_size // COMPACT_SCALE_BLOCK}) for compact MX "
                f"quantization. Got {weight_scales.shape}",
            )
        elif attention_dtype not in packed_dtypes:
            # Online quantization: input_scales not needed (computed on device)
            kernel_assert(
                weight_scales.shape == (n_d // (_q_height * _q_width), h_size),
                f"weight_scales shape must be ({n_d // (_q_height * _q_width)}, {h_size}) for MX quantization. Got {weight_scales.shape}",
            )
        else:
            # Pre-quantized: input_scales required
            kernel_assert(
                input_scales != None,
                "input_scales is required for MX quantization with pre-quantized input",
            )
            kernel_assert(
                input_scales.shape == (b_size, n_d // _q_height, s_size),
                f"input_scales shape must be ({b_size}, {n_d // _q_height}, {s_size}) for MX quantization. Got {input_scales.shape}",
            )
            kernel_assert(
                weight_scales.shape == (n_d // _q_height, h_size),
                f"weight_scales shape must be ({n_d // _q_height}, {h_size}) for MX quantization. Got {weight_scales.shape}",
            )

    if quantization_type == QuantizationType.ROW_MX:
        kernel_assert(
            weight_scales != None,
            "weight_scales is required for ROW_MX quantization",
        )
        kernel_assert(
            weight_scales.shape == (P_MAX, h_size),
            f"weight_scales shape must be ({P_MAX}, {h_size}) for ROW_MX quantization. Got {weight_scales.shape}",
        )

    if quantization_type == QuantizationType.ROW:
        kernel_assert(
            weight_scales != None,
            "weight_scales is required for ROW quantization",
        )
        kernel_assert(
            weight_scales.shape == (P_MAX, h_size),
            f"weight_scales shape must be ({P_MAX}, {h_size}) for ROW quantization. Got {weight_scales.shape}",
        )
