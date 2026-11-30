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

"""Parameter dataclasses, supported-dtype definitions, and argument validation for the MLP kernel."""

from dataclasses import dataclass

import nki.isa as nisa
import nki.language as nl

from ..lora.lora_parameters import LoRAParameters

# common utils
from ..utils.common_types import (
    ActFnType,
    ComputationMode,
    DtypeMode,
    ExpertAffinityScaleMode,
    MLPGateUpWeightLayout,
    MoEAllToAllVStrategy,
    NormType,
    QuantizationType,
)
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil, is_rms_normalization, normalization_uses_weights, resolve_dtype_to_nki

SUPPORTED_DTYPES = [
    nl.bfloat16,
    nl.float16,
    nl.float32,
    nl.float8_e4m3,
    'float8e4',
    nl.float8_e4m3fn,
    # TODO: Remove x4 dtypes from SUPPORTED_DTYPES. These should be internal.
    nl.float4_e2m1fn_x4,
    nl.float8_e4m3fn_x4,
    nl.float8_e5m2_x4,
    nl.uint32,
]
SUPPORTED_QUANT_TYPES = [
    QuantizationType.NONE,
    QuantizationType.STATIC,
    QuantizationType.ROW,
    QuantizationType.MX,
    QuantizationType.STATIC_MX,
    QuantizationType.ROW_MX,
]


def get_T_from_hidden_input(hidden_input: nl.NkiTensor, hidden_input_scale: nl.NkiTensor | None = None) -> int:
    """
    Extract T (number of tokens) from hidden_input tensor based on its layout.

    Args:
        hidden_input: Input tensor with shape depending on buffer type:
            - SBUF with scale: [H0, H/512, T] (MXFP all-expert quantized)
            - SBUF without scale: [H0, T, H1]
            - HBM 3D: [B, S, H] -> T = B * S
            - HBM 2D: [T, H]
        hidden_input_scale: Scale tensor, indicates MXFP quantized input if present

    Returns:
        T: Number of tokens
    """
    if hidden_input.buffer == nl.sbuf:
        if hidden_input_scale != None:
            return hidden_input.shape[2]
        else:
            return hidden_input.shape[1]
    elif len(hidden_input.shape) == 3:
        return hidden_input.shape[0] * hidden_input.shape[1]
    else:
        return hidden_input.shape[0]


# Threshold currently set to 96 based on existing tuning; subject to future refinement.
TKG_BS_SEQLEN_THRESHOLD = 96

BS_TILE_SIZE = 128

# MX quantization constants
_P_MAX = nl.tile_size.pmax  # Partition dimension size
_Q_WIDTH = 4  # Quantization width (elements per quantization group on free dimension)
_Q_HEIGHT = 8  # Quantization height (elements per quantization group on partition dimension)
_Q_GROUP_ELEMENTS = _Q_HEIGHT * _Q_WIDTH  # Elements in one quantization group


#
#
# ****************************
# Quantization params and method
# ****************************
#
@dataclass
class MLPQuantizationParameters(nl.NKIObject):
    quantization_type: QuantizationType
    gate_w_scale: nl.NkiTensor | None
    up_w_scale: nl.NkiTensor | None
    down_w_scale: nl.NkiTensor | None
    gate_up_in_scale: nl.NkiTensor | None
    down_in_scale: nl.NkiTensor | None
    clipping_bound: float
    mx_dummy_scale_hbm: nl.NkiTensor | None
    use_folded_mx_scales: bool

    def __init__(
        self,
        quantization_type: QuantizationType,
        gate_w_scale: nl.NkiTensor | None,
        up_w_scale: nl.NkiTensor | None,
        down_w_scale: nl.NkiTensor | None,
        gate_up_in_scale: nl.NkiTensor | None,
        down_in_scale: nl.NkiTensor | None,
        clipping_bound: float,
        mx_dummy_scale_hbm: nl.NkiTensor | None = None,
        use_folded_mx_scales: bool = False,
    ):
        self.quantization_type = quantization_type
        self.gate_w_scale = gate_w_scale
        self.up_w_scale = up_w_scale
        self.down_w_scale = down_w_scale
        self.gate_up_in_scale = gate_up_in_scale
        self.down_in_scale = down_in_scale
        self.clipping_bound = clipping_bound
        self.mx_dummy_scale_hbm = mx_dummy_scale_hbm
        self.use_folded_mx_scales = use_folded_mx_scales

    def _validate_dtype(self):
        kernel_assert(
            self.quantization_type == QuantizationType.NONE
            or self.quantization_type == QuantizationType.ROW
            or self.quantization_type == QuantizationType.STATIC
            or self.quantization_type == QuantizationType.MX
            or self.quantization_type == QuantizationType.STATIC_MX
            or self.quantization_type == QuantizationType.ROW_MX,
            f"Unsupported quantization_type: got {self.quantization_type},"
            f"expected one of the values:{SUPPORTED_QUANT_TYPES}.",
        )

        if self.quantization_type in (
            QuantizationType.ROW,
            QuantizationType.STATIC,
            QuantizationType.STATIC_MX,
            QuantizationType.ROW_MX,
        ):
            kernel_assert(
                self.gate_w_scale != None and resolve_dtype_to_nki(self.gate_w_scale.dtype) == nl.float32,
                f"Unsupported gate_w_scale dtype: got {self.gate_w_scale.dtype}, expected nl.float32.",
            )

            kernel_assert(
                self.up_w_scale != None and resolve_dtype_to_nki(self.up_w_scale.dtype) == nl.float32,
                f"Unsupported up_w_scale dtype: got {self.up_w_scale.dtype}, expected nl.float32.",
            )

            kernel_assert(
                self.down_w_scale != None and resolve_dtype_to_nki(self.down_w_scale.dtype) == nl.float32,
                f"Unsupported down_w_scale dtype: got {self.down_w_scale.dtype}, expected nl.float32.",
            )

        if self.quantization_type == QuantizationType.STATIC or self.quantization_type == QuantizationType.STATIC_MX:
            kernel_assert(
                self.gate_up_in_scale != None and resolve_dtype_to_nki(self.gate_up_in_scale.dtype) == nl.float32,
                f"Unsupported gate_up_in_scale dtype: got {self.gate_up_in_scale.dtype}, expected nl.float32.",
            )

            kernel_assert(
                self.down_in_scale != None and resolve_dtype_to_nki(self.down_in_scale.dtype) == nl.float32,
                f"Unsupported down_in_scale dtype: got {self.down_in_scale.dtype}, expected nl.float32.",
            )

        # ROW_MX: no gate_up_in_scale/down_in_scale needed (computed dynamically at runtime)

        if self.quantization_type == QuantizationType.MX:
            kernel_assert(
                self.gate_w_scale != None and resolve_dtype_to_nki(self.gate_w_scale.dtype) == nl.uint8,
                f"Unsupported gate_w_scale dtype: got {self.gate_w_scale.dtype}, expected nl.uint8.",
            )

            kernel_assert(
                self.up_w_scale != None and resolve_dtype_to_nki(self.up_w_scale.dtype) == nl.uint8,
                f"Unsupported up_w_scale dtype: got {self.up_w_scale.dtype}, expected nl.uint8.",
            )

            kernel_assert(
                self.down_w_scale != None and resolve_dtype_to_nki(self.down_w_scale.dtype) == nl.uint8,
                f"Unsupported down_w_scale dtype: got {self.down_w_scale.dtype}, expected nl.uint8.",
            )

        if self.use_folded_mx_scales:
            kernel_assert(
                self.quantization_type == QuantizationType.MX,
                f"use_folded_mx_scales is only supported for QuantizationType.MX, got {self.quantization_type}.",
            )

    def _validate_shapes(self, params: "MLPParameters"):
        # Use already-derived dimensions (handles 4D/6D MX layouts correctly).
        H = params.hidden_size
        I = params.intermediate_size
        if self.quantization_type == QuantizationType.STATIC or self.quantization_type == QuantizationType.STATIC_MX:
            kernel_assert(
                self.gate_up_in_scale != None and self.gate_up_in_scale.shape == (128, 1),
                f"Unsupported gate_up_in_scale shape: got {self.gate_up_in_scale.shape}, expected (128, 1).",
            )
            kernel_assert(
                self.down_in_scale != None and self.down_in_scale.shape == (128, 1),
                f"Unsupported down_in_scale shape: got {self.down_in_scale.shape}, expected (128, 1).",
            )
            kernel_assert(
                self.gate_w_scale == None or self.gate_w_scale.shape == (128, 1),
                f"Unsupported gate_w_scale shape: got {self.gate_w_scale.shape}, expected (128, 1).",
            )
            kernel_assert(
                self.up_w_scale == None or self.up_w_scale.shape == (128, 1),
                f"Unsupported up_w_scale shape: got {self.up_w_scale.shape}, expected (128, 1).",
            )
            kernel_assert(
                self.down_w_scale == None or self.down_w_scale.shape == (128, 1),
                f"Unsupported down_w_scale shape: got {self.down_w_scale.shape}, expected (128, 1).",
            )
        elif self.quantization_type == QuantizationType.ROW:
            kernel_assert(
                self.gate_w_scale == None or self.gate_w_scale.shape == (128, I),
                f"Unsupported gate_w_scale shape: got {self.gate_w_scale.shape}, expected (128, {I}).",
            )
            kernel_assert(
                self.up_w_scale == None or self.up_w_scale.shape == (128, I),
                f"Unsupported up_w_scale shape: got {self.up_w_scale.shape}, expected (128, {I}).",
            )
            kernel_assert(
                self.down_w_scale == None or self.down_w_scale.shape == (128, H),
                f"Unsupported down_w_scale shape: got {self.down_w_scale.shape}, expected (128, {H}).",
            )
        elif self.quantization_type == QuantizationType.ROW_MX:
            # ROW_MX: weights use per-row scaling.
            # Logical scale: gate/up [1, I] broadcast to [_P_MAX, I], down [1, H] broadcast to [_P_MAX, H].
            # Physical (pre-shuffled to match MX output layout):
            #   gate/up: [_P_MAX, n_I512 * _Q_WIDTH] where n_I512 = ceil(I / (_P_MAX * _Q_WIDTH))
            #   down:    [_P_MAX, H // _P_MAX]
            n_I512 = div_ceil(I, _P_MAX * _Q_WIDTH)
            # TODO: Align these two scale layouts
            if is_mlp_tkg(params):
                expected_gate_up_cols = n_I512 * _Q_WIDTH
                expected_down_cols = H // _P_MAX
                kernel_assert(
                    self.gate_w_scale == None or self.gate_w_scale.shape == (_P_MAX, expected_gate_up_cols),
                    f"Unsupported gate_w_scale shape: got {self.gate_w_scale.shape}, expected ({_P_MAX}, {expected_gate_up_cols}).",
                )
                kernel_assert(
                    self.up_w_scale == None or self.up_w_scale.shape == (_P_MAX, expected_gate_up_cols),
                    f"Unsupported up_w_scale shape: got {self.up_w_scale.shape}, expected ({_P_MAX}, {expected_gate_up_cols}).",
                )
                kernel_assert(
                    self.down_w_scale == None or self.down_w_scale.shape == (_P_MAX, expected_down_cols),
                    f"Unsupported down_w_scale shape: got {self.down_w_scale.shape}, expected ({_P_MAX}, {expected_down_cols}).",
                )
            else:
                kernel_assert(
                    self.gate_w_scale == None or self.gate_w_scale.shape == (_P_MAX, n_I512, _Q_WIDTH),
                    f"Unsupported gate_w_scale shape: got {self.gate_w_scale.shape}, expected ({_P_MAX}, {n_I512}, {_Q_WIDTH}).",
                )
                kernel_assert(
                    self.up_w_scale == None or self.up_w_scale.shape == (_P_MAX, n_I512, _Q_WIDTH),
                    f"Unsupported up_w_scale shape: got {self.up_w_scale.shape}, expected ({_P_MAX}, {n_I512}, {_Q_WIDTH}).",
                )
                kernel_assert(
                    self.down_w_scale == None or self.down_w_scale.shape == (_P_MAX, H),
                    f"Unsupported down_w_scale shape: got {self.down_w_scale.shape}, expected ({_P_MAX}, {H}).",
                )

    def is_quant(self):
        return self.quantization_type != QuantizationType.NONE

    def is_quant_static(self):
        return self.quantization_type == QuantizationType.STATIC

    def is_quant_row(self):
        return self.quantization_type == QuantizationType.ROW

    def is_quant_mx(self):
        return self.quantization_type == QuantizationType.MX

    def is_quant_static_mx(self):
        return self.quantization_type == QuantizationType.STATIC_MX

    def is_quant_row_mx(self):
        return self.quantization_type == QuantizationType.ROW_MX

    def is_logical_quant_row(self):
        return self.quantization_type.is_logical_row()

    def is_logical_quant_static(self):
        return self.quantization_type.is_logical_static()

    def is_dtype_mx(self):
        return self.quantization_type.is_mx()

    def has_clipping_bound(self):
        return self.clipping_bound > 0.0


#
#
# ****************************
# Fused add params and methods
# ****************************
#


@dataclass
class MLPFusedAddParameters(nl.NKIObject):
    fused_add_tensor: nl.NkiTensor | None
    store_fused_add_result: bool

    def __init__(self, fused_add_tensor: nl.NkiTensor | None, store_fused_add_result: bool):
        self.fused_add_tensor = fused_add_tensor if fused_add_tensor != None else None
        self.store_fused_add_result = store_fused_add_result

    def _validate_dtype(self):
        if self.fused_add_tensor != None:
            kernel_assert(
                resolve_dtype_to_nki(self.fused_add_tensor.dtype) in SUPPORTED_DTYPES,
                f"Unsupported fused_add_tensor dtype: got {self.fused_add_tensor.dtype}, "
                f"expected one of {SUPPORTED_DTYPES}.",
            )


#
# ********************************
# Normalization params and methods
# ********************************
#


@dataclass
class MLPNormalizationParameters(nl.NKIObject):
    normalization_type: NormType
    normalization_weights_tensor: nl.NkiTensor | None
    normalization_bias_tensor: nl.NkiTensor | None

    def __init__(
        self,
        normalization_type: NormType,
        normalization_weights_tensor: nl.NkiTensor | None,
        normalization_bias_tensor: nl.NkiTensor | None,
    ):
        if normalization_type == NormType.NO_NORM:
            self.normalization_type = NormType.NO_NORM
            self.normalization_weights_tensor = None
            self.normalization_bias_tensor = None
        else:
            self.normalization_type = normalization_type
            self.normalization_weights_tensor = normalization_weights_tensor
            self.normalization_bias_tensor = normalization_bias_tensor

    def _validate_dtype(self):
        if self.normalization_weights_tensor != None:
            kernel_assert(
                resolve_dtype_to_nki(self.normalization_weights_tensor.dtype) in SUPPORTED_DTYPES,
                f"Unsupported normalization_weights_tensor dtype: got {self.normalization_weights_tensor.dtype}, "
                f"expected one of {SUPPORTED_DTYPES}.",
            )
        if self.normalization_bias_tensor != None:
            kernel_assert(
                resolve_dtype_to_nki(self.normalization_bias_tensor.dtype) in SUPPORTED_DTYPES,
                f"Unsupported normalization_bias_tensor dtype: got {self.normalization_bias_tensor.dtype}, "
                f"expected one of {SUPPORTED_DTYPES}.",
            )


@dataclass
class MLPExpertParameters(nl.NKIObject):
    expert_affinities: nl.NkiTensor
    expert_index: nl.NkiTensor
    expert_affinities_eager: nl.NkiTensor | None
    expert_affinities_scaling_mode: ExpertAffinityScaleMode = ExpertAffinityScaleMode.NO_SCALE
    is_all_expert_dynamic: bool = False
    all_to_all_v_strategy: MoEAllToAllVStrategy = MoEAllToAllVStrategy.DISABLED
    block_size: int | None = None


#
# ***********************
# Bias params and methods
# ***********************
#


@dataclass
class MLPBiasParameters(nl.NKIObject):
    gate_proj_bias_tensor: nl.NkiTensor | None
    up_proj_bias_tensor: nl.NkiTensor | None
    down_proj_bias_tensor: nl.NkiTensor | None

    def __init__(
        self,
        gate_proj_bias_tensor: nl.NkiTensor | None,
        up_proj_bias_tensor: nl.NkiTensor | None,
        down_proj_bias_tensor: nl.NkiTensor | None,
    ):
        self.gate_proj_bias_tensor = gate_proj_bias_tensor
        self.up_proj_bias_tensor = up_proj_bias_tensor
        self.down_proj_bias_tensor = down_proj_bias_tensor

    def _validate_dtype(self):
        if self.gate_proj_bias_tensor != None:
            kernel_assert(
                resolve_dtype_to_nki(self.gate_proj_bias_tensor.dtype) in SUPPORTED_DTYPES,
                f"Unsupported gate_proj_bias_tensor dtype: got {self.gate_proj_bias_tensor.dtype}, "
                f"expected one of {SUPPORTED_DTYPES}.",
            )
        if self.up_proj_bias_tensor != None:
            kernel_assert(
                resolve_dtype_to_nki(self.up_proj_bias_tensor.dtype) in SUPPORTED_DTYPES,
                f"Unsupported up_proj_bias_tensor dtype: got {self.up_proj_bias_tensor.dtype}, "
                f"expected one of {SUPPORTED_DTYPES}.",
            )
        if self.down_proj_bias_tensor != None:
            kernel_assert(
                resolve_dtype_to_nki(self.down_proj_bias_tensor.dtype) in SUPPORTED_DTYPES,
                f"Unsupported down_proj_bias_tensor dtype: got {self.down_proj_bias_tensor.dtype}, "
                f"expected one of {SUPPORTED_DTYPES}.",
            )


#
# ***********************
# MLP params and methods
# ***********************
#


@dataclass
class MLPParameters(nl.NKIObject):
    hidden_tensor: nl.NkiTensor
    gate_proj_weights_tensor: nl.NkiTensor
    up_proj_weights_tensor: nl.NkiTensor
    down_proj_weights_tensor: nl.NkiTensor
    activation_fn: ActFnType
    output_dtype: nl.DType | None
    fused_add_params: MLPFusedAddParameters | None
    norm_params: MLPNormalizationParameters | None
    bias_params: MLPBiasParameters | None
    quant_params: MLPQuantizationParameters | None
    lora_params: LoRAParameters | None
    expert_params: MLPExpertParameters | None
    eps: float
    batch_size: int
    sequence_len: int
    hidden_size: int
    intermediate_size: int
    input_in_sbuf: bool
    hidden_input_scale: nl.NkiTensor | None
    input_dequant_scale: nl.NkiTensor | None
    store_output_in_sbuf: bool
    skip_gate_proj: bool
    use_tkg_gate_up_proj_column_tiling: bool
    use_tkg_down_proj_column_tiling: bool
    use_tkg_down_proj_optimized_layout: bool
    use_contiguous_x4_gate_up: bool
    shard_on_h_disabled: bool
    gate_clamp_lower_limit: float | None
    gate_clamp_upper_limit: float | None
    up_clamp_lower_limit: float | None
    up_clamp_upper_limit: float | None
    transposed_in: bool
    transposed_out: bool
    # Explicit FP8 E4M3 dtype selection for TKG STATIC/ROW weight tiles.
    #   NON_OCP (default) → nl.float8_e4m3 (max=240)
    #   OCP               → nl.float8_e4m3fn (max=448)
    #   AUTO              → resolve_dtype_to_nki('float8_e4m3fn'), OCP when supported
    dtype_mode: DtypeMode
    gate_up_w_layout: MLPGateUpWeightLayout

    def __init__(
        self,
        hidden_tensor: nl.NkiTensor,
        gate_proj_weights_tensor: nl.NkiTensor,
        up_proj_weights_tensor: nl.NkiTensor,
        down_proj_weights_tensor: nl.NkiTensor,
        normalization_weights_tensor: nl.NkiTensor | None = None,
        gate_proj_bias_tensor: nl.NkiTensor | None = None,
        up_proj_bias_tensor: nl.NkiTensor | None = None,
        down_proj_bias_tensor: nl.NkiTensor | None = None,
        normalization_bias_tensor: nl.NkiTensor | None = None,
        fused_add_tensor: nl.NkiTensor | None = None,
        store_fused_add_result: bool = False,
        activation_fn: ActFnType = ActFnType.SiLU,
        normalization_type: NormType = NormType.NO_NORM,
        quantization_type: QuantizationType = QuantizationType.NONE,
        gate_w_scale: nl.NkiTensor | None = None,
        up_w_scale: nl.NkiTensor | None = None,
        down_w_scale: nl.NkiTensor | None = None,
        gate_up_in_scale: nl.NkiTensor | None = None,
        down_in_scale: nl.NkiTensor | None = None,
        quant_clipping_bound: float = 0.0,
        output_dtype: nl.DType | None = None,
        store_output_in_sbuf: bool = False,
        eps: float = 1e-6,
        skip_gate_proj: bool = False,
        use_tkg_gate_up_proj_column_tiling: bool = False,
        use_tkg_down_proj_column_tiling: bool = False,
        use_tkg_down_proj_optimized_layout: bool = False,
        use_contiguous_x4_gate_up: bool = False,
        shard_on_h_disabled: bool = False,
        gate_clamp_lower_limit: float | None = None,
        gate_clamp_upper_limit: float | None = None,
        up_clamp_lower_limit: float | None = None,
        up_clamp_upper_limit: float | None = None,
        expert_params: MLPExpertParameters | None = None,
        hidden_input_scale: nl.NkiTensor | None = None,
        input_dequant_scale: nl.NkiTensor | None = None,
        force_cte_mode: bool = False,
        mx_dummy_scale_hbm: nl.NkiTensor | None = None,
        mode: ComputationMode = ComputationMode.AUTO,
        transposed_in: bool = False,
        transposed_out: bool = False,
        dtype_mode: DtypeMode = DtypeMode.NON_OCP,
        gate_up_w_layout: MLPGateUpWeightLayout = MLPGateUpWeightLayout.CONTIGUOUS,
        use_folded_mx_scales: bool = False,
        lora_gate_A: nl.NkiTensor | None = None,
        lora_gate_B: nl.NkiTensor | None = None,
        lora_up_A: nl.NkiTensor | None = None,
        lora_up_B: nl.NkiTensor | None = None,
        lora_down_A: nl.NkiTensor | None = None,
        lora_down_B: nl.NkiTensor | None = None,
        adapter_ids: nl.NkiTensor | None = None,
        lora_shared_adapter: bool = False,
    ):
        self.transposed_in = transposed_in
        self.transposed_out = transposed_out
        self.dtype_mode = dtype_mode
        self.input_in_sbuf = hidden_tensor.buffer == nl.sbuf
        self.hidden_input_scale = hidden_input_scale
        self.input_dequant_scale = input_dequant_scale
        if transposed_in:
            # Transposed input shape: [H0, n_prgs, H1_shard, BxS] in HBM
            kernel_assert(
                len(hidden_tensor.shape) == 4,
                f"Transposed input must have 4D shape [H0, n_prgs, H1_shard, BxS] ({len(hidden_tensor.shape)=})",
            )
            self.batch_size = 1
            self.sequence_len = hidden_tensor.shape[3]
        elif self.input_in_sbuf:
            # SBUF input shape: [H0, T, H1] or [H0, H/512, T] for MXFP all-expert quantized input
            kernel_assert(len(hidden_tensor.shape) == 3, f"SBUF input must have 3D shape ({len(hidden_tensor.shape)=})")
            # Might be sharded so get hidden_size from weights tensor
            if hidden_input_scale != None:
                # MXFP all-expert quantized input shape: [H0, H/512, T]
                T = hidden_tensor.shape[2]
            else:
                # Non-quantized input shape: [H0, T, H1]
                T = hidden_tensor.shape[1]
            self.batch_size = 1
            self.sequence_len = T
        elif len(hidden_tensor.shape) == 3:  # B, S, H
            self.batch_size = hidden_tensor.shape[0]
            self.sequence_len = hidden_tensor.shape[1]
        else:  # T, H
            self.batch_size = 1
            self.sequence_len = hidden_tensor.shape[0]

        if quantization_type in [QuantizationType.MX, QuantizationType.STATIC_MX, QuantizationType.ROW_MX]:
            # down_proj_weights_tensor is either fp8x4[128_I, I/512, H] or fp8[128_I, I/128, H, 4_I]
            self.hidden_size = down_proj_weights_tensor.shape[2]
        else:
            self.hidden_size = down_proj_weights_tensor.shape[-1]

        self.hidden_tensor = hidden_tensor
        self.gate_proj_weights_tensor = gate_proj_weights_tensor
        self.up_proj_weights_tensor = up_proj_weights_tensor
        self.down_proj_weights_tensor = down_proj_weights_tensor
        self.activation_fn = activation_fn
        self.eps = eps
        self.store_output_in_sbuf = store_output_in_sbuf
        self.skip_gate_proj = skip_gate_proj
        self.use_tkg_gate_up_proj_column_tiling = use_tkg_gate_up_proj_column_tiling
        self.use_tkg_down_proj_column_tiling = use_tkg_down_proj_column_tiling
        self.use_tkg_down_proj_optimized_layout = use_tkg_down_proj_optimized_layout
        self.use_contiguous_x4_gate_up = (
            use_contiguous_x4_gate_up or gate_up_w_layout == MLPGateUpWeightLayout.H_X4_INNERMOST
        )
        self.shard_on_h_disabled = shard_on_h_disabled
        self.gate_clamp_lower_limit = gate_clamp_lower_limit
        self.gate_clamp_upper_limit = gate_clamp_upper_limit
        self.up_clamp_lower_limit = up_clamp_lower_limit
        self.up_clamp_upper_limit = up_clamp_upper_limit
        self.force_cte_mode = force_cte_mode
        self.mode = mode
        self.gate_up_w_layout = gate_up_w_layout

        if output_dtype == None:
            self.output_dtype = resolve_dtype_to_nki(hidden_tensor.dtype)
        else:
            self.output_dtype = output_dtype

        self.fused_add_params = MLPFusedAddParameters(fused_add_tensor, store_fused_add_result)
        self.norm_params = MLPNormalizationParameters(
            normalization_type, normalization_weights_tensor, normalization_bias_tensor
        )
        self.bias_params = MLPBiasParameters(gate_proj_bias_tensor, up_proj_bias_tensor, down_proj_bias_tensor)
        self.lora_params = LoRAParameters.build(
            adapter_ids,
            gate=(lora_gate_A, lora_gate_B),
            up=(lora_up_A, lora_up_B),
            down=(lora_down_A, lora_down_B),
        )
        self.lora_params.shared_adapter = lora_shared_adapter
        self.expert_params = expert_params

        self.quant_params = MLPQuantizationParameters(
            quantization_type,
            gate_w_scale,
            up_w_scale,
            down_w_scale,
            gate_up_in_scale,
            down_in_scale,
            quant_clipping_bound,
            mx_dummy_scale_hbm=mx_dummy_scale_hbm,
            use_folded_mx_scales=use_folded_mx_scales,
        )

        if gate_up_w_layout == MLPGateUpWeightLayout.CONTIGUOUS:
            if self.quant_params.is_quant_mx():
                # Legacy MX path: 3D x4-packed weights [128, n_H512, I]
                self.intermediate_size = gate_proj_weights_tensor.shape[-1]
            else:
                # gate_proj_weights_tensor is [H, I]
                kernel_assert(
                    len(up_proj_weights_tensor.shape) == 2,
                    f"MLPGateUpWeightLayout.CONTIGUOUS expects up weight to have two dimensions. "
                    f"Got {len(up_proj_weights_tensor.shape)}",
                )
                self.intermediate_size = up_proj_weights_tensor.shape[1]
        else:  # gate_up_w_layout in [H_X4_INNERMOST, H_X4_MIDDLE]
            # gate_proj_weights_tensor is fp8[128, H/512, ceil(I/512), 4, 128, 4]
            kernel_assert(
                len(up_proj_weights_tensor.shape) == 6,
                f"{gate_up_w_layout} expects up weight to have six dimensions. Got {len(up_proj_weights_tensor.shape)}",
            )
            # Derive real I from down weight (not padded gate/up which uses ceil(I/512)).
            # down: [p_I, n_I512, H, 4] where p_I = I//4 if I<512 else 128
            p_I = down_proj_weights_tensor.shape[0]
            if p_I < _P_MAX:
                self.intermediate_size = p_I * _Q_WIDTH
            else:
                self.intermediate_size = (
                    up_proj_weights_tensor.shape[2] * up_proj_weights_tensor.shape[3] * up_proj_weights_tensor.shape[4]
                )


def is_mlp_tkg(params: MLPParameters) -> bool:
    kernel_assert(
        params.mode == ComputationMode.AUTO
        or params.mode == ComputationMode.PREFILL
        or params.mode == ComputationMode.DECODE,
        f"Selected mode must be AUTO, PREFILL (token gen) or DECODE (context encoding)",
    )
    return (params.mode == ComputationMode.DECODE) or (
        params.mode != ComputationMode.PREFILL
        and params.batch_size * params.sequence_len <= TKG_BS_SEQLEN_THRESHOLD
        and not params.force_cte_mode
    )


def mlpp_has_quantized_weights(params: MLPParameters) -> bool:
    return params.quant_params.is_quant()


def mlpp_has_quantized_input(params: MLPParameters) -> bool:
    return resolve_dtype_to_nki(params.hidden_tensor.dtype) in [nl.float8_e4m3, nl.float8_e4m3fn, 'float8e4']


def mlpp_input_has_packed_scale(params: MLPParameters) -> bool:
    return mlpp_has_quantized_input(params) and (
        params.quant_params.is_logical_quant_row() or params.quant_params.is_quant_mx()
    )


def mlpp_input_has_mx_block_scale(params: MLPParameters) -> bool:
    """True when hidden_tensor carries full MX per-block scales (rmsnorm_mx_prefill packed output).

    Discriminated from the ROW-scale path by the scale region size: the ROW path appends only
    4 fp8 bytes (1 fp32 scalar per token), while the MX block-scale path appends
    ceil(n_H512/4)*128 bytes (>= 128 for any H >= 512).
    """
    if not mlpp_has_quantized_input(params) or not params.quant_params.is_quant_mx():
        return False
    n_H512 = params.hidden_size // 512
    n_packed = div_ceil(n_H512, 4)
    expected_scale_region = n_packed * 128
    actual_tail = params.hidden_tensor.shape[-1] - params.hidden_size
    return actual_tail >= expected_scale_region


def mlpp_has_fused_add(params: MLPParameters) -> bool:
    return params.fused_add_params.fused_add_tensor != None


def mlpp_store_fused_add(params: MLPParameters) -> bool:
    return mlpp_has_fused_add(params) and params.fused_add_params.store_fused_add_result


def mlpp_has_normalization(params: MLPParameters) -> bool:
    return params.norm_params.normalization_type != NormType.NO_NORM


def mlpp_has_rms_normalization(params: MLPParameters) -> bool:
    return is_rms_normalization(params.norm_params.normalization_type)


def mlpp_has_layer_normalization(params: MLPParameters) -> bool:
    return params.norm_params.normalization_type == NormType.LAYER_NORM


def mlpp_has_normalization_weights(params: MLPParameters) -> bool:
    return mlpp_has_normalization(params) and normalization_uses_weights(params.norm_params.normalization_type)


def mlpp_has_gate_projection_bias(params: MLPParameters) -> bool:
    return params.bias_params.gate_proj_bias_tensor != None


def mlpp_has_up_projection_bias(params: MLPParameters) -> bool:
    return params.bias_params.up_proj_bias_tensor != None


def mlpp_has_down_projection_bias(params: MLPParameters) -> bool:
    return params.bias_params.down_proj_bias_tensor != None


def mlpp_has_projection_bias(params: MLPParameters) -> bool:
    return (
        mlpp_has_up_projection_bias(params)
        or mlpp_has_down_projection_bias(params)
        or mlpp_has_gate_projection_bias(params)
    )


def _mlpp_has_lora(params: MLPParameters) -> bool:
    """Whether the gate/up projections have LoRA (down LoRA is checked with lora_params.has("down"))."""
    return params.lora_params != None and params.lora_params.has("gate")


def mlpp_has_normalization_bias(params: MLPParameters) -> bool:
    return mlpp_has_normalization(params) and params.norm_params.normalization_bias_tensor != None


def mlpp_has_dma_xpose(params: MLPParameters) -> bool:
    """
    There are two cases where we can use the DMA engines to transpose the hidden tensor:
        1. In the MX kernel if we're using H_X4_INNERMOST layout. If the X4 dimension is the
           fastest-moving dimension then we can view the hidden tensor from fp8 to fp32 and perform
           a 4-byte DMA transpose to get the X4 dimension on free.
        2. In the basic kernel if the hidden tensor is not quantized. We can do a straightfoward
           DMA transpose to land H on partition and BxS on free. If normalization or fused add is
           enabled then we actually must use PE transpose because we need H on free during those
           operations. We must also check that the compilation target is TRN2 or newer.

    Args:
        params (MLPParameters): MLP parameters. Quantization, normalization, fused add and gate/up weight layout are inspected.

    Returns:
        bool: True if either the MX case or the basic case above applies, False otherwise.
    """
    mx_kernel_has_dma_xpose = (
        params.quant_params.is_dtype_mx()
        and mlpp_has_quantized_input(params)
        and params.gate_up_w_layout == MLPGateUpWeightLayout.H_X4_INNERMOST
    )
    basic_kernel_has_dma_xpose = (
        not mlpp_has_quantized_input(params)
        and not mlpp_has_normalization(params)
        and not mlpp_has_fused_add(params)
        and nisa.get_nc_version() >= nisa.nc_version.gen3
    )
    return mx_kernel_has_dma_xpose or basic_kernel_has_dma_xpose


def override_seq_len(mlp_params: MLPParameters, seq_len: int) -> MLPParameters:
    kernel_assert(
        seq_len > 0 and seq_len <= mlp_params.sequence_len,
        f"Internal error: Sequence length override of {seq_len} is outside the bounds of the legal range [1-{mlp_params.sequence_len}].",
    )
    mlp_params.seq_len = seq_len
    return mlp_params


def override_inter_size(mlp_params: MLPParameters, inter_sz: int) -> MLPParameters:
    kernel_assert(
        inter_sz > 0 and inter_sz <= mlp_params.intermediate_size,
        f"Internal error: Intermediate size override of {inter_sz} is outside the bounds of the legal range [1-{mlp_params.intermediate_size}].",
    )
    mlp_params.intermediate_size = inter_sz
    return mlp_params


def _validate_mlp_gate_up_weight_layout(params: MLPParameters):
    H = params.hidden_size
    I = params.intermediate_size
    shape = list(params.up_proj_weights_tensor.shape)

    if params.gate_up_w_layout == MLPGateUpWeightLayout.CONTIGUOUS:
        kernel_assert(
            shape == [H, I], f"MLPGateUpWeightLayout.CONTIGUOUS expects up proj weight to have shape [H, I].Got {shape}"
        )
    elif params.gate_up_w_layout in [
        MLPGateUpWeightLayout.H_X4_INNERMOST,
        MLPGateUpWeightLayout.H_X4_MIDDLE,
    ]:  # pragma: no branch - MLPGateUpWeightLayout enum exhaustive (3 values), fall-through dead
        # I is padded to nearest 512 in the 6D layout, so inner dims are always full (128, 4)
        n_I512 = div_ceil(I, 512)
        expected_shape = [min(H // _Q_WIDTH, 128), H // 512, n_I512, _Q_WIDTH, 128, _Q_WIDTH]
        kernel_assert(
            shape == expected_shape,
            f"{params.gate_up_w_layout} expects up proj weight to have shape "
            f"{expected_shape} when H = {H} and I = {I}. Got {shape}.",
        )


def _validate_mlp_down_weight_layout(params: MLPParameters):
    H = params.hidden_size
    I = params.intermediate_size
    shape = list(params.down_proj_weights_tensor.shape)

    if not params.quant_params.is_dtype_mx():
        kernel_assert(
            shape[-2:] == [I, H],
            f"{params.quant_params.quantization_type} expects down proj weight to have shape [I, H]",
        )
    else:  # quantization_type in [MX, ROW_MX, STATIC_MX]
        expected_shape = [min(I // _Q_WIDTH, 128), div_ceil(I, 512), H, _Q_WIDTH]
        kernel_assert(
            shape == expected_shape,
            f"{params.quant_params.quantization_type} expects down proj weight to have shape "
            f"{expected_shape} when H = {H} and I = {I}. Got {shape}.",
        )


def _validate_mlp_required_arguments(params: MLPParameters):
    kernel_assert(params.hidden_tensor != None, "Hidden tensor is a required argument")
    kernel_assert(
        params.gate_proj_weights_tensor != None,
        "Gate projection tensor is a required argument",
    )
    kernel_assert(
        params.up_proj_weights_tensor != None,
        "Up projection tensor is a required argument",
    )
    kernel_assert(
        params.down_proj_weights_tensor != None,
        "Down projection tensor is a required argument",
    )


def _validate_mlp_arguments_shapes(params: MLPParameters):
    # Get tensor dimensions
    BxS = params.batch_size * params.sequence_len
    H = params.hidden_size
    I = params.intermediate_size
    _q_width = _Q_WIDTH
    n_I512_tile = div_ceil(I, 128 * _q_width)
    i_p = I // _q_width if I <= 512 else 128

    if params.quant_params.is_dtype_mx() and not params.quant_params.is_quant_mx():
        kernel_assert(
            params.gate_up_w_layout in [MLPGateUpWeightLayout.H_X4_INNERMOST, MLPGateUpWeightLayout.H_X4_MIDDLE],
            f"MX quantization (mxfp) requires gate_up_w_layout to be one of H_X4_INNERMOST or H_X4_MIDDLE ({params.gate_up_w_layout=})",
        )
        kernel_assert(
            H % 512 == 0,
            f"MX quantization (mxfp) requires H to be divisible by 512, got H={H}. "
            f"This ensures proper alignment for quantization groups (128 * 4).",
        )
        if (
            params.quant_params.is_quant_mx()
        ):  # pragma: no branch - is_quant_mx() always False inside not-is_quant_mx() block, true arc dead
            kernel_assert(
                I % 512 == 0 or (I < 512 and I % _Q_GROUP_ELEMENTS == 0),
                f"MX quantization (mxfp) requires I to be I % 512 == 0 or (I < 512 and I % {_Q_GROUP_ELEMENTS} ==0), got I={I}. "
                f"This ensures proper alignment for quantization groups (128 * 4).",
            )

    kernel_assert(H % 128 == 0, f"Unsupported hidden dimension {H}; expected H % 128 == 0.")
    kernel_assert(BxS > 0, f'Unsupported batch by sequence dimension {BxS}; expected BxS to be positive.')
    kernel_assert(H > 0, f'Unsupported hidden dimension {H}; expected H to be positive.')
    kernel_assert(I > 0, f'Unsupported intermediate dimension {I}; expected I to be positive.')

    # Skip layout validation for QuantizationType.MX (legacy 3D x4 path predates MLPGateUpWeightLayout)
    if not params.quant_params.is_quant_mx():
        _validate_mlp_gate_up_weight_layout(params)
        _validate_mlp_down_weight_layout(params)

    if mlpp_has_gate_projection_bias(params):
        expected = (i_p, n_I512_tile, _q_width) if params.quant_params.is_dtype_mx() else (1, I)
        actual = params.bias_params.gate_proj_bias_tensor.shape
        kernel_assert(
            actual == expected,
            f"Gate projection bias shape mismatch: expected {expected}, got {actual}.",
        )

    if mlpp_has_up_projection_bias(params):
        expected = (i_p, n_I512_tile, _q_width) if params.quant_params.is_dtype_mx() else (1, I)
        actual = params.bias_params.up_proj_bias_tensor.shape
        kernel_assert(
            actual == expected,
            f"Up projection bias shape mismatch: expected {expected}, got {actual}.",
        )

    if mlpp_has_down_projection_bias(params):
        expected = (1, H)
        actual = params.bias_params.down_proj_bias_tensor.shape
        kernel_assert(
            actual == expected,
            f"Down projection bias shape mismatch: expected {expected}, got {actual}.",
        )

    if not params.skip_gate_proj:
        kernel_assert(
            params.gate_proj_weights_tensor.shape == params.up_proj_weights_tensor.shape,
            f"Gate and up projection weight shapes do not match. "
            f"Got gate shape {params.gate_proj_weights_tensor.shape} "
            f"and up shape {params.up_proj_weights_tensor.shape}",
        )

    params.quant_params._validate_shapes(params)


def _validate_mlp_arguments_dtype(params: MLPParameters):
    kernel_assert(
        resolve_dtype_to_nki(params.hidden_tensor.dtype) in SUPPORTED_DTYPES,
        f"Unsupported hidden_tensor dtype: got {params.hidden_tensor.dtype}, expected one of {SUPPORTED_DTYPES}.",
    )
    kernel_assert(
        resolve_dtype_to_nki(params.gate_proj_weights_tensor.dtype) in SUPPORTED_DTYPES
        or str(params.gate_proj_weights_tensor.dtype) in SUPPORTED_DTYPES,
        f"Unsupported gate_proj_weights_tensor dtype: got {params.gate_proj_weights_tensor.dtype}, "
        f"expected one of {SUPPORTED_DTYPES}.",
    )
    kernel_assert(
        resolve_dtype_to_nki(params.up_proj_weights_tensor.dtype) in SUPPORTED_DTYPES
        or str(params.up_proj_weights_tensor.dtype) in SUPPORTED_DTYPES,
        f"Unsupported up_proj_weights_tensor dtype: got {params.up_proj_weights_tensor.dtype}, "
        f"expected one of {SUPPORTED_DTYPES}.",
    )
    kernel_assert(
        resolve_dtype_to_nki(params.down_proj_weights_tensor.dtype) in SUPPORTED_DTYPES
        or str(params.down_proj_weights_tensor.dtype) in SUPPORTED_DTYPES,
        f"Unsupported down_proj_weights_tensor dtype: got {params.down_proj_weights_tensor.dtype}, "
        f"expected one of {SUPPORTED_DTYPES}.",
    )
    params.fused_add_params._validate_dtype()
    params.norm_params._validate_dtype()
    params.bias_params._validate_dtype()
    params.quant_params._validate_dtype()


def _validate_mlp_arguments_restrictions(params: MLPParameters):
    kernel_assert(
        nl.program_ndim() == 0 or nl.program_ndim() == 1,
        "kernel only supports no specialization or specialization along one axis",
    )

    is_tkg = is_mlp_tkg(params)

    # A norm bias is added with gamma while the source tile is transposed, which only the CTE
    # PE-transpose path does. LAYER_NORM also supports it in TKG, where layernorm_tkg takes beta.
    kernel_assert(
        not mlpp_has_normalization_bias(params)
        or params.norm_params.normalization_type == NormType.LAYER_NORM
        or (
            params.norm_params.normalization_type == NormType.RMS_NORM and not is_tkg and not mlpp_has_dma_xpose(params)
        ),
        "Normalization bias requires LAYER_NORM, or RMS_NORM on the CTE path without a DMA transpose",
    )

    if is_tkg:  # TKG mode
        if params.use_tkg_down_proj_optimized_layout:
            kernel_assert(
                not params.use_tkg_down_proj_column_tiling,
                "Optimized layout for down_proj is only supported in TKG mode without column tiling. "
                "Please disable use_tkg_down_proj_column_tiling to enable this.",
            )

        if params.input_in_sbuf or params.transposed_in:
            kernel_assert(
                not mlpp_has_fused_add(params),
                "transposed_in and input sbuf is not supported with fused add",
            )

        if params.quant_params.is_dtype_mx():
            kernel_assert(
                not params.use_tkg_gate_up_proj_column_tiling,
                "MX quantization (mxfp) does not use column tiling - set use_tkg_gate_up_proj_column_tiling=False",
            )

            kernel_assert(
                not params.use_tkg_down_proj_column_tiling,
                "MX quantization (mxfp) does not use column tiling - set use_tkg_down_proj_column_tiling=False",
            )

            kernel_assert(not mlpp_has_fused_add(params), "Fused add not supported in MX quantization path")

        if params.transposed_in:
            kernel_assert(
                not params.input_in_sbuf,
                "transposed_in is only supported for HBM input, not SBUF input",
            )
            kernel_assert(
                not params.quant_params.is_dtype_mx(),
                "transposed_in is not supported with MX quantization",
            )

        if params.transposed_out:
            kernel_assert(
                not params.use_tkg_down_proj_column_tiling,
                "transposed_out is not supported with use_tkg_down_proj_column_tiling=True",
            )
            kernel_assert(
                not params.store_output_in_sbuf,
                "transposed_out is not supported with store_output_in_sbuf=True",
            )

    else:  # CTE mode
        kernel_assert(
            params.gate_clamp_lower_limit is None and params.gate_clamp_upper_limit is None,
            "Gate projection clamp is only supported in TKG mode.",
        )

        kernel_assert(
            params.up_clamp_lower_limit is None and params.up_clamp_upper_limit is None,
            "Up projection clamp is only supported in TKG mode.",
        )

        kernel_assert(
            not params.store_output_in_sbuf,
            "Storing output in SBUF is only supported in TKG mode due to SBUF size limitations.",
        )

        kernel_assert(
            not params.input_in_sbuf,
            "Taking input in SBUF is only supported in TKG mode due to SBUF size limitations.",
        )

        kernel_assert(
            not params.use_tkg_down_proj_optimized_layout,
            "Down projection layout optimization is only supported in TKG mode.",
        )

        kernel_assert(
            not params.transposed_in and not params.transposed_out,
            "transposed_in and transposed_out are only supported in TKG mode.",
        )


def validate_mlp_arguments(params: MLPParameters):
    _validate_mlp_required_arguments(params)
    _validate_mlp_arguments_shapes(params)
    _validate_mlp_arguments_dtype(params)
    _validate_mlp_arguments_restrictions(params)
    _validate_mlp_lora_arguments(params)


def _validate_mlp_lora_arguments(params: MLPParameters) -> None:
    """Validate the optional LoRA tensors: complete gate/up and down pairs, consistent shapes, and a
    supported configuration (non-quantized)."""
    lora = params.lora_params
    gate, up, down = lora.weights("gate"), lora.weights("up"), lora.weights("down")
    if gate == None and up == None and down == None:
        return
    if params.quant_params.quantization_type != QuantizationType.NONE:
        raise NotImplementedError(
            f"MLP LoRA is only supported with quantization_type=NONE, got {params.quant_params.quantization_type}"
        )
    lora.validate_adapter_ids(params.batch_size * params.sequence_len)
    H = params.hidden_size
    num_slots, I_lora = None, None
    if gate != None or up != None:
        kernel_assert(
            gate != None and up != None and all(t != None for t in (gate.A, gate.B, up.A, up.B)),
            "MLP LoRA requires lora_gate_A/B and lora_up_A/B together",
        )
        num_slots, rank = gate.validate("gate", H)
        I_lora = gate.B.shape[2]
        up.validate("up", H, I_lora, num_slots=num_slots, rank=rank)
    if down != None:
        kernel_assert(down.A != None and down.B != None, "MLP LoRA requires lora_down_A and lora_down_B together")
        I_down = I_lora if I_lora != None else down.A.shape[1]
        down.validate("down", I_down, H, num_slots=num_slots)
