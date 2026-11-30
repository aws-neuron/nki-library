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

"""Shared keys and data-free config helpers for MXFP8 MoE and MLP."""

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Optional

import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from ..mxfp_utils.mxfp8_utils._dyn_blocks import LNC_CORES, can_split_block
from ..mxfp_utils.mxfp8_utils._quantize_mxfp8_utils import get_fp8_dtype_x4
from ..mxfp_utils.mxfp8_utils.common_dataclasses import QuantScheme, TensorOrientation
from .config_helpers import ExecutionMode
from .moe_mxfp8_block_matmul_config import MXFP8MOEBlockMatmulConfig


class WeightOrientation(Enum):
    """MXFP8 model weight layout shared by forward and backward."""

    BWD_NATURAL = "backward_natural"
    FWD_NATURAL = "forward_natural"


@dataclass(frozen=True)
class MoEInputShape(nl.NKIObject):
    """Shape facts of one block as each core runs it: the token count only sets how many blocks run.

    ``rows_per_core`` is the token rows one core computes for the block (see
    :func:`fwd_rows_per_core`; the backward runs every row on both cores). MLP weight
    shapes omit the singleton expert axis.
    """

    gate_up_weight_shape: tuple
    down_weight_shape: tuple
    rows_per_core: int
    weight_scale_shapes: Optional[tuple] = None
    num_valid_tokens_shape: Optional[tuple] = None


@dataclass(frozen=True)
class MoEConfigKey(nl.NKIObject):
    input_shape: MoEInputShape
    weight_dtype: tuple
    weight_orientation: tuple
    quant_scheme: QuantScheme
    dma_transpose_enabled: bool
    execution_mode: ExecutionMode


FWD_PHASE_NAMES = ("gate_up_config", "down_config")
BWD_PHASE_NAMES = ("phase1_config", "phase2_config", "phase3_config", "phase4_config")


def make_pair(value):
    """Normalize a shared value or a gate/up and down pair."""
    if isinstance(value, tuple):
        kernel_assert(len(value) == 2, f"Expected a gate/up and down pair, got {len(value)} values: {value}")
        return value
    return value, value


def block_field(phase_name):
    """The field holding a phase's per-block-size configs, e.g. gate_up_block_configs."""
    return phase_name[: -len("_config")] + "_block_configs"


def phase_presets(config, phase_names):
    """Every phase preset of ``config``: each phase's every-size config and block configs."""
    phases = []
    for name in phase_names:
        phases.append(getattr(config, name))
        field = block_field(name)
        for entry in getattr(config, field):
            if not isinstance(entry, MXFP8MOEBlockMatmulConfig):
                raise TypeError(f"{field} entries must be MXFP8MOEBlockMatmulConfig, got {type(entry).__name__}")
            phases.append(entry.config)
    return tuple(phases)


def phase_block_configs(config, phase_names):
    """Map each phase to the caller's configs for it by block size.

    A phase's presets live in one place: its every-size config or its block configs,
    so both at once, or a repeated size, is rejected.
    """
    blocks = {}
    for name in phase_names:
        field = block_field(name)
        entries = getattr(config, field)
        kernel_assert(
            len(entries) == 0 or getattr(config, name) == None,
            f"Set {name} for every block size or per size in {field}, not both",
        )
        by_size = {}
        for entry in entries:
            kernel_assert(entry.block_size not in by_size, f"Two {field} entries for block_size {entry.block_size}")
            by_size[entry.block_size] = entry.config
        blocks[name] = by_size
    return blocks


def phases_for_size(blocks, rows, cached, phase_names):
    """Each phase's config for blocks of ``rows``: the caller's, else the cache hit's.

    Phases with neither are left out and run the default.
    """
    phases = {}
    for name in phase_names:
        phase = blocks[name].get(rows)
        if phase == None and cached != None:
            phase = getattr(cached, name)
        if phase != None:
            phases[name] = phase
    return phases


# MatmulMxfp8KernelConfig fields that set how a phase quantizes and lays out its weight
# (RHS) operand: the K/N tiling, tile sizes and quant settings. M-side tiling, loop
# order and the PSUM/loader ratios leave that layout unchanged.
_WEIGHT_LAYOUT_FIELDS = (
    "K",
    "N",
    "tile_k",
    "tile_n",
    "TILES_IN_BLOCK_K",
    "TILES_IN_BLOCK_N",
    "TILES_IN_LOAD_K",
    "TILES_IN_LOAD_N",
    "BLOCKS_IN_K",
    "BLOCKS_IN_N",
    "rhs_matmul_tile_shape_physical",
    "rhs_load_tile_shape",
    "rhs_quantize_tile_shape",
    "enable_scale_packing",
    "lnc_sharding",
    "quant_scheme",
)


def same_weight_layout(phase, other):
    """Whether two phase configs quantize and lay out the phase's weights identically.

    A block running ``phase`` can then reuse weights another block quantized under ``other``.
    """
    return all(getattr(phase, name) == getattr(other, name) for name in _WEIGHT_LAYOUT_FIELDS)


def with_phases(config, phases, fallback, phase_names):
    """Copy ``config`` running ``phases[name]`` where given, else ``fallback``'s phase.

    ``fallback`` is ``config`` itself to keep its own phases (the whole-block config), or
    the caller's config, whose every-size presets (None for a phase set per size)
    default resolution fills later (the default and shortened-block configs).
    """
    block = copy_config(config)
    for name in phase_names:
        phase = phases.get(name)
        if phase == None:
            phase = getattr(fallback, name)
        setattr(block, name, copy_config(phase))
    return block


def resolve_quant_scheme(phases):
    """Return the quantization scheme every set phase config shares, _1x32 when none is set."""
    scheme = None
    for phase in phases:
        if phase != None:
            if scheme == None:
                scheme = phase.quant_scheme
            kernel_assert(
                phase.quant_scheme == scheme,
                f"All MXFP8 MoE phases must use the same quantization scheme, got {scheme} and {phase.quant_scheme}",
            )
    if scheme == None:
        scheme = QuantScheme._1x32
    return scheme


def copy_config(value):
    """Copy data-free config records, including nested phase configs."""
    if is_dataclass(value):
        values = {}
        for field in fields(value):
            if field.init:
                values[field.name] = copy_config(getattr(value, field.name))
        return type(value)(**values)
    return value


def validate_token_offset(token_offset, num_valid_tokens, config):
    """Check the token-offset window contract shared by the forward and backward.

    With ``token_offset`` the kernel's blocks start at the block holding that row, moved
    down to at most block ``N - n_static`` so the ``n_static``-block static prefix stays
    inside the buffer (``resolve_base``). It runs ``n_static = config.num_static_block``
    blocks statically (clamped to the buffer's N, and with a dynamic tail to at least
    ``min(LNC_CORES, N)``, as in ``resolve_blocks``), then, with ``num_valid_tokens`` (the
    rows from that row), a dynamic tail as far as they reach; without it the static
    blocks are the whole window.
    """
    if token_offset is None:
        return
    kernel_assert(
        len(token_offset.shape) == 1 and token_offset.shape[0] == 1,
        f"token_offset shape {tuple(token_offset.shape)} must be [1]",
    )
    kernel_assert(token_offset.dtype == nl.int32, f"token_offset dtype must be int32, got {token_offset.dtype}")
    kernel_assert(
        config.execution_mode == ExecutionMode.DENSE_MOE,
        f"token_offset requires ExecutionMode.DENSE_MOE, got config.execution_mode={config.execution_mode}",
    )
    kernel_assert(
        num_valid_tokens is None or tuple(num_valid_tokens.shape) == (1,),
        f"num_valid_tokens with a [1] token_offset must be [1], got {None if num_valid_tokens is None else tuple(num_valid_tokens.shape)}",
    )
    window = config.num_static_block
    kernel_assert(
        window is not None and window >= 1,
        f"token_offset needs config.num_static_block, the window length in blocks, >= 1; got {window}",
    )


def view_prequantized_weight_as_x4(weight, scales):
    """View a pre-quantized weight in the quantize_mxfp8 output layout as x4.

    quantize_mxfp8 returns FP8 data [.., K/4, F*4]; the kernel reads the same bytes as
    x4 [.., K/4, F]. BF16 weights (scales is None) and x4 weights pass through.
    """
    if scales == None or "x4" in str(weight.dtype):
        return weight
    kernel_assert(
        str(weight.dtype) in ("float8_e4m3fn", "float8_e5m2"),
        f"pre-quantized weight must be FP8 [.., K/4, F*4] (the quantize_mxfp8 output) or x4, got {weight.dtype}",
    )
    return weight.view(get_fp8_dtype_x4(str(weight.dtype)))


def input_shape_from_tensors(
    gate_up_weight,
    down_weight,
    rows_per_core,
    execution_mode,
    gate_up_scales=None,
    down_scales=None,
    num_valid_tokens=None,
):
    mlp = execution_mode == ExecutionMode.MLP
    gate_up_shape = gate_up_weight.shape[1:] if mlp else gate_up_weight.shape
    down_shape = down_weight.shape[1:] if mlp else down_weight.shape
    gate_up_scale_shape = (
        None if gate_up_scales == None else (gate_up_scales.shape[1:] if mlp else gate_up_scales.shape)
    )
    down_scale_shape = None if down_scales == None else (down_scales.shape[1:] if mlp else down_scales.shape)
    return MoEInputShape(
        gate_up_shape,
        down_shape,
        rows_per_core,
        None if gate_up_scale_shape == None and down_scale_shape == None else (gate_up_scale_shape, down_scale_shape),
        None if num_valid_tokens == None else num_valid_tokens.shape,
    )


def fwd_rows_per_core(rows, block_size, n_blocks):
    """Token rows each core runs for a forward block of ``rows`` in a call of ``n_blocks`` blocks.

    The forward gives each core whole blocks of its own, but halves a lone block and a
    shortened last block across the cores when ``block_size`` halves into whole tiles.
    An unpaired whole block in an odd count halves too, yet runs the whole blocks' config.
    """
    halved = can_split_block(block_size) and (rows < block_size or n_blocks == 1)
    return rows // LNC_CORES if halved else rows


def make_moe_config_key(input_shape, weight_dtype, config, backward=False):
    """Use tensor facts and the caller's config before default resolution."""
    orientations = []
    packed = input_shape.weight_scale_shapes != None
    default_orientation = TensorOrientation.F_BY_K
    if not backward and (packed or config.execution_mode == ExecutionMode.MLP):
        default_orientation = TensorOrientation.K_BY_F
    for descriptor in (config.gate_up_weight_td, config.down_weight_td):
        # Packed tensors have a fixed physical layout, independent of descriptor defaults.
        orientation = default_orientation if packed or descriptor == None else descriptor.orientation
        backward_natural = orientation == (TensorOrientation.F_BY_K if backward else TensorOrientation.K_BY_F)
        orientations.append(WeightOrientation.BWD_NATURAL if backward_natural else WeightOrientation.FWD_NATURAL)
    phases = phase_presets(config, BWD_PHASE_NAMES if backward else FWD_PHASE_NAMES)
    return MoEConfigKey(
        input_shape,
        make_pair(weight_dtype),
        tuple(orientations),
        resolve_quant_scheme(phases),
        config.dma_transpose_enabled,
        config.execution_mode,
    )
