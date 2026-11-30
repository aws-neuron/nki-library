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

"""The bf16 RMS-norm MLP token-generation kernel: RMS norm, then column-tiled gate/up and down projections."""

import nki.language as nl

from ...utils.allocator import SbufManager
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ..mlp_parameters import MLPParameters
from .mlp_tkg_constants import MLPTKGConstants
from .mlp_tkg_down_projection import process_down_projection
from .mlp_tkg_gate_up_projection import process_gate_up_projection
from .mlp_tkg_utils import input_norm_load

MLP_SBUF_BYTES = 200 * 1024
"""SBUF bytes per partition the MLP allocates from: its manager spans ``[0, MLP_SBUF_BYTES)``."""


def _mlp_tkg_impl(params: MLPParameters, sbm: SbufManager) -> list[nl.NkiTensor]:
    """
    RMS-norm the input, run the column-tiled gate/up and down projections, and return the SBUF output.

    Args:
        params (MLPParameters): MLP parameters for one BxS tile.
        sbm (SbufManager): Caller's manually allocated SBUF manager.

    Returns:
        list: ``[down_sb]``, the ``[T, H_per_shard]`` SBUF output.
    """
    io_dtype = params.hidden_tensor.dtype

    dims = MLPTKGConstants.calculate_constants(params)

    kernel_assert(
        sbm.get_free_space() >= MLP_SBUF_BYTES,
        f"mlp_tkg: the SBUF manager must have at least {MLP_SBUF_BYTES} free bytes per partition",
    )
    sbm.open_scope()

    input_sb = input_norm_load(params.hidden_tensor, params, dims, sbm)

    gate_up_sb = sbm.alloc_stack(
        (dims.I0, div_ceil(dims.I, dims.I0), dims.T),
        dtype=io_dtype,
        buffer=nl.sbuf,
        name="gate_up_sbuf",
    )
    sbm.open_scope()
    gate_tile_info = process_gate_up_projection(
        hidden=input_sb,
        output=gate_up_sb,
        params=params,
        dims=dims,
        sbm=sbm,
    )
    sbm.close_scope()

    # dealloc input_sb
    sbm.pop_heap()

    down_sb = sbm.alloc_stack(
        (dims.T, dims.H_per_shard),
        dtype=io_dtype,
        buffer=nl.sbuf,
        name="down_sbuf",
    )
    sbm.open_scope()
    process_down_projection(
        hidden=gate_up_sb,
        output=down_sb,
        params=params,
        dims=dims,
        gate_tile_info=gate_tile_info,
        sbm=sbm,
    )
    sbm.close_scope()

    sbm.close_scope()
    return [down_sb]


def mlp_tkg(params: MLPParameters, sbm: SbufManager) -> list[nl.NkiTensor]:
    """Run the HBM input as one BxS tile, H-sharded across the two LNC programs."""
    T = params.batch_size * params.sequence_len

    # The whole [B, S, H] input is one [1, T, H] tile.
    params.batch_size = 1
    params.sequence_len = T
    params.hidden_tensor = params.hidden_tensor.flatten_dims(start_dim=0, end_dim=1).expand_dim(dim=0)

    # The "bxs_0_" prefix keeps the tensor names of the library MLP this was cut from.
    prev_prefix = sbm.get_name_prefix()
    sbm.set_name_prefix(f"{prev_prefix}bxs_0_")
    tile_result = _mlp_tkg_impl(params, sbm=sbm)
    sbm.set_name_prefix(prev_prefix)

    return tile_result
