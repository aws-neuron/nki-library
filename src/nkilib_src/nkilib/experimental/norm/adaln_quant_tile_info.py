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

"""Tile information structures for the AdaLN Quantization kernel."""

from dataclasses import dataclass

import nki.language as nl

from ...core.utils.tile_info import TiledDimInfo


@dataclass(frozen=True)
class AdaLNQuantTileInfo(nl.NKIObject):
    """Tile information for the AdaLN Quantization kernel.

    The outer (token) dimension rides the partition axis in tiles of ``pmax`` (128); the
    processing (hidden) dimension rides the free axis and is tiled by ``gemm_moving_fmax``
    (512) for the per-free-tile loops (modulation broadcast, modulate, gated residual add).

    Args:
        outer_dim_tile (TiledDimInfo): Tile info for the outer (collapsed token) dimension.
        proc_dim_tile (TiledDimInfo): Tile info for the processing (hidden) dimension.
    """

    outer_dim_tile: TiledDimInfo
    proc_dim_tile: TiledDimInfo


def build_adaln_quant_tile_info(
    processing_shape: tuple[int, int],
) -> AdaLNQuantTileInfo:
    """Factory for :class:`AdaLNQuantTileInfo`.

    Args:
        processing_shape (tuple[int, int]): ``(outer_dim_size, proc_dim_size)``.

    Returns:
        AdaLNQuantTileInfo: Initialized tile info for the kernel.
    """
    outer_dim_tile = TiledDimInfo.build(processing_shape[0], nl.tile_size.pmax)
    proc_dim_tile = TiledDimInfo.build(processing_shape[1], nl.tile_size.gemm_moving_fmax)

    return AdaLNQuantTileInfo(outer_dim_tile, proc_dim_tile)
