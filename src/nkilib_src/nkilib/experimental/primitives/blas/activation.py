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

"""
NKI Primitives Activation Module

Provides element-wise activation operations and convenience wrappers.
"""

from typing import Optional, Union

import nki.isa as nisa
import nki.language as nl

from ....core.utils.kernel_assert import kernel_assert
from .. import tile_stream
from ..iter_order import RowMajor
from ..tile_stream import TileStream, get_logical_shape


class Activation(nl.NKIObject):
    """
    Element-wise activation primitive using nisa.activation.

    Supports operations like copy (cast), silu, exp, sin, rsqrt, etc.

    Scale and bias are handled the same way; each can be:
    - None: no term (scale defaults to 1.0, bias is omitted)
    - float: scalar applied to all elements
    - nl.NkiTensor: (P, 1) per-partition vector, wrapped in a TileStream internally
    - TileStream: (P, 1) per-partition vector

    nisa.activation broadcasts a (P, 1) vector along the free dim. A vector term is tiled
    along the partition dim in lockstep with dst/src, so P > pmax (multi-tile) is supported.
    nisa.activation requires a vector scale to be float32; a vector bias may be any
    supported dtype, and a scalar bias needs NeuronCore-v3 or newer.
    """

    def __init__(
        self,
        dst: TileStream,
        src: TileStream,
        op=nl.copy,
        scale: Optional[Union[float, nl.NkiTensor, TileStream]] = None,
        bias: Optional[Union[float, nl.NkiTensor, TileStream]] = None,
    ) -> None:
        self._name = f"Activation(dst={dst.get_name()}, src={src.get_name()}, op={op})"
        self._dst = dst
        self._src = src
        self._op = op
        self._num_tiles = dst.get_num_tiles()
        self._scale = self._normalize_term("scale", scale)
        self._bias = self._normalize_term("bias", bias)

    def _normalize_term(self, name, term):
        """Return term as None, a scalar, or a TileStream of (P, 1) tiles matching dst.

        A raw tensor is wrapped in a TileStream so that each tile is a 2D (P, 1) view of
        the alloc_logical container, which is the layout nisa.activation expects.
        """
        if term is None or isinstance(term, (int, float)):
            return term
        if not isinstance(term, TileStream):
            term = tile_stream.tile(term, get_logical_shape(term), iter_order=RowMajor())

        dst_p = self._dst.get_tile_shape()[0]
        term_shape = term.get_tile_shape()
        kernel_assert(
            len(term_shape) == 2 and term_shape[0] == dst_p and term_shape[1] == 1,
            f"{self._name}: {name} must be a (P, 1) vector with P == dst partition {dst_p}, "
            f"got tile shape {term_shape}",
        )
        kernel_assert(
            term.get_num_tiles() == self._num_tiles,
            f"{self._name}: {name} tile count {term.get_num_tiles()} must match dst tile count {self._num_tiles}",
        )
        return term

    def _term_value(self, term, default):
        """Value of a normalized term for the current tile; advances a TileStream term."""
        if term is None:
            return default
        if isinstance(term, (int, float)):
            return term
        return term.get_tile()

    def _reset_streams(self) -> None:
        for stream in (self._dst, self._src, self._scale, self._bias):
            if isinstance(stream, TileStream):
                stream.reset_cur_tile()

    def execute(self) -> None:
        self._reset_streams()

        for _ in range(self._num_tiles):
            dst_tile = self._dst.get_tile()
            src_tile = self._src.get_tile()

            nisa.activation(
                dst=dst_tile,
                op=self._op,
                data=src_tile,
                scale=self._term_value(self._scale, 1.0),
                bias=self._term_value(self._bias, None),
            )

        self._reset_streams()


def activation(
    dst: nl.NkiTensor,
    src: nl.NkiTensor = None,
    op=nl.copy,
    scale: Optional[Union[float, nl.NkiTensor]] = None,
    bias: Optional[Union[float, nl.NkiTensor]] = None,
) -> None:
    """Compact activation: dst = op(src * scale + bias). Whole tensor, no tiling.

    scale and bias may each be a scalar, a (P, 1) vector tensor, or None. If src is None,
    operates in-place (src = dst).
    """
    if src is None:
        src = dst
    logical_shape = get_logical_shape(dst)
    dst_ts = tile_stream.tile(dst, logical_shape, iter_order=RowMajor())
    src_ts = tile_stream.tile(src, logical_shape, iter_order=RowMajor())
    Activation(dst=dst_ts, src=src_ts, op=op, scale=scale, bias=bias).execute()
