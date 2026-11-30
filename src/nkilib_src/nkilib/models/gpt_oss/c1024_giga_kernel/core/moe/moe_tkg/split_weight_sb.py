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

"""Expert weight SBUF buffers split into several independently allocated tensors.

The gate/up/down expert weights are [128, n_512_tiles, F] SBUF tensors (36 KB per partition) whose
matmul consumers only ever read one 512-tile at a time (`weight_sb[:, tile, f_slice]`). Holding each
weight as ONE allocation forces the allocator to find 36 KB of contiguous bytes that are free for the
whole life of the weight; splitting the tile dimension into `n` separate tensors gives it `n` smaller
placement problems and lets the DMAs of the later tiles be issued later, when more bytes are cold.

Enabled with VLLM_NEURON_MEGA_SPLIT_WEIGHT_LOADS=<n> (n >= 2). Unset / 1 keeps the single-tensor
path and is bit-identical to before. The split object duck-types the subset of the nl.NkiTensor
interface the MoE code uses (shape, dtype, view, [:, tile, slice] indexing).
"""

import os
from typing import List, Tuple

import nki.isa as nisa
import nki.language as nl


def split_weight_loads() -> int:
    """Number of parts each expert weight buffer is split into along its 512-tile dim (1 = off)."""
    try:
        return max(1, int(os.environ.get("VLLM_NEURON_MEGA_SPLIT_WEIGHT_LOADS", "1")))
    except ValueError:
        return 1


def tile_ranges(n_tiles: int, n_parts: int) -> List[Tuple[int, int]]:
    """Contiguous (start, count) tile ranges for `n_parts` parts (later parts get the remainder)."""
    n_parts = min(n_parts, n_tiles)
    base, rem = divmod(n_tiles, n_parts)
    out, start = [], 0
    for k in range(n_parts):
        cnt = base + (1 if k >= n_parts - rem else 0)
        out.append((start, cnt))
        start += cnt
    return out


class SplitWeightSB:
    """`n` SBUF tensors standing in for one [P, n_tiles, F] weight tensor split along dim 1."""

    def __init__(self, parts: List[nl.NkiTensor], ranges: List[Tuple[int, int]]):
        self.parts = parts
        self.ranges = ranges  # (tile_start, n_tiles) per part

    @classmethod
    def alloc(cls, shape, dtype, n_parts: int, name: str = None) -> "SplitWeightSB":
        p, n_tiles, f = shape
        ranges = tile_ranges(n_tiles, n_parts)
        parts = [
            nl.ndarray((p, cnt, f), dtype=dtype, buffer=nl.sbuf, **({"name": f"{name}_p{k}"} if name else {}))
            for k, (_, cnt) in enumerate(ranges)
        ]
        return cls(parts, ranges)

    @property
    def shape(self):
        p, _, f = self.parts[0].shape
        return (p, sum(cnt for _, cnt in self.ranges), f)

    @property
    def dtype(self):
        return self.parts[0].dtype

    def view(self, dtype) -> "SplitWeightSB":
        return SplitWeightSB([p.view(dtype) for p in self.parts], self.ranges)

    def part_of(self, tile: int) -> Tuple[nl.NkiTensor, int]:
        """(part tensor, tile index local to that part) for global tile `tile`."""
        for part, (start, cnt) in zip(self.parts, self.ranges):
            if start <= tile < start + cnt:
                return part, tile - start
        raise IndexError(f"tile {tile} out of range for {self.ranges}")

    def __getitem__(self, key):
        """Only the consumer pattern `[:, <int tile>, <free slice>]` is supported."""
        if not (isinstance(key, tuple) and len(key) == 3 and isinstance(key[1], int)):
            raise TypeError("SplitWeightSB supports only [:, tile, slice] indexing")
        part, local = self.part_of(key[1])
        return part[key[0], local, key[2]]

    def memset(self, value, name: str, **kw) -> None:
        for k, part in enumerate(self.parts):
            nisa.memset(dst=part[...], value=value, name=f"{name}_p{k}", **kw)

    def dma_load(self, src_view, name: str, p_rows: int = None, f_cols: int = None, **dma_kw) -> None:
        """One DMA per part: `src_view` is the [P, n_tiles, F] HBM view; part k gets its tile range.
        p_rows / f_cols restrict the destination rows / columns (padding cases)."""
        for k, (part, (start, cnt)) in enumerate(zip(self.parts, self.ranges)):
            src = src_view.slice(dim=1, start=start, end=start + cnt)
            dst = part[
                : (p_rows if p_rows is not None else part.shape[0]),
                :,
                : (f_cols if f_cols is not None else part.shape[2]),
            ]
            nisa.dma_copy(src=src, dst=dst, name=f"{name}_p{k}", **dma_kw)


# ---- helpers used by the loaders; behave exactly like the single-tensor code when the knob is off ----


def alloc_weight_sb(shape, dtype, name: str = None):
    n = split_weight_loads()
    if n > 1:
        return SplitWeightSB.alloc(shape, dtype, n, name)
    return nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf, **({"name": name} if name else {}))


def memset_weight_sb(weight_sb, value, name: str, **kw) -> None:
    if isinstance(weight_sb, SplitWeightSB):
        weight_sb.memset(value, name, **kw)
    else:
        nisa.memset(dst=weight_sb[...], value=value, name=name, **kw)


def dma_weight_sb(weight_sb, src_view, name: str, p_rows: int = None, f_cols: int = None, **dma_kw) -> None:
    """HBM [P, n_tiles, F] view -> weight buffer (one DMA, or one per part when split)."""
    if isinstance(weight_sb, SplitWeightSB):
        weight_sb.dma_load(src_view, name, p_rows=p_rows, f_cols=f_cols, **dma_kw)
        return
    if p_rows is not None:
        dst = weight_sb[:p_rows, :, :]
    elif f_cols is not None:
        dst = weight_sb[:, :, :f_cols]
    else:
        dst = weight_sb[...]
    nisa.dma_copy(src=src_view, dst=dst, name=name, **dma_kw)
