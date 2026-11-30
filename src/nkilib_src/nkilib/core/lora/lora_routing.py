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

"""Multi-LoRA adapter loads and per-token routing shared by the QKV, output and MLP projections.

In decode each token's delta ``(x @ A[a]) @ B[a]`` uses only its own adapter ``a``; prefill loads its
single adapter with ``_load_adapter_rows``.
"""

from typing import Any, Sequence

import nki.isa as nisa
import nki.isa.constants as nisa_constants
import nki.language as nl

from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil, get_verified_program_sharding_info
from .lora_parameters import LoRAProjection

_P_MAX = nl.tile_size.pmax
# Step-2 output tile: one PSUM bank of fp32 per partition (also the matmul moving free-size limit).
_PSUM_F_MAX = nl.tile_size.psum_fmax
# Step-2 output tiles accumulated at once (PSUM banks); wider outputs are processed in groups.
_MAX_OUT_TILES = 4


def _rank_tiles(rank: int) -> list[int]:
    """Rank tile sizes (at most 128 rows each). Equal tiles when rank splits into ceil(rank / 128) or
    one more of them, so a [rank, out] B loads in one DMA; otherwise 128-row tiles and a remainder,
    loaded with two DMAs."""
    min_tile_count = div_ceil(rank, _P_MAX)
    for tile_count in (min_tile_count, min_tile_count + 1):
        if rank % tile_count == 0:
            return [rank // tile_count] * tile_count
    return [_P_MAX] * (min_tile_count - 1) + [rank - (min_tile_count - 1) * _P_MAX]


def _load_b_tiles(
    b_slots: nl.NkiTensor,
    rank: int,
    out_dim: int,
    offset: int,
    adapter_sb: nl.NkiTensor | None = None,
) -> list[nl.NkiTensor]:
    """Load B rows [0, rank) x columns [offset, offset + out_dim) of one slot (``offset`` includes
    the slot base) as one [rank tile, out_dim] SBUF view per rank tile, with one DMA for the
    equal-size tiles and one for a remainder. ``adapter_sb`` adds a runtime slot offset."""
    sizes = _rank_tiles(rank)
    row_stride = b_slots.shape[2]
    dynamic_offset = {}
    if adapter_sb != None:
        dynamic_offset = {"scalar_offset": adapter_sb, "indirect_dim": 0}
    num_equal_tiles = len(sizes) if sizes[-1] == sizes[0] else len(sizes) - 1
    rank_tile_size = sizes[0]
    dma_kwargs = {"oob_mode": nisa_constants.oob_mode.error, "dge_mode": nisa.dge_mode.hwdge} if dynamic_offset else {}
    b_equal = nl.ndarray((rank_tile_size, num_equal_tiles, out_dim), dtype=b_slots.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=b_equal,
        src=b_slots.ap(
            pattern=[[row_stride, rank_tile_size], [rank_tile_size * row_stride, num_equal_tiles], [1, out_dim]],
            offset=offset,
            **dynamic_offset,
        ),
        **dma_kwargs,
    )
    tiles = [b_equal[:, tile_idx, :] for tile_idx in range(num_equal_tiles)]
    if num_equal_tiles < len(sizes):
        tail = sizes[-1]
        b_tail = nl.ndarray((tail, out_dim), dtype=b_slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=b_tail,
            src=b_slots.ap(
                pattern=[[row_stride, tail], [1, out_dim]],
                offset=offset + num_equal_tiles * rank_tile_size * row_stride,
                **dynamic_offset,
            ),
            **dma_kwargs,
        )
        tiles.append(b_tail)
    return tiles


def _load_adapter_rows(
    slots: nl.NkiTensor,
    adapter_sb: nl.NkiTensor,
    row0: int,
    n_rows: int,
    width: int,
    name: str | None = None,
) -> list[nl.NkiTensor]:
    """Load rows [row0, row0 + n_rows) of one adapter's [rows, width] matrix into SBUF.

    Args:
        slots (nl.NkiTensor): [num_slots, rows, width] @ HBM, per-slot adapter matrices.
        adapter_sb (nl.NkiTensor): [1, 1] int32 @ SBUF, runtime slot id of the adapter to load.
        row0 (int): First row to load.
        n_rows (int): Number of rows to load.
        width (int): Row width of each slot's matrix.
        name (Optional[str]): Base name for the SBUF allocations ("<name>_full", "<name>_tail").

    Returns:
        tiles (list[nl.NkiTensor]): One [rows <= 128, width] SBUF view per 128 rows.

    Notes:
        - One DMA covers all full 128-row tiles and one more the remaining rows.
        - The runtime adapter offset is applied on the slot dimension of the full tensor with an
          explicit access pattern, never through a reshaped or permuted view.
    """
    n_full, tail = divmod(n_rows, _P_MAX)
    tiles = []
    if n_full > 0:
        full = nl.ndarray(
            (_P_MAX, n_full, width), dtype=slots.dtype, buffer=nl.sbuf, name=f"{name}_full" if name else None
        )
        nisa.dma_copy(
            dst=full,
            src=slots.ap(
                pattern=[[width, _P_MAX], [_P_MAX * width, n_full], [1, width]],
                offset=row0 * width,
                scalar_offset=adapter_sb,
                indirect_dim=0,
            ),
            oob_mode=nisa_constants.oob_mode.error,
            dge_mode=nisa.dge_mode.hwdge,
        )
        tiles = [full[:, tile_idx, :] for tile_idx in range(n_full)]
    if tail > 0:
        rest = nl.ndarray((tail, width), dtype=slots.dtype, buffer=nl.sbuf, name=f"{name}_tail" if name else None)
        nisa.dma_copy(
            dst=rest,
            src=slots.ap(
                pattern=[[width, tail], [1, width]],
                offset=(row0 + n_full * _P_MAX) * width,
                scalar_offset=adapter_sb,
                indirect_dim=0,
            ),
            oob_mode=nisa_constants.oob_mode.error,
            dge_mode=nisa.dge_mode.hwdge,
        )
        tiles.append(rest)
    return tiles


def _load_adapter_rows_concat(
    slots_list: Sequence[nl.NkiTensor],
    adapter_sb: nl.NkiTensor,
    n_rows: int,
    width: int,
) -> nl.NkiTensor:
    """Load one adapter's [n_rows, width] matrix from each of several slot tensors, side by side.

    Args:
        slots_list (Sequence[nl.NkiTensor]): Each [num_slots, n_rows, width] @ HBM, per-slot adapter matrices.
        adapter_sb (nl.NkiTensor): [1, 1] int32 @ SBUF, runtime slot id of the adapter to load.
        n_rows (int): Rows of each matrix; must be a multiple of 128.
        width (int): Row width of each matrix.

    Returns:
        nl.NkiTensor: [128, n_rows / 128, len(slots_list) * width] @ SBUF. Row tile j is [:, j, :], and
            matrix m occupies columns [m * width, (m + 1) * width), so one matmul can use all of them as
            a single moving operand.
    """
    n_tiles, rem = divmod(n_rows, _P_MAX)
    kernel_assert(rem == 0, f"_load_adapter_rows_concat requires n_rows % {_P_MAX} == 0, got {n_rows}")
    cat = nl.ndarray((_P_MAX, n_tiles, len(slots_list) * width), dtype=slots_list[0].dtype, buffer=nl.sbuf)
    for slot_idx, slots in enumerate(slots_list):
        nisa.dma_copy(
            dst=cat[:, :, slot_idx * width : (slot_idx + 1) * width],
            src=slots.ap(
                pattern=[[width, _P_MAX], [_P_MAX * width, n_tiles], [1, width]],
                offset=0,
                scalar_offset=adapter_sb,
                indirect_dim=0,
            ),
            oob_mode=nisa_constants.oob_mode.error,
            dge_mode=nisa.dge_mode.hwdge,
        )
    return cat


def _load_a_by_adapter(
    a_slots: nl.NkiTensor,
    adapter_sb: nl.NkiTensor,
    feat_in: int,
    rank: int,
    f_lo: int,
    f_hi: int,
    row_blocked: bool,
) -> dict[int, nl.NkiTensor]:
    """Load in-tiles [f_lo, f_hi) of adapter ``adapter_sb``'s A [feat_in, rank] from
    a_slots [num_slots, feat_in, rank].

    Returns {in_tile: [i_size, rank] SBUF view}. The selected full 128-row tiles are fetched with
    ONE dma; the partial last tile (index n_full) with one more. With ``row_blocked`` the full
    tiles use the layout of ``_load_x_t_row_blocked`` (partition p holds rows
    [p * n_full, (p + 1) * n_full)), so each partition reads one contiguous run instead of
    rank-sized pieces; otherwise tile t holds rows [t * 128, (t + 1) * 128).
    """
    n_full, tail = divmod(feat_in, _P_MAX)
    tiles = {}
    selected_hi = min(f_hi, n_full)
    num_selected = selected_hi - f_lo
    if num_selected > 0 and row_blocked:
        a_sel = nl.ndarray((_P_MAX, num_selected * rank), dtype=a_slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=a_sel,
            src=a_slots.ap(
                pattern=[[n_full * rank, _P_MAX], [1, num_selected * rank]],
                offset=f_lo * rank,
                scalar_offset=adapter_sb,
                indirect_dim=0,
            ),
            oob_mode=nisa_constants.oob_mode.error,
            dge_mode=nisa.dge_mode.hwdge,
        )
        for tile_idx in range(num_selected):
            tiles[f_lo + tile_idx] = a_sel[:, tile_idx * rank : (tile_idx + 1) * rank]
    elif num_selected > 0:
        a_sel = nl.ndarray((_P_MAX, num_selected, rank), dtype=a_slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=a_sel,
            src=a_slots.ap(
                pattern=[[rank, _P_MAX], [_P_MAX * rank, num_selected], [1, rank]],
                offset=f_lo * _P_MAX * rank,
                scalar_offset=adapter_sb,
                indirect_dim=0,
            ),
            oob_mode=nisa_constants.oob_mode.error,
            dge_mode=nisa.dge_mode.hwdge,
        )
        for tile_idx in range(num_selected):
            tiles[f_lo + tile_idx] = a_sel[:, tile_idx, :]
    if tail > 0 and f_hi > n_full:
        a_tail = nl.ndarray((tail, rank), dtype=a_slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=a_tail[0:tail, 0:rank],
            src=a_slots.ap(
                pattern=[[rank, tail], [1, rank]],
                offset=n_full * _P_MAX * rank,
                scalar_offset=adapter_sb,
                indirect_dim=0,
            ),
            oob_mode=nisa_constants.oob_mode.error,
            dge_mode=nisa.dge_mode.hwdge,
        )
        tiles[n_full] = a_tail
    return tiles


def _load_x_t_row_blocked(
    source: nl.NkiTensor, num_tokens: int, feat_in: int, source_is_transposed: bool, token_offset: int = 0
) -> list[nl.NkiTensor]:
    """Load X^T as per-in-tile [f_size, T] SBUF views matching ``_load_a_by_adapter``'s layout.

    Row-blocked layout: for the n_full full tiles, tile t / partition p holds input feature
    p * n_full + t (A uses the same mapping, so the contraction over features is unchanged). The
    partial last tile keeps the natural rows [n_full * 128, feat_in). ``token_offset`` selects rows
    [token_offset, token_offset + T) of a row-major source X [T_total, feat_in].
    """
    kernel_assert(
        token_offset == 0 or not source_is_transposed, "a token offset needs a row-major (non-transposed) source"
    )
    n_full, tail = divmod(feat_in, _P_MAX)
    tiles = []
    if n_full > 0:
        if source_is_transposed:
            # source X^T [feat_in, T]: partition p reads rows p*n_full .. p*n_full+n_full-1 (contiguous).
            x_all = nl.ndarray((_P_MAX, n_full * num_tokens), dtype=source.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=x_all,
                src=source.ap(pattern=[[n_full * num_tokens, _P_MAX], [1, n_full * num_tokens]], offset=0),
            )
            tiles = [x_all[:, tile_idx * num_tokens : (tile_idx + 1) * num_tokens] for tile_idx in range(n_full)]
        else:
            # source X [T, feat_in]: x_all[p, token, t] = X[token, p*n_full + t].
            x_all = nl.ndarray((_P_MAX, num_tokens, n_full), dtype=source.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=x_all,
                src=source.ap(
                    pattern=[[n_full, _P_MAX], [feat_in, num_tokens], [1, n_full]], offset=token_offset * feat_in
                ),
            )
            tiles = [x_all[:, :, tile_idx] for tile_idx in range(n_full)]
    if tail > 0:
        feat_start = n_full * _P_MAX
        tail_sb = nl.ndarray((tail, num_tokens), dtype=source.dtype, buffer=nl.sbuf)
        if source_is_transposed:
            nisa.dma_copy(dst=tail_sb, src=source[feat_start : feat_start + tail, 0:num_tokens])
        else:
            nisa.dma_transpose(
                dst=tail_sb, src=source[token_offset : token_offset + num_tokens, feat_start : feat_start + tail]
            )
        tiles.append(tail_sb)
    return tiles


def _load_b_by_adapter(
    b_slots: nl.NkiTensor, adapter_sb: nl.NkiTensor, rank: int, out_dim: int, col_offset: int
) -> list[nl.NkiTensor]:
    """Load adapter ``adapter_sb``'s B column window [col_offset : col_offset + out_dim] from
    b_slots [num_slots, rank, cols] as per-rank-tile [r_size, out_dim] SBUF views."""
    return _load_b_tiles(b_slots=b_slots, rank=rank, out_dim=out_dim, offset=col_offset, adapter_sb=adapter_sb)


def _per_token_inter(
    x_t_tiles: list[nl.NkiTensor],
    ids_sb: nl.NkiTensor,
    num_tokens: int,
    feat_in: int,
    rank: int,
    a_slots: nl.NkiTensor,
    f_lo: int,
    f_hi: int,
    row_blocked: bool,
    partial: list[nl.NkiTensor],
    col_start: int,
) -> None:
    """Step 1 over in-tiles [f_lo, f_hi), per token: stationary=A[a_t][in_tile, rank],
    moving=x_t^T[in_tile, 1] -> inter_t^T[rank, 1] in PSUM (accumulated over the in-tiles), copied
    as fp32 to column col_start + t of ``partial`` (per r-tile [r_size, n_cols])."""
    r_sizes = _rank_tiles(rank)
    n_r_tiles = len(r_sizes)
    for token_idx in range(num_tokens):
        adapter = ids_sb.ap(pattern=[[num_tokens, 1], [1, 1]], offset=token_idx)
        a_tiles = _load_a_by_adapter(
            a_slots=a_slots,
            adapter_sb=adapter,
            feat_in=feat_in,
            rank=rank,
            f_lo=f_lo,
            f_hi=f_hi,
            row_blocked=row_blocked,
        )
        for rank_tile_idx in range(n_r_tiles):
            rank_start = rank_tile_idx * r_sizes[0]
            r_size = r_sizes[rank_tile_idx]
            inter_psum = nl.ndarray((r_size, 1), dtype=nl.float32, buffer=nl.psum)
            for feat_tile_idx in range(f_lo, f_hi):
                f_size = x_t_tiles[feat_tile_idx].shape[0]
                nisa.nc_matmul(
                    dst=inter_psum[0:r_size, 0:1],
                    stationary=a_tiles[feat_tile_idx][0:f_size, rank_start : rank_start + r_size],
                    moving=x_t_tiles[feat_tile_idx][0:f_size, token_idx : token_idx + 1],
                    accumulate=(feat_tile_idx > f_lo),
                )
            nisa.tensor_copy(
                dst=partial[rank_tile_idx][0:r_size, col_start + token_idx : col_start + token_idx + 1],
                src=inter_psum[0:r_size, 0:1],
            )


def _per_token_output(
    partial: list[nl.NkiTensor],
    col_start: int,
    ids_sb: nl.NkiTensor,
    num_tokens: int,
    rank: int,
    proj: LoRAProjection,
    hidden_dtype: Any,
) -> None:
    """Step 2 for one projection; writes [T, out_dim] to ``out`` (SBUF directly, or one HBM DMA).

    Token t's inter (column col_start + t of ``partial``) is cast to ``hidden_dtype`` into column t of
    ``inter_sel[:, t, :]``, an otherwise-zero [rank, T] stationary. With moving=B[a_t][rank,
    out_tile] the matmul adds inter_t @ B[a_t] to output row t only, so all tokens accumulate into
    ONE [T, out_tile] PSUM tile (one PSUM->SBUF copy and one output DMA per projection).
    """
    b_slots, out, out_dim, b_col_start = proj.weights.B, proj.out, proj.out_dim, proj.b_col_start
    r_sizes = _rank_tiles(rank)
    n_r_tiles = len(r_sizes)
    n_o_tiles = div_ceil(out_dim, _PSUM_F_MAX)

    inter_sel = []
    for rank_tile_idx in range(n_r_tiles):
        r_size = r_sizes[rank_tile_idx]
        inter_tile = nl.ndarray((r_size, num_tokens, num_tokens), dtype=hidden_dtype, buffer=nl.sbuf)
        nisa.memset(dst=inter_tile, value=0.0)
        for token_idx in range(num_tokens):
            nisa.tensor_copy(
                dst=inter_tile[0:r_size, token_idx, token_idx : token_idx + 1],
                src=partial[rank_tile_idx][0:r_size, col_start + token_idx : col_start + token_idx + 1],
            )
        inter_sel.append(inter_tile)

    out_in_sbuf = out.buffer == nl.sbuf
    delta = out if out_in_sbuf else nl.ndarray((num_tokens, out_dim), dtype=nl.float32, buffer=nl.sbuf)
    for group_tile_start in range(0, n_o_tiles, _MAX_OUT_TILES):
        group_tile_count = min(_MAX_OUT_TILES, n_o_tiles - group_tile_start)
        group_col_start = group_tile_start * _PSUM_F_MAX
        group_width = min(group_tile_count * _PSUM_F_MAX, out_dim - group_col_start)
        psums = [
            nl.ndarray(
                (num_tokens, min(_PSUM_F_MAX, group_width - out_tile_idx * _PSUM_F_MAX)),
                dtype=nl.float32,
                buffer=nl.psum,
            )
            for out_tile_idx in range(group_tile_count)
        ]
        for token_idx in range(num_tokens):
            adapter = ids_sb.ap(pattern=[[num_tokens, 1], [1, 1]], offset=token_idx)
            b_tiles = _load_b_by_adapter(
                b_slots=b_slots,
                adapter_sb=adapter,
                rank=rank,
                out_dim=group_width,
                col_offset=b_col_start + group_col_start,
            )
            for out_tile_idx in range(group_tile_count):
                out_start = out_tile_idx * _PSUM_F_MAX
                o_size = min(_PSUM_F_MAX, group_width - out_start)
                for rank_tile_idx in range(n_r_tiles):
                    r_size = r_sizes[rank_tile_idx]
                    nisa.nc_matmul(
                        dst=psums[out_tile_idx][0:num_tokens, 0:o_size],
                        stationary=inter_sel[rank_tile_idx][0:r_size, token_idx, 0:num_tokens],
                        moving=b_tiles[rank_tile_idx][0:r_size, out_start : out_start + o_size],
                        accumulate=(token_idx > 0 or rank_tile_idx > 0),
                    )
        for out_tile_idx in range(group_tile_count):
            out_start = group_col_start + out_tile_idx * _PSUM_F_MAX
            o_size = min(_PSUM_F_MAX, out_dim - out_start)
            nisa.tensor_copy(
                dst=delta[0:num_tokens, out_start : out_start + o_size],
                src=psums[out_tile_idx][0:num_tokens, 0:o_size],
            )
    if not out_in_sbuf:
        nisa.dma_copy(dst=out[0:num_tokens, 0:out_dim], src=delta[0:num_tokens, 0:out_dim])


def _load_a_slot(
    a_slots: nl.NkiTensor,
    slot: int,
    feat_in: int,
    rank: int,
    f_lo: int,
    f_hi: int,
    row_blocked: bool,
) -> dict[int, nl.NkiTensor]:
    """Static-offset counterpart of ``_load_a_by_adapter`` for slot ``slot`` (same tile layout)."""
    base = slot * feat_in * rank
    n_full, tail = divmod(feat_in, _P_MAX)
    tiles = {}
    selected_hi = min(f_hi, n_full)
    num_selected = selected_hi - f_lo
    if num_selected > 0 and row_blocked:
        a_sel = nl.ndarray((_P_MAX, num_selected * rank), dtype=a_slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=a_sel,
            src=a_slots.ap(pattern=[[n_full * rank, _P_MAX], [1, num_selected * rank]], offset=base + f_lo * rank),
        )
        for tile_idx in range(num_selected):
            tiles[f_lo + tile_idx] = a_sel[:, tile_idx * rank : (tile_idx + 1) * rank]
    elif num_selected > 0:
        a_sel = nl.ndarray((_P_MAX, num_selected, rank), dtype=a_slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=a_sel,
            src=a_slots.ap(
                pattern=[[rank, _P_MAX], [_P_MAX * rank, num_selected], [1, rank]],
                offset=base + f_lo * _P_MAX * rank,
            ),
        )
        for tile_idx in range(num_selected):
            tiles[f_lo + tile_idx] = a_sel[:, tile_idx, :]
    if tail > 0 and f_hi > n_full:
        a_tail = nl.ndarray((tail, rank), dtype=a_slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=a_tail[0:tail, 0:rank],
            src=a_slots.ap(pattern=[[rank, tail], [1, rank]], offset=base + n_full * _P_MAX * rank),
        )
        tiles[n_full] = a_tail
    return tiles


def _load_b_slot(b_slots: nl.NkiTensor, slot: int, rank: int, out_dim: int, col_offset: int) -> list[nl.NkiTensor]:
    """Static-offset counterpart of ``_load_b_by_adapter`` for slot ``slot`` (same tiles)."""
    return _load_b_tiles(
        b_slots=b_slots, rank=rank, out_dim=out_dim, offset=slot * rank * b_slots.shape[2] + col_offset
    )


def _slot_masks(
    num_slots: int,
    num_tokens: int,
    rank: int,
    adapter_ids: nl.NkiTensor,
    token_offset: int = 0,
    mask_rows: int | None = None,
) -> dict[int, nl.NkiTensor]:
    """fp32 0/1 mask per non-base slot s, [mask_rows, T]: 1 where token token_offset + t is routed to slot s.

    ``mask_rows`` defaults to the first rank tile of ``_rank_tiles(rank)``; pass the largest rank tile of
    another tiling.
    """
    if mask_rows == None:
        mask_rows = _rank_tiles(rank)[0]
    ids_int = nl.ndarray((mask_rows, num_tokens), dtype=nl.int32, buffer=nl.sbuf)
    # The [T, 1] ids broadcast to every rank partition (partition stride 0).
    nisa.dma_copy(dst=ids_int, src=adapter_ids.ap(pattern=[[0, mask_rows], [1, num_tokens]], offset=token_offset))
    ids_float = nl.ndarray((mask_rows, num_tokens), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ids_float, src=ids_int)
    masks = {}
    for slot in range(1, num_slots):
        mask = nl.ndarray((mask_rows, num_tokens), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mask, data=ids_float, op0=nl.equal, operand0=float(slot))
        masks[slot] = mask
    return masks


def _slot_inter(
    x_t_tiles: list[nl.NkiTensor],
    num_tokens: int,
    feat_in: int,
    rank: int,
    a_slots: nl.NkiTensor,
    num_slots: int,
    f_lo: int,
    f_hi: int,
    row_blocked: bool,
    partial: list[nl.NkiTensor],
    col_start: int,
) -> None:
    """Step 1 per non-base slot s over in-tiles [f_lo, f_hi): stationary=A_s[in_tile, rank],
    moving=X^T[in_tile, T] -> inter_s^T[rank, T] in PSUM, copied as fp32 to columns
    col_start + (s - 1) * T + [0, T) of ``partial``. Every A load has a static address."""
    r_sizes = _rank_tiles(rank)
    n_r_tiles = len(r_sizes)
    for slot in range(1, num_slots):
        a_tiles = _load_a_slot(
            a_slots=a_slots,
            slot=slot,
            feat_in=feat_in,
            rank=rank,
            f_lo=f_lo,
            f_hi=f_hi,
            row_blocked=row_blocked,
        )
        slot_col_start = col_start + (slot - 1) * num_tokens
        for rank_tile_idx in range(n_r_tiles):
            rank_start = rank_tile_idx * r_sizes[0]
            r_size = r_sizes[rank_tile_idx]
            inter_psum = nl.ndarray((r_size, num_tokens), dtype=nl.float32, buffer=nl.psum)
            for feat_tile_idx in range(f_lo, f_hi):
                f_size = x_t_tiles[feat_tile_idx].shape[0]
                nisa.nc_matmul(
                    dst=inter_psum[0:r_size, 0:num_tokens],
                    stationary=a_tiles[feat_tile_idx][0:f_size, rank_start : rank_start + r_size],
                    moving=x_t_tiles[feat_tile_idx][0:f_size, 0:num_tokens],
                    accumulate=(feat_tile_idx > f_lo),
                )
            nisa.tensor_copy(
                dst=partial[rank_tile_idx][0:r_size, slot_col_start : slot_col_start + num_tokens],
                src=inter_psum[0:r_size, 0:num_tokens],
            )


def _slot_output(
    partial: list[nl.NkiTensor],
    col_start: int,
    masks: dict[int, nl.NkiTensor],
    num_slots: int,
    num_tokens: int,
    rank: int,
    proj: LoRAProjection,
    hidden_dtype: Any,
) -> None:
    """Step 2 for one projection on the slot path: sum over slots s >= 1 of (mask_s * inter_s) @ B_s.

    mask_s zeroes the tokens of other slots, so each token gets only its own adapter's delta. The
    masked inter is cast to ``hidden_dtype`` like the per-token path. Every slot accumulates into the
    same [T, out_tile] PSUM tiles; the output is written like ``_per_token_output``.
    """
    b_slots, out, out_dim, b_col_start = proj.weights.B, proj.out, proj.out_dim, proj.b_col_start
    r_sizes = _rank_tiles(rank)
    n_r_tiles = len(r_sizes)
    n_o_tiles = div_ceil(out_dim, _PSUM_F_MAX)

    masked = {}
    for slot in range(1, num_slots):
        slot_col_start = col_start + (slot - 1) * num_tokens
        masked[slot] = []
        for rank_tile_idx in range(n_r_tiles):
            r_size = r_sizes[rank_tile_idx]
            masked_tile = nl.ndarray((r_size, num_tokens), dtype=hidden_dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=masked_tile,
                data1=partial[rank_tile_idx][0:r_size, slot_col_start : slot_col_start + num_tokens],
                data2=masks[slot][0:r_size, 0:num_tokens],
                op=nl.multiply,
            )
            masked[slot].append(masked_tile)

    out_in_sbuf = out.buffer == nl.sbuf
    delta = out if out_in_sbuf else nl.ndarray((num_tokens, out_dim), dtype=nl.float32, buffer=nl.sbuf)
    for group_tile_start in range(0, n_o_tiles, _MAX_OUT_TILES):
        group_tile_count = min(_MAX_OUT_TILES, n_o_tiles - group_tile_start)
        group_col_start = group_tile_start * _PSUM_F_MAX
        group_width = min(group_tile_count * _PSUM_F_MAX, out_dim - group_col_start)
        psums = [
            nl.ndarray(
                (num_tokens, min(_PSUM_F_MAX, group_width - out_tile_idx * _PSUM_F_MAX)),
                dtype=nl.float32,
                buffer=nl.psum,
            )
            for out_tile_idx in range(group_tile_count)
        ]
        for slot in range(1, num_slots):
            b_tiles = _load_b_slot(
                b_slots=b_slots,
                slot=slot,
                rank=rank,
                out_dim=group_width,
                col_offset=b_col_start + group_col_start,
            )
            for out_tile_idx in range(group_tile_count):
                out_start = out_tile_idx * _PSUM_F_MAX
                o_size = min(_PSUM_F_MAX, group_width - out_start)
                for rank_tile_idx in range(n_r_tiles):
                    r_size = r_sizes[rank_tile_idx]
                    nisa.nc_matmul(
                        dst=psums[out_tile_idx][0:num_tokens, 0:o_size],
                        stationary=masked[slot][rank_tile_idx][0:r_size, 0:num_tokens],
                        moving=b_tiles[rank_tile_idx][0:r_size, out_start : out_start + o_size],
                        accumulate=(slot > 1 or rank_tile_idx > 0),
                    )
        for out_tile_idx in range(group_tile_count):
            out_start = group_col_start + out_tile_idx * _PSUM_F_MAX
            o_size = min(_PSUM_F_MAX, out_dim - out_start)
            nisa.tensor_copy(
                dst=delta[0:num_tokens, out_start : out_start + o_size],
                src=psums[out_tile_idx][0:num_tokens, 0:o_size],
            )
    if not out_in_sbuf:
        nisa.dma_copy(dst=out[0:num_tokens, 0:out_dim], src=delta[0:num_tokens, 0:out_dim])


def _zero_delta(proj: LoRAProjection, num_tokens: int) -> None:
    """Write an all-zero delta (no non-base slot exists)."""
    out, out_dim = proj.out, proj.out_dim
    if out.buffer == nl.sbuf:
        nisa.memset(dst=out[0:num_tokens, 0:out_dim], value=0.0)
    else:
        zero_sb = nl.ndarray((num_tokens, out_dim), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero_sb, value=0.0)
        nisa.dma_copy(dst=out[0:num_tokens, 0:out_dim], src=zero_sb)


def _lora_per_token_delta(
    num_tokens: int,
    source: nl.NkiTensor | Sequence[nl.NkiTensor],
    feat_in: int,
    projections: list[LoRAProjection],
    hidden_dtype: Any,
    adapter_ids: nl.NkiTensor,
    source_is_transposed: bool = False,
    token_offset: int = 0,
) -> None:
    """Per-token LoRA deltas for one or more projections sharing the same input.

    Per-token path: for every token, its adapter's A/B are read from the resident per-slot
    tensors by adapter id (``scalar_offset`` on the slot dim, hardware DGE). Slot path (when the
    batch has at least as many tokens as non-base slots): each slot's A/B is loaded once with a
    static address, step 1 runs for all tokens, and a 0/1 mask keeps only that slot's tokens, so
    weight loads follow the slot count and need no runtime offset. Both give each token exactly
    its own adapter's delta.

    Args:
        num_tokens (int): Number of token rows T (<= 128).
        source (Union[nl.NkiTensor, Sequence[nl.NkiTensor]]): LoRA input @ HBM, [T, feat_in] (or
            [feat_in, T] if ``source_is_transposed``), or a list of X^T SBUF tiles in natural feature
            order (tile i = features [128 i, 128 (i + 1))), e.g. an activation already resident in SBUF.
        feat_in (int): Input feature size (A may have more rows; they are not read).
        projections (list[LoRAProjection]): The projections sharing this input, all with the same
            slot count and rank (A [num_slots, >= feat_in, rank], B [num_slots, rank, cols]). Each
            ``out`` [T, out_dim] receives the delta: an SBUF tile is written directly (cast to its
            dtype), an HBM tensor (fp32) with one DMA.
        hidden_dtype (Any): dtype of the rank-sized intermediate.
        adapter_ids (nl.NkiTensor): [T, 1] int32 @ HBM, adapter slot per token (slot 0 = all-zero base).
        source_is_transposed (bool): ``source`` is already X^T [feat_in, T].
        token_offset (int): First token of this call within ``adapter_ids`` and, for a row-major HBM
            ``source``, within its rows. Lets a caller cover more than 128 tokens in 128-token calls.

    Returns:
        None: The deltas are written to each projection's ``out``.

    Notes:
        - Under LNC=2 both programs receive the same source and weights, so step 1 (the A loads and
          x @ A matmuls, the dominant cost) is split: each program covers half of the input tiles and
          the fp32 partial rank intermediates are exchanged with one sendrecv per call and summed.
        - The slot path is used when num_slots - 1 <= num_tokens (both static), else the per-token path.
        - Per-program outputs must be allocated by the caller in private_hbm: a kernel-allocated
          shared_hbm buffer is the same address for both programs.
    """
    kernel_assert(num_tokens <= _P_MAX, f"per-token LoRA supports up to {_P_MAX} tokens, got {num_tokens}")
    _, n_prgs, prg_id = get_verified_program_sharding_info("_lora_per_token_delta", (0, 1), 2)
    row_blocked = not isinstance(source, (list, tuple))
    if row_blocked:
        # A transposed source holds only this call's tokens.
        row_offset = 0 if source_is_transposed else token_offset
        x_t_tiles = _load_x_t_row_blocked(source, num_tokens, feat_in, source_is_transposed, row_offset)
    else:
        x_t_tiles = list(source)
        kernel_assert(
            len(x_t_tiles) == div_ceil(feat_in, _P_MAX),
            f"SBUF source must have one tile per 128 features: got {len(x_t_tiles)} tiles for "
            f"feat_in={feat_in} (expected {div_ceil(feat_in, _P_MAX)})",
        )
    n_f_tiles = len(x_t_tiles)

    # Slot path when it loads no more adapters than the per-token path (slot 0 is the zero base):
    # each non-base slot's A/B is loaded once with a static address and masked per token.
    num_slots = projections[0].weights.num_slots
    rank = projections[0].weights.rank
    if num_slots <= 1:
        for proj in projections:
            _zero_delta(proj, num_tokens)
        return
    use_slots = num_slots - 1 <= num_tokens

    if not use_slots:
        # All adapter ids in one DMA; each per-token weight load slices its id as the scalar offset.
        ids_sb = nl.ndarray((1, num_tokens), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids_sb, src=adapter_ids.ap(pattern=[[num_tokens, 1], [1, num_tokens]], offset=token_offset))

    split = n_prgs == 2 and n_f_tiles >= 2
    f_lo, f_hi = 0, n_f_tiles
    if split:
        half = div_ceil(n_f_tiles, 2)
        f_lo = prg_id * half
        f_hi = min(n_f_tiles, f_lo + half)

    # partial[rank_tile_idx]: [r_size, n_proj * per_proj] fp32. Per-token path: column p * T + t =
    # projection p, token t. Slot path: column p * (S - 1) * T + (s - 1) * T + t = projection p, slot s, token t.
    r_sizes = _rank_tiles(rank)
    n_r_tiles = len(r_sizes)
    per_proj = (num_slots - 1) * num_tokens if use_slots else num_tokens
    n_cols = len(projections) * per_proj
    partial = [
        nl.ndarray((r_sizes[rank_tile_idx], n_cols), dtype=nl.float32, buffer=nl.sbuf)
        for rank_tile_idx in range(n_r_tiles)
    ]
    for proj_idx, proj in enumerate(projections):
        if use_slots:
            _slot_inter(
                x_t_tiles=x_t_tiles,
                num_tokens=num_tokens,
                feat_in=feat_in,
                rank=rank,
                a_slots=proj.weights.A,
                num_slots=num_slots,
                f_lo=f_lo,
                f_hi=f_hi,
                row_blocked=row_blocked,
                partial=partial,
                col_start=proj_idx * per_proj,
            )
        else:
            _per_token_inter(
                x_t_tiles=x_t_tiles,
                ids_sb=ids_sb,
                num_tokens=num_tokens,
                feat_in=feat_in,
                rank=rank,
                a_slots=proj.weights.A,
                f_lo=f_lo,
                f_hi=f_hi,
                row_blocked=row_blocked,
                partial=partial,
                col_start=proj_idx * per_proj,
            )

    if split:
        for rank_tile_idx in range(n_r_tiles):
            r_size = r_sizes[rank_tile_idx]
            remote = nl.ndarray((r_size, n_cols), dtype=nl.float32, buffer=nl.sbuf)
            nisa.sendrecv(
                src=partial[rank_tile_idx][0:r_size, 0:n_cols],
                dst=remote[0:r_size, 0:n_cols],
                send_to_rank=1 - prg_id,
                recv_from_rank=1 - prg_id,
                pipe_id=0,
            )
            nisa.tensor_tensor(
                dst=partial[rank_tile_idx][0:r_size, 0:n_cols],
                data1=partial[rank_tile_idx][0:r_size, 0:n_cols],
                data2=remote[0:r_size, 0:n_cols],
                op=nl.add,
            )

    if use_slots:
        masks = _slot_masks(num_slots, num_tokens, rank, adapter_ids, token_offset)
        for proj_idx, proj in enumerate(projections):
            _slot_output(
                partial=partial,
                col_start=proj_idx * per_proj,
                masks=masks,
                num_slots=num_slots,
                num_tokens=num_tokens,
                rank=rank,
                proj=proj,
                hidden_dtype=hidden_dtype,
            )
    else:
        for proj_idx, proj in enumerate(projections):
            _per_token_output(
                partial=partial,
                col_start=proj_idx * per_proj,
                ids_sb=ids_sb,
                num_tokens=num_tokens,
                rank=rank,
                proj=proj,
                hidden_dtype=hidden_dtype,
            )
