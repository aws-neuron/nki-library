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
GLM5.3 MLA decode: the W_UV absorb fused with the row-parallel output projection.

The back half of the layer, and the mirror of the front-fold's W_UK absorb: the query expanded into
the cache's latent space on the way in, the value contracts back out of it on the way out.

o_proj is ROW-parallel here, not column-parallel, and not by choice -- its contraction is
``num_heads * v_head_dim``, which is precisely the axis the attention block already shards its heads
on. So this kernel's output is a PARTIAL SUM over heads, and the caller's ReduceScatter both completes
that sum and re-shards tokens onto the MLP's layout.

The absorb and projection bodies are ported from the DeepSeek-V3.2 MLA decode attention core, which
already batches both over tokens and already accumulates o_proj over heads into a single PSUM bank
per hidden tile.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from .mla_decode_constants import F_MAX, P_MAX
from .mla_proj_constants import OutProjShape, get_out_proj_shape

_O_PROJ_PSUM_BANKS = 6
"""PSUM banks the o-projection may hold live at once (of 8). Each bank is one ``[P_MAX, F_MAX]`` fp32
accumulator; with T <= 32 tokens four hidden tiles share a bank in PE column bands, so 3 banks hold the
whole 6144-wide hidden and this cap is never reached. It bounds the pre-CP shape (T = 112, one tile
per bank), which then walks the hidden in groups of 6 tiles."""


@nki.jit
def mla_decode_out_proj(
    ctx: nl.NkiTensor,
    out_absorb_w: nl.NkiTensor,
    o_proj_w: nl.NkiTensor,
    output_buffer=nl.private_hbm,
    ctx_t_sbuf: nl.NkiTensor = None,
) -> nl.NkiTensor:
    """
    Absorb W_UV into this rank's latent attention output and project it through o_proj.

    Usage:
        Tuned for: GLM5.3 MLA decode on Trn2, block-sharded o_proj at TP16, post-CP-combine
        Applicable to: any absorbed-MLA output path whose o_proj is row-parallel on heads

    Args:
        ctx (nl.NkiTensor): [T, num_heads, C] @ HBM. This rank's latent attention output, already
            CP-combined. T here is the POST-ReduceScatter token count, not the count the attention
            core scored.
        out_absorb_w (nl.NkiTensor): [C, num_heads, v_head_dim] @ HBM. The value half of ``wkv_b`` for
            this rank's heads, stored LATENT-MAJOR: row ``c`` holds every head's ``v`` weights for
            latent ``c``. That is the contraction layout the absorb matmul wants on partitions, so the
            weight is loaded as ``C / 128`` contiguous 1 MB DMAs and never transposed on chip. (The
            checkpoint's ``[num_heads, v_head_dim, C]`` order costs 128 DMAs of 256-byte rows plus 128
            PE transposes per call; the weights are stored in this order once, offline.) Per-head, so
            the head shard already covers it and no collective is needed.
        o_proj_w (nl.NkiTensor): [num_heads * v_head_dim, hidden_shard] @ HBM. This rank's ROWS of the
            output projection. Its row count is asserted against ``num_heads * v_head_dim``, because
            that is what makes the output a partial sum rather than a complete one.
        output_buffer: Placement of the output, private HBM by default. ``nl.sbuf`` hands the partial
            straight to an SBUF ReduceScatter without an HBM round trip.
        ctx_t_sbuf (nl.NkiTensor): The caller's context already on chip in the transposed layout this
            kernel loads it into (``load_ctx_transposed``), or None to load ``ctx``. Given, ``ctx`` is
            its ``(shape, dtype)``.

    Returns:
        nl.NkiTensor: [T, hidden_shard] @ ``output_buffer``. A PARTIAL SUM over heads. The caller must
        reduce it across the head-sharded ranks; a ReduceScatter over those ranks completes the sum and
        re-shards tokens in one collective.

    Notes:
        ``hidden_shard`` is read off ``o_proj_w`` and never parameterized, so one kernel serves both
        schemes: pass the full hidden width for pure row-parallel (exit is one ReduceScatter), or a
        slice for the 2-D variant (exit needs a ReduceScatter over heads AND an AllGather over
        hidden).

        The o-projection weight streams once, CONTIGUOUSLY: one DMA per 128-row chunk covering the
        whole hidden width (1.5 MB, 12 KB per partition at the production shape), 32 DMAs per call.
        The hidden-tile-outer loop it replaces read the same bytes as 384 DMAs of ``[128, 512]`` --
        49k separate 1 KB row segments -- because it kept a single PSUM bank live. Here every hidden
        tile's accumulator is live at once, packed into PE COLUMN BANDS: the stationary is only T
        columns wide, so four copies of it sit side by side in 32-column bands of the array and four
        hidden tiles accumulate into four partition bands of one PSUM bank. Three banks hold 6144
        hidden, and matmuls in different bands stream their (different) weight tiles concurrently,
        which is also what lifts the PE past the 1/16th of the array a T-wide stationary fills.
        See ``_o_proj``.
    """

    shapes = get_out_proj_shape(ctx, out_absorb_w, o_proj_w)
    T, hidden_shard = shapes.num_tokens, shapes.hidden_shard

    if ctx_t_sbuf is None:
        ctx_t_sbuf = load_ctx_transposed(ctx, shapes)
    out_absorb_t_sbuf = _load_out_absorb(out_absorb_w, shapes)

    attn_sbuf = _out_absorb(ctx_t_sbuf, out_absorb_t_sbuf, shapes)

    # private_hbm by default: the caller feeds this partial sum straight into a ReduceScatter, which
    # reads a per-program source.
    attn_out = nl.ndarray((T, hidden_shard), dtype=shapes.dtype, buffer=output_buffer)
    _o_proj(attn_out, attn_sbuf, o_proj_w, shapes)

    return attn_out


def load_ctx_transposed(ctx: nl.NkiTensor, shapes: OutProjShape) -> nl.NkiTensor:
    """
    Loads the latent attention output with the latent axis on partitions, which the absorb contracts.

    Returns ``[P_MAX, num_latent_tiles * num_heads * T]``, holding latent chunk ``chunk`` of head
    ``head`` at column ``(chunk * num_heads + head) * T``. That is the layout ``_out_absorb`` indexes.
    """

    T, Nh, C = shapes.num_tokens, shapes.num_heads, shapes.kv_lora_dim
    nC = shapes.num_latent_tiles

    ctx_t_sbuf = nl.ndarray((P_MAX, nC * Nh * T), dtype=shapes.dtype, buffer=nl.sbuf)
    for head in range(Nh):
        head_sbuf = nl.ndarray((P_MAX, C), dtype=shapes.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=head_sbuf[0:T, 0:C], src=ctx[0:T, head, 0:C])

        for latent_tile in TiledRange(C, P_MAX):
            chunk_psum = nl.ndarray((P_MAX, P_MAX), dtype=shapes.dtype, buffer=nl.psum)
            nisa.nc_transpose(
                chunk_psum[0 : latent_tile.size, 0:T],
                head_sbuf[0:T, latent_tile.start_offset : latent_tile.end_offset],
            )

            base = (latent_tile.index * Nh + head) * T
            nisa.tensor_copy(
                dst=ctx_t_sbuf[0 : latent_tile.size, base : base + T],
                src=chunk_psum[0 : latent_tile.size, 0:T],
            )

    return ctx_t_sbuf


def _load_out_absorb(out_absorb_w: nl.NkiTensor, shapes: OutProjShape) -> nl.NkiTensor:
    """
    Loads the out-absorb weight with the latent axis on partitions, straight from HBM.

    Returns ``[P_MAX, num_latent_tiles, num_heads * v_head_dim]``: latent tile ``chunk`` at
    ``[.., chunk, ..]``, head ``head``'s full v width contiguous at column ``head * v_head_dim``.

    The weight arrives ``[C, num_heads, v_head_dim]``, so latent tile ``chunk`` is rows
    ``[chunk * 128, (chunk + 1) * 128)`` -- one DMA per tile, ``num_heads * v_head_dim * 2`` contiguous
    bytes per partition (8 KB at the production shape). Nothing is transposed here: the layout is
    produced once by the weight store instead of 128 times per decode step on the PE.
    """

    Nh, v_head_dim, C = shapes.num_heads, shapes.v_head_dim, shapes.kv_lora_dim
    nC = shapes.num_latent_tiles
    width = Nh * v_head_dim

    out_absorb_flat = out_absorb_w.reshape((C, width))
    out_absorb_t_sbuf = nl.ndarray((P_MAX, nC, width), dtype=shapes.dtype, buffer=nl.sbuf)
    for latent_tile in TiledRange(C, P_MAX):
        nisa.dma_copy(
            dst=out_absorb_t_sbuf[0 : latent_tile.size, latent_tile.index, 0:width],
            src=out_absorb_flat[latent_tile.start_offset : latent_tile.end_offset, 0:width],
            dge_mode=nisa.dge_mode.none,
        )

    return out_absorb_t_sbuf


def _out_absorb(
    ctx_t_sbuf: nl.NkiTensor,
    out_absorb_t_sbuf: nl.NkiTensor,
    shapes: OutProjShape,
) -> nl.NkiTensor:
    """
    Projects every token's latent attention output back out of the cache's latent space.

    Returns ``[P_MAX, num_v_tiles, T * num_heads]``, holding v-tile ``vt`` of head ``head`` for all
    tokens at ``[.., vt, head * T]``, with the within-tile v index on partitions -- which is already
    the contraction layout the o-projection wants, so nothing is transposed between the two.

    The v axis is tiled here because it is this matmul's STATIONARY FREE dim, hence the PSUM
    partition dim, and GLM5.3's 256 exceeds the 128 partitions available. Each v tile is a separate
    matmul chain accumulating over the latent.

    Computes ``attn = einsum("thc,hvc->thv", ctx, out_absorb_w)``.
    """

    T, Nh = shapes.num_tokens, shapes.num_heads
    v_head_dim, C = shapes.v_head_dim, shapes.kv_lora_dim
    nV = shapes.num_v_tiles

    attn_sbuf = nl.ndarray((P_MAX, nV, T * Nh), dtype=shapes.dtype, buffer=nl.sbuf)
    for head in range(Nh):
        for v_tile in TiledRange(v_head_dim, P_MAX):
            v_size = v_tile.size

            attn_psum = nl.ndarray((P_MAX, T), dtype=nl.float32, buffer=nl.psum)
            is_first_matmul = True
            for latent_tile in TiledRange(C, P_MAX):
                latent_size = latent_tile.size
                weight_base = head * v_head_dim + v_tile.start_offset
                latent_base = (latent_tile.index * Nh + head) * T

                nisa.nc_matmul(
                    dst=attn_psum[0:v_size, 0:T],
                    stationary=out_absorb_t_sbuf[0:latent_size, latent_tile.index, weight_base : weight_base + v_size],
                    moving=ctx_t_sbuf[0:latent_size, latent_base : latent_base + T],
                    accumulate=not is_first_matmul,
                )
                is_first_matmul = False

            nisa.tensor_copy(
                dst=attn_sbuf[0:v_size, v_tile.index, head * T : (head + 1) * T],
                src=attn_psum[0:v_size, 0:T],
            )

    return attn_sbuf


def _pe_column_band(num_tokens: int) -> int:
    """Narrowest PE column tile (32, 64 or 128) that holds a ``num_tokens``-wide stationary."""
    for band in (P_MAX // 4, P_MAX // 2, P_MAX):
        if num_tokens <= band:
            return band
    kernel_assert(False, f"num_tokens={num_tokens} exceeds the {P_MAX}-column PE array")
    return P_MAX


def _o_proj(
    output: nl.NkiTensor,
    attn_sbuf: nl.NkiTensor,
    o_proj_w: nl.NkiTensor,
    shapes: OutProjShape,
) -> None:
    """
    Contracts every head's attention output through this rank's o-projection rows and evicts it.

    The contraction is ``num_heads * v_head_dim``, walked as ``num_heads * num_v_tiles`` 128-row
    CHUNKS: row ``head * v_head_dim + v`` of ``o_proj_w`` pairs with v-tile ``v // P_MAX`` of head
    ``head``. That row order is the reference's, which flattens ``[.., num_heads, v_head_dim]`` before
    the projection.

    Loop order is chunk-outer, hidden-inner, so each chunk's weight rows load as ONE contiguous DMA
    over the whole hidden group (the rows are adjacent in HBM), and every hidden tile's accumulator
    is live for the whole stream. They fit because the stationary is only T columns wide: the PE
    array is tiled into ``P_MAX / band`` column bands (``band`` = 32 for T <= 32), band ``k`` holds
    its own copy of the stationary and writes PSUM partitions ``[k * band, k * band + T)``, so one
    ``[P_MAX, F_MAX]`` fp32 bank accumulates ``P_MAX / band`` hidden tiles. Hidden tile ``j`` of a
    group goes to band ``j // tiles_per_band`` and bank ``j % tiles_per_band`` -- band-major, so the
    tiles that share a band (and hence a partition range) cover a CONTIGUOUS hidden span and evict
    with one DMA per band. Matmuls in different bands run concurrently on the array.

    ``_O_PROJ_PSUM_BANKS`` caps the live banks; a hidden that needs more (only the pre-CP T = 112
    shape, one tile per bank) is walked in groups, each group re-reading its own weight columns.
    """

    T, Nh = shapes.num_tokens, shapes.num_heads
    v_head_dim, hidden_shard = shapes.v_head_dim, shapes.hidden_shard

    band = _pe_column_band(T)
    n_bands = P_MAX // band
    tiles = list(TiledRange(hidden_shard, F_MAX))
    chunks = [(head, v_tile) for head in range(Nh) for v_tile in TiledRange(v_head_dim, P_MAX)]
    group_tiles = n_bands * _O_PROJ_PSUM_BANKS

    out_sbuf = nl.ndarray((P_MAX, hidden_shard), dtype=shapes.dtype, buffer=nl.sbuf)
    for g0 in range(0, len(tiles), group_tiles):
        gtiles = tiles[g0 : g0 + group_tiles]
        tiles_per_band = div_ceil(len(gtiles), n_bands)
        cols0, cols1 = gtiles[0].start_offset, gtiles[-1].end_offset
        group_width = cols1 - cols0

        o_psum = [nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum) for _ in range(tiles_per_band)]
        for chunk_idx, (head, v_tile) in enumerate(chunks):
            v_size = v_tile.size
            row_start = head * v_head_dim + v_tile.start_offset

            # The chunk's rows are adjacent in HBM, so this is one contiguous group_width * 2 * v_size
            # byte read -- 1.5 MB at the production shape -- with pre-built descriptors.
            w_sbuf = nl.ndarray((P_MAX, group_width), dtype=o_proj_w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=w_sbuf[0:v_size, 0:group_width],
                src=o_proj_w[row_start : row_start + v_size, cols0:cols1],
                dge_mode=nisa.dge_mode.none,
            )

            for j, tile in enumerate(gtiles):
                k, bank = divmod(j, tiles_per_band)
                rows = slice(k * band, k * band + T)
                nisa.nc_matmul(
                    dst=o_psum[bank][rows, 0 : tile.size],
                    stationary=attn_sbuf[0:v_size, v_tile.index, head * T : (head + 1) * T],
                    moving=w_sbuf[0:v_size, tile.start_offset - cols0 : tile.end_offset - cols0],
                    accumulate=chunk_idx > 0,
                    tile_position=(0, k * band),
                    tile_size=(P_MAX, band),
                )

        # Evict on the partitions the band wrote, then one DMA per band moves its contiguous hidden
        # span to token rows [0, T) of the output -- the DMA is what crosses partitions.
        # The evictions alternate Vector and Scalar: they sit between the last matmul and the output's
        # collective.
        for j, tile in enumerate(gtiles):
            k, bank = divmod(j, tiles_per_band)
            rows = slice(k * band, k * band + T)
            nisa.tensor_copy(
                dst=out_sbuf[rows, tile.start_offset : tile.end_offset],
                src=o_psum[bank][rows, 0 : tile.size],
                engine=nisa.engine.vector if j % 2 == 0 else nisa.engine.scalar,
            )
        for k in range(n_bands):
            band_tiles = gtiles[k * tiles_per_band : (k + 1) * tiles_per_band]
            if not band_tiles:
                break
            c0, c1 = band_tiles[0].start_offset, band_tiles[-1].end_offset
            nisa.dma_copy(
                dst=output[0:T, c0:c1], src=out_sbuf[k * band : k * band + T, c0:c1], dge_mode=nisa.dge_mode.none
            )
