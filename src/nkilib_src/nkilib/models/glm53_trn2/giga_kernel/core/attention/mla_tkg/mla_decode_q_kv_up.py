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
GLM5.3 MLA decode: rank-local compute between the latent gather and query-head gather.

This kernel exists at this boundary because of the norms, not for convenience. ``q_norm`` and
``kv_norm`` are RMSNorms that reduce over the very axis the down-projection column-shards, and RoPE
rotates ``k_pe`` in pairs that a narrow shard splits, so all three have to run on the complete axis.
Everything from here on is per head: ``wq_b`` is column-sharded on heads and the W_UK absorb is
per-head, so a rank projects, rotates and absorbs ONLY the heads whose ``wq_b`` columns it holds.
This leaf deliberately performs no communication. The architecture-level attention block owns
the gather of the finished ``q_absorbed`` / ``q_pe`` shards, because that is where collective ordering
and LNC publication are defined.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from ...utils.trace_names import unique_name
from .mla_decode_constants import F_MAX, P_MAX
from .mla_proj_constants import QKvUpShape, get_q_kv_up_shape
from .mla_proj_primitives import (
    PSUM_BANKS,
    linear,
    load_gamma_broadcast,
    load_rope_tables,
    rmsnorm_inplace,
    rope_hf_halfsplit_inplace,
    transpose_into_k_tiles,
)

_ABSORB_HEAD_CHUNK = 8
"""Heads per absorb chunk of :func:`_absorb_head_chunk` at most: one weight DMA per nope tile (1 MB + 0.5 MB at
8 heads) and one PSUM eviction per (chunk, tensor) instead of one per head. :func:`_absorb_chunk` shrinks it
until the chunk's accumulator fits one PSUM bank."""
_PSUM_TOKEN_ALIGN = 8
"""Token stride of the chunk-wide PSUM tiles. Every per-head block then starts 16 B (bf16 transposes) or
32 B (fp32 accumulators) apart; the verifier rejects the 2 B spacing a one-token block would otherwise get."""
_PSUM_BANK_BYTES = F_MAX * 4
"""One PSUM bank per partition: 512 fp32."""


@nki.jit
def mla_decode_q_kv_up(
    q_latent: nl.NkiTensor,
    kv_row: nl.NkiTensor,
    q_norm_w: nl.NkiTensor,
    kv_norm_w: nl.NkiTensor,
    wq_b: nl.NkiTensor,
    q_absorb_w: nl.NkiTensor,
    cos: nl.NkiTensor,
    sin: nl.NkiTensor,
    num_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_lora_rank: int,
    norm_eps: float = 1e-6,
    query_in_sbuf: bool = False,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Normalize the gathered latents, project the query up, apply RoPE, and absorb W_UK.

    Usage:
        Tuned for: GLM5.3 MLA decode on Trn2, head-shard-8 query heads, post-AllGather latents. In an
            LNC2 launch both programs run it on the same inputs and publish identical outputs.
        Applicable to: any absorbed-MLA front-fold whose down-projections were column-sharded

    Args:
        q_latent (nl.NkiTensor): [T, q_lora_rank] @ HBM. The COMPLETE query latent, i.e. the
            AllGather of every rank's column slice. Completeness is asserted, because ``q_norm``
            divides by this width -- a forgotten AllGather would scale the norm by the shard degree
            and still produce finite, plausible numbers.
        kv_row (nl.NkiTensor): [T, R + C] @ HBM. The COMPLETE cache row, ``cat([k_pe, kv_latent])``,
            un-normalized and un-rotated.
        q_norm_w (nl.NkiTensor): [1, q_lora_rank] fp32 @ HBM. RMSNorm gamma for the query latent.
        kv_norm_w (nl.NkiTensor): [1, C] fp32 @ HBM. RMSNorm gamma for the KV latent. It covers the
            latent field ONLY: the model does not normalize ``k_pe``.
        wq_b (nl.NkiTensor): [q_lora_rank, cols] @ HBM, where ``cols`` is this rank's COLUMNS of the
            query up-projection and must be a whole number of heads dividing
            ``num_heads * (qk_nope + qk_rope)``. Pass the full width to run unsharded; pass ``1/degree``
            of it to shard it. The shard is on the projection's OUTPUT, not its contraction, so every
            dot product stays whole on one rank. This leaf returns that rank-local head shard; the
            attention orchestrator gathers it.
        q_absorb_w (nl.NkiTensor): [num_heads / degree, qk_nope, C] @ HBM. The nope half of ``wkv_b``
            for the heads whose ``wq_b`` columns THIS rank holds (group position ``r`` holds heads
            ``[r * num_heads / degree, (r + 1) * num_heads / degree)``), mapping a head's nope query into
            the cache's latent space. All ``num_heads`` when ``wq_b`` is unsharded.
        cos (nl.NkiTensor): [T, qk_rope // 2] fp32 @ HBM. Interleaved RoPE cosine table.
        sin (nl.NkiTensor): [T, qk_rope // 2] fp32 @ HBM. Interleaved RoPE sine table.
        num_heads (int): Query heads this rank ATTENDS over, i.e. the head width of the outputs; the
            rank projects and absorbs ``num_heads / degree`` of them. Cannot be derived: ``wq_b``
            flattens heads.
        qk_nope_head_dim (int): Per-head QK width RoPE does not rotate.
        qk_rope_head_dim (int): Per-head QK width RoPE rotates. Must be even.
        kv_lora_rank (int): Latent width C.
        norm_eps (float): Epsilon for both RMSNorms.
        query_in_sbuf (bool): Return the two query outputs as the SBUF tiles they are built in,
            ``q_pe_local`` P_MAX-tall with zeros past ``R``, for a caller that gathers them from SBUF.
            Skips their HBM publication.

    Returns:
        tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
            - q_absorbed_local [P_MAX, C / P_MAX, T, heads_local] @ HBM, feature-major; the SBUF
              tile with ``query_in_sbuf``.
            - q_pe_local [R, T, heads_local] @ HBM when head-sharded, feature-major. The degree-1
              path retains padded [P_MAX, T, num_heads]. The SBUF tile with ``query_in_sbuf``.
            - kv_row_new [T, R + C] @ HBM, normalized and rotated, bf16 LOGICAL.
            - q_latent_normed [T, q_lora_rank] @ HBM, the NORMALIZED query latent.

    Notes:
        ``q_latent_normed`` exists for the DSA indexer, which takes the same
        ``q_a_layernorm(q_a_proj(x))`` this kernel computes -- so it is published rather than
        recomputed. It is NOT the tensor ``mla_decode_down_proj`` returns: that one is un-normalized,
        because the norm reduces over the axis the down-projection column-shards and so has to wait for
        the AllGather. Feeding the down-projection's output straight to the indexer would silently skip
        the norm, which is why this output exists at all.

        The two query outputs are feature-major because that is the layout ``mla_decode_attention``
        indexes its score matmuls with: latent feature ``c`` of token ``t`` head ``h`` sits at
        ``[c % P_MAX, c // P_MAX, t, h]``. The per-head transposes here are what make the hand-over
        free rather than forcing the core to re-tile.

        ``kv_row_new`` stays LOGICAL bf16 and is NOT written to the cache. The attention core owns the
        cache write, because it quantizes to fp8 and packs to a 640-byte row, and it appends this
        step's rows out of band so a speculative sibling is never read back through HBM from a row the
        same kernel just wrote. Quantizing here would duplicate that and split the layout across two
        modules.

        The row is laid out ``[k_pe | kv_latent]``, which inverts DeepSeek's reference order of
        ``[k_latent | k_pe]``. Both fields are produced by the same down-projection, so the caller's
        ``wkv_a`` columns fix the order; putting ``k_pe`` first costs nothing and saves the core a
        transpose.
    """

    shapes = get_q_kv_up_shape(
        q_latent, kv_row, wq_b, q_absorb_w, num_heads, qk_nope_head_dim, qk_rope_head_dim, kv_lora_rank
    )
    # Trn2 only: on this target an accumulation into a slice of a packed [head, latent tile, token]
    # PSUM allocation keeps only the last nope tile's contribution, so the absorb accumulates per head
    # and latent tile (see _absorb_head_chunk).
    kernel_assert(nisa.get_nc_version() == nisa.nc_version.gen3, "mla_decode_q_kv_up targets Trn2")
    T, Nh = shapes.num_tokens, shapes.num_heads
    R = shapes.qk_rope_dim
    nC = shapes.num_latent_tiles

    cos_sbuf, sin_sbuf = load_rope_tables(cos, sin, T)

    # This rank's slice of the query: the heads whose wq_b columns it holds.
    degree = shapes.qk_packed_dim // wq_b.shape[1]
    heads_local = Nh // degree
    q_sbuf, q_latent_normed_sbuf = _q_norm_and_up_projection(q_latent, q_norm_w, wq_b, norm_eps, shapes)
    rope_hf_halfsplit_inplace(
        q_sbuf,
        cos_sbuf,
        sin_sbuf,
        shapes.qk_nope_dim,
        shapes.qk_head_dim,
        heads_local,
        T,
    )

    q_absorbed_local_sbuf = nl.ndarray((P_MAX, nC, T, heads_local), dtype=shapes.dtype, buffer=nl.sbuf)
    q_pe_local_sbuf = nl.ndarray((P_MAX, T, heads_local), dtype=shapes.dtype, buffer=nl.sbuf)
    # q_pe is declared P_MAX-tall because that is the attention core's contract, but only the first
    # qk_rope_dim partitions carry a value. Zero the tile once, over the full 128 partitions, so the
    # published tensor is deterministic instead of exposing whatever SBUF held: the core never reads
    # above qk_rope_dim, but a test comparing the whole tensor would otherwise see stale bytes. A
    # ragged memset of just the tail would trip the quadrant-alignment rule; a full-tile one is free.
    nisa.memset(q_pe_local_sbuf[0:P_MAX, 0:T, 0:heads_local], 0)
    heads_per_chunk, token_stride = _absorb_chunk(shapes)
    for head_chunk in TiledRange(heads_local, heads_per_chunk):
        _absorb_head_chunk(
            q_sbuf,
            q_absorb_w,
            shapes,
            head_chunk.start_offset,
            head_chunk.size,
            token_stride,
            q_absorbed_local_sbuf,
            q_pe_local_sbuf,
        )

    kv_row_sbuf = _kv_norm_and_rope(kv_row, kv_norm_w, cos_sbuf, sin_sbuf, norm_eps, shapes)

    # A head-sharded caller gathers the query shards itself, so they stay private to each program; an
    # unsharded caller takes them as the kernel's shared outputs.
    if query_in_sbuf:
        q_absorbed_out, q_pe_out = q_absorbed_local_sbuf, q_pe_local_sbuf
    else:
        query_output_buffer = nl.shared_hbm if degree == 1 else nl.private_hbm
        q_absorbed_out = nl.ndarray(
            (P_MAX, nC, T, heads_local),
            dtype=shapes.dtype,
            buffer=query_output_buffer,
            name=unique_name("q_absorbed_local_out"),
        )
        q_pe_output_shape = (P_MAX, T, heads_local) if degree == 1 else (R, T, heads_local)
        q_pe_out = nl.ndarray(
            q_pe_output_shape,
            dtype=shapes.dtype,
            buffer=query_output_buffer,
            name=unique_name("q_pe_local_out"),
        )
    kv_row_out = nl.ndarray((T, shapes.kv_row_dim), dtype=shapes.dtype, buffer=nl.shared_hbm)
    # Private: each program hands its own copy to the indexer that consumes it.
    q_latent_normed_out = nl.ndarray(
        (T, shapes.q_lora_rank),
        dtype=shapes.dtype,
        buffer=nl.private_hbm,
        name=unique_name("q_latent_normed_out"),
    )

    if not query_in_sbuf:
        nisa.dma_copy(
            dst=q_absorbed_out,
            src=q_absorbed_local_sbuf[0:P_MAX, 0:nC, 0:T, 0:heads_local],
        )
        nisa.dma_copy(
            dst=q_pe_out,
            src=q_pe_local_sbuf[0 : q_pe_output_shape[0], 0:T, 0:heads_local],
        )
    nisa.dma_copy(
        dst=kv_row_out[0:T, 0 : shapes.kv_row_dim],
        src=kv_row_sbuf[0:T, 0 : shapes.kv_row_dim],
        dge_mode=nisa.dge_mode.none,
    )
    nisa.dma_copy(
        dst=q_latent_normed_out[0:T, 0 : shapes.q_lora_rank],
        src=q_latent_normed_sbuf[0:T, 0 : shapes.q_lora_rank],
        dge_mode=nisa.dge_mode.none,
    )

    return q_absorbed_out, q_pe_out, kv_row_out, q_latent_normed_out


def _q_norm_and_up_projection(
    q_latent: nl.NkiTensor,
    q_norm_w: nl.NkiTensor,
    wq_b: nl.NkiTensor,
    eps: float,
    shapes: QKvUpShape,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Normalizes the gathered query latent and projects it up to this rank's wq_b columns.

    Returns the packed query ``[P_MAX, wq_b.shape[1]]``, each head's ``[q_nope | q_pe]`` concatenated,
    and the NORMALIZED latent it was built from, which the DSA indexer needs as its own input.

    Computes ``q = RMSNorm(q_latent, q_norm_w) @ wq_b``.

    The projection is tiled over HEAD GROUPS, because ``linear`` keeps one PSUM bank live per 512
    output columns across its whole K loop and so caps N at ``F_MAX * PSUM_BANKS`` = 4096. That is
    ``4096 / qk_head_dim`` heads at a time -- 16 at GLM5.3's 256 -- which only matters once a rank
    holds more than 16 heads, i.e. under a token shard rather than a head shard. Its own docstring
    prescribes exactly this ("Callers whose N exceeds that must tile N themselves in an outer loop"),
    and ``mla_decode_out_proj`` already does the same for hidden. The chunk boundary is a whole number
    of heads, so nothing downstream has to know the projection was split.
    """

    T, q_lora_rank, head_dim = shapes.num_tokens, shapes.q_lora_rank, shapes.qk_head_dim

    q_latent_sbuf, q_latent_tiles_sbuf = _q_norm_and_transpose(q_latent, q_norm_w, eps, shapes)

    # Only this rank's COLUMNS of wq_b. At the production sharding that is 1/8 of them, which is where
    # the 8x on both DMA and PE comes from: wq_b is 67.1 MB unsharded and read exactly once per rank.
    shard = wq_b.shape[1]

    chunk = (F_MAX * PSUM_BANKS // head_dim) * head_dim
    if shard <= chunk:
        q_shard_sbuf = linear(q_latent_tiles_sbuf, wq_b, T)
    else:
        q_shard_sbuf = nl.ndarray((P_MAX, shard), dtype=shapes.dtype, buffer=nl.sbuf)
        for n_tile in TiledRange(shard, chunk):
            n_start, n_end, n_size = n_tile.start_offset, n_tile.end_offset, n_tile.size
            part = linear(q_latent_tiles_sbuf, wq_b[0:q_lora_rank, n_start:n_end], T)
            nisa.tensor_copy(dst=q_shard_sbuf[0:T, n_start:n_end], src=part[0:T, 0:n_size])

    return q_shard_sbuf, q_latent_sbuf


def _q_norm_and_transpose(
    q_latent: nl.NkiTensor, q_norm_w: nl.NkiTensor, eps: float, shapes: QKvUpShape
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """Loads and RMS-normalizes the gathered query latent; returns it and its K-tiled transpose."""

    T, q_lora_rank = shapes.num_tokens, shapes.q_lora_rank

    q_latent_sbuf = nl.ndarray((P_MAX, q_lora_rank), dtype=shapes.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_latent_sbuf[0:T, 0:q_lora_rank], src=q_latent[0:T, 0:q_lora_rank], dge_mode=nisa.dge_mode.none)

    q_gamma_sbuf = load_gamma_broadcast(q_norm_w, T)
    rmsnorm_inplace(q_latent_sbuf[0:P_MAX, 0:q_lora_rank], q_gamma_sbuf, T, eps)

    return q_latent_sbuf, transpose_into_k_tiles(q_latent_sbuf[0:P_MAX, 0:q_lora_rank], T)


def _kv_norm_and_rope(
    kv_row: nl.NkiTensor,
    kv_norm_w: nl.NkiTensor,
    cos_sbuf: nl.NkiTensor,
    sin_sbuf: nl.NkiTensor,
    eps: float,
    shapes: QKvUpShape,
) -> nl.NkiTensor:
    """
    Normalizes the latent field of the gathered cache row and rotates its ``k_pe`` field.

    The two fields are treated separately because the model does: ``kv_a_layernorm`` covers the latent
    only, and RoPE covers ``k_pe`` only. The norm is handed a slice of exactly the latent field, so its
    mean cannot pick up ``k_pe``.
    """

    T, R, kv_row_dim = shapes.num_tokens, shapes.qk_rope_dim, shapes.kv_row_dim

    kv_row_sbuf = nl.ndarray((P_MAX, kv_row_dim), dtype=shapes.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=kv_row_sbuf[0:T, 0:kv_row_dim], src=kv_row[0:T, 0:kv_row_dim], dge_mode=nisa.dge_mode.none)

    kv_gamma_sbuf = load_gamma_broadcast(kv_norm_w, T)
    rmsnorm_inplace(kv_row_sbuf[0:P_MAX, R:kv_row_dim], kv_gamma_sbuf, T, eps)

    # One HF-half-split rope block covering k_pe, which occupies the start of the row.
    rope_hf_halfsplit_inplace(kv_row_sbuf, cos_sbuf, sin_sbuf, 0, R, 1, T)

    return kv_row_sbuf


def _absorb_chunk(shapes: QKvUpShape) -> tuple[int, int]:
    """
    Heads per absorb chunk and the token stride of its PSUM tiles.

    The chunk's fp32 accumulator ``[heads, latent tiles, token stride]`` is the largest tile and must fit
    one PSUM bank, so the chunk shrinks with the token count: 8 heads at the 8-token decode shape, one
    head at 112 tokens (where the tile is 1.75 KB on its own).
    """

    token_stride = div_ceil(shapes.num_tokens, _PSUM_TOKEN_ALIGN) * _PSUM_TOKEN_ALIGN
    acc_bytes_per_head = shapes.num_latent_tiles * token_stride * 4
    heads = max(1, min(_ABSORB_HEAD_CHUNK, _PSUM_BANK_BYTES // acc_bytes_per_head))
    kernel_assert(
        heads * acc_bytes_per_head <= _PSUM_BANK_BYTES,
        f"one head's absorb accumulator ({acc_bytes_per_head} B) exceeds a PSUM bank ({_PSUM_BANK_BYTES} B)",
    )
    return heads, token_stride


def _absorb_head_chunk(
    q_sbuf: nl.NkiTensor,
    q_absorb_w: nl.NkiTensor,
    shapes: QKvUpShape,
    h0: int,
    hc: int,
    Tp: int,
    q_absorbed_sbuf: nl.NkiTensor,
    q_pe_sbuf: nl.NkiTensor,
) -> None:
    """
    Splits heads ``[h0, h0 + hc)`` of the packed query into nope and rope halves and folds W_UK into
    the nope half, writing both outputs feature-major -- the layout the attention core's score matmuls
    want: ``q_absorbed[:, :, :, h] = einsum("td,dc->ct", q_nope[:, h], q_absorb_w[h])``.

    Two things are batched per chunk, both because at T=8 every per-head instruction is fixed overhead:

    * The absorb weight is staged with one DMA per nope tile, the nope row on partitions and
      ``(head, latent)`` on the free axis: two DMAs of 0.5-1 MB per 8 heads instead of two of 64-128 KB
      per head. A per-head form pays GpSimd descriptor generation for every DGE DMA; these use static
      descriptors. The source rows of one (head, nope) pair are contiguous 1 KB runs, which is what the
      pattern below reads.
    * The transposes of all ``hc`` heads land in chunk-wide PSUM tiles that are evicted once per
      (chunk, tensor): Vector copies per chunk instead of per head. A small
      PSUM->SBUF copy costs a fixed overhead regardless of size, so a per-head chain transpose -> copy
      -> matmul -> copy would pace the absorb. The absorb eviction permutes
      ``(head, tile, token)`` into the core's ``(tile, token, head)`` on the way out, through an access
      pattern on the PSUM source. ``Tp`` is the tiles' token stride (see ``_PSUM_TOKEN_ALIGN``).
    """

    qk_nope_dim, qk_rope_dim, qk_head_dim = shapes.qk_nope_dim, shapes.qk_rope_dim, shapes.qk_head_dim
    C, T, nN = shapes.kv_lora_dim, shapes.num_tokens, shapes.num_nope_tiles

    # The whole chunk's weight, one DMA per nope tile: element (d, h, c) of the tile is read from
    # q_absorb_w[h0 + h, tile_start + d, c].
    w_chunk_sbuf = nl.ndarray((P_MAX, nN, hc, C), dtype=shapes.dtype, buffer=nl.sbuf)
    for nope_tile in TiledRange(qk_nope_dim, P_MAX):
        nisa.dma_copy(
            dst=w_chunk_sbuf[0 : nope_tile.size, nope_tile.index, 0:hc, 0:C],
            src=q_absorb_w.ap(
                pattern=[[C, nope_tile.size], [qk_nope_dim * C, hc], [1, C]],
                offset=(h0 * qk_nope_dim + nope_tile.start_offset) * C,
            ),
            dge_mode=nisa.dge_mode.none,
        )

    # Transpose every head's q_nope (per nope tile, so the absorb contracts it on partitions) and q_pe
    # into chunk-wide PSUM tiles; one eviction per nope tile, one for q_pe.
    q_nope_psum = nl.ndarray((P_MAX, nN, hc, Tp), dtype=shapes.dtype, buffer=nl.psum)
    q_pe_psum = nl.ndarray((P_MAX, hc, Tp), dtype=shapes.dtype, buffer=nl.psum)
    for hi in range(hc):
        q_nope_start = (h0 + hi) * qk_head_dim
        q_pe_start = q_nope_start + qk_nope_dim
        for nope_tile in TiledRange(qk_nope_dim, P_MAX):
            nisa.nc_transpose(
                q_nope_psum[0 : nope_tile.size, nope_tile.index, hi, 0:T],
                q_sbuf[0:T, q_nope_start + nope_tile.start_offset : q_nope_start + nope_tile.end_offset],
            )
        nisa.nc_transpose(
            q_pe_psum[0:qk_rope_dim, hi, 0:T],
            q_sbuf[0:T, q_pe_start : q_pe_start + qk_rope_dim],
        )

    q_nope_chunk_sbuf = nl.ndarray((P_MAX, nN, hc, T), dtype=shapes.dtype, buffer=nl.sbuf)
    for nope_tile in TiledRange(qk_nope_dim, P_MAX):
        nisa.tensor_copy(
            dst=q_nope_chunk_sbuf[0 : nope_tile.size, nope_tile.index, 0:hc, 0:T],
            src=q_nope_psum[0 : nope_tile.size, nope_tile.index, 0:hc, 0:T],
        )
    # q_pe: (head, token) in PSUM -> (token, head) in the output.
    nisa.tensor_copy(
        dst=q_pe_sbuf[0:qk_rope_dim, 0:T, h0 : h0 + hc],
        src=q_pe_psum.ap(pattern=[[hc * Tp, qk_rope_dim], [1, T], [Tp, hc]], offset=0),
    )

    # Trn2 does not preserve accumulation into a slice of one packed [head, latent tile, token] PSUM
    # allocation: only the last nope tile's contribution comes back. So one simple PSUM tile is reused,
    # and each completed (head, latent tile) is evicted before the next one starts.
    acc_tile_psum = nl.ndarray((P_MAX, Tp), dtype=nl.float32, buffer=nl.psum)
    for hi in range(hc):
        for kv_tile in TiledRange(C, P_MAX):
            is_first_nope = True
            for nope_tile in TiledRange(qk_nope_dim, P_MAX):
                nisa.nc_matmul(
                    dst=acc_tile_psum[0 : kv_tile.size, 0:T],
                    stationary=w_chunk_sbuf[
                        0 : nope_tile.size,
                        nope_tile.index,
                        hi,
                        kv_tile.start_offset : kv_tile.end_offset,
                    ],
                    moving=q_nope_chunk_sbuf[0 : nope_tile.size, nope_tile.index, hi, 0:T],
                    accumulate=not is_first_nope,
                )
                is_first_nope = False
            nisa.tensor_copy(
                dst=q_absorbed_sbuf[
                    0 : kv_tile.size,
                    kv_tile.index,
                    0:T,
                    h0 + hi,
                ],
                src=acc_tile_psum[0 : kv_tile.size, 0:T],
            )
