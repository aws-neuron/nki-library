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

"""Primitives shared by the GLM5.3 MLA decode projection kernels: linear, RMSNorm, RoPE, transpose."""

import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from .mla_decode_constants import F_MAX, P_MAX

PSUM_BANKS = 8
"""PSUM banks available to one kernel. A ``[P_MAX, F_MAX]`` fp32 tile occupies exactly one."""

BATCH_LOAD_MAX_N = 256
"""
Widest weight (columns) that ``linear`` loads whole, with ONE strided DMA, instead of one DMA per k-tile.

A per-k-tile load of ``w[K, N]`` moves ``P_MAX`` runs of ``N * 2`` bytes: at N <= 256 that is <= 512 B per
partition per DMA, so the load is descriptor-bound (the indexer's ``wk`` [6144, 128] and
``weights_proj`` [6144, 32] and the down-projection's ``wkv_a`` [6144, 144] are such weights), and each
of the 48 loads is a Sync WRITE plus a semaphore the k-tile's matmuls wait on. Loading the whole weight into
``[P_MAX, K / P_MAX, N]`` with one access-pattern DMA replaces those with one instruction; the runs are
the same size but the issue and dependency chain are gone, and the tile stays small (<= 14 KB per
partition at these shapes). Wide weights keep the per-tile loads: their DMAs are already efficient, and
tile-by-tile loading overlaps the k-loop with the transfer, which a single whole-weight DMA would not.
"""


_PSUM_BANK_BYTES = 2048


def pe_column_band(num_tokens: int) -> int:
    """Narrowest PE column tile (32, 64 or 128) that holds a ``num_tokens``-wide stationary."""
    for band in (P_MAX // 4, P_MAX // 2, P_MAX):
        if num_tokens <= band:
            return band
    kernel_assert(False, f"num_tokens={num_tokens} exceeds the {P_MAX}-column PE array")
    return P_MAX


def load_weight_columns(weights: tuple) -> nl.NkiTensor:
    """
    Load narrow weights side by side as one ``[P_MAX, K / P_MAX, sum(N)]`` k-tiled SBUF tile.

    Each ``w[K, N_i]`` arrives with one strided DMA into its own column range, the layout ``linear``
    loads a single narrow weight into, so ``linear(..., w_tiles_sbuf=...)`` runs them as one wider
    projection: the fixed per-matmul cost is paid once per k-tile instead of once per weight.
    """
    K = weights[0].shape[0]
    kernel_assert(
        K % P_MAX == 0 and all(w.shape[0] == K for w in weights),
        f"concatenated weights need one contraction width, a multiple of {P_MAX}",
    )
    n_k_tiles = K // P_MAX
    N = sum(w.shape[1] for w in weights)
    tiles = nl.ndarray((P_MAX, n_k_tiles, N), dtype=weights[0].dtype, buffer=nl.sbuf)
    c0 = 0
    for w in weights:
        n = w.shape[1]
        w_tiled = w.reshape((n_k_tiles, P_MAX, n))
        nisa.dma_copy(
            dst=tiles[0:P_MAX, 0:n_k_tiles, c0 : c0 + n],
            src=w_tiled.ap(pattern=[[n, P_MAX], [P_MAX * n, n_k_tiles], [1, n]], offset=0),
            dge_mode=nisa.dge_mode.none,
        )
        c0 += n
    return tiles


def linear(
    stationary_tiles_sbuf: nl.NkiTensor,
    w_hbm: nl.NkiTensor | None,
    P: int,
    pe_bands: bool = False,
    w_tiles_sbuf: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """
    Computes ``y[P, N] = x[P, K] @ w_hbm[K, N]`` from an already K-tiled stationary operand.

    The weight is the MOVING operand and the stationary is only ``P`` tokens wide, so a plain matmul
    would drive 8 of the PE array's 128 columns and the weight tiles would stream one at a time. The
    array is therefore split into ``P_MAX / band`` column bands (``band`` = 32 at ``P <= 32``): band
    ``b`` holds its own copy of the stationary (``tile_position=(0, b * band)``), accumulates its
    chain in PSUM partitions ``[b * band, b * band + P)``, and bands run concurrently. The independent
    chains are the ``F_MAX``-wide n tiles; where there are fewer of them than bands (``wq_a``: N = 512,
    one tile) every n tile is split into ``subs`` column ranges so each band has a chain. The fp32 K
    accumulation order of every output element is unchanged, so the result is bit-identical to the
    single-band walk. Bands other than 0 land on partitions ``[b * band, ..)`` and are moved to rows
    ``[0, P)`` by one SBUF->SBUF DMA per chain -- the DMA is what crosses partitions.

    Every chain keeps its PSUM region live across the whole K loop, so N is bounded by PSUM capacity:
    ``ceil(chains / bands)`` banks. Callers whose N exceeds ``F_MAX * PSUM_BANKS`` must tile N
    themselves in an outer loop -- see ``mla_decode_out_proj``, where hidden is 6144.

    Weights up to ``BATCH_LOAD_MAX_N`` columns are loaded whole with one strided DMA; wider ones one
    k-tile at a time, overlapping the K loop (see ``BATCH_LOAD_MAX_N``). ``w_tiles_sbuf`` instead
    passes a weight already loaded as ``[P_MAX, K / P_MAX, N]`` (see ``load_weight_columns``), and
    ``w_hbm`` is then None.

    ``pe_bands`` is a per-call-site choice. On Trn2 the bands pay in ``indexer_q_proj`` and
    ``mla_decode_down_proj`` and cost in ``indexer_kv_score`` and ``mla_decode_q_kv_up``: there the
    kernel is bound by its per-chunk dependency chain, and splitting one matmul into several narrower
    ones lengthens the chain the loop waits on.
    """
    if w_tiles_sbuf is not None:
        K, N = w_tiles_sbuf.shape[1] * P_MAX, w_tiles_sbuf.shape[2]
    else:
        K, N = w_hbm.shape[0], w_hbm.shape[1]
    kernel_assert(
        stationary_tiles_sbuf.shape[1] == div_ceil(K, P_MAX) * P,
        f"stationary packing {stationary_tiles_sbuf.shape[1]} must equal div_ceil(K={K}, {P_MAX}) * P={P}",
    )
    band = pe_column_band(P) if pe_bands else P_MAX
    n_bands = P_MAX // band
    n_tiles = list(TiledRange(N, F_MAX))
    subs = max(1, n_bands // len(n_tiles))
    # Chain c covers columns [c0, c1) of one n tile and lives in band c % n_bands of bank c // n_bands.
    chains = []
    for n_tile in n_tiles:
        width = div_ceil(n_tile.size, subs)
        for sub in range(subs):
            c0 = n_tile.start_offset + sub * width
            c1 = min(n_tile.end_offset, c0 + width)
            if c0 < c1:
                chains.append((c0, c1))
    n_banks = div_ceil(len(chains), n_bands)
    kernel_assert(
        n_banks <= PSUM_BANKS,
        f"N={N} needs {n_banks} PSUM banks but only {PSUM_BANKS} exist; tile N in the caller",
    )
    acc_psums = []
    for _ in range(n_banks):
        acc_psums.append(nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum))

    n_k_tiles = div_ceil(K, P_MAX)
    batched = w_tiles_sbuf is not None or (N <= BATCH_LOAD_MAX_N and K % P_MAX == 0)
    w_all_sbuf = w_tiles_sbuf
    if batched and w_all_sbuf is None:
        # Whole weight in one DMA: partition p receives rows p, p + P_MAX, ... as k-tile columns. The
        # reshape is also the contiguity check -- ``.ap`` addresses storage, so a column-sliced view
        # (a wider row stride than N) must not reach it; ``reshape`` refuses a non-contiguous view.
        w_tiled = w_hbm.reshape((n_k_tiles, P_MAX, N))
        w_all_sbuf = nl.ndarray((P_MAX, n_k_tiles, N), dtype=w_hbm.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=w_all_sbuf,
            src=w_tiled.ap(pattern=[[N, P_MAX], [P_MAX * N, n_k_tiles], [1, N]], offset=0),
            dge_mode=nisa.dge_mode.none,
        )

    is_first_k = True
    for k_tile in TiledRange(K, P_MAX):
        k_start, k_end, k_size = k_tile.start_offset, k_tile.end_offset, k_tile.size

        if batched:
            w_moving = w_all_sbuf[0:k_size, k_tile.index, 0:N]
        else:
            w_moving_sbuf = nl.ndarray((P_MAX, N), dtype=w_hbm.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=w_moving_sbuf[0:k_size, 0:N], src=w_hbm[k_start:k_end, 0:N], dge_mode=nisa.dge_mode.none)
            w_moving = w_moving_sbuf[0:k_size, 0:N]

        stationary_tile_start = k_tile.index * P
        for c, (c0, c1) in enumerate(chains):
            b, bank = c % n_bands, c // n_bands
            rows = slice(b * band, b * band + P)
            nisa.nc_matmul(
                dst=acc_psums[bank][rows, 0 : c1 - c0],
                stationary=stationary_tiles_sbuf[0:k_size, stationary_tile_start : stationary_tile_start + P],
                moving=w_moving[:, c0:c1],
                accumulate=not is_first_k,
                tile_position=(0, b * band),
                tile_size=(P_MAX, band),
            )
        is_first_k = False

    # Evict each chain on the partitions its band wrote (the fp32 -> output cast happens here, as
    # before), then bring bands 1.. down to rows [0, P).
    out_sbuf = nl.ndarray((P_MAX, N), dtype=stationary_tiles_sbuf.dtype, buffer=nl.sbuf)
    band_sbuf = nl.ndarray((P_MAX, N), dtype=stationary_tiles_sbuf.dtype, buffer=nl.sbuf)
    for c, (c0, c1) in enumerate(chains):
        b, bank = c % n_bands, c // n_bands
        rows = slice(b * band, b * band + P)
        if b == 0:
            nisa.tensor_copy(dst=out_sbuf[rows, c0:c1], src=acc_psums[bank][rows, 0 : c1 - c0])
        else:
            nisa.tensor_copy(dst=band_sbuf[rows, c0:c1], src=acc_psums[bank][rows, 0 : c1 - c0])
            nisa.dma_copy(dst=out_sbuf[0:P, c0:c1], src=band_sbuf[rows, c0:c1], dge_mode=nisa.dge_mode.none)
    return out_sbuf


def transpose_into_k_tiles(x_sbuf: nl.NkiTensor, P: int) -> nl.NkiTensor:
    """
    Tiles ``[P, K]`` across K, transposed so K lands on partitions.

    Returns ``[P_MAX, div_ceil(K, P_MAX) * P]``, the packing ``linear`` expects: k-tile ``i``
    occupies columns ``[i * P, (i + 1) * P)``.
    """

    dtype, K = x_sbuf.dtype, x_sbuf.shape[1]
    n_k_tiles = div_ceil(K, P_MAX)

    tiles_sbuf = nl.ndarray((P_MAX, n_k_tiles * P), dtype=dtype, buffer=nl.sbuf)

    # A 2-byte transpose lands at column j * P of the bank: PSUM writes must be 4-byte aligned, so P even.
    if K % P_MAX == 0 and P % 2 == 0 and dtype in (nl.bfloat16, nl.float16):
        # As many transposes as one 2 KiB PSUM bank holds land side by side, then ONE eviction per bank:
        # at P = 8 one copy replaces 48, each of which was mostly fixed cost on the Vector queue.
        per_bank = max(1, (_PSUM_BANK_BYTES // 2) // P)
        for t0 in range(0, n_k_tiles, per_bank):
            group = min(per_bank, n_k_tiles - t0)
            group_psum = nl.ndarray((P_MAX, group * P), dtype=dtype, buffer=nl.psum)
            for j in range(group):
                k0 = (t0 + j) * P_MAX
                nisa.nc_transpose(group_psum[0:P_MAX, j * P : (j + 1) * P], x_sbuf[0:P, k0 : k0 + P_MAX])
            nisa.tensor_copy(dst=tiles_sbuf[0:P_MAX, t0 * P : (t0 + group) * P], src=group_psum[0:P_MAX, 0 : group * P])
        return tiles_sbuf

    for tile in TiledRange(K, P_MAX):
        tile_psum = nl.ndarray((P_MAX, P_MAX), dtype=dtype, buffer=nl.psum)
        nisa.nc_transpose(tile_psum[0 : tile.size, 0:P], x_sbuf[0:P, tile.start_offset : tile.end_offset])

        tile_start = tile.index * P
        nisa.tensor_copy(dst=tiles_sbuf[0 : tile.size, tile_start : tile_start + P], src=tile_psum[0 : tile.size, 0:P])

    return tiles_sbuf


def broadcast_row_values(vals_sbuf: nl.NkiTensor, rows: int) -> nl.NkiTensor:
    """
    ``[P_MAX, rows]`` fp32 with ``out[p, r] = vals_sbuf[r, 0]`` on every partition, exactly.

    ``vals_sbuf`` is ``[>= rows, 1]`` fp32, one value per row lane. One fp32 matmul: the values ride the
    stationary, broadcast along its free axis, against a ``rows x rows`` identity, so each output is a
    single product with 1.0. A partition broadcast has no Vector or Scalar form, and a DMA from SBUF
    cannot step its partition by 0.
    """
    stationary = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=stationary[0:rows, 0:P_MAX], src=vals_sbuf[0:rows, 0:1].broadcast(1, P_MAX))
    # identity[k, r] = (k == r): iota k - r, compared with 0.
    diff = nl.ndarray((P_MAX, P_MAX), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(diff[0:rows, 0:rows], pattern=[[-1, rows]], offset=0, channel_multiplier=1)
    identity = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=identity[0:rows, 0:rows], data=diff[0:rows, 0:rows], op0=nl.equal, operand0=0.0)
    out_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(
        dst=out_psum[0:P_MAX, 0:rows], stationary=stationary[0:rows, 0:P_MAX], moving=identity[0:rows, 0:rows]
    )
    out = nl.ndarray((P_MAX, rows), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=out_psum[0:P_MAX, 0:rows])
    return out


def k_tile_columns(vec_hbm: nl.NkiTensor) -> nl.NkiTensor:
    """
    A ``[1, K]`` HBM vector as fp32 ``[P_MAX, K / P_MAX]`` in ``transpose_into_k_tiles``' layout:
    ``out[p, i] = vec[i * P_MAX + p]``, exactly.

    The vector loads as ``K / P_MAX`` contiguous rows and transposes through one fp32 matmul against an
    identity, each output a single product with 1.0 (a strided DMA would move every element alone).
    """
    K = vec_hbm.shape[1]
    n_k = K // P_MAX
    kernel_assert(K % P_MAX == 0 and n_k <= P_MAX, f"k_tile_columns needs a whole number of at most {P_MAX} tiles")
    rows = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows[0:n_k, 0:P_MAX], src=vec_hbm.reshape((n_k, P_MAX)))
    diff = nl.ndarray((P_MAX, P_MAX), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(diff[0:n_k, 0:n_k], pattern=[[-1, n_k]], offset=0, channel_multiplier=1)
    identity = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=identity[0:n_k, 0:n_k], data=diff[0:n_k, 0:n_k], op0=nl.equal, operand0=0.0)
    out_psum = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=out_psum[0:P_MAX, 0:n_k], stationary=rows[0:n_k, 0:P_MAX], moving=identity[0:n_k, 0:n_k])
    out = nl.ndarray((P_MAX, n_k), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=out_psum[0:P_MAX, 0:n_k])
    return out


def rmsnorm_inplace(x_sbuf: nl.NkiTensor, gamma_sbuf: nl.NkiTensor, P: int, eps: float) -> None:
    """
    Applies ``x *= rsqrt(mean(x^2) + eps) * gamma`` in place over ``x_sbuf[P, F]``.

    F is the tile's full free width, so a caller normalizing one FIELD of a wider row must pass a
    slice of exactly that field -- passing the whole row would fold the other field into the mean.
    """

    F = x_sbuf.shape[1]

    squares_discard = nl.ndarray((P_MAX, F), dtype=nl.float32, buffer=nl.sbuf)
    inv_rms = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(
        dst=squares_discard[0:P, 0:F],
        op=nl.square,
        data=x_sbuf[0:P, 0:F],
        reduce_op=nl.add,
        reduce_res=inv_rms[0:P, 0:1],
    )

    # The mean's 1/F and the eps fold into the activation's scale and bias: rsqrt(sum/F + eps).
    nisa.activation(inv_rms[0:P, 0:1], op=nl.rsqrt, data=inv_rms[0:P, 0:1], scale=1.0 / F, bias=eps)

    nisa.scalar_tensor_tensor(
        dst=x_sbuf[0:P, 0:F],
        data=x_sbuf[0:P, 0:F],
        op0=nl.multiply,
        operand0=inv_rms[0:P, 0:1],
        op1=nl.multiply,
        operand1=gamma_sbuf[0:P, 0:F],
    )


def rope_hf_halfsplit_inplace(
    x_sbuf: nl.NkiTensor,
    cos_sbuf: nl.NkiTensor,
    sin_sbuf: nl.NkiTensor,
    col_offset: int,
    block_stride: int,
    n_rope_blocks: int,
    P: int,
) -> None:
    """
    Applies HF GLM MLA RoPE in place and emits each rotated field in half-split order.

    HF's ``apply_rotary_pos_emb_interleave`` reads pairs ``(2i, 2i + 1)`` from the input field, but
    concatenates the outputs as ``[all rotated-even, all rotated-odd]``. The partition and block
    strides remain unchanged, so only the ordering within each RoPE field changes.
    """

    _rope_inplace(x_sbuf, cos_sbuf, sin_sbuf, col_offset, block_stride, n_rope_blocks, P, hf_half_split=True)


def _rope_inplace(
    x_sbuf: nl.NkiTensor,
    cos_sbuf: nl.NkiTensor,
    sin_sbuf: nl.NkiTensor,
    col_offset: int,
    block_stride: int,
    n_rope_blocks: int,
    P: int,
    hf_half_split: bool,
) -> None:
    """Rotate interleaved input pairs and select the trace-time output packing."""

    rope_dim_half = cos_sbuf.shape[1]
    partition_stride = x_sbuf.shape[1]

    # [stride, count] per axis: partition, then block, then the stride-2 even or odd lane.
    input_pattern = [[partition_stride, P], [block_stride, n_rope_blocks], [2, rope_dim_half]]

    even = x_sbuf.ap(pattern=input_pattern, offset=col_offset)
    odd = x_sbuf.ap(pattern=input_pattern, offset=col_offset + 1)

    cos_blocks = cos_sbuf[0:P, 0:rope_dim_half].expand_dim(1).broadcast(1, n_rope_blocks)
    sin_blocks = sin_sbuf[0:P, 0:rope_dim_half].expand_dim(1).broadcast(1, n_rope_blocks)

    even_out = nl.ndarray((P_MAX, n_rope_blocks, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)
    odd_out = nl.ndarray((P_MAX, n_rope_blocks, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)
    scratch = nl.ndarray((P_MAX, n_rope_blocks, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)

    nisa.tensor_tensor(even_out[0:P], even, cos_blocks, nl.multiply)
    nisa.tensor_tensor(scratch[0:P], odd, sin_blocks, nl.multiply)
    nisa.tensor_tensor(even_out[0:P], even_out[0:P], scratch[0:P], nl.subtract)

    nisa.tensor_tensor(odd_out[0:P], odd, cos_blocks, nl.multiply)
    nisa.tensor_tensor(scratch[0:P], even, sin_blocks, nl.multiply)
    nisa.tensor_tensor(odd_out[0:P], odd_out[0:P], scratch[0:P], nl.add)

    if hf_half_split:
        output_pattern = [[partition_stride, P], [block_stride, n_rope_blocks], [1, rope_dim_half]]
        even_dst = x_sbuf.ap(pattern=output_pattern, offset=col_offset)
        odd_dst = x_sbuf.ap(pattern=output_pattern, offset=col_offset + rope_dim_half)
    else:
        even_dst = even
        odd_dst = odd

    nisa.tensor_copy(dst=even_dst, src=even_out[0:P])
    nisa.tensor_copy(dst=odd_dst, src=odd_out[0:P])


def load_gamma_broadcast(gamma_hbm: nl.NkiTensor, P: int) -> nl.NkiTensor:
    """Loads an RMSNorm gamma ``[1, D]`` broadcast to ``[P, D]``."""

    D = gamma_hbm.shape[1]

    gamma_sbuf = nl.ndarray((P_MAX, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gamma_sbuf[0:P, 0:D], src=gamma_hbm[0:1, 0:D].broadcast(0, P), dge_mode=nisa.dge_mode.none)

    return gamma_sbuf


def load_rope_tables(cos: nl.NkiTensor, sin: nl.NkiTensor, P: int) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """Loads the interleaved-RoPE ``cos`` and ``sin`` tables, each ``[P, rope_dim // 2]``."""

    rope_dim_half = cos.shape[1]

    cos_sbuf = nl.ndarray((P_MAX, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)
    sin_sbuf = nl.ndarray((P_MAX, rope_dim_half), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cos_sbuf[0:P, 0:rope_dim_half], src=cos[0:P, 0:rope_dim_half], dge_mode=nisa.dge_mode.none)
    nisa.dma_copy(dst=sin_sbuf[0:P, 0:rope_dim_half], src=sin[0:P, 0:rope_dim_half], dge_mode=nisa.dge_mode.none)

    return cos_sbuf, sin_sbuf
