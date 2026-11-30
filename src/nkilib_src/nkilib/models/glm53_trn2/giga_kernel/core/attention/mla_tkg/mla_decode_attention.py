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
Absorbed-MLA decode attention over selector-chosen keys, for one context-parallel rank (GLM5.3).

MLA's compressed cache holds ONE latent per token, so decode is MQA over a 576-wide row rather
than 64-head attention over 512-wide K and V. Folding W_UK into the query and W_UV into the output
is what makes that possible, and it is why this kernel never materializes a per-head K or V:

    scores[t,h,s] = scale * ( q_absorbed[t,h,:C] . kv_latent[s,:C]
                            + q_pe[t,h,:R]      . k_pe[s,:R] )
    ctx[t,h,:C]   = softmax_s(scores[t,h,:]) . kv_latent[:,:C]

The rope half is NOT absorbed -- there is no W_UK to fold it through -- which is why a cache row is
``cat([k_pe(R), kv_latent(C)])`` and why two matmuls accumulate into one PSUM tile per key tile.

WHAT THIS KERNEL DOES NOT DO, and why. It stops at ``ctx`` in the LATENT space and also returns the
log-sum-exp. Under context parallelism the ranks combine partial attention with
AllGather(LSE) + ReduceScatter(partial), and W_UV then runs on the post-scatter head slice -- so
absorbing W_UV here would need every rank to hold the whole W_UV instead of its share. o_proj is
likewise outside, after the head/token all-to-all. Both are exact either way: W_UV is linear and the
CP combine is a weighted sum, so they commute.

The token axis is FLAT over speculation: ``num_tokens = num_seqs * spec``, each token carrying its
own position and its own selected-key row. The step's ``spec`` new latents are appended out of band
rather than gathered, so a speculative sibling is never read back through HBM from a row this same
kernel just wrote.
"""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange
from .kv_row_layout import LATENT_DTYPE
from .mla_decode_bias import append_spec_rows_sbuf, build_bias_rows
from .mla_decode_cache_write import quantize_new_rows, update_kv_cache
from .mla_decode_constants import F_MAX, P_MAX, MlaDecodeShape, get_mla_decode_shape
from .prior_index import build_prior_index, gather_prior_rows

_PAIR_SLOTS = 2
"""
Token PAIRS kept resident, i.e. how many consecutive pairs' gathered rows and feature-major keys may
be in flight. Two lets pair p+1's gathers and key transposes overlap pair p's softmax and context sum.

Tokens are processed two at a time, on the two halves of the PE array and of the partition axis:
token A's queries are the stationary of PE column band 0 and its scores land on partitions
[0, Nh), token B's use column band 1 and land on partitions [64, 64 + Nh). Each token streams ITS
OWN keys (the selections differ per token), which is exactly what hardware column tiling permits --
independent matmuls in the two bands, which run concurrently. Everything after the scores is per
partition and so processes both
tokens in ONE instruction: eviction, max, exp+sum, log, reciprocal; the weight transposes become
``num_key_tiles`` transposes of a 128-row tile per PAIR instead of per token, with a full 128-row
contraction instead of 64 (a sub-128 transpose is a di/dt throttle trigger).

Capped by SBUF: a pair slot holds two tokens' gathered rows (``2 * num_key_tiles * kv_row_bytes``
bytes per partition, 21.8 KB at the shipping shape) and two tokens' feature-major keys (13 KB), plus
the SHARED fp32 scores (8.5 KB) and bf16 weights (4.3 KB) of the pair.
"""

_PAIR_BAND = 64
"""Width of one PE column band = the partition offset of token B. Fixed by the array (2 x 64 column
tiles); ``num_heads`` must fit in it."""


@dataclass
class SelectionCarry:
    """
    The selection-derived tables of one index-share group, carried across its layers within one trace.

    Every layer of a group attends over the same selection, block table, CP shift and query positions,
    so its prior-index tables and score-bias rows are identical to every other layer's. Pass ONE empty
    carry to every ``mla_decode_attention`` call of a group: the first builds the tables and stores them
    here, and the rest skip the resolve, the snake transposes and the bias build. Start a new carry for
    each group, since a new selection invalidates every table.
    """

    tok_start: int = -1
    tok_count: int = -1
    snake_rows: nl.NkiTensor = None
    key_pos_f: nl.NkiTensor = None
    bias_rows: nl.NkiTensor = None
    pending: object = None
    """A callable ``pending(carry)`` that stores the tables (``defer``), traced by the first ``holds``."""

    def defer(self, tok_start: int, tok_count: int, build) -> None:
        """Hand the table build to the first ``mla_decode_attention`` of the group, which traces
        ``build(self)`` where it would resolve the selection: after its cache write, so that work does not
        queue behind a build that waits on a collective."""
        kernel_assert(self.bias_rows is None and self.pending is None, "selection carry already holds tables")
        self.tok_start, self.tok_count, self.pending = tok_start, tok_count, build

    def store(
        self,
        tok_start: int,
        tok_count: int,
        snake_rows: nl.NkiTensor,
        key_pos_f: nl.NkiTensor,
        bias_rows: nl.NkiTensor,
    ) -> None:
        """Record the tables one token window built."""
        self.tok_start, self.tok_count = tok_start, tok_count
        self.snake_rows, self.key_pos_f = snake_rows, key_pos_f
        self.bias_rows = bias_rows

    def holds(self, tok_start: int, tok_count: int) -> bool:
        """Whether the carry already holds tables, checking they were built for this token window."""
        if self.pending is not None:
            kernel_assert(
                (self.tok_start, self.tok_count) == (tok_start, tok_count),
                f"selection carry was deferred for tokens [{self.tok_start}, {self.tok_start + self.tok_count}), "
                f"not [{tok_start}, {tok_start + tok_count})",
            )
            build, self.pending = self.pending, None
            build(self)
        if self.bias_rows is None:
            return False
        kernel_assert(
            (self.tok_start, self.tok_count) == (tok_start, tok_count),
            f"selection carry was built for tokens [{self.tok_start}, {self.tok_start + self.tok_count}), "
            f"not [{tok_start}, {tok_start + tok_count})",
        )
        return True


def selection_shape(
    positions: nl.NkiTensor,
    kv_cache: nl.NkiTensor,
    block_table: nl.NkiTensor,
    spec: int,
    kv_lora_rank: int,
    qk_rope_dim: int,
    num_heads: int,
    num_prior: int,
    dtype: nl.DType,
    cp_degree: int,
) -> MlaDecodeShape:
    """The ``MlaDecodeShape`` a CP-shifted core (``cp_rank`` 0) resolves its selection tables with."""
    return MlaDecodeShape(
        num_seqs=positions.shape[0] // spec,
        spec=spec,
        num_heads=num_heads,
        kv_lora_dim=kv_lora_rank,
        qk_rope_dim=qk_rope_dim,
        num_prior=num_prior,
        num_blocks=kv_cache.shape[0],
        block_size=kv_cache.shape[2],
        max_blocks=block_table.shape[1],
        block_shift=kv_cache.shape[2].bit_length() - 1,
        cp_degree=cp_degree,
        cp_rank=0,
        dtype=dtype,
    )


def store_selection(
    selection_carry: SelectionCarry,
    mla: MlaDecodeShape,
    snake_rows: nl.NkiTensor,
    key_pos_f: nl.NkiTensor,
    current_sib_i: nl.NkiTensor,
    positions: nl.NkiTensor,
    tok_start: int,
    tok_count: int,
) -> None:
    """Build the window's bias rows from ``build_prior_index``-convention tables (window-local, SBUF) and
    store all of them in ``selection_carry``."""
    bias_rows = build_bias_rows(positions, key_pos_f, current_sib_i, mla, tok_start, tok_count)
    selection_carry.store(tok_start, tok_count, snake_rows, key_pos_f, bias_rows)


_KEY_TILES_PER_BANK = 8
"""Key tiles whose bf16 transposes share one 2 KiB PSUM bank, evicted in one copy."""


@nki.jit
def mla_decode_attention(
    q_absorbed: nl.NkiTensor,
    q_pe: nl.NkiTensor,
    kv_cache: nl.NkiTensor,
    kv_row_new: nl.NkiTensor,
    new_slot_mapping: nl.NkiTensor,
    gather_indices: nl.NkiTensor,
    block_table: nl.NkiTensor,
    positions: nl.NkiTensor,
    softmax_scale: float,
    kv_scale: float,
    spec: int,
    kv_lora_rank: int,
    cp_degree: int,
    cp_rank: int,
    pos_offset: nl.NkiTensor = None,
    positions_km: nl.NkiTensor = None,
    tok_start: int = 0,
    tok_count: int = -1,
    write_kv_cache: bool = True,
    ctx_out: nl.NkiTensor = None,
    lse_out: nl.NkiTensor = None,
    selection_carry: SelectionCarry = None,
    ctx_pack: nl.NkiTensor = None,
    zero_engine: nisa.engine = nisa.engine.unknown,
) -> tuple[nl.NkiTensor, nl.NkiTensor, nl.NkiTensor]:
    """
    Score one decode step's queries against this rank's share of the selected keys.

    Usage:
        Tuned for: GLM5.3 absorbed-MLA decode on Trn2, one CP rank; the two programs of an LNC2 launch
            score complementary token windows
        Applicable to: any absorbed-MLA decode over an externally selected, globally indexed key set

    Args:
        q_absorbed (nl.NkiTensor): [P_MAX, C/P_MAX, T, Nh] @ HBM or SBUF, the query already pushed
            through W_UK, feature-major: latent feature ``c`` of token ``t`` head ``h`` is at
            ``[c % P_MAX, c // P_MAX, t, h]``. In HBM it is loaded once below; an SBUF tile (a
            giga kernel's gathered queries) is read in place.
        q_pe (nl.NkiTensor): [P_MAX, T, Nh] @ HBM or SBUF, the RoPE'd query half, feature-major, valid
            in the leading ``R`` partitions. An SBUF ``q_pe`` (with an SBUF ``q_absorbed``) must hold ones
            in partitions ``[R, P_MAX)``, the rows the score's bias contraction reads.
        kv_cache (nl.NkiTensor): [num_blocks, 1, block_size, 640] uint8 @ HBM, this rank's LOCAL paged
            latent cache, in PACKED BYTES -- bf16 k_pe then fp8 latent, see ``kv_row_layout``. MUTATED:
            this step's rows are quantized and written before the gather, and the tensor is returned so
            the write is observable.
        kv_row_new (nl.NkiTensor): [num_seqs, spec, R + C] bf16 @ HBM, this step's new rows as LOGICAL
            unquantized values. The kernel quantizes and packs them; the caller never needs to know
            the byte layout.
        new_slot_mapping (nl.NkiTensor): [num_seqs, spec] int32 @ HBM, the flat local cache row each
            new row is written to, or negative to skip that write.
        gather_indices (nl.NkiTensor): [num_seqs, spec, num_prior] int32 @ HBM, GLOBAL absolute
            positions the selector chose, ONE ROW PER (sequence, speculative token) -- the reference's
            own ``[B, S, topk]`` shape. Negative means "not selected".

            This is why the speculative tokens cannot share a matmul: the gathered key tile is the
            score matmul's STATIONARY operand, and a per-token selection makes it different for every
            token. Sharing one selection per sequence would widen the moving free dim from Nh to
            spec*Nh, but it is not what the reference computes, so it is not done.
        block_table (nl.NkiTensor): [num_seqs, max_blocks] int32 @ HBM, this rank's LOCAL table.
        positions (nl.NkiTensor): [T] int32 @ HBM, each query token's absolute position. A sequence's
            ``spec`` speculative tokens MUST occupy consecutive positions, which is what speculative
            decoding means and what lets the sibling causal mask be a position-free iota.
        softmax_scale (float): Score scale. GLM5.3 is ``qk_head_dim ** -0.5`` = 0.0625 exactly; it
            ships ``rope_type="default"``, so there is NO yarn mscale factor to fold in here.
        kv_scale (float): Dequantization scale of the packed cache. The cache stores
            ``latent / kv_scale`` and ``k_pe / kv_scale``, and this undoes both -- folded into
            ``softmax_scale`` on the score path and into the softmax denominator on the context path,
            so it costs zero instructions. MUST be a power of two, so that pre-dividing the bf16 k_pe
            at write time is bit-exact and ``kv_scale = 1.0`` is a true no-op. 1.0 is right for a
            layernorm-output latent: both supported E4M3 formats comfortably cover it without
            saturating.
        spec (int): Speculative tokens per sequence. 1 is plain decode.
        kv_lora_rank (int): Latent width C.
        cp_degree (int): Context-parallel degree; this rank holds every cp_degree'th logical block.
        cp_rank (int): This rank's index within its CP group.
        pos_offset (nl.NkiTensor): [1, 1] int32 @ HBM, or None. Added to every NON-NEGATIVE entry of
            ``gather_indices`` as it is resolved, leaving -1 slots alone. Lets a caller hand over its
            per-rank position shift instead of materializing a shifted copy of the selection, which
            costs an HBM round trip of the whole thing per layer.
        positions_km (nl.NkiTensor): [num_seqs * P_MAX, spec * num_prior_tiles] int32 @ HBM, or None.
            The same selection as ``gather_indices``, already key-major. Supplying it replaces the
            strided 4-byte-per-partition read of ``gather_indices`` with one contiguous DMA per
            sequence. See ``prior_index.build_prior_index``.
        tok_start (int): First query token this invocation SCORES. The step itself stays whole --
            ``spec``, the sibling set, the cache write and every input extent -- because a sibling of
            an unscored token is still a key, so the inputs cannot simply be sliced.
        tok_count (int): Query tokens this invocation scores, or -1 for the rest of the step. A whole
            number of token pairs unless it ends the step, since a pair shares one PSUM tile, one
            softmax and one set of weight transposes. The window must cover whole sequences or lie
            inside one sequence. Complementary windows, with ``write_kv_cache`` set on exactly one,
            compute what one whole-step invocation does; that is how the two programs of an LNC2
            launch split the work.
        write_kv_cache (bool): Perform this step's cache scatter. Nothing in the step reads the rows
            it writes (the siblings are appended in band), so a window that skips it is still exact.
        ctx_out (nl.NkiTensor): [T, Nh, C] @ HBM, or None to allocate. Caller-owned so a windowed
            invocation writes its rows straight into the caller's buffer; indexed by GLOBAL token.
        lse_out (nl.NkiTensor): [T, Nh] fp32 @ HBM, or None to allocate. See ``ctx_out``.
        selection_carry (SelectionCarry): Tables shared across one index-share group, or None to build
            them here every call. An empty carry is filled by this call; a filled one is reused, and
            ``gather_indices`` and ``positions_km`` are then only shape inputs.
        ctx_pack (nl.NkiTensor): [P_MAX, ceil(T_own / 2), C + 2] @ SBUF, or None. When given, each window
            token's context lands in it head-major on the partition band the core scored it in -- head
            ``h`` of window token ``t`` at ``[(t % 2) * 64 + h, t // 2, 0:C]`` -- with its fp32 lse
            bit-copied into the two words ``[.., C:C + 2]``, in place of ``ctx_out`` and ``lse_out``. The
            normalize writes it in place, so no DMA moves the context between the core and the exchange.
            ``(ctx_pack, None, kv_cache)`` is then returned.
        zero_engine (nisa.engine): Engine for the two buffer zero-fills ahead of the scores. The default
            lets the compiler pick; a caller whose GpSimd is idle there passes it, so the fills stay out
            of the Vector queue the query RoPE runs on.

    Returns:
        ctx (nl.NkiTensor): [T, Nh, C] @ HBM, the softmax-NORMALIZED latent context for this rank's
            key share. Normalized rather than raw, so its magnitude is bounded by the latent's and
            it survives bf16; the CP combine reweights it by ``exp(lse_r - lse_max)``. Under a token
            window only the window's rows are written.
        lse (nl.NkiTensor): [T, Nh] fp32 @ HBM, ``max + log(sum(exp(score - max)))`` over this
            rank's keys. A token owning no resident key still yields a finite lse, because its own
            appended row is always kept. Windowed as ``ctx``.
        kv_cache (nl.NkiTensor): the input cache, returned so its mutation is part of the result.
    """
    mla = get_mla_decode_shape(
        kv_cache,
        block_table,
        gather_indices,
        q_absorbed,
        positions,
        kv_row_new,
        kv_lora_rank,
        spec,
        cp_degree,
        cp_rank,
    )

    C, R = mla.kv_lora_dim, mla.qk_rope_dim
    T, Nh = mla.num_tokens, mla.num_heads
    Sk = mla.num_keys
    kv_row = mla.kv_row_dim
    row_b, rope_b = mla.kv_row_bytes, mla.rope_bytes
    nC, nS = mla.num_latent_tiles, mla.num_key_tiles
    io_dtype = q_absorbed.dtype

    kernel_assert(
        q_absorbed.shape == (P_MAX, nC, T, Nh),
        f"q_absorbed must be ({P_MAX}, {nC}, {T}, {Nh}), got {q_absorbed.shape}",
    )
    kernel_assert(
        q_pe.shape == (P_MAX, T, Nh),
        f"q_pe must be ({P_MAX}, {T}, {Nh}), got {q_pe.shape}",
    )
    kernel_assert(
        kv_row_new.shape == (mla.num_seqs, spec, kv_row),
        f"kv_row_new must be ({mla.num_seqs}, {spec}, {kv_row}), got {kv_row_new.shape}",
    )
    """
    THE TOKEN WINDOW. ``T`` stays the whole step; ``T_own`` sizes the per-token scoring pipeline. A
    GLOBAL token ``tok_g`` indexes ``positions``, the sibling append and the two HBM outputs; the LOCAL
    ``tok_l = tok_g - tok_start`` indexes every SBUF array sized on the window and the prior-index
    tables.
    """
    if tok_count < 0:
        tok_count = T - tok_start
    kernel_assert(
        0 <= tok_start and 0 <= tok_count and tok_start + tok_count <= T,
        f"token window [{tok_start}, {tok_start + tok_count}) must lie inside [0, {T})",
    )
    T_own = tok_count
    seq_first, spec_first = divmod(tok_start, spec)
    whole_seqs = spec_first == 0 and T_own % spec == 0
    kernel_assert(
        T_own == 0 or whole_seqs or seq_first == (tok_start + T_own - 1) // spec,
        f"token window [{tok_start}, {tok_start + T_own}) must cover whole sequences or lie inside one "
        f"sequence; spec={spec}",
    )
    kernel_assert(
        tok_start % 2 == 0 and (T_own % 2 == 0 or tok_start + T_own == T),
        f"token window [{tok_start}, {tok_start + T_own}) must be whole token pairs",
    )

    if ctx_pack is not None:
        kernel_assert(
            ctx_out is None and lse_out is None and tuple(ctx_pack.shape) == (P_MAX, (T_own + 1) // 2, C + 2),
            f"ctx_pack replaces ctx_out and lse_out and must be ({P_MAX}, {(T_own + 1) // 2}, {C + 2})",
        )
    elif ctx_out is None:
        ctx_out = nl.ndarray((T, Nh, C), dtype=io_dtype, buffer=nl.shared_hbm)
    if ctx_pack is None and lse_out is None:
        lse_out = nl.ndarray((T, Nh), dtype=nl.float32, buffer=nl.shared_hbm)

    # ---------------------------------------------------------------- #
    # 0) QUANTIZE this step's new rows, then write them, before anything reads the cache.
    # ---------------------------------------------------------------- #
    # Whole-step in every window: a window's tokens still need their sequence's full sibling set.
    packed_new = quantize_new_rows(kv_row_new, kv_scale, mla)
    if write_kv_cache:
        update_kv_cache(kv_cache, packed_new, new_slot_mapping, mla)
    if T_own == 0:
        return ctx_out, lse_out, kv_cache
    # ---------------------------------------------------------------- #
    # 1) Resolve the global selection to local rows, once per SEQUENCE.
    # ---------------------------------------------------------------- #
    reuse_selection = selection_carry is not None and selection_carry.holds(tok_start, T_own)
    if reuse_selection:
        snake_rows, key_pos_f, current_sib_i = selection_carry.snake_rows, selection_carry.key_pos_f, None
    else:
        snake_rows, key_pos_f, current_sib_i = build_prior_index(
            gather_indices,
            block_table,
            mla,
            current_positions=positions,
            pos_offset=pos_offset,
            positions_km=positions_km,
            tok_start=tok_start,
            tok_count=T_own,
        )
    # ---------------------------------------------------------------- #
    # 2) Buffers.
    # ---------------------------------------------------------------- #
    # The queries land in SBUF once, in the feature-major layout the score matmuls index in place.
    # Only the window's tokens, indexed LOCALLY from here on.
    tok_end = tok_start + T_own
    if q_absorbed.buffer == nl.sbuf:
        # The caller's tiles over every token, read in place at the window's tokens: no round trip.
        kernel_assert(q_pe.buffer == nl.sbuf, "an SBUF q_absorbed needs an SBUF q_pe")
        q_absorbed_sb, q_pe_sb, q_tok0 = q_absorbed, q_pe, tok_start
    else:
        q_tok0 = 0
        q_absorbed_sb = nl.ndarray((P_MAX, nC, T_own, Nh), dtype=io_dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=q_absorbed_sb[0:P_MAX, 0:nC, 0:T_own, 0:Nh],
            src=q_absorbed[0:P_MAX, 0:nC, tok_start:tok_end, 0:Nh],
            dge_mode=nisa.dge_mode.none,
        )
        q_pe_sb = nl.ndarray((P_MAX, T_own, Nh), dtype=io_dtype, buffer=nl.sbuf)
        # Ones everywhere first, then the real rope query over partitions [0, R): partition R stays a row
        # of ONES, the 65th contraction row through which the mask bias enters the score (see below).
        nisa.memset(dst=q_pe_sb[0:P_MAX, 0:T_own, 0:Nh], value=1.0)
        nisa.dma_copy(
            dst=q_pe_sb[0:R, 0:T_own, 0:Nh], src=q_pe[0:R, tok_start:tok_end, 0:Nh], dge_mode=nisa.dge_mode.none
        )

    """
    The token-major gather tile, one slot per group member.

    EVERY BYTE THE WEIGHTED SUM READS MUST BE FINITE. The weighted sum below reads this tile DIRECTLY
    as its moving operand, where ``0 * Inf`` is NaN and no score mask can undo it, and uninitialized
    SBUF in a multi-kernel program can hold another kernel's bytes that decode as a bf16 NaN or Inf.
    The prior tiles are always fully written: the resolve clamps every selected row into range and the
    gather runs at the default oob_mode, so no slot is skipped. Only the sibling tile is partially
    written, so it is zeroed below. Exact-zero contribution of a dropped key comes from the mask alone;
    the memset only guarantees the bytes are finite. 0x00 is +0.0 as E4M3 and as bf16.

    The tile is uint8 because a packed row is heterogeneous. Both views are taken ONCE here, on the
    whole buffer, never on a sub-slice: the narrowing uint8 -> bf16 view has offset and stride
    divisibility requirements that hold for the allocation but would need re-checking for every
    strided sub-slice, and taking it once removes that question entirely.
    """

    # ---------------------------------------------------------------- #
    # 2b) Buffers for the per-token pipeline.
    # ---------------------------------------------------------------- #
    # Gathered-row slots kept resident: two per pair slot (token A, token B). It is purely the
    # pipelining depth that lets pair p+1's gathers and key transposes overlap pair p's softmax and
    # context sum.
    kernel_assert(Nh <= _PAIR_BAND, f"num_heads={Nh} must fit one PE column band of {_PAIR_BAND}")
    n_pairs = div_ceil(T_own, 2)
    n_pair_slots = min(_PAIR_SLOTS, n_pairs)
    n_slots = 2 * n_pair_slots
    rows_sb = nl.ndarray((P_MAX, n_slots, nS, row_b), dtype=nl.uint8, buffer=nl.sbuf)
    # Only the SIBLING tile needs zeroing. The prior tiles are fully overwritten for every token,
    # because _resolve_local_rows clamps every selected row into range -- including the non-resident
    # ones -- and the gather runs at the default oob_mode, so no slot is ever skipped. The sibling tile
    # is the one that is only partially written (partitions [0, spec)), and it is the last tile, so
    # narrowing to it keeps the finite-bytes guarantee where it is actually load-bearing.
    nisa.memset(dst=rows_sb[0:P_MAX, 0:n_slots, nS - 1, 0:row_b], value=0.0, engine=zero_engine)
    rows_bf = rows_sb.view(nl.bfloat16)  # [P_MAX, n_slots, nS, row_b // 2]
    rows_f8 = rows_sb.view(LATENT_DTYPE)  # [P_MAX, n_slots, nS, row_b]

    """
    Feature-major keys for the score matmul.

    The latent buffer is bf16-TYPED but holds fp8 BYTES: the transpose that fills it moves whole
    16-bit words, so the 512 fp8 latent bytes travel as 256 bf16 words in TWO 128-column tiles instead
    of four. Its width is therefore 2 * Sk words, and the score matmul reads it back through an fp8
    view. Halving the transposes is the largest single compute win of the fp8 conversion -- the
    transpose count is set by the latent's BYTES, not by its element count.

    One per token in flight (two per pair slot), so the next pair's transposes do not wait on this
    pair's last matmul.
    """

    # The key buffers are ``Sk_full = nS * P_MAX`` words wide, and the two latent halves are strided by
    # it: every tile at full width, so the ragged sibling tile can be scored full width too (see the
    # rope+bias matmul).
    Sk_full = nS * P_MAX
    n_bufs = n_slots
    kv_res_all = nl.ndarray((P_MAX, n_bufs, 2 * Sk_full), dtype=nl.bfloat16, buffer=nl.sbuf)
    kpe_res_all = nl.ndarray((P_MAX, n_bufs, Sk_full), dtype=nl.bfloat16, buffer=nl.sbuf)
    # The key rows past the last real key are never written by a transpose, but the score matmuls
    # stream every bank at FULL width (see below), so the ragged tail of the last bank is read: zero it
    # once so those columns contribute exactly nothing and the bias row alone decides them. Both the
    # rope buffer and both latent halves (the tail of each half lies in [Sk, Sk_full) words).
    if Sk_full > Sk:
        nisa.memset(dst=kpe_res_all[0:R, 0:n_bufs, Sk:Sk_full], value=0.0)
        for jw in range(2):
            nisa.memset(dst=kv_res_all[0:P_MAX, 0:n_bufs, jw * Sk_full + Sk : jw * Sk_full + Sk_full], value=0.0)
    # Rope key rows ABOVE the bias row (R + 1 .. 127) are never written: zero them once so the rope+bias
    # matmul can contract over the full 128 partitions (the query side holds ones there) instead of
    # K = R + 1 = 65. The array works all 128 rows either way; a sub-128 contraction is one of the
    # shapes reported to trip the 50%-duty di/dt throttle, and the padding is exact (1 * 0).
    # Starts at R (= 64, a legal partition start) rather than R + 1: row R is the bias row, which every
    # token's bias DMA rewrites before the score matmul reads it, and this memset runs once, up front.
    kernel_assert(R % 32 == 0, f"rope_dim={R} must be a multiple of 32 to zero the rows above it in one access")
    nisa.memset(dst=kpe_res_all[R:P_MAX, 0:n_bufs, 0:Sk_full], value=0.0, engine=zero_engine)

    """
    HEAD-MAJOR scores and weights: head ``h`` of key ``si * P_MAX + p`` sits at ``[h, si * P_MAX + p]``.

    Heads on partitions makes the score matmul's STATIONARY the query -- ``q[latent, Nh]``, invariant
    across a token's key tiles, so it is loaded into the array once per contraction chunk instead of
    once per key tile -- and streams the keys as the moving operand at their full 128-wide tile
    instead of the 64-wide head axis. It also makes the softmax a per-partition free-axis reduction:
    one max, one fused exp+sum, no cross-partition transposes, no ones-matmuls, no group barrier, and
    the denominator lands on partitions where the deferred reciprocal wants it.

    What it costs is a transpose of the WEIGHTS on the way into the context sum, whose contraction
    over keys wants them key-major: ``nS`` transposes of a ``[Nh, <=128]`` bf16 tile per token, a third
    of the key-data transposes -- and unlike those it carries real bf16 values, so its evictions need no
    bit-accurate pin.

    Every key tile is written FULL WIDTH (``P_MAX`` columns) so the ragged sibling tile's unused
    columns hold a defined value; see the additive mask below.

    One tile per PAIR slot: token A's heads on partitions [0, Nh), token B's on [64, 64 + Nh). The
    transposes read all 128 rows, so the rows no token writes are zeroed once (they only ever feed
    output columns nobody reads, but the transpose must not move uninitialised bytes).
    """
    w_hm = nl.ndarray((P_MAX, n_pair_slots, Sk_full), dtype=io_dtype, buffer=nl.sbuf)
    if Nh < _PAIR_BAND:
        # The whole tile, once: a memset must start on partition 0 or 64, which the rows above Nh do not.
        nisa.memset(dst=w_hm[0:P_MAX, 0:n_pair_slots, 0:Sk_full], value=0.0)
    # fp32 scores in SBUF, one PAIR per slot on the two partition halves: PSUM holds only the bank
    # being accumulated, so the next pair's matmuls can start while this pair's softmax reads from here.
    s_sb = nl.ndarray((P_MAX, n_pair_slots, Sk_full), dtype=nl.float32, buffer=nl.sbuf)
    # Key tiles per PSUM bank (2 KB = 512 fp32 per partition), and the bank split of a token's key tiles.
    # No bank holds exactly ONE tile unless the token has only one: a 1-tile bank would be a score matmul
    # with a moving free dim of exactly 128, a shape reported to trip the 50%-duty di/dt throttle, so a
    # trailing 4 + 1 becomes 3 + 2 (widths 384 and 256). Identical work, just a different split.
    tiles_per_bank = F_MAX // P_MAX
    bank_ranges = _split_banks(nS, tiles_per_bank)
    n_banks = len(bank_ranges)

    if reuse_selection:
        bias_rows_flat = selection_carry.bias_rows
    else:
        bias_rows_flat = build_bias_rows(
            positions,
            key_pos_f,
            current_sib_i,
            mla,
            tok_start,
            T_own,
        )
        if selection_carry is not None:
            selection_carry.store(tok_start, T_own, snake_rows, key_pos_f, bias_rows_flat)

    # The dequant rides the softmax scale: the cache holds latent/kv_scale and k_pe/kv_scale, so one
    # scalar undoes both halves of the score.
    scale = softmax_scale * kv_scale

    # ============================================================ #
    # PER PAIR OF QUERY TOKENS: each gathers its own selection and builds its own feature-major keys;
    # the pair then shares the score PSUM tile (token A on partitions [0, Nh) from PE column band 0,
    # token B on [64, 64 + Nh) from band 1), one softmax, one set of weight transposes and one
    # column-banded context sum.
    #
    # Per token, not per sequence: the selection is HF-faithful, one top-k row per (sequence,
    # speculative token), so each token's gathered key tile is different and the speculative tokens
    # cannot share a MOVING operand. They can share the array: each band streams its own keys.
    # ============================================================ #
    def prep_token(tok: int, slot: int) -> None:
        """Gather window-local token ``tok``'s rows into ``slot`` and build its feature-major keys + bias
        row in key buffer ``slot``."""
        tok_g = tok_start + tok
        gather_prior_rows(
            rows_sb,
            slot,
            kv_cache,
            snake_rows,
            tok,
            mla,
        )
        # A selected current-step slot gathered its own cache row, whose bytes are finite whether or not
        # this step's write has landed (see prior_index); its sentinel key position drops it from the
        # score, so it contributes exactly zero and the sibling append supplies it.
        append_spec_rows_sbuf(rows_bf, slot, packed_new, tok_g, mla)
        kv_res = kv_res_all[0:P_MAX, slot]
        kpe_res = kpe_res_all[0:P_MAX, slot]

        """
        Build the feature-major keys. The gather leaves rows token-major, which is what the
        weighted sum wants, so this is the kernel's only transpose of key data.

        The latent is transposed as bf16 WORDS over the packed bytes: 512 fp8 bytes are 256 bf16
        elements, so TWO 128-column tiles cover what four did at bf16. The words are arbitrary bit
        patterns -- a pair whose exponent-bearing byte quantized to fp8 +/-0 reads as a bf16
        SUBNORMAL whose mantissa field is the partner dimension's live byte -- so the transpose and
        its eviction must be BIT-accurate, not merely value-preserving. The PE transpose is
        bit-accurate on this target and a same-dtype tensor_copy is a bit-accurate copy; the
        eviction is pinned to Vector, the documented bit-accurate PSUM reader. The k_pe rows are real
        bf16 values, so their eviction runs on Scalar, which has idle time here, while Vector is the
        binding engine of the core.
        """
        pe_tiles = list(TiledRange(Sk, P_MAX))
        # Eight key tiles' transposes fill one 2 KiB PSUM bank side by side and leave in ONE eviction
        # per bank and stream: 51 small evictions per token become 9 (same engines, same bits).
        for g0 in range(0, len(pe_tiles), _KEY_TILES_PER_BANK):
            grp = pe_tiles[g0 : g0 + _KEY_TILES_PER_BANK]
            c0, c1 = grp[0].start_offset, grp[-1].end_offset
            kpe_psum = nl.ndarray((P_MAX, _KEY_TILES_PER_BANK * P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
            for k, st in enumerate(grp):
                nisa.nc_transpose(
                    kpe_psum[0:R, k * P_MAX : k * P_MAX + st.size], rows_bf[0 : st.size, slot, st.index, 0:R]
                )
            nisa.tensor_copy(dst=kpe_res[0:R, c0:c1], src=kpe_psum[0:R, 0 : c1 - c0], engine=nisa.engine.scalar)
            for jw in range(2):
                w0 = rope_b // 2 + 128 * jw
                ckv_psum = nl.ndarray((P_MAX, _KEY_TILES_PER_BANK * P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
                for k, st in enumerate(grp):
                    nisa.nc_transpose(
                        ckv_psum[0:P_MAX, k * P_MAX : k * P_MAX + st.size],
                        rows_bf[0 : st.size, slot, st.index, w0 : w0 + 128],
                    )
                nisa.tensor_copy(
                    dst=kv_res[0:P_MAX, jw * Sk_full + c0 : jw * Sk_full + c1],
                    src=ckv_psum[0:P_MAX, 0 : c1 - c0],
                    engine=nisa.engine.vector,
                )
        # This token's bias row lands on partition R of its rope key buffer: one contiguous DMA of the
        # precomputed ``[1, Sk_full]`` bf16 biases, the 65th contraction row of the rope matmul.
        nisa.dma_copy(
            dst=kpe_res[R : R + 1, 0:Sk_full], src=bias_rows_flat[tok : tok + 1, 0:Sk_full], dge_mode=nisa.dge_mode.none
        )

    """
    ISSUE EVERY GATHER UP FRONT WHEN EACH PAIR HAS ITS OWN SLOTS.

    The prior-row gather is the dominant DMA, and in the rolling ``prep(p), compute(p)`` order the
    first pair's gather is fully exposed -- more so under a token window, where two pairs expose half
    of it. When no slot is reused (``n_pairs <= n_pair_slots``, which a window split creates), hoisting
    all of them lets the DMA engines run the window's gathers while PE and Vector work on pair 0.
    """
    prefetch_all = n_pairs <= n_pair_slots
    if prefetch_all:
        for pair in range(n_pairs):
            prep_token(2 * pair, 2 * pair)
            if 2 * pair + 1 < T_own:
                prep_token(2 * pair + 1, 2 * pair + 1)

    band_a = dict(tile_position=(0, 0), tile_size=(P_MAX, _PAIR_BAND))
    band_b = dict(tile_position=(0, _PAIR_BAND), tile_size=(P_MAX, _PAIR_BAND))
    lse_flat = lse_out.reshape((T * Nh, 1)) if ctx_pack is None else None
    for pair in range(n_pairs):
        pslot = pair % n_pair_slots
        # Local tokens, which index the window's SBUF, and their global rows in the HBM outputs.
        tok_a = 2 * pair
        has_b = tok_a + 1 < T_own
        toks = [tok_a, tok_a + 1] if has_b else [tok_a]
        toks_g = [tok_start + tok_a, tok_start + tok_a + 1] if has_b else [tok_start + tok_a]
        slots = [2 * pslot, 2 * pslot + 1]
        # Partition base of each token of the pair, and the PE column band it computes in. A lone
        # trailing token (odd T) takes the whole array and partitions [0, Nh) with no tiling at all.
        bases = [0, _PAIR_BAND]
        bands = [band_a, band_b] if has_b else [{}]
        if not prefetch_all:
            for k, tok in enumerate(toks):
                prep_token(tok, slots[k])
        # The partition ranges the per-partition stages cover: one contiguous range when the two tokens'
        # heads abut (Nh == 64), else one range per token.
        abut = has_b and Nh == _PAIR_BAND
        ranges = [(0, 2 * Nh)] if abut else [(bases[k], bases[k] + Nh) for k in range(len(toks))]

        """
        SCORES, head-major, one PSUM BANK at a time, BOTH tokens of the pair: ``s[b * 64 + h, key]``.

        dst[M, N] = stationary[K, M]^T . moving[K, N] with the QUERY stationary (M = Nh) and the
        feature-major keys moving. ONE matmul per (token, contraction chunk, bank), streaming the WHOLE
        bank -- up to ``F_MAX`` = 512 keys -- so the instruction count is 25 per token and no matmul has
        a moving free dim of exactly 128 or a contraction under 128 (both di/dt throttle triggers). The
        two tokens' matmuls are issued into the two PE column bands (each 64 columns wide, the
        stationary is only Nh <= 64 wide) and write the two partition halves of the SAME PSUM tile; the
        hardware runs the bands concurrently with independent moving streams. The rope+bias matmul
        initialises a token's half at full width, the nC latent chunks accumulate on top, and the
        finished bank -- both tokens -- is evicted to ``s_sb`` and max-reduced in one instruction each
        while the next bank computes. The ragged last bank reads the zeroed tail of the key buffers, so
        its unused columns are exactly the bias (-MASK_BOUND).

        Keeping only one bank in PSUM is what lets consecutive PAIRS overlap: a whole pair's scores
        would occupy five of the eight banks, and with the transposes' and context sum's regions on top
        the next pair could not start its matmuls until this one's softmax had drained PSUM.

        The latent moving operand is read as fp8 through a view of the bf16 word buffer. Partition p
        of chunk ``ci = 2j + parity`` holds latent dim ``128 * ci + p``, because the cache's byte order
        was permuted at write time to make it so. Mixing a bf16 stationary with an fp8 moving is
        allowed (only fp32 must pair with fp32), and accumulation is fp32 in PSUM regardless.

        The fp8 view is taken on the PER-TOKEN 2-D slice, not the 3-D buffer: viewing the 3-D tensor
        would leave the buffer axis in place, so a free-axis slice would index slots rather than words
        and silently read the wrong token's keys.
        """
        kv_f8 = [kv_res_all[0:P_MAX, slots[k]].view(LATENT_DTYPE) for k in range(len(toks))]
        m_parts = nl.ndarray((P_MAX, n_banks), dtype=nl.float32, buffer=nl.sbuf)
        for bank, (t0, t1) in enumerate(bank_ranges):
            c0 = t0 * P_MAX
            c1 = t1 * P_MAX
            ncol = c1 - c0
            s_psum = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
            for k, tok in enumerate(toks):
                pb = bases[k]
                # rope + bias first, the whole bank. Contracts over all 128 partitions: rows [0, R) are
                # the rope features, row R is the ones row against the bias row, rows above are ones
                # against zeros (see the kpe_res_all memset), so the padding is exact.
                nisa.nc_matmul(
                    dst=s_psum[pb : pb + Nh, 0:ncol],
                    stationary=q_pe_sb[0:P_MAX, q_tok0 + tok, 0:Nh],
                    moving=kpe_res_all[0:P_MAX, slots[k], c0:c1],
                    accumulate=False,
                    **bands[k],
                )
                for ci in range(nC):
                    jw, parity = ci // 2, ci % 2
                    base = 2 * (jw * Sk_full + c0) + parity
                    nisa.nc_matmul(
                        dst=s_psum[pb : pb + Nh, 0:ncol],
                        stationary=q_absorbed_sb[0:P_MAX, ci, q_tok0 + tok, 0:Nh],
                        moving=kv_f8[k].slice(1, start=base, end=base + (ncol - 1) * 2 + 1, step=2),
                        accumulate=True,
                        **bands[k],
                    )
            # Evict the finished bank (both tokens) on Scalar while Vector takes its max from PSUM, off
            # the PE's critical path. Both read the same fp32 bank, so neither waits on the other.
            for p0, p1 in ranges:
                nisa.tensor_copy(dst=s_sb[p0:p1, pslot, c0:c1], src=s_psum[p0:p1, 0:ncol], engine=nisa.engine.scalar)
                nisa.tensor_reduce(m_parts[p0:p1, bank : bank + 1], nl.maximum, s_psum[p0:p1, 0:ncol], 1)

        """
        SOFTMAX, per partition -- both tokens in each instruction.

        m = max over keys of the RAW score (the per-bank maxima reduced once more); then
        w = exp(scale * s - scale * m) with the per-partition sum fused into the same Scalar
        instruction (reduce_cmd MUST be passed -- its default ``idle`` would leave ``reduce_res``
        reading a stale accumulator). Every row has at least one kept key -- its own appended row,
        which the non-strict rule always keeps -- so m is a real score and l >= 1, and the LSE below
        is finite even on a rank owning none of the selection.
        """
        m_col = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        negm = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        l_col = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        lse_col = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
        for p0, p1 in ranges:
            nisa.tensor_reduce(m_col[p0:p1, 0:1], nl.maximum, m_parts[p0:p1, 0:n_banks], 1)
            nisa.tensor_scalar(dst=negm[p0:p1, 0:1], data=m_col[p0:p1, 0:1], op0=nl.multiply, operand0=-scale)
            nisa.activation(
                w_hm[p0:p1, pslot, 0:Sk_full],
                nl.exp,
                s_sb[p0:p1, pslot, 0:Sk_full],
                bias=negm[p0:p1, 0:1],
                scale=scale,
                reduce_op=nl.add,
                reduce_res=l_col[p0:p1, 0:1],
                reduce_cmd=nisa.reduce_cmd.reset_reduce,
            )
            # lse = scale * m + log(l), for the cross-rank combine.
            nisa.activation(lse_col[p0:p1, 0:1], nl.log, l_col[p0:p1, 0:1])
            nisa.scalar_tensor_tensor(
                dst=lse_col[p0:p1, 0:1],
                data=m_col[p0:p1, 0:1],
                op0=nl.multiply,
                operand0=scale,
                op1=nl.add,
                operand1=lse_col[p0:p1, 0:1],
            )
        # Written as the pair's 2 * Nh-row slice when the halves abut, else one Nh-row slice per token.
        if ctx_pack is not None:
            # Raw bits through uint32 views, so the exchange carries exactly the computed lse; on each
            # token's own partitions, so an engine copy rather than a DMA.
            words = (C + 2) // 2
            pack_u32 = ctx_pack.reshape((P_MAX, ctx_pack.shape[1] * (C + 2))).view(nl.uint32)
            lse_u32 = lse_col.view(nl.uint32)
            for p0, p1 in ranges:
                nisa.tensor_copy(
                    dst=pack_u32[p0:p1, pair * words + C // 2 : (pair + 1) * words],
                    src=lse_u32[p0:p1, 0:1],
                    engine=nisa.vector_engine,
                )
        elif abut:
            nisa.dma_copy(
                dst=lse_flat[toks_g[0] * Nh : (toks_g[0] + 2) * Nh, 0:1],
                src=lse_col[0 : 2 * Nh, 0:1],
                dge_mode=nisa.dge_mode.hwdge,
            )
        else:
            for k, tok in enumerate(toks_g):
                pb = bases[k]
                nisa.dma_copy(
                    dst=lse_flat[tok * Nh : (tok + 1) * Nh, 0:1],
                    src=lse_col[pb : pb + Nh, 0:1],
                    dge_mode=nisa.dge_mode.hwdge,
                )

        # The weighted sum, reusing what the pair gathered.
        _emit_context_pair(
            ctx_out,
            rows_f8,
            w_hm,
            l_col,
            toks_g,
            slots,
            bases,
            bands,
            ranges,
            pslot,
            mla,
            io_dtype,
            kv_scale,
            ctx_pack=ctx_pack,
            pair=pair,
        )

    if ctx_pack is not None:
        return ctx_pack, None, kv_cache
    return ctx_out, lse_out, kv_cache


def _split_banks(n_tiles: int, tiles_per_bank: int) -> list:
    """Split ``n_tiles`` key tiles into PSUM banks of at most ``tiles_per_bank`` tiles, never leaving a
    one-tile bank unless there is only one tile (e.g. 17 -> [4, 4, 4, 3, 2])."""
    ranges = []
    t = 0
    while t < n_tiles:
        rem = n_tiles - t
        n = min(tiles_per_bank, rem)
        if rem - n == 1 and n > 1:
            n -= 1
        ranges.append((t, t + n))
        t += n
    return ranges


def _emit_context_pair(
    ctx_out: nl.NkiTensor,
    rows_f8: nl.NkiTensor,
    w_hm: nl.NkiTensor,
    l_col: nl.NkiTensor,
    toks: list,
    slots: list,
    bases: list,
    bands: list,
    ranges: list,
    pslot: int,
    mla: MlaDecodeShape,
    io_dtype: nl.DType,
    kv_scale: float,
    ctx_pack: nl.NkiTensor = None,
    pair: int = 0,
) -> None:
    """
    ctx[Nh, C] = w[Nh, Sk] . kv_latent[Sk, C], normalized, for the one or two tokens of a pair.

    The contraction is over keys, so the latent is wanted TOKEN-major -- which is exactly how the
    gather already left it. So the fp8 latent bytes are fed to the matmul DIRECTLY out of the packed
    row: no transpose here, no feature-major copy, and no dequantization pass. Dequantizing the
    gathered tile instead would be a per-element pass over nS * C elements per token, which at this
    shape is the same order as the entire kernel.

    The weights are head-major and the contraction wants them key-major as the stationary, so each
    key tile's ``[128, 128]`` slice -- token A's heads on rows [0, Nh), token B's on [64, 64 + Nh) --
    is transposed on the PE first: ONE transpose per key tile per PAIR, contracting all 128 rows. The
    transposed tile's columns [0, Nh) are token A's key-major weights, [64, 64 + Nh) token B's; each is
    the stationary of that token's context matmul, which streams that token's own gathered rows in
    that token's PE column band and lands on that token's partition half. These carry real bf16 values
    (not the fp8-as-bf16 words of the key transposes), so any PSUM reader is exact; the eviction is put
    on Scalar, which the per-partition softmax left almost idle.

    x_psum's free index is the row's PERMUTED BYTE ORDER, not latent-dim order. The un-permute
    happens below, inside the denominator multiply that has to run anyway.

    ``toks`` are GLOBAL token indices: they only address ``ctx_out``.
    """
    C, Nh = mla.kv_lora_dim, mla.num_heads
    rope_b = mla.rope_bytes
    nS = mla.num_key_tiles
    T = mla.num_tokens

    # Full 128 keys per tile (the last tile's extra columns are exactly zero weights), so the context
    # matmul can contract over K = 128 on every tile.
    wT_sb = nl.ndarray((P_MAX, nS, P_MAX), dtype=io_dtype, buffer=nl.sbuf)
    # Eight weight transposes per PSUM bank, one eviction per bank (see prep_token).
    for s0 in range(0, nS, _KEY_TILES_PER_BANK):
        group = min(_KEY_TILES_PER_BANK, nS - s0)
        wT_psum = nl.ndarray((P_MAX, _KEY_TILES_PER_BANK * P_MAX), dtype=io_dtype, buffer=nl.psum)
        for j in range(group):
            si = s0 + j
            nisa.nc_transpose(
                wT_psum[0:P_MAX, j * P_MAX : (j + 1) * P_MAX], w_hm[0:P_MAX, pslot, si * P_MAX : (si + 1) * P_MAX]
            )
        nisa.tensor_copy(
            dst=wT_sb.reshape((P_MAX, nS * P_MAX))[0:P_MAX, s0 * P_MAX : (s0 + group) * P_MAX],
            src=wT_psum[0:P_MAX, 0 : group * P_MAX],
            engine=nisa.engine.scalar,
        )

    x_psum = nl.ndarray((P_MAX, C), dtype=nl.float32, buffer=nl.psum)
    for si in range(nS):
        for k, tok in enumerate(toks):
            pb = bases[k]
            # K = 128 on every tile, the ragged last one included: its key rows past the real keys are
            # zero in BOTH operands (the sibling tile of ``rows_sb`` is zeroed once and only the real rows
            # are ever gathered into it; the weight rows there are exact zeros, exp(-MASK_BOUND - m)), so
            # the padded contraction adds exactly nothing while avoiding a sub-128 partition count.
            nisa.nc_matmul(
                dst=x_psum[pb : pb + Nh, 0:C],
                stationary=wT_sb[0:P_MAX, si, pb : pb + Nh],
                moving=rows_f8[0:P_MAX, slots[k], si, rope_b : rope_b + C],
                accumulate=(si > 0),
                **bands[k],
            )

    # Fold in the deferred softmax denominator. Applying it to x[Nh, C] after the matmul rather than
    # to w[Nh, Sk] before touches far fewer elements, since Sk greatly exceeds C. The denominator is
    # already one element per partition (head), so the reciprocal is 26 cycles on one lane each.
    # With ``ctx_pack`` the normalize writes the pair's slot of it in place: each token's band already sits
    # on the partitions ``ctx_pack`` keeps it on, so no DMA follows.
    x_sb = nl.ndarray((P_MAX, C), dtype=io_dtype, buffer=nl.sbuf) if ctx_pack is None else None
    recip_col = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    for p0, p1 in ranges:
        nisa.reciprocal(recip_col[p0:p1, 0:1], l_col[p0:p1, 0:1])

    """
    UN-PERMUTE while normalizing. x_psum's free axis is byte order, so restoring latent-dim order
    costs three extra instruction issues rather than a data movement pass: dims
    ``256a + 128b .. +127`` sit at byte-order positions ``256a + b`` with stride 2.

    The partition slice on ``data`` is not optional -- tensor_scalar asserts the partition dims match
    exactly, with no broadcasting, and ``operand0`` must be one element per partition of ``data``.
    """
    for p0, p1 in ranges:
        for a in range(2):
            for b in range(2):
                dst_off = 256 * a + 128 * b
                src_off = 256 * a + b
                # The latent dequant rides op1's otherwise-unused slot: the context matmul contracts the
                # RAW fp8 latent, so its result is in units of latent/kv_scale. Free -- tensor_scalar
                # charges by elements, not by how many of its two operator slots are used.
                if ctx_pack is None:
                    dst = x_sb[p0:p1, dst_off : dst_off + 128]
                else:
                    dst = ctx_pack[p0:p1, pair, dst_off : dst_off + 128]
                nisa.tensor_scalar(
                    dst=dst,
                    data=x_psum.slice(1, start=src_off, end=src_off + 255, step=2)[p0:p1],
                    op0=nl.multiply,
                    operand0=recip_col[p0:p1, 0:1],
                    op1=nl.multiply,
                    operand1=kv_scale,
                )
    # Plain 2-D writes, pinned to the hardware DGE (left to the default they lowered to a software
    # descriptor build on GpSimd, the engine the indirect gathers already saturate). One write for the
    # pair when the halves abut: ``ctx_out[tok_a : tok_a + 2]`` is ``[2 * Nh, C]`` contiguous.
    if ctx_pack is not None:
        return
    if len(toks) == 2 and Nh == _PAIR_BAND:
        nisa.dma_copy(
            dst=ctx_out.reshape((T * Nh, C))[toks[0] * Nh : (toks[0] + 2) * Nh, 0:C],
            src=x_sb[0 : 2 * Nh, 0:C],
            dge_mode=nisa.dge_mode.hwdge,
        )
    else:
        for k, tok in enumerate(toks):
            pb = bases[k]
            nisa.dma_copy(dst=ctx_out[tok, 0:Nh, 0:C], src=x_sb[pb : pb + Nh, 0:C], dge_mode=nisa.dge_mode.hwdge)


__all__ = ["mla_decode_attention"]
