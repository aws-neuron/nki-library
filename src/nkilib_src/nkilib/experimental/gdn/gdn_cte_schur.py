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
GDN chunked prefill, SCHUR-COMPLEMENT intra-chunk inverse (level-major grouped).

The default algorithm behind `gdn_cte`, and the faster of the two at every benchmarked
shape (see the family README for the table). Same math as FLA/CUDA
chunk_gated_delta_rule; specific to this implementation is how (I + A)^-1 is formed and
how the work is ordered.

  INVERSE   Schur complement on a 2x2 block-triangular matrix, applied recursively:
            inv([[P, 0], [R, Q]]) = [[P^-1, 0], [-Q^-1 R P^-1, Q^-1]]. Block size doubles
            per level from 1 to CHUNK, so a CHUNK x CHUNK inverse is log2(CHUNK) = 7 merge
            levels. Written literally that is 127 tiny block operations; because every
            block of one level lands in a DISJOINT region of the same tile, one tile-wide
            chain resolves a whole level at once -- 12 matmuls instead of 127. No power of
            A is formed, so nothing depends on A being small.
  ORDER     the LOOP NEST IS INVERTED relative to a per-chunk implementation: the merge
            LEVEL is the outer loop and the CHUNK the inner one.

Three stages, by what each depends on:

  STAGE 1  per chunk, STATE-INDEPENDENT: load, cumulative gate, decay matrix M, A, and
           every state-independent stage-3 operand.
  LEVEL 0  the first merge level, LEVEL-MAJOR over the group like stage 2 -- NOT part of
           stage 1, which is per chunk.
  STAGE 2  the remaining block-merge levels, LEVEL-MAJOR over the group. Do not merge
           these sub-loops back into a per-chunk loop.
  STAGE 3  the recurrent part, sequential over the group. The only stage that touches the
           carried state.

Algorithm (per chunk of CHUNK tokens):
  1. log_G[s] = cumsum(g_log[..s]), as a prefix sum along the FREE axis on the vector engine
     -- one instruction for the whole group at once -- then transposed once so each chunk's
     per-token column is a free slice.
  2. A = beta * M * (k^T k). Only its STRICTLY LOWER triangle is ever read (every merge mask
     is strictly lower), so the diagonal beta*|k|^2 it carries is left in place, unmasked.
  3. (I + A)^-1 by the recursive block merge above. Level 0 (block size 1) is pure
     elementwise because Inv == I there, and it builds Inv, so its transpose hands the
     first merge level both orientations. Inv_T is what the levels carry, in the MATMUL
     OPERAND dtype; Inv is re-derived per level as its transpose.
  4. o = G * (q^T S0) + (M * (q^T k)) @ delta,  where delta = (I+A)^-1 b_vec and
     b_vec = beta*v - (beta*G) * (k^T S0)
  5. S_new = G_last * S0 + ((G_last / G) * k)^T @ delta.

NUMERICS. The COMPUTE DTYPE is the dtype of `query` at trace time: it sets the matmul
operands, the q/k/v tiles and `out`. The recurrent state is always fp32 (it accumulates
across the whole sequence) and PSUM accumulates fp32 whatever the operand width.
"""

from typing import NamedTuple, Optional

import nki.isa as nisa
import nki.language as nl

from ...core.utils.kernel_assert import kernel_assert
from .gdn_cte_utils import (
    CHUNK,
    COPY_ENGINE,
    IDX_EYE,
    IDX_NEG_OFF,
    IDX_OFF0,
    IDX_UPPER_NEG,
    MAX_HEAD_DIM,
    N_MASKS,
    N_MERGE_LEVELS,
    group_layout,
    transpose_tile,
)

# Chunks per grouped inverse. `group_layout` CLAMPS it to the chunk count, then splits into
# full groups of that width plus one residual group of the remainder.
DEFAULT_GROUP_SIZE = 8

# Upper bound on `group_size`: an SBUF/PSUM bound. At the stage-2 peak a group holds several
# (CHUNK, CHUNK) tiles PER MEMBER -- the interaction, Inv_T, Inv, R, Mid and W_T -- plus one
# live PSUM bank per member, so the footprint grows with `group_size` at that multiple.
MAX_GROUP_SIZE = 16

# Lanes (batch x value-head pairs) whose stage-3 recurrences are emitted in lockstep, see
# LANE SETS in the kernel body. Each lane of a set holds its own group of stage-2 tiles, so
# the SBUF/PSUM footprint grows with `LANE_SET_SIZE * group_size`. Measured on trn2, bf16,
# LNC=2, against one lane at a time: 4 lanes/set -19% at 8 lanes per core (B=4, Hk=2, Hv=4,
# S=2048: 1018 -> 824 us; B=1, Hk=4, Hv=16, S=8192: 3902 -> 3152 us), beating 2 and 3; at 2
# lanes per core the set is just those 2, -15% (S=4096: 519 -> 441 us; S=32768: 3912 ->
# 3345 us). Group size 8 stays the optimum with lane sets (4 and 6 measured slower). The
# largest pair, MAX_GROUP_SIZE with LANE_SET_SIZE, compiles and matches the reference on
# trn2 (B=1, Hk=2, Hv=8, S=4096, LNC=2): no spills at bf16, spills but still correct at fp32.
LANE_SET_SIZE = 4

# Chunks per instruction in the 2-byte half-width merge (`_half_merge_inverse`): two half-width
# (CHUNK/2) tiles fill one CHUNK-wide free dimension.
UNIT_SIZE = 2


def gdn_cte_schur(
    query: nl.NkiTensor,
    key: nl.NkiTensor,
    value: nl.NkiTensor,
    g_log: nl.NkiTensor,
    beta: nl.NkiTensor,
    mask_pack: nl.NkiTensor,
    scale: float = 1.0,
    group_size: int = DEFAULT_GROUP_SIZE,
    recurrent_state: Optional[nl.NkiTensor] = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Chunked gated delta-rule (GDN) prefill kernel, Schur-complement intra-chunk inverse.

    Computes the gated delta-rule linear-attention recurrence in chunk-parallel form,
    forming (I + A)^-1 by a recursive Schur-complement block merge with the merge level as
    the OUTER loop, so each sub-loop emits `group_size` independent same-kind operations and
    the per-level dependency stall is amortized across the group. Requires S a multiple of
    CHUNK=128 and head dims at most MAX_HEAD_DIM=128. The grouping needs enough chunks to
    amortize; below `group_size` chunks the width is clamped to the chunk count, so the whole
    sequence runs as ONE group of everything it has.

    Dimensions:
        B: Batch size
        Hk: Key/query head count
        Hv: Value head count, a multiple of Hk (GQA ratio Hv // Hk)
        Dk: Key/query/state head dimension (<= 128; 128 is the efficient value)
        Dv: Value/state head dimension (<= 128, and independent of Dk)
        S: Sequence length (must be a multiple of CHUNK)
        CHUNK: Chunk length (128)
        GROUP: Chunks per grouped inverse (`group_size`), plus a residual group of
            S/CHUNK mod GROUP when the split is not exact

    Args:
        query (nl.NkiTensor): [B, Hk, S, Dk], Query tensor in HBM, TOKEN-major. ITS DTYPE
            SETS THE COMPUTE DTYPE for the whole kernel. Must be L2-normalized, see Notes.
        key (nl.NkiTensor): [B, Hk, S, Dk], Key tensor in HBM, TOKEN-major, L2-normalized,
            same dtype as `query`.
        value (nl.NkiTensor): [B, Hv, S, Dv], Value tensor in HBM, same dtype as `query`.
        g_log (nl.NkiTensor): [B, Hv, S], Per-token log-decay (negative) in HBM, fp32.
        beta (nl.NkiTensor): [B, Hv, S], Per-token update strength in (0, 1) in HBM.
        mask_pack (nl.NkiTensor): [N_MASKS, CHUNK, CHUNK], Constant mask pack in HBM,
            fp32. Build it with `build_mask_pack()`.
        scale (float): Query scaling, typically 1/sqrt(Dk). Applied ON DEVICE: free on the
            `W_T` transpose evacuation, which runs either way, plus ONE (CHUNK, 1) pass per
            chunk to carry it on the gate column when `scale != 1.0`.
        group_size (int): Chunks per grouped inverse, honored whenever the sequence has at
            least that many chunks: with `group_width = min(group_size, n_chunks)`, the chunk
            count runs as full groups of `group_width` plus one residual group of
            `n_chunks % group_width`. Defaults to DEFAULT_GROUP_SIZE, the measured optimum.
        recurrent_state (Optional[nl.NkiTensor]): [B, Hv, Dk, Dv] fp32, OPTIONAL MUTABLE IN/OUT.
            Supplied, it is aliased to the second output, updated IN PLACE, and its
            incoming contents are the initial state. Omitted, the output is allocated and
            the state starts at zero with no load emitted.

    Returns:
        out (nl.NkiTensor): [B, Hv, S, Dv], Output hidden states in HBM in the compute
            dtype, HEAD-major and UN-normalized (no fused output epilogue).
        recurrent_state (nl.NkiTensor): [B, Hv, Dk, Dv], Final recurrent state, always fp32 --
            the caller's buffer when one was supplied.

    Notes:
        - S must be divisible by CHUNK=128; Dk and Dv must be at most MAX_HEAD_DIM=128.
          Dk = Dv is NOT required.
        - Hv must be divisible by Hk; value head h reads key/query head h // (Hv//Hk).
        - `group_size` is honored whenever the sequence has at least that many chunks, and
          clamped to the chunk count below that: full groups plus ONE residual group at its
          own width, so no padding beyond CHUNK is needed. The residual group
          changes only emission order -- output verified bit-identical to group_size=1.

    Pseudocode:
        # Every matmul below contracts its STATIONARY operand: nc_matmul(stationary=S,
        # moving=M) computes S^T @ M, so each product is written with that transpose explicit.
        state = recurrent_state or 0
        # group_width = min(group_size, n_chunks) chunks at a time, then one last group of
        # n_chunks % group_width if any
        for group in full_groups + ([residual_group] if n_chunks % group_width else []):
            log_G = cumsum(g_log[group])          # one vector instruction for the group
            # STAGE 1: per chunk, state-independent
            for member in range(n_group_chunks):
                M = exp(log_G[r] - log_G[s]) masked   # log_G from the group prefix sum
                A = beta * M * (k^T k)
                cache A, scale*W_T = (M * q^T k)^T, (G_last/G) * k^T, beta*v, and the
                      gate columns beta*G, scale*G, G_last
            # LEVEL 0 of the merge: elementwise, because Inv == I at block size 1
            for member: Inv[member]   = I - A[member] * off0
            for member: Inv_T[member] = transpose(Inv[member])
            # STAGE 2: block-merge levels, LEVEL-MAJOR over the group. Inv arrives from
            # level 0 already, so only later levels pay for the transpose. This is the fp32
            # form (`_full_merge_inverse`); at a 2-byte dtype `_half_merge_inverse` computes the
            # same thing on half-width tiles, two chunks per instruction, with the add
            # accumulated in PSUM (I^T @ Inv_T seeds the bank).
            for level in merge_levels:            # block sizes 2, 4, ... 64
                if level > 0: for member: Inv[member] = transpose(Inv_T[member])
                for member: R[member]     = A[member] * neg_off_mask
                for member: Mid[member]   = R[member]^T @ Inv_T[member]
                for member: Inv_T[member] = Inv_T[member] + Inv[member]^T @ Mid[member]
            # STAGE 3: recurrent, sequential over the group. Lanes run in sets of
            # LANE_SET_SIZE; within a set each line below is emitted for every lane
            # before the next line, so independent recurrences interleave.
            for member in range(n_group_chunks):
                b_vec = beta*v - (beta*G) * (k^T state)
                delta = Inv_T^T @ b_vec                # = (I + A)^-1 b_vec
                out[chunk] = (scale*G) * (q^T state) + (scale*W_T)^T @ delta
                state = G_last * state + ((G_last/G) * k)^T @ delta
        return out, state
    """
    batch, n_k_heads, seqlen, key_head_dim = query.shape
    n_v_heads = value.shape[1]
    value_head_dim = value.shape[-1]

    # q and k contract against each other in k^T k and q^T k, so their head dims must match.
    kernel_assert(
        key_head_dim == key.shape[-1],
        f"query and key must have the same head dim, got {key_head_dim} and {key.shape[-1]}",
    )
    kernel_assert(
        key_head_dim <= MAX_HEAD_DIM and value_head_dim <= MAX_HEAD_DIM,
        f"head dims must be at most MAX_HEAD_DIM={MAX_HEAD_DIM}, got key_head_dim="
        f"{key_head_dim} and value_head_dim={value_head_dim}",
    )
    kernel_assert(
        seqlen >= CHUNK and seqlen % CHUNK == 0,
        f"seqlen must be a positive multiple of CHUNK={CHUNK}, got {seqlen}",
    )
    kernel_assert(
        n_v_heads % n_k_heads == 0,
        f"n_v_heads must be divisible by n_k_heads, got {n_v_heads} and {n_k_heads}",
    )
    kernel_assert(
        mask_pack.shape[0] == N_MASKS,
        f"mask_pack must have {N_MASKS} planes, got {mask_pack.shape[0]} -- build it with build_mask_pack()",
    )
    kernel_assert(
        mask_pack.shape[1] == CHUNK and mask_pack.shape[2] == CHUNK,
        f"mask_pack planes must be {CHUNK}x{CHUNK}, got {mask_pack.shape[1]}x{mask_pack.shape[2]}",
    )
    kernel_assert(
        1 <= group_size <= MAX_GROUP_SIZE,
        f"group_size must be in [1, {MAX_GROUP_SIZE}], got {group_size}.",
    )

    v_heads_per_k_head = n_v_heads // n_k_heads
    n_chunks = seqlen // CHUNK

    """SPMD SHARDING OVER (BATCH x VALUE HEAD) PAIRS. Call each pair a LANE: it owns one
    (Dk, Dv) recurrence, one slice of `out` and one slice of the state, and shares nothing with
    any other lane. So the whole `batch * n_v_heads` set is one flat list of independent work,
    and splitting it needs no communication and no reduction."""
    n_shards = nl.num_programs(axes=0)
    shard_id = nl.program_id(axis=0)
    n_lanes = batch * n_v_heads
    lanes_per_shard, extra_lanes = divmod(n_lanes, n_shards)
    if shard_id < extra_lanes:
        lanes_per_shard += 1
    lane_start = shard_id * (n_lanes // n_shards) + min(shard_id, extra_lanes)
    # `n_full_groups` groups of `group`, then ONE residual group of what is left, so
    # `group_size` holds at every sequence length (see `group_layout`).
    group_width, n_full_groups, residual = group_layout(n_chunks, group_size)
    group_widths = [group_width]
    group_counts = [n_full_groups]
    group_offsets = [0]
    if residual:
        group_widths.append(residual)
        group_counts.append(1)
        group_offsets.append(n_full_groups * group_width)

    # COMPUTE DTYPE from the query tensor: it governs the matmul operands, the q/k/v
    # tiles and `out`. The state and PSUM stay fp32.
    compute_dtype = query.dtype

    out = nl.ndarray((batch, n_v_heads, seqlen, value_head_dim), dtype=compute_dtype, buffer=nl.shared_hbm)

    """`recurrent_state` is an OPTIONAL MUTABLE IN/OUT. Supplied -> a device operand aliased
    to output 1, so its incoming contents are the initial state and the caller's buffer is
    updated in place. Omitted -> allocate the output and start from zero, emitting no load."""
    state_is_input = recurrent_state is not None
    if not state_is_input:
        recurrent_state = nl.ndarray(
            (batch, n_v_heads, key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.shared_hbm
        )

    query_view = query.reshape((batch, n_k_heads, n_chunks, CHUNK, key_head_dim))
    key_view = key.reshape((batch, n_k_heads, n_chunks, CHUNK, key_head_dim))
    value_view = value.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))
    # g_log is read as ROWS, a whole group at a time: the cumulative gate is a prefix sum
    # along the free axis, and the vector engine does one for every chunk of the group at once.
    g_log_row_view = g_log.reshape((batch, n_v_heads, n_chunks, CHUNK))
    # beta is read as ROWS too, a whole group at a time, riding the cumulative gate's transpose.
    beta_row_view = beta.reshape((batch, n_v_heads, n_chunks, CHUNK))
    out_view = out.reshape((batch, n_v_heads, n_chunks, CHUNK, value_head_dim))

    """TWO PATHS, by compute dtype. At a 2-byte dtype (bf16/fp16) every optimization below is
    on; at fp32 every one is off, each for its own reason:
      - STAGE 2 ACCUMULATES IN PSUM: an identity matmul seeds each merge level's accumulator
        with Inv_T, so the level's add rides on the tensor engine and a one-input copy replaces
        the two-input vector-engine add. At fp32 the seed is a quarter-rate fp32 matmul and
        costs more than the add. Measured at S=4096 (B=1, Hk=2, Hv=4, LNC=2): bf16 535 -> 519 us,
        fp32 672 -> 732 us.
      - THE CUMULATIVE GATE'S PARTITION SPREAD (stage 1) is TWO bf16 matmuls, not one
        quarter-rate fp32 matmul: log_G = hi + lo with both halves bf16. Against the identity
        every product is exact and PSUM adds them in fp32, keeping ~16 bits of log_G: invisible
        next to a 2-byte output (simulator errors unchanged at per-token gates up to 60x the test
        suite's), but up to 1e-3 on fp32 outputs. A 3-way split restores fp32 accuracy but
        measured slower than the fp32 matmul. Measured bf16, LNC=2: S=4096 (B=1, Hk=2, Hv=4)
        442 -> 428 us; S=32768 3346 -> 3270 us.
      - A, AND EVERY MASK IT MEETS, IN THE COMPUTE DTYPE, so the merge's masking has 2-byte
        inputs, which the vector engine runs in its 2x mode. Exact: every mask entry is 0 or
        +-1, and each masked product was rounded to the compute dtype anyway. At fp32 there is
        nothing to narrow. Measured bf16, LNC=2: S=4096 (B=1, Hk=2, Hv=4) 412 -> 391 us;
        S=32768 3116 -> 2941 us; B=1, Hk=4, Hv=16, S=8192 2927 -> 2801 us.
      - HALF-WIDTH MERGE (`_half_merge_inverse`), built on the PSUM accumulate. A merge level of
        block size b pairs block P (columns [2jb, 2jb+b)) with block Q (columns
        [2jb+b, 2(j+1)b)), and it changes ONLY Inv_T's Q columns (Inv_T + Inv^T @ Mid lands in
        them) while reading only Inv's P columns (Mid is zero outside P rows, and Inv is lower
        triangular). So every level runs on HALF-WIDTH (CHUNK/2) tiles, and two chunks (a
        UNIT) share each instruction's free dimension: a unit is one CHUNK x (2 * CHUNK/2)
        tile per operation, the width of a 128x128 tile. R's mask moves onto Mid's evacuation:
        Mid = (A^T @ Inv_T) * neg_off^T on the Q columns, exact because Inv_T is block diagonal
        at the level's block size, so the contraction only sees the block that the mask then
        keeps or zeroes. Inv's P columns come from an identity matmul against Inv_T (one
        nonzero term per sum: exact), not a full transpose. Measured bf16, LNC=2: S=4096
        (B=1, Hk=2, Hv=4) 391.6 -> 335.9 us; B=4, S=2048 722.0 -> 603.3 us. At fp32 its identity
        matmuls are quarter-rate, and it measured slower than `_full_merge_inverse`: S=4096
        527 -> 634 us, B=4, S=2048 972 -> 1072 us, B=1, Hk=1, Hv=2, S=8192 652 -> 696 us."""
    is_two_byte = compute_dtype != nl.float32

    # Constant masks, loaded once.
    upper_neg = nl.load(mask_pack[IDX_UPPER_NEG, :, :])
    # The identity serves the cumulative gate's partition spread, `off0` the elementwise
    # level 0 of the merge.
    eye_mat = nl.load(mask_pack[IDX_EYE, :, :])
    off0 = nl.load(mask_pack[IDX_OFF0, :, :])
    eye_operand = None
    eye_bf16 = None
    if is_two_byte:
        # The identity as a matmul operand for the PSUM seed and the half-width merge's P
        # columns: a matmul operand pair must share a dtype, so the fp32 plane cannot serve.
        eye_operand = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
        nisa.activation(dst=eye_operand, op=nl.copy, data=eye_mat)
        # The hi/lo gate spread is always bf16, so fp16 needs a bf16 identity of its own.
        if compute_dtype == nl.bfloat16:
            eye_bf16 = eye_operand
        else:
            eye_bf16 = nl.ndarray((CHUNK, CHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=eye_bf16, op=nl.copy, data=eye_mat)
    """`neg_off_masks[i]` is the off-block mask for block size 2^(i+1). Level 0 has no plane
    because it is elementwise, so there is one fewer of these than there are merge levels."""
    neg_off_masks = []
    for level in range(N_MERGE_LEVELS - 1):
        neg_off_masks.append(nl.load(mask_pack[IDX_NEG_OFF + level, :, :]))

    # Half-width merge constants, 2-byte only: built once, here, before any lane's work.
    half_masks = None
    if is_two_byte:
        half_masks = _half_merge_masks(eye_mat=eye_mat, eye_operand=eye_operand, off0=off0, neg_off_masks=neg_off_masks)

    """LANE SETS. One lane's stage 3 is a single serial chain: each chunk's state reaches the next
    chunk's first matmul through six instructions that alternate tensor -> vector -> tensor ->
    scalar -> tensor -> vector, so on its own it leaves two of the three engines waiting at
    every step. Lanes share nothing, so LANE_SET_SIZE of them go through the group loop
    TOGETHER: stages 1 and 2 are emitted lane after lane, and stage 3 STEP-MAJOR across the
    set, so each engine queue alternates between independent chains and one lane's step fills
    another's wait. The shard's lanes are cut into full sets plus one smaller set of the rest."""
    lane_stop = lane_start + lanes_per_shard
    lane_sets = []
    for set_start in range(lane_start, lane_stop, LANE_SET_SIZE):
        lane_sets.append(list(range(set_start, min(set_start + LANE_SET_SIZE, lane_stop))))

    for lane_set in lane_sets:
        n_set_lanes = len(lane_set)
        batch_idxs = []
        v_head_idxs = []
        k_head_idxs = []
        states = []
        state_operands = []
        for lane_idx in lane_set:
            # Batch-major, so lane order matches the nested (batch, head) loops this replaced.
            batch_idx, v_head_idx = divmod(lane_idx, n_v_heads)
            if state_is_input:
                state = nl.load(recurrent_state[batch_idx, v_head_idx, :, :], dtype=nl.float32)
            else:
                # No DMA, but the tile must exist before the first chunk's k^T @ state.
                state = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=state, value=0.0)
            """`state` is carried fp32 and consumed by matmuls in the operand dtype, so both
            widths are live at once."""
            state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
            nisa.activation(dst=state_operand, op=nl.copy, data=state)
            batch_idxs.append(batch_idx)
            v_head_idxs.append(v_head_idx)
            k_head_idxs.append(v_head_idx // v_heads_per_k_head)
            states.append(state)
            state_operands.append(state_operand)

        # One emission per DISTINCT group width.
        for schedule_idx in range(len(group_widths)):
            n_group_chunks = group_widths[schedule_idx]
            chunk_offset = group_offsets[schedule_idx]
            # Chunks of the group in UNITs of `UNIT_SIZE` (the last one may be short).
            units = [
                list(range(unit_start, min(unit_start + UNIT_SIZE, n_group_chunks)))
                for unit_start in range(0, n_group_chunks, UNIT_SIZE)
            ]
            for group_idx in nl.sequential_range(group_counts[schedule_idx]):
                chunk_base = chunk_offset + group_idx * n_group_chunks
                """Per-chunk tiles live across the level loop, per lane of the set. Indexed by
                HOST ints (static unroll), never a LoopVar: the tracer cannot index a Python
                list with a loop variable."""
                lane_operands = []
                for lane_pos in range(n_set_lanes):
                    batch_idx = batch_idxs[lane_pos]
                    v_head_idx = v_head_idxs[lane_pos]
                    k_head_idx = k_head_idxs[lane_pos]
                    key_tiles = []
                    key_t_tiles = []
                    query_tiles = []
                    beta_value_tiles = []
                    beta_gate_tiles = []
                    gate_scaled_tiles = []
                    gate_last_tiles = []
                    interaction_tiles = []
                    w_t_tiles = []
                    interaction_units = []
                    if is_two_byte:
                        for unit in units:
                            interaction_units.append(
                                nl.ndarray((CHUNK, len(unit), CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                            )

                    """THE CUMULATIVE GATE, for every chunk of the group in one pass.
                    log_G[s] = cumsum(g_log[..s]) is a prefix sum along the free axis"""
                    g_log_rows = nl.ndarray((n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dst=g_log_rows,
                        src=g_log_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n_group_chunks, :],
                        dge_mode=nisa.dge_mode.none,
                    )
                    # Rows [0, G): the group's log_G. Rows [G, 2G): its beta, loaded straight in, so
                    # ONE transpose hands both over as per-token columns.
                    gate_beta_rows = nl.ndarray((2 * n_group_chunks, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                    log_gate_rows = gate_beta_rows[0:n_group_chunks, :]
                    nisa.tensor_scalar_cumulative(
                        dst=log_gate_rows, src=g_log_rows, op0=nl.multiply, imm0=1.0, op1=nl.add
                    )
                    nisa.dma_copy(
                        dst=gate_beta_rows[n_group_chunks : 2 * n_group_chunks, :],
                        src=beta_row_view[batch_idx, v_head_idx, chunk_base : chunk_base + n_group_chunks, :],
                        dge_mode=nisa.dge_mode.none,
                    )
                    # (CHUNK, 2 * n_group_chunks): column `member_idx` is that chunk's log_G, per
                    # token, and column `n_group_chunks + member_idx` its beta.
                    gate_beta_cols = transpose_tile(tile=gate_beta_rows, rows=2 * n_group_chunks, cols=CHUNK)
                    log_gate_cols = gate_beta_cols[:, 0:n_group_chunks]
                    beta_cols = gate_beta_cols[:, n_group_chunks : 2 * n_group_chunks]

                    """THE GATE COLUMNS, all (CHUNK, 1) per chunk and all state-independent, computed
                    for the WHOLE GROUP at once as (CHUNK, n_group_chunks) tiles: each instruction is
                    one column of work per chunk, so per chunk they were almost entirely fixed
                    per-instruction cost. Each is consumed as a per-partition operand in stage 3, and
                    each is fused with whatever multiply it would otherwise need a separate pass for:
                    `beta*G` and `beta*v` make stage 3's b_vec one instruction, `scale*G` carries the
                    query scale so `state` needs only one cast, and `G_last/G` carries the state
                    update's decay ratio. Measured fp32, LNC=2, S=4096: 563 -> 527 us."""
                    gate_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=gate_cols, op=nl.exp, data=log_gate_cols)
                    beta_gate_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=beta_gate_cols, data1=gate_cols, data2=beta_cols, op=nl.multiply)
                    gate_scaled_cols = gate_cols
                    if scale != 1.0:
                        gate_scaled_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=gate_scaled_cols, data=gate_cols, op0=nl.multiply, operand0=scale)
                    """Each chunk's TOTAL decay log_G[CHUNK - 1], spread down the partitions: an fp32
                    matmul against the identity with every stationary column the group's last-token
                    column, so out[p, m] = log_G_m[CHUNK - 1]. One small matmul for the group."""
                    log_gate_last = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=log_gate_last,
                        stationary=log_gate_rows[:, CHUNK - 1 : CHUNK].broadcast(1, CHUNK),
                        moving=eye_mat[0:n_group_chunks, 0:n_group_chunks],
                    )
                    # ratio[s] = exp(log_G_last - log_G[s])
                    log_ratio_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=log_ratio_cols, data1=log_gate_last, data2=log_gate_cols, op=nl.subtract)
                    ratio_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=ratio_cols, op=nl.exp, data=log_ratio_cols)
                    gate_last_cols = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation(dst=gate_last_cols, op=nl.exp, data=log_gate_last)
                    if is_two_byte:
                        # hi = bf16(log_G), lo = bf16(log_G - hi), for the whole group at once.
                        log_gate_hi = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=log_gate_hi, src=log_gate_cols)
                        log_gate_lo = nl.ndarray((CHUNK, n_group_chunks), dtype=nl.bfloat16, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=log_gate_lo, data1=log_gate_cols, data2=log_gate_hi, op=nl.subtract)

                    """STAGE 1: per chunk, load + M + A + every state-INDEPENDENT stage-3
                    operand. Emitted together so sibling chunks' vector work fills each other's
                    matmul stalls. Level 0 of the inverse is NOT here -- it follows this loop,
                    emitted level-major over the group like stage 2."""
                    for member_idx in range(n_group_chunks):
                        chunk_idx = chunk_base + member_idx

                        """q/k arrive TOKEN-major. dma_transpose does the permute INSIDE the load."""
                        q_tile = nl.ndarray((key_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.dma_transpose(
                            dst=q_tile,
                            src=query_view[batch_idx, k_head_idx, chunk_idx, :, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        k_tile = nl.ndarray((key_head_dim, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.dma_transpose(
                            dst=k_tile,
                            src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        """k a SECOND time, un-transposed, because the state update contracts
                        over tokens and so needs the token axis on partitions. A second load
                        rather than a tensor-engine transpose of `k_tile`: a load costs no
                        engine instruction at all, only HBM bandwidth and DMA queue time, and
                        the DMA engines run at well under half the utilization of the three
                        compute engines this would otherwise occupy."""
                        key_token_major = nl.ndarray((CHUNK, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.dma_copy(
                            dst=key_token_major,
                            src=key_view[batch_idx, k_head_idx, chunk_idx, :, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        v_tile = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.dma_copy(
                            dst=v_tile,
                            src=value_view[batch_idx, v_head_idx, chunk_idx, :, :],
                            dge_mode=nisa.dge_mode.none,
                        )
                        beta_col = beta_cols[:, member_idx : member_idx + 1]

                        log_gate_col = log_gate_cols[:, member_idx : member_idx + 1]
                        log_gate_bcast = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                        if is_two_byte:
                            for part_idx, part in enumerate((log_gate_hi, log_gate_lo)):
                                nisa.nc_matmul(
                                    dst=log_gate_bcast,
                                    stationary=part[:, member_idx : member_idx + 1].broadcast(1, CHUNK),
                                    moving=eye_bf16,
                                    accumulate=part_idx > 0,
                                )
                        else:
                            nisa.nc_matmul(
                                dst=log_gate_bcast, stationary=log_gate_col.broadcast(1, CHUNK), moving=eye_mat
                            )

                        """M[r, s] = exp(log_G[r] - log_G[s]) for r >= s, strict upper masked out,
                        as ONE scalar_tensor_tensor. `reverse0=True` makes `operand0` the LEFT
                        operand, so the subtraction is (log_gate_col - log_gate_bcast): row index r
                        from the column, column index s from the spread. That order is what keeps
                        the exponent <= 0 on the retained triangle -- the gates are negative and
                        log_G is their prefix sum, so log_G[r] <= log_G[s] for r >= s."""
                        log_diff = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=log_diff,
                            data=log_gate_bcast,
                            op0=nl.subtract,
                            operand0=log_gate_col,
                            reverse0=True,
                            op1=nl.add,
                            operand1=upper_neg,
                        )
                        decay_matrix = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(dst=decay_matrix, op=nl.exp, data=log_diff)

                        """A = beta * M * (k^T k) as ONE instruction, read straight out of PSUM and
                        written in the compute dtype. M is already zero above the diagonal, and NO
                        strict-lower mask is applied for the diagonal: every consumer of A (level 0's
                        `off0`, each level's off-block mask) reads only strictly-lower entries.
                        Measured bf16, LNC=2: S=4096 (B=1, Hk=2, Hv=4) 427 -> 418 us; S=32768
                        3262 -> 3156 us."""
                        key_gram = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=key_gram, stationary=k_tile, moving=k_tile)
                        if is_two_byte:
                            interaction = interaction_units[member_idx // UNIT_SIZE][:, member_idx % UNIT_SIZE, :]
                        else:
                            interaction = nl.ndarray((CHUNK, CHUNK), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=interaction,
                            data=key_gram,
                            op0=nl.multiply,
                            operand0=beta_col,
                            op1=nl.multiply,
                            operand1=decay_matrix,
                        )

                        beta_gate_col = beta_gate_cols[:, member_idx : member_idx + 1]
                        gate_scaled_col = gate_scaled_cols[:, member_idx : member_idx + 1]
                        ratio_col = ratio_cols[:, member_idx : member_idx + 1]
                        gate_last_col = gate_last_cols[0:key_head_dim, member_idx : member_idx + 1]
                        # beta*v, the state-independent half of stage 3's b_vec.
                        beta_value = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_scalar(dst=beta_value, data=v_tile, op0=nl.multiply, operand0=beta_col)

                        """W_T = (M * (q^T k))^T -- the output's intra-chunk operand. QK stays
                        in PSUM for the multiply to read, and THE QUERY SCALE RIDES ON THE
                        TRANSPOSE'S EVACUATION. Putting it here rather than on `delta` is what
                        lets stage 3 feed one unweighted `delta` to both of its matmuls."""
                        query_key = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(dst=query_key, stationary=q_tile, moving=k_tile)
                        weighted_qk = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_tensor(dst=weighted_qk, data1=decay_matrix, data2=query_key, op=nl.multiply)
                        w_t = transpose_tile(
                            tile=weighted_qk, rows=CHUNK, cols=CHUNK, out_dtype=compute_dtype, scale=scale
                        )

                        """THE DECAY RATIO RIDES ON k, not on delta: it is indexed by the token,
                        which is the state-update matmul's contraction index, so it can sit on
                        either operand -- and this one is state-independent, which takes a whole
                        instruction off the recurrence's critical path."""
                        key_t = nl.ndarray((CHUNK, key_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.tensor_scalar(
                            dst=key_t,
                            data=key_token_major,
                            op0=nl.multiply,
                            operand0=ratio_col,
                            engine=nisa.engine.scalar,
                        )

                        key_tiles.append(k_tile)
                        key_t_tiles.append(key_t)
                        query_tiles.append(q_tile)
                        beta_value_tiles.append(beta_value)
                        beta_gate_tiles.append(beta_gate_col)
                        gate_scaled_tiles.append(gate_scaled_col)
                        gate_last_tiles.append(gate_last_col)
                        interaction_tiles.append(interaction)
                        w_t_tiles.append(w_t)

                    if is_two_byte:
                        inv_t_tiles = _half_merge_inverse(
                            interaction_units=interaction_units, units=units, masks=half_masks
                        )
                    else:
                        inv_t_tiles = _full_merge_inverse(
                            interaction_tiles=interaction_tiles, eye_mat=eye_mat, off0=off0, neg_off_masks=neg_off_masks
                        )

                    lane_operands.append(
                        _LaneOperands(
                            key=key_tiles,
                            key_t=key_t_tiles,
                            query=query_tiles,
                            beta_value=beta_value_tiles,
                            beta_gate=beta_gate_tiles,
                            gate_scaled=gate_scaled_tiles,
                            gate_last=gate_last_tiles,
                            inv_t=inv_t_tiles,
                            w_t=w_t_tiles,
                        )
                    )

                """STAGE 3, STEP-MAJOR across the lane set: every step below is emitted for each
                lane before the next step for any lane. Do NOT fold the lane loops back into
                one per-lane body -- that restores the serial chain this ordering hides."""
                set_lanes = range(n_set_lanes)
                for member_idx in range(n_group_chunks):
                    chunk_idx = chunk_base + member_idx

                    """b_vec = beta*v - (beta*G) * (k^T state), as ONE instruction: both
                    beta products are chunk-local and were hoisted into stage 1, and this
                    writes the MATMUL OPERAND dtype straight out of PSUM, so neither the
                    fp32 intermediate nor the cast that followed it exists any more."""
                    key_states = []
                    for lane_pos in set_lanes:
                        key_state = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=key_state,
                            stationary=lane_operands[lane_pos].key[member_idx],
                            moving=state_operands[lane_pos],
                        )
                        key_states.append(key_state)
                    b_vec_operands = []
                    for lane_pos in set_lanes:
                        b_vec_operand = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=b_vec_operand,
                            data=key_states[lane_pos],
                            op0=nl.multiply,
                            operand0=lane_operands[lane_pos].beta_gate[member_idx],
                            op1=nl.subtract,
                            operand1=lane_operands[lane_pos].beta_value[member_idx],
                            reverse1=True,
                        )
                        b_vec_operands.append(b_vec_operand)

                    # delta = (I + A)^-1 b_vec. Inv_T is exactly (I + A)^-T here and is
                    # ALREADY the matmul operand dtype, so no cast sits on this read.
                    delta_psums = []
                    for lane_pos in set_lanes:
                        delta_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=delta_psum,
                            stationary=lane_operands[lane_pos].inv_t[member_idx],
                            moving=b_vec_operands[lane_pos],
                        )
                        delta_psums.append(delta_psum)
                    """ONE evacuation of delta, feeding both matmuls below. The per-token weight each of
                    them wants -- the query scale, the decay ratio -- rides on the OTHER operand instead,
                    and both of those are state-independent."""
                    delta_operands = []
                    for lane_pos in set_lanes:
                        delta_operand = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.activation(dst=delta_operand, op=nl.copy, data=delta_psums[lane_pos])
                        delta_operands.append(delta_operand)

                    # o = (scale*G) * (q^T state) + (scale*W_T)^T @ delta, per the transpose
                    # convention in the Pseudocode: the matmul contracts its stationary operand.
                    intra_chunks = []
                    for lane_pos in set_lanes:
                        intra_chunk_psum = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=intra_chunk_psum,
                            stationary=lane_operands[lane_pos].w_t[member_idx],
                            moving=delta_operands[lane_pos],
                        )
                        intra_chunk = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=intra_chunk, src=intra_chunk_psum, engine=COPY_ENGINE)
                        intra_chunks.append(intra_chunk)
                    chunk_outs = []
                    for lane_pos in set_lanes:
                        query_state = nl.ndarray((CHUNK, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=query_state,
                            stationary=lane_operands[lane_pos].query[member_idx],
                            moving=state_operands[lane_pos],
                        )
                        chunk_out = nl.ndarray((CHUNK, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=chunk_out,
                            data=query_state,
                            op0=nl.multiply,
                            operand0=lane_operands[lane_pos].gate_scaled[member_idx],
                            op1=nl.add,
                            operand1=intra_chunks[lane_pos],
                        )
                        chunk_outs.append(chunk_out)

                    # state = G_last * state + ((G_last/G) * k)^T @ delta, from PSUM.
                    contributions = []
                    for lane_pos in set_lanes:
                        contribution = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.psum)
                        nisa.nc_matmul(
                            dst=contribution,
                            stationary=lane_operands[lane_pos].key_t[member_idx],
                            moving=delta_operands[lane_pos],
                        )
                        contributions.append(contribution)
                    state_nexts = []
                    for lane_pos in set_lanes:
                        state_next = nl.ndarray((key_head_dim, value_head_dim), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=state_next,
                            data=states[lane_pos],
                            op0=nl.multiply,
                            operand0=lane_operands[lane_pos].gate_last[member_idx],
                            op1=nl.add,
                            operand1=contributions[lane_pos],
                        )
                        state_nexts.append(state_next)
                    """The same value again, narrow: the next chunk's matmul operand. Written from
                    `state` and `contribution` so it does not wait on `state_next`."""
                    for lane_pos in set_lanes:
                        state_operand = nl.ndarray((key_head_dim, value_head_dim), dtype=compute_dtype, buffer=nl.sbuf)
                        nisa.scalar_tensor_tensor(
                            dst=state_operand,
                            data=states[lane_pos],
                            op0=nl.multiply,
                            operand0=lane_operands[lane_pos].gate_last[member_idx],
                            op1=nl.add,
                            operand1=contributions[lane_pos],
                        )
                        state_operands[lane_pos] = state_operand
                        states[lane_pos] = state_nexts[lane_pos]

                    for lane_pos in set_lanes:
                        nisa.dma_copy(
                            dst=out_view[batch_idxs[lane_pos], v_head_idxs[lane_pos], chunk_idx, :, :],
                            src=chunk_outs[lane_pos],
                            dge_mode=nisa.dge_mode.none,
                        )

        for lane_pos in range(n_set_lanes):
            nl.store(recurrent_state[batch_idxs[lane_pos], v_head_idxs[lane_pos], :, :], states[lane_pos])

    return out, recurrent_state


class _LaneOperands(NamedTuple):
    """What stage 3 reads for one lane of a lane set, each a list indexed by `member_idx`."""

    key: list[nl.NkiTensor]  # (Dk, CHUNK) k tiles, the k^T @ state stationary
    key_t: list[nl.NkiTensor]  # (CHUNK, Dk) (G_last/G) * k, the state update's stationary
    query: list[nl.NkiTensor]  # (Dk, CHUNK) q tiles
    beta_value: list[nl.NkiTensor]  # (CHUNK, Dv) beta * v, fp32
    beta_gate: list[nl.NkiTensor]  # (CHUNK, 1) beta * G
    gate_scaled: list[nl.NkiTensor]  # (CHUNK, 1) scale * G
    gate_last: list[nl.NkiTensor]  # (Dk, 1) G_last
    inv_t: list[nl.NkiTensor]  # (CHUNK, CHUNK) (I + A)^-T in the compute dtype
    w_t: list[nl.NkiTensor]  # (CHUNK, CHUNK) (scale * M * (q^T k))^T in the compute dtype


# Which half of a merge level's block pair `_half_cols` and `_unit_half_cols` select.
_P_HALF = 0
_Q_HALF = 1


def _half_cols(tile: nl.NkiTensor, block_size: int, half: int) -> nl.NkiTensor:
    """View the P or Q columns of a (CHUNK, CHUNK) tile at merge block size `block_size`.

    A merge level pairs block P (columns [2jb, 2jb+b)) with block Q (columns [2jb+b, 2(j+1)b)),
    for b = `block_size` and every pair j.

    Args:
        tile (nl.NkiTensor): [CHUNK, CHUNK], SBUF tile.
        block_size (int): Merge block size b, a power of two below CHUNK.
        half (int): `_P_HALF` or `_Q_HALF`.

    Returns:
        nl.NkiTensor: [CHUNK, CHUNK // (2 * b), b], View of that half's columns.
    """
    n_block_pairs = CHUNK // (2 * block_size)
    return tile.reshape_dim(1, (n_block_pairs, 2, block_size))[:, :, half, :]


def _unit_half_cols(unit_tile: nl.NkiTensor, block_size: int, half: int) -> nl.NkiTensor:
    """View the P or Q columns of every member of a unit tile, as `_half_cols` does for one.

    Args:
        unit_tile (nl.NkiTensor): [CHUNK, unit width, CHUNK], SBUF tile, one chunk per member.
        block_size (int): Merge block size b, a power of two below CHUNK.
        half (int): `_P_HALF` or `_Q_HALF`.

    Returns:
        nl.NkiTensor: [CHUNK, unit width, CHUNK // (2 * b), b], View of that half's columns.
    """
    n_block_pairs = CHUNK // (2 * block_size)
    return unit_tile.reshape_dim(2, (n_block_pairs, 2, block_size))[:, :, :, half, :]


class _HalfMergeMasks(NamedTuple):
    """Constants of the 2-byte half-width merge, all in the compute dtype."""

    eye: nl.NkiTensor  # (CHUNK, CHUNK) identity, the matmul operand
    eye_unit: nl.NkiTensor  # (CHUNK, UNIT_SIZE, CHUNK): the identity per unit member
    off0_unit: nl.NkiTensor  # (CHUNK, UNIT_SIZE, CHUNK): level 0's off-block mask per unit member
    neg_off_t_q: list[nl.NkiTensor]  # per later level: the negated off-block mask transposed, Q columns, per member


def _half_merge_masks(
    eye_mat: nl.NkiTensor,
    eye_operand: nl.NkiTensor,
    off0: nl.NkiTensor,
    neg_off_masks: list[nl.NkiTensor],
) -> _HalfMergeMasks:
    """Build the half-width merge's constants from the fp32 mask planes.

    Per later level: the negated off-block mask transposed and restricted to the Q columns
    (applied on Mid's evacuation). For level 0: the identity and `off0`, each repeated per
    unit member.

    Args:
        eye_mat (nl.NkiTensor): [CHUNK, CHUNK], fp32 identity plane (SBUF).
        eye_operand (nl.NkiTensor): [CHUNK, CHUNK], Identity in the compute dtype (SBUF).
        off0 (nl.NkiTensor): [CHUNK, CHUNK], fp32 level-0 off-block mask (SBUF).
        neg_off_masks (list[nl.NkiTensor]): Per later level, the fp32 negated off-block mask
            [CHUNK, CHUNK] (SBUF).

    Returns:
        _HalfMergeMasks: The constants, in the dtype of `eye_operand`.
    """
    dtype = eye_operand.dtype
    narrow_off0 = nl.ndarray((CHUNK, CHUNK), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=narrow_off0, src=off0)
    narrow_masks = []
    for level_idx in range(len(neg_off_masks)):
        narrow_mask = nl.ndarray((CHUNK, CHUNK), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=narrow_mask, src=neg_off_masks[level_idx])
        narrow_masks.append(narrow_mask)
    neg_off_t_q_masks = []
    for level_idx in range(len(neg_off_masks)):
        block_size = 2 ** (level_idx + 1)
        n_block_pairs = CHUNK // (2 * block_size)
        neg_off_t = transpose_tile(tile=narrow_masks[level_idx], rows=CHUNK, cols=CHUNK)
        neg_off_t_q = nl.ndarray((CHUNK, UNIT_SIZE, n_block_pairs, block_size), dtype=dtype, buffer=nl.sbuf)
        for unit_pos in range(UNIT_SIZE):
            nisa.tensor_copy(
                dst=neg_off_t_q[:, unit_pos], src=_half_cols(tile=neg_off_t, block_size=block_size, half=_Q_HALF)
            )
        neg_off_t_q_masks.append(neg_off_t_q)
    eye_unit = nl.ndarray((CHUNK, UNIT_SIZE, CHUNK), dtype=dtype, buffer=nl.sbuf)
    off0_unit = nl.ndarray((CHUNK, UNIT_SIZE, CHUNK), dtype=dtype, buffer=nl.sbuf)
    for unit_pos in range(UNIT_SIZE):
        nisa.tensor_copy(dst=eye_unit[:, unit_pos, :], src=eye_mat)
        nisa.tensor_copy(dst=off0_unit[:, unit_pos, :], src=narrow_off0)
    return _HalfMergeMasks(eye=eye_operand, eye_unit=eye_unit, off0_unit=off0_unit, neg_off_t_q=neg_off_t_q_masks)


def _half_merge_inverse(
    interaction_units: list[nl.NkiTensor],
    units: list[list[int]],
    masks: _HalfMergeMasks,
) -> list[nl.NkiTensor]:
    """2-byte: level 0 and stage 2 of the merge on half-width unit tiles (see TWO PATHS in the kernel).

    Args:
        interaction_units (list[nl.NkiTensor]): Per unit, A as a [CHUNK, len(unit), CHUNK]
            SBUF tile in the compute dtype, one chunk per member.
        units (list[list[int]]): The group's chunk indices in units of up to UNIT_SIZE.
        masks (_HalfMergeMasks): From `_half_merge_masks`.

    Returns:
        list[nl.NkiTensor]: Per chunk of the group, Inv_T = (I + A)^-T as a [CHUNK, CHUNK]
            view into its unit tile, which is what stage 3 reads.
    """
    dtype = interaction_units[0].dtype
    n_units = len(units)
    inv_tiles = []
    inv_t_tiles = []
    inv_units = []
    inv_t_units = []
    for unit in units:
        inv_unit = nl.ndarray((CHUNK, len(unit), CHUNK), dtype=dtype, buffer=nl.sbuf)
        inv_t_unit = nl.ndarray((CHUNK, len(unit), CHUNK), dtype=dtype, buffer=nl.sbuf)
        inv_units.append(inv_unit)
        inv_t_units.append(inv_t_unit)
        for unit_pos in range(len(unit)):
            inv_tiles.append(inv_unit[:, unit_pos, :])
            inv_t_tiles.append(inv_t_unit[:, unit_pos, :])

    # LEVEL 0, level-major like stage 2: Inv = I - (A * off0), one instruction per unit.
    masked_tiles = []
    for unit_idx in range(n_units):
        width = len(units[unit_idx])
        masked = nl.ndarray((CHUNK, width, CHUNK), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=masked, data1=interaction_units[unit_idx], data2=masks.off0_unit[:, 0:width, :], op=nl.multiply
        )
        masked_tiles.append(masked)
    for unit_idx in range(n_units):
        width = len(units[unit_idx])
        nisa.tensor_tensor(
            dst=inv_units[unit_idx], data1=masks.eye_unit[:, 0:width, :], data2=masked_tiles[unit_idx], op=nl.subtract
        )
    for unit_idx in range(n_units):
        width = len(units[unit_idx])
        transposed = nl.ndarray((CHUNK, width, CHUNK), dtype=dtype, buffer=nl.psum)
        for unit_pos in range(width):
            nisa.nc_transpose(
                dst=transposed[:, unit_pos, :], data=inv_units[unit_idx][:, unit_pos, :], engine=nisa.engine.tensor
            )
        nisa.tensor_copy(dst=inv_t_units[unit_idx], src=transposed, engine=COPY_ENGINE)

    # STAGE 2, level-major over the units.
    for level_idx in range(N_MERGE_LEVELS - 1):
        block_size = 2 ** (level_idx + 1)
        n_block_pairs = CHUNK // (2 * block_size)

        mid_tiles = []
        for unit_idx in range(n_units):
            width = len(units[unit_idx])
            if level_idx > 0:
                # Inv's P columns from Inv_T by an identity matmul. Level 0 left all of Inv.
                inv_p = nl.ndarray((CHUNK, width, n_block_pairs, block_size), dtype=nl.float32, buffer=nl.psum)
                for unit_pos, member_idx in enumerate(units[unit_idx]):
                    nisa.nc_matmul(
                        dst=inv_p[:, unit_pos],
                        stationary=inv_t_tiles[member_idx],
                        moving=_half_cols(tile=masks.eye, block_size=block_size, half=_P_HALF),
                    )
                nisa.tensor_copy(
                    dst=_unit_half_cols(unit_tile=inv_units[unit_idx], block_size=block_size, half=_P_HALF),
                    src=inv_p,
                    engine=nisa.engine.scalar,
                )
            # Mid = -R^T @ Inv_T, Q columns only, with R's mask applied on the evacuation.
            inv_t_q = _unit_half_cols(unit_tile=inv_t_units[unit_idx], block_size=block_size, half=_Q_HALF)
            mid_psum = nl.ndarray((CHUNK, width, n_block_pairs, block_size), dtype=nl.float32, buffer=nl.psum)
            for unit_pos in range(width):
                nisa.nc_matmul(
                    dst=mid_psum[:, unit_pos],
                    stationary=interaction_units[unit_idx][:, unit_pos, :],
                    moving=inv_t_q[:, unit_pos],
                )
            mid_unit = nl.ndarray((CHUNK, width, n_block_pairs, block_size), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=mid_unit, data1=mid_psum, data2=masks.neg_off_t_q[level_idx][:, 0:width], op=nl.multiply
            )
            mid_tiles.append(mid_unit)
        sum_tiles = []
        for unit_idx in range(n_units):
            width = len(units[unit_idx])
            # Inv_T(Q) + Inv^T @ Mid in PSUM: one identity matmul seeds the unit's Q columns.
            sum_psum = nl.ndarray((CHUNK, width, n_block_pairs, block_size), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=sum_psum,
                stationary=masks.eye,
                moving=_unit_half_cols(unit_tile=inv_t_units[unit_idx], block_size=block_size, half=_Q_HALF),
                accumulate=False,
            )
            for unit_pos, member_idx in enumerate(units[unit_idx]):
                nisa.nc_matmul(
                    dst=sum_psum[:, unit_pos],
                    stationary=inv_tiles[member_idx],
                    moving=mid_tiles[unit_idx][:, unit_pos],
                    accumulate=True,
                )
            sum_tiles.append(sum_psum)
        for unit_idx in range(n_units):
            # In place: only the Q columns of Inv_T change at this level.
            nisa.tensor_copy(
                dst=_unit_half_cols(unit_tile=inv_t_units[unit_idx], block_size=block_size, half=_Q_HALF),
                src=sum_tiles[unit_idx],
                engine=nisa.engine.scalar,
            )
    return inv_t_tiles


def _full_merge_inverse(
    interaction_tiles: list[nl.NkiTensor],
    eye_mat: nl.NkiTensor,
    off0: nl.NkiTensor,
    neg_off_masks: list[nl.NkiTensor],
) -> list[nl.NkiTensor]:
    """fp32: level 0 and stage 2 of the merge on full [CHUNK, CHUNK] tiles.

    Args:
        interaction_tiles (list[nl.NkiTensor]): Per chunk of the group, A as a [CHUNK, CHUNK]
            SBUF tile in the compute dtype.
        eye_mat (nl.NkiTensor): [CHUNK, CHUNK], fp32 identity (SBUF).
        off0 (nl.NkiTensor): [CHUNK, CHUNK], fp32 level-0 off-block mask (SBUF).
        neg_off_masks (list[nl.NkiTensor]): Per later level, the fp32 negated off-block mask
            [CHUNK, CHUNK] (SBUF).

    Returns:
        list[nl.NkiTensor]: Per chunk of the group, Inv_T = (I + A)^-T as a [CHUNK, CHUNK]
            SBUF tile, which is what stage 3 reads.
    """
    dtype = interaction_tiles[0].dtype
    n_group_chunks = len(interaction_tiles)
    """LEVEL 0 of the merge, emitted LEVEL-MAJOR like stage 2 so the group's same-kind
    operations issue back to back. It produces Inv rather than Inv_T -- the transpose that
    follows then hands stage 2's first level both orientations, so that level pays for no
    transpose of its own."""
    # Block size 1 is PURE ELEMENTWISE: Inv == I there, so the merge reduces to
    # Inv = I - (A * off0).
    masked_tiles = []
    for member_idx in range(n_group_chunks):
        masked = nl.ndarray((CHUNK, CHUNK), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=masked, data1=interaction_tiles[member_idx], data2=off0, op=nl.multiply)
        masked_tiles.append(masked)
    inv_tiles = []
    for member_idx in range(n_group_chunks):
        inv = nl.ndarray((CHUNK, CHUNK), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=inv, data1=eye_mat, data2=masked_tiles[member_idx], op=nl.subtract)
        inv_tiles.append(inv)
    inv_t_tiles = []
    for member_idx in range(n_group_chunks):
        inv_t_tiles.append(transpose_tile(tile=inv_tiles[member_idx], rows=CHUNK, cols=CHUNK))

    """STAGE 2: block-merge levels, LEVEL-MAJOR over the group. Each sub-loop emits this
    group's `n_group_chunks` same-kind operations back to back with no dependency between
    them; do NOT merge these sub-loops into a per-chunk loop."""
    for level_idx in range(len(neg_off_masks)):
        neg_off_mask = neg_off_masks[level_idx]
        if level_idx > 0:
            # Inv = P^-1, derived from the carried Inv_T rather than stored. Level 0 above
            # already left it here.
            inv_tiles = []
            for member_idx in range(n_group_chunks):
                inv_tiles.append(transpose_tile(tile=inv_t_tiles[member_idx], rows=CHUNK, cols=CHUNK))
        r_tiles = []
        for member_idx in range(n_group_chunks):
            """R = -(A restricted to this level's off-blocks); the negation rides in the host
            mask, and A stands in for I + A because no off mask ever touches the diagonal."""
            r_tile = nl.ndarray((CHUNK, CHUNK), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=r_tile, data1=interaction_tiles[member_idx], data2=neg_off_mask, op=nl.multiply)
            r_tiles.append(r_tile)
        mid_tiles = []
        for member_idx in range(n_group_chunks):
            # Mid = -R^T @ (Q^-1)^T
            mid_psum = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=mid_psum, stationary=r_tiles[member_idx], moving=inv_t_tiles[member_idx])
            mid_tile = nl.ndarray((CHUNK, CHUNK), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=mid_tile, src=mid_psum, engine=COPY_ENGINE)
            mid_tiles.append(mid_tile)
        # Inv_T + (P^-1)^T @ Mid, the un-masked scatter-add: the product stays in PSUM and
        # the vector engine adds it.
        sum_tiles = []
        for member_idx in range(n_group_chunks):
            sum_psum = nl.ndarray((CHUNK, CHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=sum_psum, stationary=inv_tiles[member_idx], moving=mid_tiles[member_idx])
            sum_tiles.append(sum_psum)
        for member_idx in range(n_group_chunks):
            inv_t_next = nl.ndarray((CHUNK, CHUNK), dtype=dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=inv_t_next, data1=inv_t_tiles[member_idx], data2=sum_tiles[member_idx], op=nl.add)
            inv_t_tiles[member_idx] = inv_t_next
    return inv_t_tiles
