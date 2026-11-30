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

"""GLM5.3 MTP greedy sampling tail: RMSNorm -> lm_head -> global argmax, in one trace.

    norm -> lm_head GEMM (vocab shard) -> local argmax -> AllGather of (max, id) pairs -> token

This is the head of the MTP (speculative-decode draft) layer and of the gigakernel's verify pass. A
draft step's token is the NEXT draft step's input, so the head sits on a serial dependency that runs
``K`` times per round rather than once; running it on device keeps it inside the round's one NEFF.

WHY THIS IS NOT THE GPT-OSS TAIL
--------------------------------
Forked from ``experimental/gpt_oss_tail/tail_chunked_megakernel``, which solves a harder problem:
a top-k of 256 candidates over a vocab that is column-parallel across ranks. No rank can rank the
global vocab alone, so that kernel spends one ``all_to_all`` bringing the FULL vocab onto each
rank -- trading vocab-parallelism for batch-parallelism -- and then takes the whole top-k locally.

**Greedy sampling does not need any of that.** An argmax is a MAX, and a max reduces across ranks
in constant space, which a top-k cannot. So this kernel keeps the vocab parallel, takes the argmax
of its own shard, and reduces across ranks with one AllGather of a ``(max, id)`` pair per row --
``8 * VTP`` bytes per row -- instead of moving logits. Everything the parent needs in between is
simply absent: no ``chunked_topk``, no sampler, no per-row sampling params, and no ``[T, V]`` logits
materialization at all.

THE REDUCE, AND WHY THE ID RIDES AS A KEY
-----------------------------------------
LNC2: the two programs split the rank's vocab shard by columns. Each program takes the argmax of
its half, gathers every rank's ``(max, id)`` pair for the same half over SBUF (an SBUF collective is
lane-local), reduces them on chip, and the two programs then swap their lane winners and reduce
again. Every reduce picks the largest value, and among equal values the smallest global id:

1. ``best = max(values)`` -- EXACT, because a max returns one of its inputs bitwise, so a winner's
   own value is bit-identical to ``best`` and no tolerance is needed.
2. ``key = (value == best) * (vocab_size - id)``, and ``token = vocab_size - max(key)``.

The complement is what makes ties deterministic and matches ``torch.argmax``'s lowest-index rule.
It is also why the key is always positive for a winner (``id <= V - 1``) and therefore always beats
a loser's zero. fp32 carries every id exactly: ``V = 154880 < 2**24``.

THE PER-RANK VOCAB BASE MUST BE A TENSOR
----------------------------------------
The parent needs no vocab base at all: its all-to-all is routed over a rank-ORDERED group, so a
column index in the assembled row already IS a global vocab id. Reducing instead of exchanging means
each rank must add its own ``rank * V_s`` -- a RANK-VARIANT scalar -- and one NEFF is compiled from
rank 0 and shipped to every rank, so a Python ``int`` here would silently become rank 0's ``0``
everywhere. Every rank would then report a token id inside shard 0. ``vocab_base`` is therefore an
``int32`` tensor input, exactly as ``key_offset`` and ``rank_id`` are in the attention and MoE
layers.

SHAPES
------
The gigakernel runs the head over one 64-rank vocab group per node, so ``V_s`` = 154880 / 64 = 2420.
``hidden_states`` must be REPLICATED across that group: this rank owns a slice of the vocab and
therefore needs every row. The caller gathers the group's rows first -- 64 at CP8 (one per rank)
and 128 at the CP4 pair (two per rank).

STREAMED, NOT RESIDENT
----------------------
The parent holds its whole ``[H, V_s]`` shard in SBUF because it re-read it once per pair of
128-row tiles. Here there is only ONE row tile (``T <= 128``), so each weight byte is read exactly
once whether it is resident or streamed, and streaming keeps SBUF at ~1 KB per partition. The
transposed ACTIVATIONS are hoisted instead: they are reused by every vocab chunk and cost
``H / 128 * T * 2`` bytes per partition.
"""

from typing import Tuple

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from ..attention.mla_tkg.mla_decode_constants import F_MAX, P_MAX
from ..attention.mla_tkg.mla_proj_primitives import k_tile_columns
from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil
from ..utils.tiled_range import TiledRange

_ERROR_PREFIX = "[GLM5.3 MTP Greedy Tail Kernel]"

_NORM_DMA_BLOCK = 6 * P_MAX
"""Column block for the input load and its sum of squares, inherited from the parent kernel: each
block's squares run on the Scalar Engine while later blocks are still in flight."""

_ARGMAX_RELAY_PIPE_ID = 16
"""LNC2 sendrecv pipe for the two programs' argmax winners; distinct from the attention layer's pipes."""

_FIND_INDEX8_MAX = 16384
"""``nisa.nc_find_index8`` accepts between 8 and 16,384 elements per partition, so one call covers
a program's half of the vocab shard only while it stays inside that. Over a 64-rank group the half
is 1210."""


@nki.jit
def glm53_mtp_greedy_tail(
    hidden_states: nl.NkiTensor,
    gamma: nl.NkiTensor,
    lm_head_weight_t: nl.NkiTensor,
    vocab_base: nl.NkiTensor,
    vocab_replica_group: ncc.ReplicaGroup,
    vocab_size: int,
    eps: float = 1e-5,
    emit_logits: bool = False,
) -> Tuple[nl.NkiTensor, ...]:
    """
    Greedy-sample one token per sequence from the MTP layer's hidden state.

    Usage:
        Tuned for: GLM5.3 MTP and verify heads on Trn2, bf16 lm_head over a 64-rank vocab group, LNC=2
        Applicable to: any greedy decode head whose vocab is column-parallel over a replica group

    Dimensions:
        T: Rows needing a token: the vocab group's gathered rows (64 at CP8, 128 at the CP4 pair)
        H: Hidden dimension (6144)
        V: Global vocab (154880)
        V_s: This rank's vocab shard, ``V / VTP`` (2420 at VTP = 64)

    Args:
        hidden_states (nl.NkiTensor): [T, H] @ HBM, fp32/fp16/bf16. The MTP block's output,
            REPLICATED across ``vocab_replica_group`` -- this rank holds a slice of the vocab and
            so needs every row. A 16-bit input is widened through an explicit on-chip copy, which
            is exact and halves this load; feeding 16-bit data straight into the square and gamma
            chains would instead make those engines compute at input precision.
        gamma (nl.NkiTensor): [1, H] @ HBM. The final RMSNorm weight: ``shared_head.norm`` for a draft
            step, ``model.norm`` for the verify head. bf16 in the checkpoint; loaded into fp32 SBUF.
        lm_head_weight_t (nl.NkiTensor): [H, V_s] @ HBM, **bf16, ALREADY TRANSPOSED** from the
            checkpoint's [V, H] and C-contiguous. ``nc_matmul`` contracts the partition dim, so H
            must present on partitions; a transposed VIEW gives none of the benefit because a DMA
            descriptor is built from strides. bf16 is the checkpoint's own precision, so fp32 would
            not be more accurate than the model -- it would just double the dominant HBM read.
            GLM5.3 ties ``shared_head.head`` to ``lm_head``, so one shard serves the target's head
            and the MTP's.
        vocab_base (nl.NkiTensor): [1, 1] int32 @ HBM. This rank's ``rank * V_s``. A TENSOR because
            one NEFF serves all ranks -- see THE PER-RANK VOCAB BASE MUST BE A TENSOR.
        vocab_replica_group (ReplicaGroup): the ``VTP`` ranks that share the vocab, contiguous within
            a node (a multi-partition SBUF collective needs a mesh-capable group). Order is
            irrelevant, unlike the parent's all-to-all: a max is commutative and the global id comes
            from ``vocab_base``, not from position in the group.
        vocab_size (int): ``V``, the GLOBAL vocab. Rank-invariant, so a Python int is safe.
        eps (float): RMSNorm epsilon. GLM5.3's ``rms_norm_eps`` is 1e-5.
        emit_logits (bool): also return this rank's [T, V_s] fp32 logit shard. A GATING output --
            nothing downstream reads it, and it costs a full HBM write of the shard -- but it lets
            a test gate the norm and the GEMM independently of the argmax and the reduces, which
            is the only way to tell a wrong token from a wrong logit. Each program writes the columns
            it computed.

    Returns:
        Tuple[nl.NkiTensor, ...]: ``(tokens,)`` or ``(logits, tokens)`` when ``emit_logits``.
        ``tokens`` is [T, 1] uint32 GLOBAL vocab ids, identical on every rank of the group.

    Notes:
        DEFERRED RMS, as in the parent: the per-row scale is applied on the GEMM's PSUM reads
        rather than on its input. Exact algebra -- ``rms`` is a per-row scalar and the GEMM is
        linear -- and it removes the dependency that made every matmul wait on the whole row's
        sum of squares. The bf16 rounding lands on ``x * gamma`` instead of ``x * rms * gamma``,
        which is the same one-rounding-per-element bound because bf16's relative error is
        scale-invariant.

        The index path runs in fp32 throughout and never in the logit dtype. bf16 represents
        integers exactly only to 256; within a 2420-wide shard its spacing already exceeds 1, so a
        true argmax would round to a different -- possibly out-of-range -- token.

    Pseudocode:
        x    = rmsnorm(hidden_states, gamma, eps)
        lg   = x @ lm_head_weight_t                       # [T, V_s], this rank's shard
        m    = max(lg, axis=1);  i = argmax(lg, axis=1) + vocab_base
        m, i = all_gather((m, i)) over vocab_replica_group, per program half
        gm   = max(m)
        tok  = vocab_size - max((m == gm) * (vocab_size - i))     # then again across the two programs
    """

    T, H = hidden_states.shape
    v_s = lm_head_weight_t.shape[1]

    _validate_mtp_greedy_tail(hidden_states, gamma, lm_head_weight_t, vocab_base, vocab_size, T, H, v_s)

    # ═══════ RMSNorm, blocked so the squares overlap the load ═══════
    xt, rms = _norm_stage(hidden_states, eps, T, H)

    # ═══════ Transposed activations, hoisted: every vocab chunk reuses them ═══════
    if H % P_MAX == 0 and H // P_MAX <= P_MAX and (H // P_MAX) * T <= F_MAX:
        xt_chunks = _transpose_activations_banked(xt, gamma, T, H)
    else:
        xt_chunks = _transpose_activations(xt, _load_gamma_broadcast(gamma, H, T), T, H)

    # The two programs split this rank's shard by columns, each reading half the weights.
    cols = v_s // 2
    col0 = nl.program_id(0) * cols

    # ═══════ lm_head, one vocab chunk at a time, into an SBUF logit tile ═══════
    logits_sb = nl.ndarray((P_MAX, cols), dtype=nl.float32, buffer=nl.sbuf)
    for v_tile in TiledRange(cols, F_MAX):
        v0, v_len = v_tile.start_offset, v_tile.size

        acc_ps = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
        for c in range(div_ceil(H, P_MAX)):
            h0 = c * P_MAX
            h_len = min(P_MAX, H - h0)

            # Streamed, not resident: with a single row tile each byte is read exactly once
            # either way, and streaming keeps SBUF free -- see STREAMED, NOT RESIDENT.
            w_sb = nl.ndarray((P_MAX, F_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=w_sb[0:h_len, 0:v_len],
                src=lm_head_weight_t[h0 : h0 + h_len, col0 + v0 : col0 + v0 + v_len],
                dge_mode=nisa.dge_mode.none,
            )
            nisa.nc_matmul(
                dst=acc_ps[0:T, 0:v_len],
                stationary=xt_chunks[c][0:h_len, 0:T],
                moving=w_sb[0:h_len, 0:v_len],
                accumulate=c > 0,
            )

        # The deferred per-row rms rides the PSUM read, so normalization costs no extra op.
        nisa.tensor_scalar(
            dst=logits_sb[0:T, v0 : v0 + v_len], data=acc_ps[0:T, 0:v_len], op0=nl.multiply, operand0=rms[0:T, 0:1]
        )

    logits = None
    if emit_logits:
        logits = nl.ndarray((T, v_s), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=logits[0:T, col0 : col0 + cols], src=logits_sb[0:T, 0:cols])

    # ═══════ Local argmax over this program's columns ═══════
    local_max, local_idx = _local_argmax(logits_sb, vocab_base, T, cols, col0)

    # ═══════ Global argmax over the vocab group ═══════
    tokens = _global_argmax_lnc2(local_max, local_idx, vocab_replica_group, vocab_size, T)

    return (logits, tokens) if emit_logits else (tokens,)


def _load_gamma_broadcast(gamma_hbm: nl.NkiTensor, hidden: int, rows: int) -> nl.NkiTensor:
    """Loads ``gamma [1, H]`` broadcast to ``[P_MAX, H]`` fp32.

    A PARTITION-dim broadcast of an on-chip tensor is illegal, so it happens at the DMA boundary
    with an HBM-side ``.broadcast`` view. fp32 regardless of the HBM dtype: the DMA casts, and the
    normalization multiply then runs in fp32 whatever the checkpoint stores.
    """

    gamma_sb = nl.ndarray((P_MAX, hidden), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gamma_sb[0:rows, 0:hidden], src=gamma_hbm[0:1, 0:hidden].broadcast(0, rows))
    return gamma_sb


def _norm_stage(x_hbm: nl.NkiTensor, eps: float, rows: int, hidden: int):
    """Loads the hidden state and returns ``(xt fp32 [P_MAX, H], rms fp32 [P_MAX, 1])``.

    The row loads in ``_NORM_DMA_BLOCK`` column blocks and each block's ``sum(x^2)`` accumulates
    into the Scalar Engine's ``reduce_regs`` while later blocks are still in flight -- the parent
    kernel's idiom. ``rsqrt(ssq / H + eps)`` is ONE activation, because the Scalar Engine applies
    ``op(data * scale + bias)`` natively.

    GLM5.3 has no padded hidden (``H == hidden_size == 6144``), so the divisor is plain ``H`` and
    the parent's interleaved-padding variance convention does not apply here.

    Args:
        x_hbm (nl.NkiTensor): [T, H] hidden states. gamma is applied downstream, with the transposes.
        eps (float): RMSNorm epsilon.
        rows (int): T.
        hidden (int): H.

    Returns:
        tuple: ``(xt, rms)``, both SBUF.
    """
    widen = x_hbm.dtype != nl.float32
    x_raw = nl.ndarray((P_MAX, hidden), dtype=x_hbm.dtype, buffer=nl.sbuf) if widen else None
    xt = nl.ndarray((P_MAX, hidden), dtype=nl.float32, buffer=nl.sbuf)
    ssq = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    sq_scratch = nl.ndarray((P_MAX, _NORM_DMA_BLOCK), dtype=nl.float32, buffer=nl.sbuf)

    n_blk = div_ceil(hidden, _NORM_DMA_BLOCK)
    for b in range(n_blk):
        b0 = b * _NORM_DMA_BLOCK
        b_len = min(_NORM_DMA_BLOCK, hidden - b0)
        nisa.dma_copy(
            dst=(x_raw if widen else xt)[0:rows, b0 : b0 + b_len],
            src=x_hbm[0:rows, b0 : b0 + b_len],
            dge_mode=nisa.dge_mode.none,
        )
    if widen:
        # An explicit conversion COPY is what makes a 16-bit input bitwise-equivalent to a
        # pre-widened fp32 one: fp16/bf16 are subsets of fp32, whereas feeding 16-bit data
        # straight into the chains below makes the engines compute at the input's precision.
        for b in range(n_blk):
            b0 = b * _NORM_DMA_BLOCK
            b_len = min(_NORM_DMA_BLOCK, hidden - b0)
            nisa.tensor_copy(dst=xt[0:rows, b0 : b0 + b_len], src=x_raw[0:rows, b0 : b0 + b_len])

    for b in range(n_blk):
        b0 = b * _NORM_DMA_BLOCK
        b_len = min(_NORM_DMA_BLOCK, hidden - b0)
        nisa.activation(
            dst=sq_scratch[0:rows, 0:b_len],
            op=nl.square,
            data=xt[0:rows, b0 : b0 + b_len],
            reduce_op=nl.add,
            reduce_res=ssq[0:rows, 0:1] if b == n_blk - 1 else None,
            reduce_cmd=nisa.reduce_cmd.reset_reduce if b == 0 else nisa.reduce_cmd.reduce,
        )

    rms = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rms[0:rows, 0:1], op=nl.rsqrt, data=ssq[0:rows, 0:1], scale=1.0 / float(hidden), bias=eps)
    return xt, rms


def _transpose_activations_banked(xt: nl.NkiTensor, gamma_hbm: nl.NkiTensor, rows: int, hidden: int) -> list:
    """``_transpose_activations``, bit-identically, as one PSUM bank of transposes and one scaling pass.

    The rows transpose UNSCALED (an exact copy), side by side in one bank, and the gamma multiply then
    runs once over the bank on 128 partitions, rounding straight to bf16: per element the same fp32
    product and the same single rounding as scaling each chunk on the row lanes, transposing it and
    casting it. That was three instructions per 128-column chunk, ~19 us a head at one row.
    """
    n_k = hidden // P_MAX
    t_ps = nl.ndarray((P_MAX, F_MAX), dtype=nl.float32, buffer=nl.psum)
    for c in range(n_k):
        nisa.nc_transpose(
            dst=t_ps[0:P_MAX, c * rows : (c + 1) * rows],
            data=xt[0:rows, c * P_MAX : (c + 1) * P_MAX],
            engine=nisa.tensor_engine,
        )
    gamma_t = k_tile_columns(gamma_hbm)
    t_sb = nl.ndarray((P_MAX, n_k, rows), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=t_sb,
        data1=t_ps[0:P_MAX, 0 : n_k * rows].reshape((P_MAX, n_k, rows)),
        data2=gamma_t[0:P_MAX, 0:n_k].reshape((P_MAX, n_k, 1)).broadcast(2, rows),
        op=nl.multiply,
    )
    return [t_sb[0:P_MAX, c, 0:rows] for c in range(n_k)]


def _transpose_activations(xt: nl.NkiTensor, gamma_sb: nl.NkiTensor, rows: int, hidden: int) -> list:
    """Scales by gamma and transposes, one 128-column chunk at a time.

    Returns ``H / P_MAX`` bf16 tiles, chunk ``c`` holding ``[128, T]`` with H on PARTITIONS --
    which is what ``nc_matmul`` needs of a stationary operand. Hoisted out of the vocab loop
    because every vocab chunk contracts against all of them: recomputing per chunk would repeat
    ``H / 128`` transposes ``V_s / F_MAX`` times. At the production shape the whole set is 12 KB
    per partition.

    RMS is deliberately NOT in this chain -- see DEFERRED RMS in the entry's Notes.
    """

    xt_chunks = []
    for c in range(div_ceil(hidden, P_MAX)):
        h0 = c * P_MAX
        h_len = min(P_MAX, hidden - h0)

        scaled = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=scaled[0:rows, 0:h_len],
            data1=xt[0:rows, h0 : h0 + h_len],
            data2=gamma_sb[0:rows, h0 : h0 + h_len],
            op=nl.multiply,
        )
        t_ps = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=t_ps[0:h_len, 0:rows], data=scaled[0:rows, 0:h_len], engine=nisa.tensor_engine)
        t_sb = nl.ndarray((P_MAX, P_MAX), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t_sb[0:h_len, 0:rows], src=t_ps[0:h_len, 0:rows])
        xt_chunks.append(t_sb)
    return xt_chunks


def _local_argmax(logits_sb: nl.NkiTensor, vocab_base: nl.NkiTensor, rows: int, v_s: int, col0: int = 0):
    """This rank's per-row ``(max value, GLOBAL index)`` over its vocab shard.

    ``nc_find_index8`` returns the index of the FIRST occurrence of each probed value, so probing
    with the row max yields the lowest local index on a tie -- ``torch.argmax``'s rule. Only slot
    0 is read; the instruction's other seven are unused here.

    The index is cast to fp32 by ``tensor_copy`` (a true numeric cast, unlike a dma_copy across
    dtypes, which bit-reinterprets) and stays fp32 through both reduces. fp32 holds every index
    below 2**24 exactly.

    Args:
        logits_sb (nl.NkiTensor): [P_MAX, V_s] fp32 logits for this rank's shard.
        vocab_base (nl.NkiTensor): [1, 1] int32 ``rank * V_s``.
        rows (int): T.
        v_s (int): columns in ``logits_sb``.
        col0 (int): the shard column of ``logits_sb``'s column 0.

    Returns:
        tuple: ``(local_max [P_MAX, 1] fp32, local_idx [P_MAX, 1] fp32 global ids)``.
    """

    local_max = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(op=nl.maximum, data=logits_sb[0:rows, 0:v_s], dst=local_max[0:rows, 0:1], axis=1)

    idx8 = nl.ndarray((P_MAX, 8), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.nc_find_index8(
        data=logits_sb[0:rows, 0:v_s], vals=local_max[0:rows, 0:1].broadcast(1, 8), dst=idx8[0:rows, 0:8]
    )

    local_idx = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=local_idx[0:rows, 0:1], src=idx8[0:rows, 0:1])

    # Partition-broadcast the rank's base at the DMA boundary, as with gamma.
    base_i = nl.ndarray((P_MAX, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=base_i[0:rows, 0:1], src=vocab_base[0:1, 0:1].broadcast(0, rows))
    base_f = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=base_f[0:rows, 0:1], src=base_i[0:rows, 0:1])
    if col0:
        nisa.tensor_scalar(dst=base_f[0:rows, 0:1], data=base_f[0:rows, 0:1], op0=nl.add, operand0=float(col0))

    nisa.tensor_tensor(dst=local_idx[0:rows, 0:1], data1=local_idx[0:rows, 0:1], data2=base_f[0:rows, 0:1], op=nl.add)
    return local_max, local_idx


def _global_argmax_lnc2(
    local_max: nl.NkiTensor, local_idx: nl.NkiTensor, group: ncc.ReplicaGroup, vocab_size: int, rows: int
) -> nl.NkiTensor:
    """The global argmax: one gather of every rank's ``(max, index)`` pair, then the two programs merge.

    Each program holds half of its rank's columns. Its lane gathers the pairs of the same half on every
    rank (SBUF collectives are lane-local), reduces them on chip, and the programs then exchange their
    lane winners. See THE REDUCE: the largest value, lowest id on a tie.

    Args:
        group (ReplicaGroup): the vocab group. A multi-partition SBUF collective needs a mesh-capable
            group, i.e. ranks contiguous within a node.

    Returns:
        nl.NkiTensor: [T, 1] uint32 in shared HBM, identical on every rank and program.
    """
    # SBUF collectives take 2D tiles, so pairs travel as [rows, 2 * ranks] and are viewed 3D on chip.
    pair = nl.ndarray((rows, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pair[0:rows, 0:1], src=local_max[0:rows, 0:1])
    nisa.tensor_copy(dst=pair[0:rows, 1:2], src=local_idx[0:rows, 0:1])
    # ReplicaGroup exposes its rank lists only as its ``_value`` dataclass field.
    degree = len(group._value[0])
    gathered = nl.ndarray((rows, 2 * degree), dtype=nl.float32, buffer=nl.sbuf)
    ncc.all_gather(srcs=[pair], dsts=[gathered], replica_group=group, collective_dim=1)
    lane_max, lane_token = _reduce_pairs(gathered, degree, vocab_size, rows)

    # Merge the two programs' lane winners.
    own = nl.ndarray((rows, 4), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=own[0:rows, 0:1], src=lane_max[0:rows, 0:1])
    nisa.tensor_copy(dst=own[0:rows, 1:2], src=lane_token[0:rows, 0:1])
    peer = nl.ndarray((rows, 2), dtype=nl.float32, buffer=nl.sbuf)
    peer_program = 1 - nl.program_id(0)
    nisa.sendrecv(
        src=own[0:rows, 0:2],
        dst=peer,
        send_to_rank=peer_program,
        recv_from_rank=peer_program,
        pipe_id=_ARGMAX_RELAY_PIPE_ID,
    )
    nisa.tensor_copy(dst=own[0:rows, 2:4], src=peer[0:rows, 0:2])
    _, token_f = _reduce_pairs(own, 2, vocab_size, rows)

    # tensor_copy value-casts; a dma_copy across dtypes would bit-reinterpret the float.
    token_u = nl.ndarray((P_MAX, 1), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=token_u[0:rows, 0:1], src=token_f[0:rows, 0:1])
    tokens = nl.ndarray((rows, 1), dtype=nl.uint32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=tokens[0:rows, 0:1], src=token_u[0:rows, 0:1])
    return tokens


def _reduce_pairs(pairs: nl.NkiTensor, count: int, vocab_size: int, rows: int) -> tuple:
    """``(max, id)`` of ``count`` ``(value, id)`` pairs per row, ``pairs`` [rows, 2 * count] interleaved:
    the largest value, the lowest id on a tie."""
    # Reductions run over trailing dims, so the pairs are viewed [rows, 2, count].
    viewed = pairs.reshape((rows, count, 2)).permute(dims=(0, 2, 1))
    values = viewed[0:rows, 0:1, 0:count]
    ids = viewed[0:rows, 1:2, 0:count]
    best = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(op=nl.maximum, data=values, dst=best[0:rows, 0:1], axis=2)
    won = nl.ndarray((P_MAX, 1, count), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=won[0:rows, 0:1, 0:count], data=values, op0=nl.equal, operand0=best[0:rows, 0:1])
    # key = won * (vocab_size - id): a winner's key is >= 1, a loser's 0, and max picks the lowest id.
    key = nl.ndarray((P_MAX, 1, count), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=key[0:rows, 0:1, 0:count],
        data=ids,
        op0=nl.multiply,
        operand0=-1.0,
        op1=nl.add,
        operand1=float(vocab_size),
    )
    nisa.tensor_tensor(
        dst=key[0:rows, 0:1, 0:count], data1=key[0:rows, 0:1, 0:count], data2=won[0:rows, 0:1, 0:count], op=nl.multiply
    )
    best_key = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(op=nl.maximum, data=key[0:rows, 0:1, 0:count], dst=best_key[0:rows, 0:1], axis=2)
    token = nl.ndarray((P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=token[0:rows, 0:1],
        data=best_key[0:rows, 0:1],
        op0=nl.multiply,
        operand0=-1.0,
        op1=nl.add,
        operand1=float(vocab_size),
    )
    return best, token


def _validate_mtp_greedy_tail(
    hidden_states: nl.NkiTensor,
    gamma: nl.NkiTensor,
    lm_head_weight_t: nl.NkiTensor,
    vocab_base: nl.NkiTensor,
    vocab_size: int,
    rows: int,
    hidden: int,
    v_s: int,
) -> None:
    """
    Rejects the launches and shapes this single-configuration kernel does not handle.

    Args:
        hidden_states (nl.NkiTensor): [T, H] replicated hidden states.
        gamma (nl.NkiTensor): [1, H] final-norm weight.
        lm_head_weight_t (nl.NkiTensor): [H, V_s] transposed bf16 vocab shard.
        vocab_base (nl.NkiTensor): [1, 1] int32 rank vocab offset.
        vocab_size (int): global vocab V.
        rows (int): T.
        hidden (int): H.
        v_s (int): V_s.

    Returns:
        None
    """

    # The two programs split the vocab shard by columns and reduce over SBUF, lane-locally.
    kernel_assert(
        nl.program_ndim() == 1 and nl.num_programs(axes=0) == 2,
        f"{_ERROR_PREFIX} runs as a one-dimensional LNC2 launch of two programs",
    )
    kernel_assert(
        nisa.get_nc_version() == nisa.nc_version.gen3,
        f"{_ERROR_PREFIX} only supports Trn2 (gen3) but got {nisa.get_nc_version()=}",
    )

    kernel_assert(len(hidden_states.shape) == 2, f"{_ERROR_PREFIX} hidden_states must be [T, H]")
    kernel_assert(
        hidden_states.dtype in (nl.float32, nl.float16, nl.bfloat16),
        f"{_ERROR_PREFIX} hidden_states must be fp32/fp16/bf16 (16-bit widens exactly), got {hidden_states.dtype}",
    )
    kernel_assert(
        rows <= P_MAX,
        f"{_ERROR_PREFIX} T must be at most {P_MAX}, the rows of one PE tile, got T={rows}",
    )
    kernel_assert(
        hidden % P_MAX == 0,
        f"{_ERROR_PREFIX} H must be a multiple of {P_MAX} so the contraction tiles evenly, got H={hidden}",
    )
    kernel_assert(
        gamma.shape == (1, hidden),
        f"{_ERROR_PREFIX} gamma must be (1, {hidden}), got {gamma.shape}",
    )
    kernel_assert(
        len(lm_head_weight_t.shape) == 2 and lm_head_weight_t.shape[0] == hidden,
        f"{_ERROR_PREFIX} lm_head_weight_t must be [H={hidden}, V_s] -- the checkpoint's [V, H] "
        f"TRANSPOSED -- got {lm_head_weight_t.shape}",
    )
    kernel_assert(
        lm_head_weight_t.dtype == nl.bfloat16,
        f"{_ERROR_PREFIX} lm_head_weight_t must be bf16, the checkpoint's own precision, got {lm_head_weight_t.dtype}",
    )
    kernel_assert(
        v_s % 2 == 0 and 8 <= v_s // 2 <= _FIND_INDEX8_MAX,
        f"{_ERROR_PREFIX} V_s={v_s} must be even, each program's half in [8, {_FIND_INDEX8_MAX}] for one "
        f"nc_find_index8 pass; a smaller VTP needs the argmax chunked over the shard",
    )
    kernel_assert(
        vocab_size % v_s == 0,
        f"{_ERROR_PREFIX} vocab_size={vocab_size} must be a whole number of {v_s}-wide shards",
    )
    kernel_assert(
        vocab_base.shape == (1, 1) and vocab_base.dtype == nl.int32,
        f"{_ERROR_PREFIX} vocab_base must be a (1, 1) int32 TENSOR -- a Python int would fold to "
        f"rank 0's value on every rank -- got shape {vocab_base.shape} dtype {vocab_base.dtype}",
    )
    kernel_assert(
        vocab_size < 2**24,
        f"{_ERROR_PREFIX} vocab_size={vocab_size} must stay below 2**24 so fp32 carries every index exactly",
    )
