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

"""The GLM5.3 decode gigakernel's speculative verify pass around its trunk, at LNC2.

``mtp_verify_entry`` embeds each sequence's last committed token and its drafts into this rank's trunk
rows; ``mtp_verify_head`` runs the target's greedy head over the vocab group's trunk rows, counts the
drafts each sequence keeps and norms the next round's carried hidden.
"""

import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from ...core.mtp_embed.mtp_embed_gather import glm53_mtp_embed_gather
from ...core.mtp_tail.mtp_greedy_tail import glm53_mtp_greedy_tail
from ...core.utils.trace_names import unique_name
from .mtp_rows import (
    gather_head_rows,
    int32_constant,
    live_row_indices,
    rms_norm_rows,
    select_rows,
    sequence_first_rows,
)


def mtp_verify_entry(
    *,
    token_ids: nl.NkiTensor,
    accepted: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    slot_index: nl.NkiTensor,
    drafts: nl.NkiTensor,
    embed_table: nl.NkiTensor,
    embed_vocab_base: nl.NkiTensor,
    embed_replica_group: ReplicaGroup,
    forced_drafts: nl.NkiTensor | None = None,
    force_drafts: nl.NkiTensor | None = None,
) -> nl.NkiTensor:
    """
    This rank's verify rows: each sequence's slot 0 embeds its last committed token, slots 1..K its drafts.

    Args:
        token_ids (nl.NkiTensor): [R, 1] int32, the previous verify's target tokens in rank order. Sequence
            ``s``'s committed token is row ``seq_base + spec * s + accepted[s]``.
        accepted (nl.NkiTensor): [S, 1] int32, each sequence's accepted drafts.
        drafts (nl.NkiTensor): [S, K] uint32, each sequence's drafts, K = spec - 1.
        forced_drafts (nl.NkiTensor): [S, K] int32 host tokens for slots 1..K, or None.
        force_drafts (nl.NkiTensor): [1, 1] int32: 1 verifies ``forced_drafts`` in place of the drafts for
            every sequence of the group (a prefill chunk), 0 the drafts (a speculative round).
        The rest are as in ``run_draft_chain``.

    Returns:
        nl.NkiTensor: [T_shard, H] bf16 @ shared HBM, the trunk's ``x_shard``.
    """

    num_seqs, num_drafts = drafts.shape
    spec = num_drafts + 1
    rows = num_seqs * spec
    verify_tokens = nl.ndarray((rows, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("mtp_verify_tokens"))
    chosen = None
    if forced_drafts is not None:
        # Row 0 holds the drafts and row 1 the host's tokens, sequence-major; the device flag picks a row.
        # One allocation per name and trace, so the two LNC2 programs cannot pair different tensors.
        width = num_seqs * num_drafts
        candidates = nl.ndarray(
            (2, width), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("mtp_verify_draft_candidates")
        )
        for seq in range(num_seqs):
            c0, c1 = seq * num_drafts, (seq + 1) * num_drafts
            nisa.dma_copy(dst=candidates[0:1, c0:c1], src=drafts[seq : seq + 1, 0:num_drafts])
            nisa.dma_copy(dst=candidates[1:2, c0:c1], src=forced_drafts[seq : seq + 1, 0:num_drafts])
        chosen = select_rows(candidates, force_drafts, "mtp_verify_chosen_drafts")
        verify_row = verify_tokens.reshape((1, rows))
    for seq, live_row in enumerate(live_row_indices(seq_base, accepted, spec)):
        committed = select_rows(token_ids, live_row, "mtp_committed_token")
        r0 = seq * spec
        nisa.dma_copy(dst=verify_tokens[r0 : r0 + 1, 0:1], src=committed[0:1, 0:1])
        if chosen is not None:
            nisa.dma_copy(
                dst=verify_row[0:1, r0 + 1 : r0 + spec],
                src=chosen[0:1, seq * num_drafts : (seq + 1) * num_drafts],
            )
            continue
        # A same-width dma_copy reinterprets bits, which is exact for vocab ids.
        nisa.dma_copy(
            dst=verify_tokens[r0 + 1 : r0 + spec, 0:1],
            src=drafts[seq : seq + 1, 0:num_drafts].reshape((num_drafts, 1)),
        )

    embeds = glm53_mtp_embed_gather(
        token_ids=verify_tokens,
        embed_table=embed_table,
        vocab_base=embed_vocab_base,
        seq_base=int32_constant((1, 1), 0, "mtp_verify_seq_base"),
        embed_replica_group=embed_replica_group,
        num_rows=rows,
    )
    # ReplicaGroup exposes its rank lists only as its ``_value`` dataclass field.
    t_shard = rows // len(embed_replica_group._value[0])
    return select_rows(embeds, slot_index, "mtp_block_rows", count=t_shard)


def mtp_verify_head(
    *,
    hidden: nl.NkiTensor,
    drafts: nl.NkiTensor,
    seq_base: nl.NkiTensor,
    model_norm_w: nl.NkiTensor,
    lm_head_weight_t: nl.NkiTensor,
    head_vocab_base: nl.NkiTensor,
    vocab_replica_group: ReplicaGroup,
    vocab_size: int,
    eps: float,
    emit_logits: bool,
) -> tuple:
    """
    Greedy verify head over every rank's trunk row, then accept and the next round's carry.

    Args:
        hidden (nl.NkiTensor): [T_shard, H] this rank's trunk exit, before ``model.norm``.
        drafts (nl.NkiTensor): [S, K] uint32, the group's sequences' drafts.
        seq_base (nl.NkiTensor): [1, 1] int32, the group's first row; sequence ``s`` starts ``spec * s``
            rows later.
        model_norm_w (nl.NkiTensor): [1, H], the target's final norm.

    Returns:
        tuple: ``(tokens, accepted, next_hidden, logits)``. ``tokens`` [R, 1] uint32 is the target's
        argmax for every row in rank order; ``accepted`` [S, 1] int32 the drafts each sequence keeps;
        ``next_hidden`` [S * spec, H] bf16 the group's rows after ``model.norm``, the next MTP_0 carry.
        ``logits`` [R, V_s] fp32 is None unless ``emit_logits``.
    """

    t_shard, H = hidden.shape
    num_seqs, num_drafts = drafts.shape
    spec = num_drafts + 1
    rows = gather_head_rows(hidden, vocab_replica_group, t_shard, H)
    head = glm53_mtp_greedy_tail(
        hidden_states=rows,
        gamma=model_norm_w,
        lm_head_weight_t=lm_head_weight_t,
        vocab_base=head_vocab_base,
        vocab_replica_group=vocab_replica_group,
        vocab_size=vocab_size,
        eps=eps,
        emit_logits=emit_logits,
    )
    logits = head[0] if emit_logits else None
    tokens = head[1] if emit_logits else head[0]
    accepted = _greedy_accept(drafts, tokens, sequence_first_rows(seq_base, num_seqs, spec))
    next_hidden = rms_norm_rows(rows, [seq_base], num_seqs * spec, model_norm_w, eps, "mtp_next_hidden")
    return tokens, accepted, next_hidden, logits


def _greedy_accept(drafts: nl.NkiTensor, targets: nl.NkiTensor, seq_bases: list) -> nl.NkiTensor:
    """Leading drafts the target reproduces, per sequence: sequence ``s`` keeps draft k iff
    ``drafts[s, j] == targets[seq_bases[s] + j]`` for all j <= k. One sequence per partition."""
    S, K = drafts.shape
    target_u = nl.ndarray((S, K), dtype=nl.uint32, buffer=nl.sbuf)
    for seq, seq_base in enumerate(seq_bases):
        base_sb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=base_sb[0:1, 0:1], src=seq_base[0:1, 0:1])
        nisa.dma_copy(
            dst=target_u[seq : seq + 1, 0:K],
            src=targets.ap(pattern=[[1, 1], [1, K]], offset=0, scalar_offset=base_sb, indirect_dim=0),
        )
    draft_u = nl.ndarray((S, K), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.dma_copy(dst=draft_u[0:S, 0:K], src=drafts[0:S, 0:K])

    # fp32 compares and counts exactly: every id is below 2**24. tensor_copy value-casts.
    target_f = nl.ndarray((S, K), dtype=nl.float32, buffer=nl.sbuf)
    draft_f = nl.ndarray((S, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=target_f[0:S, 0:K], src=target_u[0:S, 0:K])
    nisa.tensor_copy(dst=draft_f[0:S, 0:K], src=draft_u[0:S, 0:K])
    match = nl.ndarray((S, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=match[0:S, 0:K], data1=draft_f[0:S, 0:K], data2=target_f[0:S, 0:K], op=nl.equal)

    # accepted = sum_k prod_{j <= k} match[j]
    prefix = nl.ndarray((S, 1), dtype=nl.float32, buffer=nl.sbuf)
    total = nl.ndarray((S, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=prefix[0:S, 0:1], src=match[0:S, 0:1])
    nisa.tensor_copy(dst=total[0:S, 0:1], src=match[0:S, 0:1])
    for k in range(1, K):
        nisa.tensor_tensor(dst=prefix[0:S, 0:1], data1=prefix[0:S, 0:1], data2=match[0:S, k : k + 1], op=nl.multiply)
        nisa.tensor_tensor(dst=total[0:S, 0:1], data1=total[0:S, 0:1], data2=prefix[0:S, 0:1], op=nl.add)

    total_i = nl.ndarray((S, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=total_i[0:S, 0:1], src=total[0:S, 0:1])
    accepted = nl.ndarray((S, 1), dtype=nl.int32, buffer=nl.shared_hbm, name=unique_name("mtp_accepted"))
    nisa.dma_copy(dst=accepted[0:S, 0:1], src=total_i[0:S, 0:1])
    return accepted


__all__ = [
    "mtp_verify_entry",
    "mtp_verify_head",
]
