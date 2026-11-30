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

"""Per-rank inputs for the GLM5.3 decode gigakernel with ``enable_mtp`` (one speculative round).

Three parts, each a plain dict keyed by kernel argument name:

* ``static_rank_inputs``: weights, caches and rank selectors. Built once; the caches are then updated
  in place by every round.
* ``verify_window`` / ``mtp_window``: the runtime tensors for the target's verify rows at ``N .. N + 7``
  and for MTP_0's rows at the previous verify's ``P .. P + 7``, for each sequence of the rank's CP group.
  A pure function of those sequences' ``RoundState``, so a driver rebuilds them every round.
* ``carry_inputs``: the previous round's ``tokens`` / ``next_hidden`` / ``accepted``.

RoPE is the real table (``rope_theta`` 8e6) at each row's own position, for MLA and the indexer alike.

``Topology`` is an LNC2 launch point (64 ranks per node, one sequence per CP group: two slots per rank at CP4,
one at CP8). One node's head group covers that node's rows: 128 at CP4, 64 at CP8.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np

from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.idx_layout import (
    rr_local,
    rr_owner,
    rr_threshold,
)

RANKS = 128
"""Rows per node at CP4, and so per head group: the vocab gather and greedy head never cross nodes;
``Topology.node_rows`` is the general count."""
SPEC = 8
NUM_DRAFTS = SPEC - 1
HIDDEN = 6144
VOCAB = 154880
ROPE_HALF = 32
CONTEXT = 131072
MTP_LAYER = 78

# Layer-78 store stacks -> the kernel's ``mtp_*`` names. Each stack holds one layer here.
_MTP_LAYER_TENSORS = {
    "input_norm_w_all": "mtp_input_norm_w",
    "wq_a_all": "mtp_wq_a",
    "wkv_a_all": "mtp_wkv_a",
    "q_norm_w_all": "mtp_q_norm_w",
    "kv_norm_w_all": "mtp_kv_norm_w",
    "wq_b_all": "mtp_wq_b",
    "q_absorb_w_all": "mtp_q_absorb_w",
    "out_absorb_w_all": "mtp_out_absorb_w",
    "o_proj_w_all": "mtp_o_proj_w",
    "idx_wq_b_all": "mtp_idx_wq_b",
    "idx_wk_all": "mtp_idx_wk",
    "idx_k_norm_w_all": "mtp_idx_k_norm_w",
    "idx_k_norm_b_all": "mtp_idx_k_norm_b",
    "idx_weights_proj_all": "mtp_idx_weights_proj",
    "gamma_all": "mtp_gamma",
    "router_weights_all": "mtp_router_weights",
    "router_bias_all": "mtp_router_bias",
    "routed_gate_up_weights_all": "mtp_routed_gate_up_weights",
    "routed_gate_up_weights_scale_all": "mtp_routed_gate_up_weights_scale",
    "routed_down_weights_all": "mtp_routed_down_weights",
    "routed_down_weights_scale_all": "mtp_routed_down_weights_scale",
    "shared_gate_up_weights_all": "mtp_shared_gate_up_weights",
    "shared_gate_up_weights_scale_all": "mtp_shared_gate_up_weights_scale",
    "shared_down_weights_all": "mtp_shared_down_weights",
    "shared_down_weights_scale_all": "mtp_shared_down_weights_scale",
}
_MTP_CACHES = {
    "kv_cache_all.must_alias_input": "mtp_kv_cache.must_alias_input",
    "idx_k_cache_all.must_alias_input": "mtp_idx_k_cache.must_alias_input",
}
_MTP_STORE_FILES = {
    "embed_table": "embed_tokens_w",
    "lm_head_weight_t": "lm_head_w_t",
    "mtp_enorm_w": "mtp_enorm_w",
    "mtp_hnorm_w": "mtp_hnorm_w",
    "mtp_eh_proj_w": "mtp_eh_proj_w",
    "mtp_head_norm_w": "mtp_head_norm_w",
}

RUNTIME_NAMES = (
    "positions",
    "kv_new_slot_mapping",
    "idx_new_slot_mapping",
    "idx_positions",
    "cos",
    "sin",
    "idx_cos",
    "idx_sin",
)
"""The verify window's tensors; ``mtp_window`` returns the same set with an ``mtp_`` prefix, plus
``mtp_row_positions`` / ``mtp_step_cos`` / ``mtp_step_sin``."""


@dataclass(frozen=True)
class Topology:
    """One LNC2 launch point over ``nodes``: two slots per rank at CP4; at CP8 one per sequence of a CP
    group, which holds ``cp_seqs`` sequences. ``lnc`` must be 2.

    A CP group's rows are its sequences' slots, sequence-major, dealt ``t_shard`` to a rank in rank
    order: every rank's slots belong to one sequence. Two-node CP4 pairs consecutive CP groups into
    query groups (``query_cp_groups``), whose query path runs both groups' rows.
    """

    lnc: int = 2
    nodes: int = 2
    cp_seqs: int = 1
    lnc2_cp_degree: int | None = None
    """LNC2 CP degree; None selects the world's own (``selected_lnc2_cp_degree``)."""

    def __post_init__(self) -> None:
        _require_lnc2(self.lnc)
        if self.cp_seqs != 1:
            raise ValueError(f"a CP group holds one sequence, got cp_seqs={self.cp_seqs}")

    @property
    def node_ranks(self) -> int:
        return RANKS // 2

    @property
    def world_size(self) -> int:
        return self.node_ranks * self.nodes

    @property
    def cp_degree(self) -> int:
        """Ranks per CP group: 8 at CP8, 4 at CP4."""
        from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.input_contract import (
            selected_lnc2_cp_degree,
        )

        return selected_lnc2_cp_degree(self.nodes, self.lnc2_cp_degree)

    @property
    def query_cp_groups(self) -> int:
        """CP groups sharing one query path (``lnc2_head_shard``)."""
        from nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.glm53_decode_giga_kernel_config import (
            lnc2_head_shard,
        )

        return lnc2_head_shard(self.world_size, self.cp_degree)

    @property
    def t_shard(self) -> int:
        """Slots per rank."""
        return self.cp_seqs * SPEC // self.cp_degree

    @property
    def node_rows(self) -> int:
        """Token rows per node: the head group's rows."""
        return self.node_ranks * self.t_shard

    @property
    def node_seqs(self) -> int:
        """Sequences per node."""
        return self.node_rows // SPEC

    @property
    def seq_ranks(self) -> int:
        """Ranks holding one sequence's slots."""
        return SPEC // self.t_shard

    def sequence(self, rank: int) -> int:
        """This rank's sequence within its node."""
        return (rank % self.node_ranks) // self.seq_ranks

    def slots(self, rank: int) -> range:
        """This rank's slots within its sequence."""
        first = (rank % self.seq_ranks) * self.t_shard
        return range(first, first + self.t_shard)

    def group_sequences(self, rank: int) -> range:
        """The sequences of this rank's CP group, within its node, in group order."""
        first = (rank % self.node_ranks) // self.cp_degree * self.cp_seqs
        return range(first, first + self.cp_seqs)

    def query_sequences(self, rank: int) -> range:
        """The sequences of this rank's query group, within its node, in group order: its CP group's
        alone unless CP groups pair (``query_cp_groups``)."""
        width = self.cp_degree * self.query_cp_groups
        first = (rank % self.node_ranks) // width * self.query_cp_groups * self.cp_seqs
        return range(first, first + self.query_cp_groups * self.cp_seqs)


def _require_lnc2(lnc: int) -> None:
    if lnc != 2:
        raise ValueError(f"the GLM5.2 Trn2 decode gigakernel runs at LNC2 only, got lnc={lnc}")


@dataclass(frozen=True)
class RoundState:
    """One sequence's place in the decode loop at the start of a round.

    ``previous_start`` is P, the position of the previous verify's slot 0, and so of MTP_0's row 0.
    ``accepted`` is how many drafts that verify kept, so MTP_0's live row and the last committed
    token both sit at ``P + accepted`` and this round verifies from ``N = P + accepted + 1``.
    """

    previous_start: int
    accepted: int

    @property
    def start(self) -> int:
        return self.previous_start + self.accepted + 1

    def advance(self, accepted: int) -> RoundState:
        return RoundState(previous_start=self.start, accepted=accepted)


def giga_config(
    nodes: int = 2,
    context: int = CONTEXT,
    lnc: int = 2,
    cp_seqs: int = 1,
    cp_degree: int | None = None,
):
    from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_glm53_decode_giga_kernel_utils import (
        Trn2Fp8GigaConfig,
    )

    _require_lnc2(lnc)
    return Trn2Fp8GigaConfig(
        num_layers=78,
        layer_offset=0,
        nodes=nodes,
        lnc2_cp_degree=cp_degree,
        lnc2_cp_seqs=cp_seqs,
        context=context,
        deterministic_inputs=False,
    )


def runtime_rope_rows(
    position: int,
    *,
    rows: int,
    half: int,
    theta: float = 8_000_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one RoPE row per consecutive absolute token position in fp64."""
    positions = np.arange(position, position + rows, dtype=np.float64)[:, None]
    frequencies = theta ** (-np.arange(half, dtype=np.float64) / half)
    angles = positions * frequencies[None, :]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _store_bf16(stack_dir: Path, rank: int, name: str) -> np.ndarray:
    raw = np.load(stack_dir / f"rank{rank:02d}" / f"{name}.npy", mmap_mode="r")
    return raw.view(ml_dtypes.bfloat16) if raw.dtype != ml_dtypes.bfloat16 else raw


def _synthetic_mtp_tensors(topology: Topology, query_width: int) -> dict:
    """Zero ``_MTP_STORE_FILES`` tensors at the store's shapes: ``embed_tokens`` vocab-sharded over the
    query group, ``lm_head`` transposed and vocab-sharded over the node, ``eh_proj`` column-sharded over the
    query group, and the three ``[1, H]`` norms."""
    bf16 = ml_dtypes.bfloat16
    return {
        "embed_table": np.zeros((VOCAB // query_width, HIDDEN), dtype=bf16),
        "lm_head_weight_t": np.zeros((HIDDEN, VOCAB // topology.node_ranks), dtype=bf16),
        "mtp_enorm_w": np.zeros((1, HIDDEN), dtype=bf16),
        "mtp_hnorm_w": np.zeros((1, HIDDEN), dtype=bf16),
        "mtp_eh_proj_w": np.zeros((2 * HIDDEN, HIDDEN // query_width), dtype=bf16),
        "mtp_head_norm_w": np.zeros((1, HIDDEN), dtype=bf16),
    }


def static_rank_inputs(
    rank: int,
    *,
    giga_store: Path | None = None,
    mtp_store: Path | None = None,
    model_norm_w: np.ndarray | None = None,
    nodes: int = 2,
    lnc: int = 2,
    context: int = CONTEXT,
    cp_seqs: int = 1,
    cp_degree: int | None = None,
) -> dict:
    """Everything a round does not change. ``model_norm_w`` is the checkpoint's ``model.norm.weight``.

    With no stores and no ``model_norm_w``, every weight and cache is zero at its exact shape and dtype,
    which is all a compile-only target needs.

    Across nodes each node is its own head group: ``lm_head`` is sharded over the node's ranks and
    replicated across nodes, and ``tokens`` covers the node's rows.
    """
    _require_lnc2(lnc)
    return _static_rank_inputs_lnc2(
        rank,
        giga_store=giga_store,
        mtp_store=mtp_store,
        model_norm_w=model_norm_w,
        nodes=nodes,
        context=context,
        cp_seqs=cp_seqs,
        cp_degree=cp_degree,
    )


def _static_rank_inputs_lnc2(
    rank: int,
    *,
    giga_store: Path | None = None,
    mtp_store: Path | None = None,
    model_norm_w: np.ndarray | None = None,
    nodes: int,
    context: int,
    cp_seqs: int,
    cp_degree: int | None = None,
) -> dict:
    """``static_rank_inputs`` at LNC2: the stores are 64-rank, and a wider world reshards on load.

    The stores' caches are sized for 128K; any other context starts from empty caches. The MTP rows are
    the query group's (``Topology.query_sequences``): the embedding and the prologue shard over it.
    """
    from nki.collectives import ReplicaGroup

    from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.input_contract import (
        InputContract,
        build_inputs,
        world_batch_size,
    )
    from test.integration.nkilib.models.glm53_trn2.giga_kernel.experimental.glm53.test_glm53_decode_giga_kernel_utils import (
        Trn2Fp8GigaConfig,
        build_trn2_fp8_giga_inputs,
    )

    topology = Topology(lnc=2, nodes=nodes, cp_seqs=cp_seqs, lnc2_cp_degree=cp_degree)
    inputs = build_inputs(
        InputContract(
            lnc=2,
            num_layers=78,
            layer_offset=0,
            prior_tokens=0,
            context=context,
            batch_size=world_batch_size(2, nodes, cp_degree=cp_degree, cp_seqs=cp_seqs),
            nodes=nodes,
            lnc2_cp_degree=cp_degree,
            lnc2_cp_seqs=cp_seqs,
        ),
        rank,
        stack_dir=giga_store,
    )
    for name in ("x_shard", *RUNTIME_NAMES):
        inputs.pop(name, None)

    layer78 = build_trn2_fp8_giga_inputs(
        Trn2Fp8GigaConfig(
            num_layers=1,
            layer_offset=MTP_LAYER,
            nodes=nodes,
            lnc2_cp_degree=cp_degree,
            lnc2_cp_seqs=cp_seqs,
            context=context,
        ),
        rank,
        stack_dir=mtp_store,
    )
    for old, new in _MTP_LAYER_TENSORS.items():
        inputs[new] = np.ascontiguousarray(layer78[old][0])
    for old, new in _MTP_CACHES.items():
        inputs[new] = np.array(layer78[old][0], copy=True)
    node_rank = rank % topology.node_ranks
    query_width = topology.cp_degree * topology.query_cp_groups
    query_pos = node_rank % query_width
    if mtp_store is None:
        inputs.update(_synthetic_mtp_tensors(topology, query_width))
    else:
        for name, file in _MTP_STORE_FILES.items():
            inputs[name] = _store_bf16(mtp_store, node_rank, file)
    if model_norm_w is None:
        model_norm_w = np.zeros((1, HIDDEN), dtype=ml_dtypes.bfloat16)
    inputs.update(
        {
            "embed_vocab_base": np.array([[query_pos * (VOCAB // query_width)]], dtype=np.int32),
            "head_vocab_base": np.array([[node_rank * (VOCAB // topology.node_ranks)]], dtype=np.int32),
            # The query group's first row, and this rank's first slot of the group's rows.
            "mtp_seq_base": np.array([[topology.query_sequences(rank)[0] * SPEC]], dtype=np.int32),
            "mtp_slot_index": np.array([[topology.t_shard * query_pos]], dtype=np.int32),
            "model_norm_w": np.asarray(model_norm_w).reshape(1, HIDDEN).astype(ml_dtypes.bfloat16),
            "vocab_replica_group": ReplicaGroup(
                [list(range(node * topology.node_ranks, (node + 1) * topology.node_ranks)) for node in range(nodes)]
            ),
            "vocab_size": VOCAB,
            "x_shard": None,
            "enable_mtp": True,
        }
    )
    return inputs


def _window(
    attention, rank: int, block_table: np.ndarray, starts: list, lives: list, query_starts: list | None = None
) -> dict:
    """Runtime tensors for each local sequence's 8 rows at ``starts[s] .. starts[s] + 7``, sequence-major;
    rows ``>= lives[s]`` write no cache.

    ``query_starts`` are the starts of the query group's sequences when it spans CP groups
    (``query_cp_groups``): ``cos``/``sin`` then cover all of their rows, the query path's RoPE.
    """
    coords = attention.coords(rank)
    cp_rank, key_rank = coords["cp"], coords["key_rank"]
    key_base = key_rank * attention.idx_keys
    num_seqs = attention.num_seqs_local
    if len(starts) != num_seqs or len(lives) != num_seqs:
        raise ValueError(f"a window covers {num_seqs} sequences, got {len(starts)} starts and {len(lives)} lives")

    positions = np.concatenate([np.arange(start, start + SPEC, dtype=np.int32) for start in starts])
    kv_slots = np.full((num_seqs, SPEC), -1, dtype=np.int32)
    idx_slots = np.full((num_seqs * SPEC,), -1, dtype=np.int32)
    rr = attention.idx_rr_block
    if rr:
        if key_rank != cp_rank or rr != attention.block_size:
            raise ValueError(
                f"the round-robin indexer layout needs key rank == CP rank and block {attention.block_size}"
            )
    cos, sin = [], []
    for seq, (start, live) in enumerate(zip(starts, lives, strict=True)):
        for row in range(live):
            position = start + row
            block = position // attention.block_size
            local_block = block // attention.cp_degree
            if block % attention.cp_degree == cp_rank and local_block < attention.local_blocks_per_seq:
                kv_slots[seq, row] = (
                    int(block_table[seq, local_block + 1]) * attention.block_size + position % attention.block_size
                )
            if rr:
                if rr_owner(position, rr, attention.cp_degree) == cp_rank:
                    local = rr_local(position, rr, attention.cp_degree)
                    if local < attention.idx_keys:
                        idx_slots[seq * SPEC + row] = local
            elif 0 <= position - key_base < attention.idx_keys:
                idx_slots[seq * SPEC + row] = position - key_base
        seq_cos, seq_sin = runtime_rope_rows(start, rows=SPEC, half=ROPE_HALF)
        cos.append(seq_cos)
        sin.append(seq_sin)
    cos, sin = np.concatenate(cos), np.concatenate(sin)
    query_cos, query_sin = cos, sin
    if attention.query_cp_groups > 1:
        if query_starts is None or len(query_starts) != num_seqs * attention.query_cp_groups:
            raise ValueError(f"a query group of {attention.query_cp_groups} CP groups needs its sequences' starts")
        rows = [runtime_rope_rows(start, rows=SPEC, half=ROPE_HALF) for start in query_starts]
        query_cos, query_sin = np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
    return {
        "positions": positions + (attention.cp_degree - cp_rank) * attention.block_size,
        "kv_new_slot_mapping": kv_slots,
        "idx_new_slot_mapping": idx_slots,
        "idx_positions": (
            np.array([rr_threshold(int(p), cp_rank, rr, attention.cp_degree) for p in positions], dtype=np.int32)
            if rr
            else positions - key_base
        ),
        "cos": query_cos,
        "sin": query_sin,
        "idx_cos": cos.copy(),
        "idx_sin": sin.copy(),
    }


def verify_window(
    attention,
    rank: int,
    block_table: np.ndarray,
    starts: list,
    lives: list | None = None,
    query_starts: list | None = None,
) -> dict:
    """The target's 8 rows of each local sequence. ``lives[s]`` < 8 only for a plain decode step that commits
    fewer rows; None commits all of them. ``query_starts``: see ``_window``."""
    return _window(attention, rank, block_table, starts, lives or [SPEC] * len(starts), query_starts)


def mtp_window(
    attention,
    rank: int,
    block_table: np.ndarray,
    states: list,
    writes: list | None = None,
    step_rope_offset: int = 0,
    query_states: list | None = None,
) -> dict:
    """MTP_0's rows (the previous verify's) and the RoPE for MTP_1..K-1, for each local sequence.

    Rows past a sequence's live one get no cache write, so layer 78's cache only ever holds committed
    rows. ``writes[s]`` False suppresses every write of sequence ``s``, for a sequence slot with nothing to
    decode. ``step_rope_offset`` moves MTP_k's query rotation off N - 1 + k, to probe that convention.

    ``query_states`` are the query group's sequences' states when it spans CP groups: the MTP rows
    (``mtp_row_positions``) and every RoPE table then cover all of them, and the attention's other
    per-row tensors stay this CP group's.
    """
    writes = writes or [True] * len(states)
    query_states = query_states or states
    lives = [state.accepted + 1 if write else 0 for state, write in zip(states, writes, strict=True)]
    window = _window(
        attention,
        rank,
        block_table,
        [state.previous_start for state in states],
        lives,
        query_starts=[state.previous_start for state in query_states],
    )
    out = {f"mtp_{name}": value for name, value in window.items()}
    out["mtp_row_positions"] = np.concatenate(
        [np.arange(state.previous_start, state.previous_start + SPEC, dtype=np.int32) for state in query_states]
    ).reshape(-1, 1)
    # MTP_k's query sits at N - 1 + k, the same in every slot of a sequence.
    step_cos = np.empty((NUM_DRAFTS - 1, len(query_states) * SPEC, ROPE_HALF), dtype=np.float32)
    step_sin = np.empty_like(step_cos)
    for seq, state in enumerate(query_states):
        live = state.previous_start + state.accepted
        rows = slice(seq * SPEC, (seq + 1) * SPEC)
        for k in range(1, NUM_DRAFTS):
            cos, sin = runtime_rope_rows(live + k + step_rope_offset, rows=1, half=ROPE_HALF)
            step_cos[k - 1, rows], step_sin[k - 1, rows] = cos[0], sin[0]
    out["mtp_step_cos"], out["mtp_step_sin"] = step_cos, step_sin
    return out


def carry_inputs(tokens: np.ndarray, next_hidden: np.ndarray, accepted) -> dict:
    """The previous round's outputs, as this round's inputs. ``tokens`` is every row of the node;
    ``next_hidden`` and ``accepted`` (an int or one per sequence) cover the rank's query group: its CP
    group, or a chip pair's two at two-node CP4."""
    accepted = np.asarray(accepted, dtype=np.int32).reshape(-1, 1)
    return {
        "mtp_token_ids": np.asarray(tokens).astype(np.int32).reshape(-1, 1),
        "mtp_previous_hidden": np.asarray(next_hidden).astype(ml_dtypes.bfloat16).reshape(-1, HIDDEN),
        "mtp_accepted": accepted,
    }


def forced_draft_inputs(forced_drafts=None, num_seqs: int = 1) -> dict:
    """``mtp_forced_drafts`` / ``mtp_force_drafts`` for a NEFF compiled with them: ``forced_drafts`` [S, 7]
    tokens make the round verify them in slots 1..7 (a prefill chunk); None verifies the drafts."""
    force = forced_drafts is not None
    tokens = np.zeros((num_seqs, NUM_DRAFTS), np.int32) if not force else np.asarray(forced_drafts, np.int32)
    return {
        "mtp_forced_drafts": tokens.reshape(-1, NUM_DRAFTS),
        "mtp_force_drafts": np.array([[int(force)]], dtype=np.int32),
    }


def round_inputs(
    attention,
    rank: int,
    block_table: np.ndarray,
    states: list,
    writes: list | None = None,
    step_rope_offset: int = 0,
    query_states: list | None = None,
) -> dict:
    """Every per-round tensor except the carry, for each local sequence's ``RoundState``. ``writes[s]``
    False leaves sequence ``s``'s caches untouched. ``query_states``: see ``mtp_window``."""
    writes = writes or [True] * len(states)
    query_states = query_states or states
    return {
        **verify_window(
            attention,
            rank,
            block_table,
            [state.start for state in states],
            [SPEC if write else 0 for write in writes],
            query_starts=[state.start for state in query_states],
        ),
        **mtp_window(attention, rank, block_table, states, writes, step_rope_offset, query_states),
    }
