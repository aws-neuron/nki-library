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

"""Per-rank input builder and whole-layer validators for the GLM5.3 DSA attention layer test."""

from dataclasses import dataclass, field
from typing import Any

import neuron_dtypes as dt
import nki.language as nl
import numpy as np
import numpy.typing as npt
import torch
from nki.collectives import ReplicaGroup
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.kv_row_layout import ROW_BYTES
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    pack_kv_rows,
)

from test.utils.common_dataclasses import CustomValidator, CustomValidatorWithOutputTensorData

ROPE_THETA = 8000000.0
"""``config.rope_parameters.rope_theta``. GLM5.3 uses 8e6, not the 1e4 DeepSeek and Llama use."""

INPUT_NORM_EPS = 1e-5
"""``config.rms_norm_eps``, which is what ``input_layernorm`` is constructed with."""

LATENT_NORM_EPS = 1e-6
"""
``q_a_layernorm`` / ``kv_a_layernorm``.

Both are constructed with NO eps argument (``modeling_glm_moe_dsa.py``), so they run at
``GlmMoeDsaRMSNorm``'s class default of 1e-6 rather than at ``config.rms_norm_eps``. Using 1e-5 for
these is a real, silent 10x error in the epsilon of two of the layer's four norms.
"""

IDX_NORM_EPS = 1e-6
"""The indexer's ``k_norm``, an ``nn.LayerNorm(index_head_dim, eps=1e-6)``."""


@dataclass
class DsaAttentionLayerConfig:
    """One sharding + shape point of the GLM5.3 DSA attention layer.

    A DP group's ranks factor as ``cp_degree x head_shard x token_shard``. The attention kernel runs
    ``head_shard = 1`` (every rank holds every head of its own sequence); the CP4 pair's query split over
    the chip pair is ``query_cp_groups`` below, not ``head_shard``. The output path is sharded over the
    o_proj block group of ``oproj_tp`` ranks.

    Attributes:
        ranks: Total devices in the model replica.
        dp_size: Data-parallel groups over sequences. Each holds ``ranks / dp_size`` ranks.
        cp_degree: Context-parallel degree. Shards KEYS.
        head_shard: Ranks sharing one token slice's heads. 1 for the attention kernel.
        t_shard: Token slots each rank owns on entry and exit.
        spec: PADDED speculative token slots per sequence. 8 for GLM5.3's speculation length 7.
        hidden: Hidden dimension.
        total_heads: Query heads before the head shard.
        q_lora_rank: Query down-projection rank.
        kv_lora_rank: KV latent rank C.
        qk_nope_head_dim: Per-head QK width RoPE does not rotate.
        qk_rope_head_dim: Per-head QK width RoPE rotates.
        v_head_dim: Per-head value width.
        idx_n_heads: Indexer query heads. Not sharded.
        idx_head_dim: Indexer head width.
        idx_rope_dim: Indexer rotated width, the LEADING slice of each indexer head.
        index_topk: Keys the selector keeps per query token. A multiple of 128, and 2048 specifically:
            ``prior_index.build_prior_index`` takes a fast hardware-DGE snake path only at 2048 (its
            ``_HWDGE_2D_PDIM`` branch) and otherwise falls back to an int32 HBM round trip.
        context: Key positions per sequence, INCLUDING this step's ``spec`` new ones. 131072 is the
            long-context target and the largest the key4 grid can serve: ``idx_keys`` = 32768 is the
            biggest ``n`` a single ``nisa.topk`` accepts (``n < 65536``).
        block_size: Rows per block of the paged latent cache.
        kv_scale: Latent dequantization scale. A power of two.
        weight_std: Standard deviation of every generated weight. Small on purpose -- these kernels
            chain an RMSNorm reciprocal into two-stage projections.
        dtype: Activation dtype.
    """

    ranks: int
    dp_size: int
    cp_degree: int
    head_shard: int
    t_shard: int = 2
    spec: int = 8
    hidden: int = 6144
    total_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    idx_n_heads: int = 32
    idx_head_dim: int = 128
    idx_rope_dim: int = 64
    index_topk: int = 2048
    context: int = 131072
    block_size: int = 32
    kv_scale: float = 1.0
    weight_std: float = 0.02
    dtype: object = nl.bfloat16
    share_rank_weights: bool = False
    """
    Pin every rank's WEIGHT and CACHE pool selection to shard position 0. Profiling only.

    Each rank normally draws its own shard of each projection (``col_pool[pos_in_group]``,
    ``out_pool[hh*oproj_degree + d]``, ``wq_b_pool[...]``, ``idx_q_pool[key_rank]``) plus its own paged
    latent and indexer caches, so the harness materializes and stores a distinct multi-GB tensor set
    per rank. With this set they are byte-identical, so ONE copy is built and the rest hard-link: at
    72 layers / 128 ranks that is 8.4 GB rather than 1.08 TB, and the per-rank build collapses.

    Byte counts -- and therefore every DMA, every collective and the whole schedule -- are unchanged;
    only the VALUES repeat. The STRUCTURAL tensors keep their true per-rank coords, and that split is
    the entire safety argument: ``kv_new_slot_mapping`` gates the cache write, where exactly one CP
    rank of ``cp_degree`` holds non-negative rows and issues that DMA. Pinning it would make every
    rank write and inflate cache-write traffic ``cp_degree``-fold, corrupting the very measurement
    this flag exists to make affordable. Same for ``block_table``, ``positions``, ``key_offset`` and
    ``cp_pos_offset``.

    NEVER for a correctness run, and the reason is stronger than for sharing across layers: identical
    shards on every rank would hide an entire bug class -- a kernel that gathers the wrong shard
    position, or reassembles an AllGather in the wrong order, would still produce the right answer.
    """
    oproj_tp: int = 16
    """
    Ranks the output projection's HEADS are sharded over: the BLOCK GROUP of ``oproj_tp`` consecutive
    ranks, the CP group and its ``slices = oproj_tp / cp_degree`` neighbouring token slices (the
    kernel's ``_run_block_out_proj``, which requires TP16): rank ``(kk, cp)`` at block position
    ``d = cp_degree * (kk mod slices) + cp`` projects heads ``[d * nh_out, (d + 1) * nh_out)`` with
    ``nh_out = num_heads / oproj_tp`` -- 12.5 MB of ``o_proj_w`` instead of 50 MB at cp4 with 16. ``slices``
    must divide ``token_shard``; requires ``head_shard == 1``.
    """

    seed_offset: int = 0
    """Added to every RNG seed, so a multi-layer stack can give each layer its own weights and its own
    cache contents from the same builder. 0 reproduces the single-layer test's tensors byte for byte,
    which is what keeps its golden unchanged. It is part of the globals cache key, so two offsets never
    collide."""
    key_shard: int = 0
    """Indexer key-shard degree; 0 means the token group. The kernel shards the sequence's indexer keys
    over its CP group, so the key group equals the CP group."""
    query_cp_groups: int = 1
    """Consecutive token groups sharing one query projection: the QUERY GROUP of ``query_group`` ranks
    runs the down projections, the query up-projection and the head gather over all of its token
    groups' rows, sharding ``wq_a``, ``wkv_a``, ``wq_b``, ``q_absorb`` and the indexer ``wq_b`` over
    ``query_group`` ranks. The cache rows, the indexer and the MLA core stay on the rank's own token
    group. Two at LNC2 two-node CP4, whose chip pairs keep the CP8 point's query shards. Requires
    ``head_shard == 1``."""
    idx_round_robin: bool = False
    """The indexer key cache's layout over the key group (``idx_layout``). False: key rank ``r`` holds
    positions ``[r * idx_keys, (r + 1) * idx_keys)``. True: blocks of ``block_size`` positions dealt
    round-robin, like the latent cache, so the keys a rank scores are the latent rows it holds (the
    attention kernel's ``idx_rr_block``). Needs key rank == CP rank."""

    def __post_init__(self) -> None:
        if self.query_cp_groups > 1 and (self.head_shard != 1 or self.token_shard % self.query_cp_groups):
            raise ValueError(
                f"query_cp_groups={self.query_cp_groups} needs head_shard 1 and a token-shard multiple, got "
                f"head_shard={self.head_shard}, token_shard={self.token_shard}"
            )

    @property
    def idx_rr_block(self) -> int:
        """The indexer's round-robin block, or 0 for the contiguous layout."""
        return self.block_size if self.idx_round_robin else 0

    @property
    def attn_size(self) -> int:
        """Ranks per DP group."""
        return self.ranks // self.dp_size

    @property
    def token_group(self) -> int:
        """Ranks sharing one token slice: ``cp_degree * head_shard``. Also the column-shard degree."""
        return self.cp_degree * self.head_shard

    @property
    def token_shard(self) -> int:
        """Token-shard degree, the third factor of ``attn_size``."""
        return self.attn_size // self.token_group

    @property
    def query_group(self) -> int:
        """Ranks sharing one query projection: ``token_group * query_cp_groups``. The query weights'
        column-shard degree."""
        return self.token_group * self.query_cp_groups

    @property
    def query_rows(self) -> int:
        """Token rows the query path projects: its query group's token slices, in order."""
        return self.t_local * self.query_cp_groups

    @property
    def tokens(self) -> int:
        """Token slots one DP group holds."""
        return self.t_shard * self.attn_size

    @property
    def t_local(self) -> int:
        """Token slots one rank's MLA scores."""
        return self.t_shard * self.token_group

    @property
    def num_seqs(self) -> int:
        """Sequences per DP group."""
        return self.tokens // self.spec

    @property
    def num_seqs_local(self) -> int:
        """Sequences in one rank's token slice. Also the indexer's sequence scatter/gather degree."""
        return self.t_local // self.spec

    @property
    def key_size(self) -> int:
        """Indexer key-shard degree: the other factor of a token group beside its sequence groups."""
        return self.key_shard or self.token_group // self.num_seqs_local

    @property
    def seq_groups(self) -> int:
        """Sequence groups a token group splits into, one per indexer sequence slice."""
        return self.token_group // self.key_size

    @property
    def idx_seqs(self) -> int:
        """Local sequences whose keys one rank indexes."""
        return self.num_seqs_local // self.seq_groups

    @property
    def num_heads(self) -> int:
        """Query heads one rank ATTENDS over."""
        return self.total_heads // self.head_shard

    @property
    def wq_b_shard(self) -> int:
        """Columns of ``wq_b`` one rank holds: its heads' QK width, column-sharded over the token group.

        The query up-projection is sharded on its OUTPUT (a whole number of heads), not its contraction,
        so each rank's dot products stay whole and the gathered result is bit-identical to the unsharded
        projection. That takes ``wq_b`` from 67.1 MB to 8.4 MB per rank and its 512 matmuls to 64.
        """
        # The shard has to land on WHOLE heads, because RoPE and the W_UK absorb both index per head. So
        # it is only available when the token group divides the head count -- true for every scheme with
        # a small head shard, and false at head_shard = 8, where a rank holds 8 heads but its token group
        # is 64 ranks. That arm falls back to the unsharded weight rather than being rejected.
        if self.num_heads % self.query_group != 0:
            return self.num_heads * self.qk_head_dim
        return self.num_heads * self.qk_head_dim // self.query_group

    @property
    def oproj_degree(self) -> int:
        """Ranks the output projection's heads are sharded over: ``oproj_tp``."""
        return self.oproj_tp

    @property
    def oproj_slices(self) -> int:
        """Token slices in one o_proj block group (1 = the CP group alone)."""
        return self.oproj_degree // self.cp_degree

    @property
    def nh_out(self) -> int:
        """Query heads one rank PROJECTS through ``o_proj`` and ``W_UV``.

        The output path is head-sharded a further ``oproj_degree`` ways on top of ``head_shard``, because
        the collective the CP group runs anyway to combine the key partials (a ReduceScatter over the CP
        group, or an all_to_all over the block group) splits the head axis rather than the token axis.
        So a rank attends over ``num_heads`` heads but only owns ``num_heads / oproj_degree`` rows of
        ``o_proj_w`` -- 25 MB at cp8, 12.5 MB at cp4 x 4 slices, instead of 201 MB at ``num_heads = 64``.
        """
        return self.num_heads // self.oproj_degree

    @property
    def qk_head_dim(self) -> int:
        """One head's packed QK width. Also fixes ``softmax_scale``."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def softmax_scale(self) -> float:
        """``qk_head_dim ** -0.5``, exactly 0.0625. GLM5.3 ships ``rope_type="default"``, so
        ``yarn_apply_mscale`` returns its argument untouched and there is NO mscale factor."""
        return self.qk_head_dim**-0.5

    @property
    def kv_row_dim(self) -> int:
        """One logical cache row: ``cat([k_pe, kv_latent])``."""
        return self.qk_rope_head_dim + self.kv_lora_rank

    @property
    def q_lora_shard(self) -> int:
        """One rank's columns of the query down-projection. Sharded over the QUERY group, because a
        column shard needs its participants to hold the same tokens."""
        return self.q_lora_rank // self.query_group

    @property
    def kv_row_shard(self) -> int:
        """One rank's columns of the KV down-projection."""
        return self.kv_row_dim // self.query_group

    @property
    def idx_q_width(self) -> int:
        """The complete indexer query width."""
        return self.idx_n_heads * self.idx_head_dim

    @property
    def idx_q_shard(self) -> int:
        """One rank's columns of the indexer query up-projection: over the key group, or over the query
        group when it spans token groups."""
        return self.idx_q_width // (self.query_group if self.query_cp_groups > 1 else self.key_size)

    @property
    def idx_keys(self) -> int:
        """Key positions one indexer rank holds of each of its sequences. Its key range is contiguous."""
        return self.context // self.key_size

    @property
    def idx_cache_rows(self) -> int:
        """Rows of one rank's indexer cache: ``idx_keys`` for each of its ``idx_seqs`` sequences."""
        return self.idx_seqs * self.idx_keys

    @property
    def prior_len(self) -> int:
        """First position of this step. The ``spec`` new tokens occupy ``[prior_len, context)``."""
        return self.context - self.spec

    @property
    def local_blocks_per_seq(self) -> int:
        """Blocks of one sequence this CP rank owns."""
        return self.context // self.block_size // self.cp_degree

    @property
    def num_blocks(self) -> int:
        """Blocks in one rank's paged cache: only its OWN sequences, which is the memory win of the
        token shard. Under a head shard the ranks of a head group held identical copies."""
        return self.num_seqs_local * self.local_blocks_per_seq

    @property
    def table_width(self) -> int:
        """
        Columns of ``block_table``: ``local_blocks_per_seq + 1``.

        The extra leading column is a consequence of the CP position shift that lets the kernel run at
        ``cp_rank = 0``: shifting by ``(cp_degree - cp_rank) * block_size`` maps an owned global logical
        block ``b = cp_rank + k*cp_degree`` to local index ``k + 1``, so column 0 is never a real block
        and is filled with -1, which ``prior_index``'s validity test turns into the non-resident
        sentinel. The width is also right at the top end: an UNOWNED block's shifted index stays within
        ``[0, local_blocks_per_seq]``, so the lookup never runs off the end.
        """
        return self.local_blocks_per_seq + 1

    def coords(self, rank_id: int) -> dict:
        """Decompose a global rank into ``(dp, kk, cp, hh)`` plus its indexer coordinates.

        The digit order ``i = token_group * kk + head_shard * cp + hh`` is not a free choice: it is
        what makes the exit's two scatters compose onto global slots ``[t_shard*i, t_shard*(i+1))``.
        The CP scatter hands position ``cp`` rows ``[t_local/cp * cp, ...)`` of the rank's token slice
        and the head scatter hands position ``hh`` rows ``[t_shard*hh, ...)`` of those, which sums to
        ``t_local*kk + (t_local/cp)*cp + t_shard*hh == t_shard*i`` exactly for this order.

        Within a token group, position ``cp*head_shard + hh`` splits as
        ``(sequence, key shard)`` -- so the indexer's sequence always lies INSIDE the rank's own token
        slice, which it must, because that is the only data the rank holds.

        Args:
            rank_id (int): Global rank in ``[0, ranks)``.

        Returns:
            dict: ``dp``, ``i``, ``kk``, ``cp``, ``hh``, ``pos_in_group``, ``seq_local``, ``key_rank``,
            ``seq_global``, and ``query_slot`` (the token group's position in its query group) and
            ``query_pos`` (the rank's position in it, which selects its query-weight shards).
        """
        dp, i = divmod(rank_id, self.attn_size)
        kk, r = divmod(i, self.token_group)
        cp, hh = divmod(r, self.head_shard)
        pos = cp * self.head_shard + hh
        seq_local, key_rank = divmod(pos, self.key_size)
        return {
            "dp": dp,
            "i": i,
            "kk": kk,
            "cp": cp,
            "hh": hh,
            "pos_in_group": pos,
            "seq_local": seq_local,
            "key_rank": key_rank,
            # The first of the ``idx_seqs`` sequences this rank indexes.
            "seq_global": self.num_seqs_local * kk + seq_local * self.idx_seqs,
            "query_slot": kk % self.query_cp_groups,
            "query_pos": i % self.query_group,
        }


def _rope_tables(positions: np.ndarray, rope_dim: int, theta: float = ROPE_THETA):
    """Build a REAL interleaved-RoPE cos/sin pair for the given absolute positions.

    Real rather than random because ``cos^2 + sin^2 == 1`` makes the rotation norm-preserving, so a
    wrong even/odd pairing shows up as a magnitude change instead of hiding inside noise -- the one bug
    on this path a shape check cannot catch.

    Args:
        positions (np.ndarray): [T] absolute positions.
        rope_dim (int): Rotated width. The table is half as wide.
        theta (float): RoPE base.

    Returns:
        tuple[np.ndarray, np.ndarray]: (cos, sin), each [T, rope_dim // 2] fp32.
    """
    inv_freq = 1.0 / (theta ** (np.arange(rope_dim // 2, dtype=np.float32) * 2.0 / rope_dim))
    angles = np.outer(positions.astype(np.float32), inv_freq)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


@dataclass
class _LayerGlobals:
    """Everything shared across ranks, built once per config."""

    cfg: DsaAttentionLayerConfig
    tokens: dict = field(default_factory=dict)
    norms: dict = field(default_factory=dict)
    rope: dict = field(default_factory=dict)
    col_pool: list = field(default_factory=list)
    head_pool: list = field(default_factory=list)
    wq_b_pool: list = field(default_factory=list)
    out_pool: list = field(default_factory=list)
    idx_q_pool: list = field(default_factory=list)
    idx_shared: dict = field(default_factory=dict)
    kv_caches: dict = field(default_factory=dict)
    idx_caches: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    per_rank: dict = field(default_factory=dict)


_GLOBALS_CACHE: dict = {}


def _replica_groups(cfg: DsaAttentionLayerConfig) -> dict:
    """Build the five collective groups, in the orders the kernel asserts.

    A group's POSITION order is its semantics: for ``token``/``cp``/``head`` it decides which rows a
    gather or scatter hands a rank, and for ``key``/``seq`` it decides which columns (or sequences) a
    block belongs to. ``token`` and ``head`` must additionally be CONSECUTIVE blocks, because that is
    what makes the exit land on the right global slots.

    Args:
        cfg (DsaAttentionLayerConfig): The sharding point.

    Returns:
        dict: ``token``, ``cp``, ``head``, ``oproj``, ``seq``, ``key`` ReplicaGroups.
    """
    a, cp, h, k = cfg.attn_size, cfg.cp_degree, cfg.head_shard, cfg.token_shard
    sl = cfg.oproj_slices
    tg, ns, ks = cfg.token_group, cfg.seq_groups, cfg.key_size

    def lin(base, kk, c, hh):
        return base + tg * kk + h * c + hh

    base = [d * a for d in range(cfg.dp_size)]
    qg = cfg.query_cp_groups
    return {
        # Consecutive blocks of query_group: the ranks sharing one query projection, one token slice or
        # query_cp_groups of them side by side.
        "token": ReplicaGroup(
            [
                [lin(b, q * qg + j, c, hh) for j in range(qg) for c in range(cp) for hh in range(h)]
                for b in base
                for q in range(k // qg)
            ]
        ),
        # Stride head_shard within a token slice: same heads, every key share.
        "cp": ReplicaGroup(
            [[lin(b, kk, c, hh) for c in range(cp)] for b in base for kk in range(k) for hh in range(h)]
        ),
        # The o_proj BLOCK group: the CP group and its oproj_slices neighbouring token slices, oproj_degree
        # CONSECUTIVE ranks in rank order (position cp_degree * (kk mod slices) + cp at head_shard 1).
        # Carries the context all_to_all and the exit ReduceScatter of the block-sharded o_proj; equals
        # the cp group at one slice. Contiguity matters: the runtime's all_to_all aborts on strided groups.
        "oproj": ReplicaGroup(
            [
                [lin(b, q * sl + p, c, hh) for p in range(sl) for c in range(cp) for hh in range(h)]
                for b in base
                for q in range(k // sl)
            ]
        ),
        # Same token slice and sequence, increasing key shard.
        "key": ReplicaGroup(
            [
                [lin(b, kk, *divmod(s * ks + j, h)) for j in range(ks)]
                for b in base
                for kk in range(k)
                for s in range(ns)
            ]
        ),
    }


def _build_globals(cfg: DsaAttentionLayerConfig) -> _LayerGlobals:
    """Generate every rank-invariant tensor and every per-shard-position weight pool.

    Weights are pooled by SHARD POSITION rather than by rank, which is exact rather than a saving: two
    ranks holding the same shard of a weight must be handed the same bytes. Generating each slice
    independently is equivalent to slicing one wider i.i.d. weight, so the full matrices are never
    materialized -- an unsharded ``o_proj_w`` would be 201 MB on its own.

    Args:
        cfg (DsaAttentionLayerConfig): The sharding + shape point.

    Returns:
        _LayerGlobals: Shared tensors, weight pools, caches and replica groups.
    """
    g = _LayerGlobals(cfg=cfg)
    rng = np.random.default_rng(42 + cfg.seed_offset)
    std = cfg.weight_std

    def w(shape):
        return dt.static_cast(rng.normal(scale=std, size=shape).astype(np.float32), cfg.dtype)

    # Every token slot carries real data, padding slots included: production discards slot spec-1 of
    # each sequence, but filling it validates every slot and keeps a padding value from masking a
    # token-mapping bug.
    for dp in range(cfg.dp_size):
        g.tokens[dp] = dt.static_cast(
            rng.normal(scale=1.0, size=(cfg.tokens, cfg.hidden)).astype(np.float32), cfg.dtype
        )

    g.norms = {
        "input_norm_w": (rng.normal(loc=1.0, scale=0.1, size=(1, cfg.hidden))).astype(np.float32),
        "q_norm_w": (rng.normal(loc=1.0, scale=0.1, size=(1, cfg.q_lora_rank))).astype(np.float32),
        "kv_norm_w": (rng.normal(loc=1.0, scale=0.1, size=(1, cfg.kv_lora_rank))).astype(np.float32),
        "idx_k_norm_w": (rng.normal(loc=1.0, scale=0.1, size=(1, cfg.idx_head_dim))).astype(np.float32),
        "idx_k_norm_b": (rng.normal(loc=0.0, scale=0.1, size=(1, cfg.idx_head_dim))).astype(np.float32),
    }

    # Every sequence's spec slots sit at the same consecutive positions [prior_len, context), so one
    # per-sequence table serves all of them. The MLA and indexer tables are generated separately even
    # though both widths are rope//2 here, so a divergence in either convention stays visible.
    seq_positions = np.arange(cfg.prior_len, cfg.prior_len + cfg.spec, dtype=np.int32)
    cos, sin = _rope_tables(np.tile(seq_positions, cfg.num_seqs_local).astype(np.int32), cfg.qk_rope_head_dim)
    idx_cos, idx_sin = _rope_tables(np.tile(seq_positions, cfg.idx_seqs).astype(np.int32), cfg.idx_rope_dim)
    g.rope = {
        "seq_positions": seq_positions,
        "local_positions": np.tile(seq_positions, cfg.num_seqs_local).astype(np.int32),
        "cos": cos,
        "sin": sin,
        "idx_cos": idx_cos,
        "idx_sin": idx_sin,
    }

    # Column-sharded down-projections: one pool entry per position in the TOKEN group.
    for _ in range(cfg.token_group):
        g.col_pool.append({"wq_a": w((cfg.hidden, cfg.q_lora_shard)), "wkv_a": w((cfg.hidden, cfg.kv_row_shard))})

    # Head-sharded weights of the INPUT path: one pool entry per head-shard position. These cover every
    # head the rank attends over.
    wq_b_degree = cfg.num_heads * cfg.qk_head_dim // cfg.wq_b_shard
    for _ in range(cfg.head_shard):
        # wq_b is drawn FIRST and at FULL width, exactly where the unsharded builder drew it, then
        # sliced. Both halves of that matter. Full width + slicing makes the column shard's BIT-EXACTNESS
        # claim testable -- the logical weight is identical to the unsharded kernel's, so any movement in
        # the golden is a real bug rather than a different random matrix. Drawing it in its original
        # STREAM POSITION is what keeps every later tensor (q_absorb_w, the output pool, the caches)
        # byte-identical too, without which the comparison is swamped by unrelated re-draws.
        full_wq_b = w((cfg.q_lora_rank, cfg.num_heads * cfg.qk_head_dim))
        for r in range(wq_b_degree):
            g.wq_b_pool.append(np.ascontiguousarray(full_wq_b[:, r * cfg.wq_b_shard : (r + 1) * cfg.wq_b_shard]))
        g.head_pool.append(
            {
                "q_absorb_w": w((cfg.num_heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank)),
            }
        )

    # OUTPUT-path weights, sharded head_shard x oproj_degree: entry (hh, d) holds the nh_out heads that
    # the context collective delivers to o_proj group position d (the CP position, or the block position
    # cp_degree * (kk mod slices) + cp). Pooling by position is what enforces the invariant that matters
    # -- two ranks receiving the same head slice must be handed the same bytes -- and generating each
    # slice independently is equivalent to slicing one wider i.i.d. weight, so the 201 MB full o_proj_w
    # is never materialized.
    for _ in range(cfg.head_shard * cfg.oproj_degree):
        g.out_pool.append(
            {
                "out_absorb_w": w((cfg.kv_lora_rank, cfg.nh_out, cfg.v_head_dim)),  # latent-major
                "o_proj_w": w((cfg.nh_out * cfg.v_head_dim, cfg.hidden)),
            }
        )

    # The query up-projection's COLUMN shard: one entry per (head-shard position, token-group position).
    # Column-sharded over the TOKEN group because that is the only group whose members hold the same
    # tokens, which a column shard of a per-token projection requires.
    # Indexer: wq_b is column-sharded over the key group; wk and weights_proj are REPLICATED.
    for _ in range(cfg.key_size):
        g.idx_q_pool.append(w((cfg.q_lora_rank, cfg.idx_q_shard)))
    g.idx_shared = {
        "idx_wk": w((cfg.hidden, cfg.idx_head_dim)),
        "idx_weights_proj": w((cfg.hidden, cfg.idx_n_heads)),
    }

    # The paged latent cache depends on (dp, token slice, cp) and NOT on the head position: the cache
    # is head-independent, so ranks of a head group MUST hold identical caches. Sharing the array is
    # what enforces that rather than merely economizing.
    for dp in range(cfg.dp_size):
        for kk in range(cfg.token_shard):
            for cp in range(cfg.cp_degree):
                logical = rng.normal(scale=1.0, size=(cfg.num_blocks * cfg.block_size, cfg.kv_row_dim)).astype(
                    np.float32
                )
                g.kv_caches[dp, kk, cp] = (
                    pack_kv_rows(torch.from_numpy(logical), cfg.kv_scale, cfg.qk_rope_head_dim, cfg.kv_lora_rank)
                    .numpy()
                    .reshape(cfg.num_blocks, 1, cfg.block_size, ROW_BYTES)
                )

    # The indexer cache is per (dp, global sequence, key shard): one sequence's contiguous key quarter.
    for dp in range(cfg.dp_size):
        for s in range(cfg.num_seqs):
            for j in range(cfg.key_size):
                g.idx_caches[dp, s, j] = dt.static_cast(
                    rng.normal(scale=1.0, size=(cfg.idx_keys, cfg.idx_head_dim)).astype(np.float32), cfg.dtype
                )

    g.groups = _replica_groups(cfg)
    return g


def _kv_slot_mapping(cfg: DsaAttentionLayerConfig, cp: int, block_table: np.ndarray) -> np.ndarray:
    """Destination row of each new latent, or -1 where this CP rank does not own the block.

    All ``spec`` new positions of a sequence share one global block at this config, so exactly one CP
    rank writes and the other ``cp_degree - 1`` pass negatives -- the real production asymmetry, not a
    test artifact: the in-band sibling append is what makes the step's own rows visible on the ranks
    that skip the write.

    Args:
        cfg (DsaAttentionLayerConfig): The sharding point.
        cp (int): This rank's CP position.
        block_table (np.ndarray): [num_seqs_local, table_width] this rank's local table.

    Returns:
        np.ndarray: [num_seqs_local, spec] int32.
    """
    slots = np.full((cfg.num_seqs_local, cfg.spec), -1, dtype=np.int32)
    for s in range(cfg.num_seqs_local):
        for j in range(cfg.spec):
            pos = cfg.prior_len + j
            block_g = pos // cfg.block_size
            if block_g % cfg.cp_degree != cp:
                continue
            block_l = block_g // cfg.cp_degree
            if block_l >= cfg.local_blocks_per_seq:
                continue
            # Column block_l + 1: the CP position shift moves local logical k to column k + 1.
            slots[s, j] = int(block_table[s, block_l + 1]) * cfg.block_size + (pos % cfg.block_size)
    return slots


def _idx_slot_mapping(cfg: DsaAttentionLayerConfig, key_rank: int) -> np.ndarray:
    """Indexer-cache row of each new key, or -1 where this key shard does not own the position.

    The key shard is contiguous, so this step's ``spec`` positions land wholly inside one shard's range
    and only that rank writes. The written rows are EXCLUDED from this step's own scoring, because
    ``indexer_kv_score`` stops the scored range at ``positions[0]`` -- so the write is exercised without
    creating a write-then-read hazard.

    Args:
        cfg (DsaAttentionLayerConfig): The sharding point.
        key_rank (int): This rank's key-shard position.

    Returns:
        np.ndarray: [spec] int32.
    """
    key_base = key_rank * cfg.idx_keys
    slots = np.full((cfg.spec,), -1, dtype=np.int32)
    for j in range(cfg.spec):
        local = cfg.prior_len + j - key_base
        if 0 <= local < cfg.idx_keys:
            slots[j] = local
    return slots


def build_dsa_attention_layer_inputs(cfg: DsaAttentionLayerConfig, rank_id: int) -> dict:
    """Build one rank's kwargs for ``glm53_dsa_attention_decode_layer_trn2_kernel``.

    Args:
        cfg (DsaAttentionLayerConfig): The sharding + shape point.
        rank_id (int): This rank's index in ``[0, cfg.ranks)``.

    Returns:
        dict: Keyword arguments keyed by the kernel's parameter names.
    """
    if cfg.query_cp_groups > 1:
        raise NotImplementedError(
            "the synthetic attention-layer inputs shard the query path over the token group; a query group "
            "spanning token groups runs from a weight store (test_glm53_decode_giga_kernel_trn2_fp8_utils)"
        )
    key = tuple(sorted(cfg.__dict__.items(), key=lambda kv: kv[0]))
    if key not in _GLOBALS_CACHE:
        _GLOBALS_CACHE[key] = _build_globals(cfg)
    g = _GLOBALS_CACHE[key]

    if rank_id in g.per_rank:
        return g.per_rank[rank_id]

    c = cfg.coords(rank_id)
    # Coords used ONLY to pick a weight or cache out of a pool. Pinned to shard position 0 under
    # ``share_rank_weights`` so every rank's big tensors are byte-identical; the structural tensors
    # below keep ``c`` itself. See the field's docstring for why that split is the safety argument.
    w = dict.fromkeys(c, 0) if cfg.share_rank_weights else c
    col, head = g.col_pool[w["pos_in_group"]], g.head_pool[w["hh"]]
    # The output head slice is picked by CP GROUP POSITION, which is exactly what the context
    # ReduceScatter delivers -- so the kernel never computes an offset for it.
    out = g.out_pool[w["hh"] * cfg.oproj_degree + cfg.cp_degree * (w["kk"] % cfg.oproj_slices) + w["cp"]]
    # The wq_b column shard is picked by TOKEN-GROUP position, which is exactly what the AllGather that
    # reassembles the query concatenates on.
    wq_b_degree = cfg.num_heads * cfg.qk_head_dim // cfg.wq_b_shard
    wq_b_pos = w["pos_in_group"] % wq_b_degree
    wq_b = g.wq_b_pool[w["hh"] * wq_b_degree + wq_b_pos]
    # The kernel absorbs only the heads of its wq_b columns and gathers the absorbed query, so W_UK is
    # handed over for those heads alone.
    heads_local = cfg.num_heads // wq_b_degree

    # Column 0 is never a real block (see table_width); columns 1.. hold this rank's physical blocks
    # in local logical order.
    block_table = np.full((cfg.num_seqs_local, cfg.table_width), -1, dtype=np.int32)
    block_table[:, 1:] = np.arange(cfg.num_blocks, dtype=np.int32).reshape(cfg.num_seqs_local, cfg.local_blocks_per_seq)

    # The two per-rank offsets. Both are TENSORS in the kernel's signature, because the harness
    # compiles one NEFF from rank 0's inputs and folds every Python scalar.
    cp_shift = (cfg.cp_degree - c["cp"]) * cfg.block_size
    key_base = c["key_rank"] * cfg.idx_keys

    g.per_rank[rank_id] = {
        # Rank i of a DP group owns that group's slots [t_shard*i, t_shard*(i+1)) -- the layout the
        # exit reproduces, and the layout the MoE block consumes.
        "x_shard": np.ascontiguousarray(g.tokens[c["dp"]][cfg.t_shard * c["i"] : cfg.t_shard * (c["i"] + 1)]),
        "input_norm_w": g.norms["input_norm_w"],
        "wq_a": col["wq_a"],
        "wkv_a": col["wkv_a"],
        "q_norm_w": g.norms["q_norm_w"],
        "kv_norm_w": g.norms["kv_norm_w"],
        "wq_b": wq_b,
        "q_absorb_w": np.ascontiguousarray(head["q_absorb_w"][wq_b_pos * heads_local : (wq_b_pos + 1) * heads_local]),
        "out_absorb_w": out["out_absorb_w"],
        "o_proj_w": out["o_proj_w"],
        "cos": g.rope["cos"],
        "sin": g.rope["sin"],
        "idx_wq_b": g.idx_q_pool[w["key_rank"]],
        "idx_wk": g.idx_shared["idx_wk"],
        "idx_k_norm_w": g.norms["idx_k_norm_w"],
        "idx_k_norm_b": g.norms["idx_k_norm_b"],
        "idx_weights_proj": g.idx_shared["idx_weights_proj"],
        "idx_cos": g.rope["idx_cos"],
        "idx_sin": g.rope["idx_sin"],
        # Both caches are MUTATED, so both are declared aliased: the writes are only observable if the
        # kernel returns the tensor and the compiler emits an input/output alias.
        "kv_cache.must_alias_input": g.kv_caches[w["dp"], w["kk"], w["cp"]],
        "kv_new_slot_mapping": _kv_slot_mapping(cfg, c["cp"], block_table),
        "block_table": block_table,
        # CP-SHIFTED. The causal mask is unaffected because every key position is shifted identically.
        "positions": (g.rope["local_positions"] + cp_shift).astype(np.int32),
        # One contiguous key slice per indexed sequence, sequence-major.
        "idx_k_cache.must_alias_input": (
            g.idx_caches[w["dp"], w["seq_global"], w["key_rank"]]
            if cfg.idx_seqs == 1
            else np.concatenate(
                [g.idx_caches[w["dp"], w["seq_global"] + j, w["key_rank"]] for j in range(cfg.idx_seqs)]
            )
        ),
        "idx_new_slot_mapping": np.tile(_idx_slot_mapping(cfg, c["key_rank"]), cfg.idx_seqs),
        # KEY-SHIFTED. Only each sequence's first element is read, as its residency threshold, and
        # shifting it is what lets the kernel be given key_base = 0.
        "idx_positions": np.tile(g.rope["seq_positions"] - key_base, cfg.idx_seqs).astype(np.int32),
        "key_offset": np.array([[key_base]], dtype=np.int32),
        "cp_pos_offset": np.array([[cp_shift]], dtype=np.int32),
        "oproj_replica_group": g.groups["oproj"],
        "token_replica_group": g.groups["token"],
        "cp_replica_group": g.groups["cp"],
        "key_replica_group": g.groups["key"],
        "cp_degree": cfg.cp_degree,
        "head_shard": cfg.head_shard,
        "token_shard": cfg.token_shard,
        "key_size": cfg.key_size,
        "num_heads": cfg.num_heads,
        "qk_nope_head_dim": cfg.qk_nope_head_dim,
        "qk_rope_head_dim": cfg.qk_rope_head_dim,
        "kv_lora_rank": cfg.kv_lora_rank,
        "idx_n_heads": cfg.idx_n_heads,
        "idx_rope_dim": cfg.idx_rope_dim,
        "index_topk": cfg.index_topk,
        "spec": cfg.spec,
        "softmax_scale": cfg.softmax_scale,
        "kv_scale": cfg.kv_scale,
        "input_norm_eps": INPUT_NORM_EPS,
        "latent_norm_eps": LATENT_NORM_EPS,
        "idx_norm_eps": IDX_NORM_EPS,
    }
    return g.per_rank[rank_id]


# ── Accuracy gates ───────────────────────────────────────────────────────────────────────────
#
# THE LAYER OUTPUT IS NOT GATED ELEMENT-WISE, and the reason is a property of the model rather than of
# the kernel. The DSA indexer ranks its 2048-key selection in bfloat16, because ``nisa.topk`` accepts
# nothing else, while the reference ranks the same scores in fp32. Wherever a key sits within a bf16
# LSB of the selection threshold, either answer is a correct top-k of the scores each side computed --
# and a swapped key is not a small perturbation of the attention output, because two keys tied in
# INDEX score have unrelated attention scores. So the layer output is gated on cosine / relative L2,
# and the selection itself is gated on how MANY keys may differ rather than on which.
#
# That split is what keeps the loosened gate sharp. Every wiring bug this layer can have is a
# STRUCTURAL error, and each one moves the numbers by orders of magnitude rather than percent:
#
#   * a mis-ordered CP or KVDP group re-attributes whole token rows      -> cosine collapses
#   * feeding the indexer the un-normalized latent, or the pre-norm
#     hidden, changes every score                                        -> the whole selection differs
#   * a wrong key_base offsets every selected position by a shard width  -> the whole selection differs
#   * a transposed feature repack silently permutes q_latent's columns   -> cosine collapses
#   * skipping the CP combine leaves a partial-of-a-partial              -> relative L2 ~ 1
#
# None of those can hide inside a tie allowance, which is bounded at a few keys of `index_topk`.

MIN_COSINE = 0.98
"""
Aggregate cosine floor for the layer output. Set from a 128-rank run of an earlier version of this test (floor
0.9834); the 64-rank CP4 and CP8 layer tests on Trn2 pass it.

A structural error is not near this. The same test with a broken key range -- every rank selecting
from one quarter of the context -- measured cosine 0.017 to 0.086 and relative L2 1.38 to 1.59, so a
wiring bug and a tie allowance are separated by more than an order of magnitude, not by a margin.
"""

MAX_RELATIVE_L2 = 0.22
"""
Relative-L2 ceiling for the layer output. Set from a 128-rank run of an earlier version of this test (max
0.1824).

The measured spread is worth knowing because it is bimodal, and the two modes have different causes:

* **0.0059** on the 15 of 128 ranks whose selection matched the reference EXACTLY on both of their
  token rows, at per-token cosine **0.99998**. That is the layer's own arithmetic floor -- eleven
  collectives, four norms, an fp8 cache round trip and a bf16 chain, all against an fp32 reference.
  Six tenths of a percent, and it is the number that actually characterizes this kernel.
* **0.14 - 0.18** on the ranks BOTH of whose token rows hit a bf16 selection tie, and 0.08 - 0.12 on
  the ranks where one row did. One swapped key out of ``index_topk`` is ~0.8% of the attention mass,
  and two keys tied in INDEX score have unrelated ATTENTION scores, so a few swaps move a token row to
  ~0.98 cosine.

The per-rank aggregate is therefore NOT the sharp gate here -- a rank owns only ``t_shard`` token rows,
so how many of them happen to contain a tie is luck, and at 128 ranks 22 of them drew two. The sharp
gate is :data:`MIN_TOKEN_COSINE` below, which bounds the damage a tie can do to ONE row, plus the
discrete selection check. This aggregate is kept as a backstop.
"""

MIN_TOKEN_COSINE = 0.96
"""
Cosine floor for a SINGLE token row. Set from a 128-rank run of an earlier version of this test (floor
0.9779).

This is the gate that distinguishes a selection tie from a wiring bug, because a tie is a per-token
event with a bounded cost while every structural error in this layer is uniform across tokens. Both
modes were measured on the same test: with a broken key range every row landed at cosine 0.017 - 0.086,
against 0.9779 for the worst tie-affected row and 0.99998 for an unaffected one. Two orders of
magnitude of separation, so this bound can be tight without being brittle.
"""

MAX_SELECTION_DIFF_FRACTION = 0.05
"""
Fraction of a query row's ``index_topk`` selection allowed to differ from the reference's.

Bounds the bf16-vs-fp32 ranking divergence, which is real and not a kernel defect: ``nisa.topk``
accepts only bfloat16 while the reference ranks in fp32, so a key within a bf16 LSB of the threshold
can be resolved either way and NEITHER answer is more correct.

Measured worst 4 of 128 positions per row at 16 ranks (3.1%). The per-kernel suite measures 4-6 of
2048 (0.25%) at the shipping shape; the rate is higher here because the divergence is a THRESHOLD
effect and this test's top-k is far less selective than production's.

The cap is applied to the symmetric difference, i.e. twice this fraction of positions, and it refuses
exactly what it should: a wrong ``key_base``, a lost key shard or a mis-ordered sequence gather moves
the whole selection, not a few percent of it.
"""


def _as_typed(inference_output: npt.NDArray[Any], reference: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Reinterpret a CustomValidator's raw output bytes with the reference's dtype and shape.

    The framework reads a CustomValidator-gated output with ``load_output_tensor_as_bytes``, so
    ``inference_output`` arrives as bytes rather than a typed array.

    Args:
        inference_output (npt.NDArray): Raw device bytes.
        reference (npt.NDArray): The typed golden, whose dtype and shape are adopted.

    Returns:
        npt.NDArray: The device output with the reference's dtype and shape.
    """
    return np.frombuffer(np.asarray(inference_output).tobytes(), dtype=reference.dtype).reshape(reference.shape)


def _make_attn_out_validator(golden: npt.NDArray[Any], rank_id: int, t_shard: int, token_group: int):
    """Gate one rank's layer output on cosine / relative L2, with a per-token-row breakdown.

    The row breakdown is not decoration: a selection tie perturbs the token rows whose selection moved
    and leaves the others clean, while every structural error listed above degrades every row. Printing
    both makes the failure mode readable from a single run.

    Args:
        golden (npt.NDArray): This rank's reference ``[t_shard, H]`` output.
        rank_id (int): This rank's index, for the message.
        t_shard (int): Token slots per rank, to name the slots this rank owns.
        token_group (int): Ranks sharing one token slice, so the row label is relative to the slice
            the returned tensors actually cover.

    Returns:
        type[CustomValidator]: The validator class.
    """
    reference_typed = np.asarray(golden)
    reference = reference_typed.astype(np.float32)

    class _AttnOutValidator(CustomValidator):
        """Cosine / relative-L2 gate on the completed attention output."""

        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            device = _as_typed(inference_output, reference_typed).astype(np.float32)
            if not np.all(np.isfinite(device)):
                self._print_with_log(
                    f"rank {rank_id}: attn_out FAILED, {int(np.count_nonzero(~np.isfinite(device)))} non-finite entries"
                )
                return False

            reference_norm = float(np.linalg.norm(reference))
            device_norm = float(np.linalg.norm(device))
            cosine = float(reference.ravel() @ device.ravel()) / max(reference_norm * device_norm, 1e-30)
            relative_l2 = float(np.linalg.norm(device - reference)) / max(reference_norm, 1e-30)

            # Per-token, because that is the axis a selection tie acts on: it perturbs the token rows
            # whose selection moved and leaves the others at the arithmetic floor, while every
            # structural error in this layer degrades all of them together.
            rows = []
            for row in range(reference.shape[0]):
                ref_row, dev_row = reference[row], device[row]
                rows.append(
                    float(ref_row @ dev_row)
                    / max(float(np.linalg.norm(ref_row)) * float(np.linalg.norm(dev_row)), 1e-30)
                )
            worst_token = min(rows)

            passed = worst_token >= MIN_TOKEN_COSINE and cosine >= MIN_COSINE and relative_l2 <= MAX_RELATIVE_L2
            self._print_with_log(
                f"rank {rank_id}: attn_out cosine={cosine:.7f} (min {MIN_COSINE}) "
                f"relative_l2={relative_l2:.5f} (max {MAX_RELATIVE_L2}) worst-token="
                f"{worst_token:.5f} (min {MIN_TOKEN_COSINE}) -> {'PASS' if passed else 'FAIL'}; "
                f"per-token {[f'{c:.5f}' for c in rows]}; owns query rows "
                f"{list(range(t_shard * (rank_id % token_group), t_shard * (rank_id % token_group + 1)))} "
                f"of its DP group"
            )
            return passed

    return _AttnOutValidator


def _make_selection_validator(golden: npt.NDArray[Any], rank_id: int, index_topk: int, t_shard: int, token_group: int):
    """Gate the indexer's selection on the SET of positions chosen, per query row.

    Slot order is deliberately not compared. ``nisa.topk`` returns its results snaked and in ascending
    value order, and every consumer treats the ``index_topk`` slots as an unordered set, so comparing
    slots would fail on the threshold tie group while proving nothing extra.

    Checks, in order: no position outside the addressable key range; no duplicate within a row (a
    duplicated key would be scored twice and carry double softmax weight); and at most
    ``MAX_SELECTION_DIFF_FRACTION`` of each row's positions differing from the reference's.

    Args:
        golden (npt.NDArray): The reference ``[num_seqs, spec, index_topk]`` selection.
        rank_id (int): This rank's index, for the message.
        index_topk (int): Selection budget per query row.
        t_shard (int): Token slots per rank, to name the query rows whose damage lands on this rank.
        token_group (int): Ranks sharing one token slice. The rank index is reduced mod this,
            because ``gather_indices_out`` covers only THIS RANK's ``T_local`` query rows -- a
            rank owns rows [t_shard*pos, +t_shard) of its own slice, not of the DP group.

    Returns:
        type[CustomValidator]: The validator class.
    """
    reference_typed = np.asarray(golden)
    max_diff = max(1, int(np.ceil(MAX_SELECTION_DIFF_FRACTION * index_topk)))

    class _SelectionValidator(CustomValidator):
        """Set-equality gate, with a bounded allowance for bf16 ranking ties."""

        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            device = _as_typed(inference_output, reference_typed)
            failures = []
            worst_diff, worst_row = 0, None

            flat_device = device.reshape(-1, index_topk)
            flat_reference = reference_typed.reshape(-1, index_topk)
            per_row = {}
            for row in range(flat_reference.shape[0]):
                dev_row = flat_device[row]
                ref_row = flat_reference[row]

                live = dev_row[dev_row >= 0]
                if live.size != np.unique(live).size:
                    failures.append(
                        f"row {row} selects {live.size - np.unique(live).size} duplicate position(s); "
                        "a duplicate is gathered twice and carries double softmax weight"
                    )

                diff = np.setdiff1d(ref_row, dev_row).size + np.setdiff1d(dev_row, ref_row).size
                per_row[row] = diff
                if diff > worst_diff:
                    worst_diff, worst_row = diff, row
                if diff > 2 * max_diff:
                    failures.append(
                        f"row {row} differs by {diff} positions, over the {2 * max_diff} a bf16 ranking tie can explain"
                    )

            # The query rows this rank OWNS are the ones whose damage lands in its attn_out, so
            # printing them next to the global list is what makes "the degraded token rows are exactly
            # the rows whose selection moved" checkable rather than assumed.
            group_rank = rank_id % token_group
            own_rows = list(range(t_shard * group_rank, t_shard * (group_rank + 1)))
            differing = [r for r, d in per_row.items() if d]

            if failures:
                # The per-shard-quarter histogram is the fingerprint that separates a bf16 ranking tie
                # from a broken key range: a tie moves a handful of positions, while a wrong key_base
                # or a lost key shard collapses the whole selection into one quarter of the context.
                dev0, ref0 = np.sort(flat_device[0]), np.sort(flat_reference[0])
                span = max(1, (int(ref0.max()) + 4) // 4)

                def hist(row):
                    return [int(((row >= q * span) & (row < (q + 1) * span)).sum()) for q in range(4)]

                self._print_with_log(
                    f"rank {rank_id}: selection FAILED: "
                    + "; ".join(failures[:4])
                    + f"\n  DEV row0 head {dev0[:16].tolist()} tail {dev0[-4:].tolist()}"
                    + f"\n  REF row0 head {ref0[:16].tolist()} tail {ref0[-4:].tolist()}"
                    + f"\n  per-quarter counts (quarter width {span}): DEV {hist(dev0)} REF {hist(ref0)}"
                )
                return False
            self._print_with_log(
                f"rank {rank_id}: selection PASS ({flat_reference.shape[0]} query rows, worst row "
                f"{worst_row} differs by {worst_diff} of {index_topk} positions, allowance "
                f"{2 * max_diff}); {len(differing)} rows differ at all; THIS RANK's rows {own_rows} "
                f"differ by {[per_row[r] for r in own_rows]}"
            )
            return True

    return _SelectionValidator


def _make_cache_validator(golden: npt.NDArray[Any], rank_id: int, name: str, written_elements: int):
    """Gate a mutated cache on an EXACT pass-through plus a bounded write.

    The kernel rewrites only this step's rows, so all but ``written_elements`` of the cache must come
    back bit-identical -- which catches a stray scatter, a wrong block-table resolve or a clobbered
    alias precisely. The written rows themselves are allowed to differ, because their value passes
    through a norm the reference computes in fp32 and hardware computes in bf16 before an fp8
    quantization, so a code at a bucket boundary can legitimately land either side.

    Args:
        golden (npt.NDArray): The reference cache after this step's write.
        rank_id (int): This rank's index, for the message.
        name (str): Which cache, for the message.
        written_elements (int): Upper bound on elements this rank may have rewritten.

    Returns:
        type[CustomValidator]: The validator class.
    """
    reference_typed = np.asarray(golden)

    class _CacheValidator(CustomValidator):
        """Exact everywhere the kernel did not write; bounded where it did."""

        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            device = _as_typed(inference_output, reference_typed)
            differing = int(np.count_nonzero(np.asarray(device) != np.asarray(reference_typed)))
            passed = differing <= written_elements
            self._print_with_log(
                f"rank {rank_id}: {name} {'PASS' if passed else 'FAIL'} -- {differing} of "
                f"{reference_typed.size} elements differ, at most {written_elements} may "
                f"(this step's own rows)"
            )
            return passed

    return _CacheValidator


def _make_key_major_selection_validator(
    golden: npt.NDArray[Any], rank_id: int, index_topk: int, t_shard: int, token_group: int
):
    """Gate the selection's key-major twin with the token-major set gate.

    ``positions_km_out[p, t, i]`` is slot ``p * (index_topk / P_MAX) + i`` of query row ``t``, so
    transposing the leading two axes recovers ``[rows, index_topk]``.

    Args:
        golden (npt.NDArray): The reference ``[P_MAX, rows, index_topk // P_MAX]`` selection.
        rank_id (int): This rank's index, for the message.
        index_topk (int): Selection budget per query row.
        t_shard (int): Token slots per rank.
        token_group (int): Ranks sharing one token slice.

    Returns:
        type[CustomValidator]: The validator class.
    """
    reference_km = np.asarray(golden)
    rows = reference_km.shape[1]

    def token_major(km: npt.NDArray[Any]) -> npt.NDArray[Any]:
        return np.ascontiguousarray(km.transpose(1, 0, 2).reshape(rows, index_topk))

    inner = _make_selection_validator(token_major(reference_km), rank_id, index_topk, t_shard, token_group)

    class _KeyMajorSelectionValidator(CustomValidator):
        """Token-major set equality on the key-major publication."""

        def validate(self, inference_output: npt.NDArray[Any]) -> bool:
            return inner(self.logfile).validate(token_major(_as_typed(inference_output, reference_km)))

    return _KeyMajorSelectionValidator


def make_dsa_attention_layer_comparator(cfg: DsaAttentionLayerConfig):
    """Build the per-rank comparator for every output present on this specialization.

    Args:
        cfg (DsaAttentionLayerConfig): The sharding + shape point.

    Returns:
        Callable[[int, dict], dict]: A ``custom_comparator`` for ``run_test``.
    """

    def comparator(rank_id: int, golden: dict) -> dict:
        # Preserve the reference's key ORDER: the framework derives the NEFF's output names from this
        # mapping positionally against the kernel's returns, so reordering renames the outputs and
        # hands each validator another output's bytes. Replace values in place.
        gated = dict(golden)

        def gate(key: str, validator_factory):
            reference = np.asarray(golden[key])
            gated[key] = CustomValidatorWithOutputTensorData(
                validator=validator_factory(reference),
                output_ndarray=np.ndarray(reference.shape, dtype=reference.dtype),
            )

        gate("attn_out", lambda r: _make_attn_out_validator(r, rank_id, cfg.t_shard, cfg.token_group))
        gate(
            "gather_indices_out",
            lambda r: _make_selection_validator(r, rank_id, cfg.index_topk, cfg.t_shard, cfg.token_group),
        )
        if golden.get("positions_km_out") is not None:
            gate(
                "positions_km_out",
                lambda r: _make_key_major_selection_validator(r, rank_id, cfg.index_topk, cfg.t_shard, cfg.token_group),
            )
        # One CP rank writes num_seqs * spec packed rows; the others write nothing.
        gate(
            "kv_cache",
            lambda r: _make_cache_validator(r, rank_id, "kv_cache", cfg.num_seqs_local * cfg.spec * ROW_BYTES),
        )
        # Shared-indexer layers have no indexer cache argument or output.
        if golden.get("idx_k_cache") is not None:
            # One key-shard rank writes spec key rows; the others write nothing.
            gate(
                "idx_k_cache",
                lambda r: _make_cache_validator(r, rank_id, "idx_k_cache", cfg.spec * cfg.idx_head_dim),
            )
        return gated

    return comparator
