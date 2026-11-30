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
Shapes for the GLM5.3 DSA indexer kernels.

A kernel sees one sequence on one rank of its context-parallel group, so there is NO batch axis:
``num_tokens`` is that sequence's speculative tokens and ``num_keys`` the slice of its key cache the rank
holds.

As in the MLA projection kernels, **no shard degree is a parameter**. Each kernel reads its widths off
the operands it is handed, so the same kernel serves a sharded and an unsharded run.
"""

from dataclasses import dataclass

import nki.language as nl

from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil

P_MAX = 128
"""Partition-dim max."""

HEAD_SUM_BANK_COLS = 512
"""
fp32 columns of the one PSUM bank the score loop accumulates its key-major head sums into.

The head sum lands as ``[128 keys, T_q]`` per 128-key tile, so a bank holds ``512 // T_q`` tiles (64 at
``T_q = 8``, i.e. 8192 keys) and the loop evicts, masks and transposes once per such BLOCK rather than
once per 512-key chunk. See ``IndexerScoreShape.head_sum_block_tiles``.
"""

PARTITION_ALIGN = 32
"""
Granularity an SBUF partition range must start on.

SBUF is banked 32 partitions at a time, so an access whose partition range starts anywhere else is
rejected by the backend -- ``Expected 'dst' partition start in {0, 32, 64, 96}``. It bounds how the
score's ``(token, head)`` partition axis may be cut into per-token pieces.
"""

F_MAX = 512
"""Moving-free / PSUM-free max per bank, in fp32 elements. Also the keys of one score chunk: see
``IndexerScoreShape.key_chunk``."""

PSUM_BANKS = 8
"""PSUM banks available to one kernel."""

SNAKE_PARTITIONS = 16
"""
Partitions ``nisa.topk`` devotes to one logical row.

The instruction reads a 16-partition snake: element ``e`` of the row sits at partition ``e % 16``,
free column ``e // 16``. So a 128-partition tile carries 8 independent rows, and a kernel scoring
``num_tokens`` query tokens needs ``num_tokens * 16`` partitions.
"""

TOPK_MAX_N = 65536
"""
Exclusive upper bound on ``nisa.topk``'s ``n``.
"""

TOPK_SELECT_MAX_KEYS = 32768
"""
Widest ``nisa.topk`` the kernels issue on trn2: one over 49152 keys hung the next NEFF launch, and 32768
is the widest that has run. A wider shard selects in chunks of at most this many keys
(``indexer_topk_local_chunked``).
"""

MASK_BOUND = 1.0e30
"""
Magnitude of the key-residency mask and of the dropped-slot sentinel.

The mask ADDS ``-MASK_BOUND`` to a dropped key's score (and 0.0 to a kept one), and a dropped slot reads
back as exactly ``-MASK_BOUND``: bf16 shares fp32's exponent range, so the value is representable in
both and stays far from overflow.

Masking to ZERO would be wrong here, which is why a large negative value is used at all. ``relu`` makes each per-head
score non-negative, but ``weights_proj`` is unconstrained in sign, so a real ``index_score`` can be
negative -- and a zeroed slot would then outrank it.

The sentinel is finite on purpose. ``nisa.topk`` silently folds a true NaN to BFLOAT16_MIN, which would
leave a masked slot ranking ABOVE a legitimately negative score.
"""


@dataclass
class IndexerQProjShape(nl.NKIObject):
    """Extents for the column-sharded indexer query up-projection."""

    num_tokens: int
    """Query tokens this rank projects."""

    q_lora_rank: int
    """COMPLETE query latent width, shared with the MLA path's ``q_a`` output."""

    q_shard: int
    """This rank's slice of ``index_n_heads * index_head_dim``. Its width IS the shard."""

    dtype: nl.DType
    """Kernel compute dtype."""


@dataclass
class IndexerScoreShape(nl.NKIObject):
    """Extents for the indexer score kernel: k projection, RoPE, cache write, score, head reduce."""

    num_tokens: int
    """Query tokens: one sequence's speculative tokens."""

    num_heads: int
    """Indexer query heads. 32 in GLM5.3, and NOT sharded -- the head axis is reduced."""

    head_dim: int
    """Indexer head width. 128 in GLM5.3."""

    rope_dim: int
    """Rotated width, the LEADING slice of head_dim. 64 in GLM5.3, exactly half."""

    hidden: int
    """Model hidden width, the contraction of wk and weights_proj."""

    num_keys: int
    """Context positions THIS rank holds."""

    key_base: int
    """This rank's first global key position. Ownership is contiguous, so local i is key_base + i."""

    dtype: nl.DType
    """Kernel compute dtype."""

    @property
    def num_key_tiles(self) -> int:
        """Partition tiles the local key range spans."""
        return div_ceil(self.num_keys, P_MAX)

    @property
    def q_packed_dim(self) -> int:
        """Width of the complete query this kernel consumes: every head's head_dim concatenated."""
        return self.num_heads * self.head_dim

    @property
    def key_chunk(self) -> int:
        """
        Keys scored per iteration of the score loop: one PSUM bank of the fp32 score, 512 keys.

        The score's output lands with keys on the FREE axis, so a chunk is bounded by PSUM capacity
        rather than by the 128 partitions a key-major score would allow. A chunk spanning two banks is
        both slower and WRONG in this kernel, so keep the chunk within one bank and check accuracy, not
        just latency, before changing it.
        """
        return F_MAX

    @property
    def head_sum_block_tiles(self) -> int:
        """
        128-key tiles whose head sums share one PSUM bank, i.e. the eviction/mask/transpose granularity.

        ``HEAD_SUM_BANK_COLS // num_tokens`` tiles fit a bank; rounded down to whole score chunks so a
        block boundary is also a chunk boundary, and capped at the key range.
        """
        tiles_per_chunk = self.key_chunk // P_MAX
        fit = (HEAD_SUM_BANK_COLS // self.num_tokens) // tiles_per_chunk * tiles_per_chunk
        return max(tiles_per_chunk, min(fit, self.num_key_tiles))

    @property
    def head_sum_block_keys(self) -> int:
        """Keys per head-sum block. See ``head_sum_block_tiles``."""
        return self.head_sum_block_tiles * P_MAX

    @property
    def mask_cols(self) -> int:
        """Columns of the key-major residency mask: one ``num_tokens``-wide group per 128-key tile."""
        return self.num_key_tiles * self.num_tokens

    @property
    def tokens_per_group(self) -> int:
        """
        Query tokens whose heads together fill one score matmul's output partitions.

        The score matmul emits ``dst[(token, head), key]``, so a matmul could cover
        ``P_MAX / num_heads`` whole tokens. At GLM5.3's 32 heads that is 4, i.e. two matmuls cover all
        8 speculative tokens and the partition dim is fully used.

        Grouping is only taken when ``num_heads`` is a multiple of ``PARTITION_ALIGN``. Token ``i`` of
        a group owns partitions ``[i * num_heads, (i + 1) * num_heads)``, and an SBUF partition range
        must START at a multiple of 32 -- so for a ``num_heads`` that is not, the per-token operands
        the head sum needs (its weight column and its 0/1 selector block) are inexpressible. Falling
        back to one token per group is always legal, and costs only the small unit-test shapes: every
        production ``num_heads`` this kernel is built for is a multiple of 32.
        """
        return P_MAX // self.num_heads if self.num_heads % PARTITION_ALIGN == 0 else 1

    @property
    def num_token_groups(self) -> int:
        """Score matmuls per key chunk: the (token, head) axis split to fit ``P_MAX`` partitions."""
        return div_ceil(self.num_tokens, self.tokens_per_group)

    def group_tokens(self, group: int) -> int:
        """Tokens in token group ``group``. Only the last group can be short."""
        return min(self.tokens_per_group, self.num_tokens - group * self.tokens_per_group)

    def group_partitions(self, group: int) -> int:
        """Partitions token group ``group`` occupies, i.e. its ``(token, head)`` pair count."""
        return self.group_tokens(group) * self.num_heads


@dataclass
class IndexerTopkShape(nl.NKIObject):
    """Extents for a ``nisa.topk`` stage, local or merge."""

    num_tokens: int
    """Query tokens, one logical top-k row each."""

    num_candidates: int
    """Row width fed to nisa.topk: num_keys for the local stage, degree * topk for the merge."""

    topk: int
    """Selected count. 2048 in GLM5.3, an exact budget rather than a padded one."""

    dtype: nl.DType
    """Score dtype. nisa.topk requires bfloat16, which is asserted."""

    @property
    def snake_partitions(self) -> int:
        """Partitions the whole batch of rows occupies: 16 per row."""
        return self.num_tokens * SNAKE_PARTITIONS

    @property
    def snake_columns(self) -> int:
        """Free width one row's snake needs, i.e. ceil(num_candidates / 16)."""
        return div_ceil(self.num_candidates, SNAKE_PARTITIONS)


def get_indexer_q_proj_shape(q_resid: nl.NkiTensor, wq_b: nl.NkiTensor) -> IndexerQProjShape:
    """Derive the query up-projection extents. The column-shard degree is implied by wq_b's width."""

    shapes = IndexerQProjShape(
        num_tokens=q_resid.shape[0],
        q_lora_rank=q_resid.shape[1],
        q_shard=wq_b.shape[1],
        dtype=q_resid.dtype,
    )

    kernel_assert(
        shapes.num_tokens <= P_MAX,
        f"num_tokens={shapes.num_tokens} must be <= {P_MAX}, one token per partition",
    )
    kernel_assert(
        wq_b.shape[0] == shapes.q_lora_rank,
        f"wq_b.shape[0]={wq_b.shape[0]} must equal q_lora_rank={shapes.q_lora_rank}; the column "
        f"shard splits wq_b's OUTPUT, so its contraction stays whole",
    )
    kernel_assert(
        div_ceil(shapes.q_shard, F_MAX) <= PSUM_BANKS,
        f"q_shard={shapes.q_shard} needs {div_ceil(shapes.q_shard, F_MAX)} PSUM banks, only {PSUM_BANKS} exist",
    )
    return shapes


def get_indexer_score_shape(
    q: nl.NkiTensor,
    hidden_states: nl.NkiTensor,
    wk: nl.NkiTensor,
    weights_proj: nl.NkiTensor,
    k_cache: nl.NkiTensor,
    mask_add: nl.NkiTensor,
    num_heads: int,
    rope_dim: int,
    key_base: int,
) -> IndexerScoreShape:
    """Derive the score extents. num_heads cannot be recovered: q flattens head and head_dim."""

    head_dim = wk.shape[1]

    shapes = IndexerScoreShape(
        num_tokens=q.shape[0],
        num_heads=num_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        hidden=hidden_states.shape[1],
        num_keys=k_cache.shape[0],
        key_base=key_base,
        dtype=q.dtype,
    )

    kernel_assert(
        shapes.num_tokens <= P_MAX,
        f"num_tokens={shapes.num_tokens} must be <= {P_MAX}, one token per partition",
    )
    kernel_assert(
        shapes.num_keys % P_MAX == 0,
        f"num_keys={shapes.num_keys} must be a multiple of {P_MAX}: the head sum is tiled by 128 keys",
    )
    kernel_assert(
        tuple(mask_add.shape) == (P_MAX, shapes.mask_cols),
        f"mask_add is {tuple(mask_add.shape)}, expected ({P_MAX}, {shapes.mask_cols}) for "
        f"{shapes.num_keys} keys x {shapes.num_tokens} tokens",
    )
    kernel_assert(
        shapes.head_dim <= P_MAX,
        f"head_dim={shapes.head_dim} must be <= {P_MAX}, it is the score's contraction",
    )
    kernel_assert(
        shapes.num_heads <= P_MAX,
        f"num_heads={shapes.num_heads} must be <= {P_MAX}; the score matmul emits one partition per "
        f"(token, head) pair, so a single head's worth must fit the partition dim",
    )
    kernel_assert(
        q.shape[0] == shapes.num_tokens and q.shape[1] == shapes.q_packed_dim,
        f"q must be (num_tokens={shapes.num_tokens}, q_packed_dim={shapes.q_packed_dim}), got {q.shape}; "
        f"this kernel runs AFTER the all-to-all, so every head must be present",
    )
    kernel_assert(
        k_cache.shape[1] == shapes.head_dim,
        f"k_cache.shape[1]={k_cache.shape[1]} must equal head_dim={shapes.head_dim}",
    )
    kernel_assert(
        weights_proj.shape[0] == shapes.hidden and weights_proj.shape[1] == shapes.num_heads,
        f"weights_proj must be (hidden={shapes.hidden}, num_heads={shapes.num_heads}), got {weights_proj.shape}",
    )
    kernel_assert(
        wk.shape[0] == shapes.hidden,
        f"wk.shape[0]={wk.shape[0]} must equal hidden={shapes.hidden}; wk is REPLICATED, because a "
        f"column shard would split the axis its LayerNorm reduces over and the score contracts over",
    )
    # The rotated slice LEADS the head, which is the opposite of the MLA path's [nope | pe]. The
    # reference cats [q_rot, q_pass], so a kernel that assumed the MLA order would rotate the wrong 64.
    kernel_assert(
        0 < shapes.rope_dim <= shapes.head_dim,
        f"rope_dim={shapes.rope_dim} must be in (0, head_dim={shapes.head_dim}]",
    )
    kernel_assert(
        shapes.rope_dim % 2 == 0,
        f"rope_dim={shapes.rope_dim} must be even; interleaved RoPE pairs 2i with 2i+1",
    )
    kernel_assert(shapes.key_base >= 0, f"key_base={shapes.key_base} must be non-negative")
    return shapes


def get_indexer_topk_shape(scores: nl.NkiTensor, topk: int) -> IndexerTopkShape:
    """Derive a top-k stage's extents from its score row and the selected count."""

    shapes = IndexerTopkShape(
        num_tokens=scores.shape[0],
        num_candidates=scores.shape[1],
        topk=topk,
        dtype=scores.dtype,
    )

    # nisa.topk asserts all of these itself; restating them here turns a compiler-time assert deep in
    # the ISA into a kernel-entry message that names the operand.
    kernel_assert(
        shapes.dtype == nl.bfloat16,
        f"nisa.topk requires a bfloat16 source, got {shapes.dtype}. Note the reference ranks in fp32, "
        f"so the bf16 key is a real ~0.25% selection divergence, not a lossless choice",
    )
    kernel_assert(
        SNAKE_PARTITIONS <= shapes.num_candidates < TOPK_MAX_N,
        f"num_candidates={shapes.num_candidates} must be in [{SNAKE_PARTITIONS}, {TOPK_MAX_N}); the "
        f"upper bound is what forces a key-shard degree of at least 4 at a 131072 context",
    )
    kernel_assert(
        1 <= shapes.topk <= shapes.num_candidates,
        f"topk={shapes.topk} must be in [1, num_candidates={shapes.num_candidates}]",
    )
    kernel_assert(
        shapes.snake_partitions <= P_MAX,
        f"num_tokens={shapes.num_tokens} needs {shapes.snake_partitions} partitions at "
        f"{SNAKE_PARTITIONS} per row, over the {P_MAX} available; nisa.topk fits 8 rows per issue",
    )
    return shapes
