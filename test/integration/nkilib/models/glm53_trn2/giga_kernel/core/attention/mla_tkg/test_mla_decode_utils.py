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

"""Input builders for the GLM5.3 absorbed-MLA decode attention tests."""

import ml_dtypes
import numpy as np
import torch
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.kv_row_layout import (
    ROPE_BYTES,
    ROW_BYTES,
    latent_byte_offset,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    _decode_fp8,
    pack_kv_rows,
)

P_MAX = 128


def dequant_cache(
    packed: np.ndarray,
    kv_scale: float,
    r_dim: int,
    c_dim: int,
) -> np.ndarray:
    """
    Dequantize a packed uint8 cache to [rows, r_dim + c_dim] fp32 logical values.

    Bytewise comparison is not an option: a tolerance derived from a uint8 global range spans an fp8
    mantissa field, leaving the write path unchecked.
    """
    rows = np.ascontiguousarray(packed).reshape(-1, ROW_BYTES)
    rope = rows[:, :ROPE_BYTES].view(ml_dtypes.bfloat16).astype(np.float32) * kv_scale
    byte_of = np.array([latent_byte_offset(c) for c in range(c_dim)], dtype=np.int64)
    lat = _decode_fp8(np.ascontiguousarray(rows[:, byte_of])) * kv_scale
    return np.concatenate([rope, lat], axis=1)


def build_mla_decode(
    num_seqs: int,
    spec: int,
    num_heads: int,
    kv_lora_rank: int,
    qk_rope_dim: int,
    num_prior: int,
    block_size: int,
    local_rows_per_seq: int,
    global_context: int,
    cp_degree: int,
    cp_rank: int,
    dtype,
    kv_scale: float = 1.0,
    resident_fraction: float | None = None,
    seed: int = 42,
    prior_limit: int | None = None,
    current_in_selection: str | None = None,
) -> dict:
    """
    Build one decode step's inputs for a single CP rank.

    The selection is GLOBAL: ``gather_indices`` holds absolute positions over the whole
    ``global_context``, so only about ``1 / cp_degree`` of them land on this rank's blocks. The
    kernel is what discovers that.

    Args:
        resident_fraction: If given, force approximately this fraction of each token's selection onto
            blocks this rank owns, instead of drawing uniformly. Use 1.0 for an all-resident control
            arm (which must match a no-localization run bit for bit) and 0.0 for the degenerate case
            where a rank owns nothing and only the token's own appended row survives.
        prior_limit: If given, draw the selection from positions ``[0, prior_limit)`` only, as a
            short-context step does: with ``prior_limit < num_prior`` the selector cannot fill its
            slots and pads the rest with ``-1``. That is the EMPTY-slot path (the first ~2048 tokens
            of every sequence in production), which the full-context arms never exercise.
        current_in_selection: If given, plant THIS step's own positions into the selection, which is
            what the decode gigakernel's exact top-k selector does. See ``_plant_current_positions``. Leave
            None for a prior-only selection.
    """
    rng = np.random.default_rng(seed)
    np_dtype = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.float32

    tokens = num_seqs * spec
    kv_row = qk_rope_dim + kv_lora_rank
    n_c = kv_lora_rank // P_MAX
    local_blocks_per_seq = local_rows_per_seq // block_size
    num_blocks = num_seqs * local_blocks_per_seq

    # ---- queries, feature-major exactly as the front-fold leaves them in SBUF ---- #
    q_absorbed = np.zeros((P_MAX, n_c, tokens, num_heads), dtype=np_dtype)
    q_absorbed[:] = rng.normal(0.0, 0.5, q_absorbed.shape).astype(np_dtype)
    q_pe = np.zeros((P_MAX, tokens, num_heads), dtype=np_dtype)
    q_pe[0:qk_rope_dim] = rng.normal(0.0, 0.5, (qk_rope_dim, tokens, num_heads)).astype(np_dtype)

    # ---- this rank's paged latent cache, PACKED ---- #
    # Draw logical values, then quantize+pack with the kernel's own helper so the test never
    # duplicates the byte layout. A packed row is uint8: bf16 k_pe then fp8 latent, permuted.
    cache_logical = rng.normal(0.0, 1.0, (num_blocks * block_size, kv_row)).astype(np.float32)
    kv_cache = (
        pack_kv_rows(torch.from_numpy(cache_logical), kv_scale, qk_rope_dim, kv_lora_rank)
        .numpy()
        .reshape(num_blocks, 1, block_size, ROW_BYTES)
    )

    # Sequence s owns physical blocks [s * local_blocks_per_seq, (s+1) * local_blocks_per_seq), and
    # local logical block i of that sequence maps to global logical block i * cp_degree + cp_rank.
    block_table = np.arange(num_blocks, dtype=np.int32).reshape(num_seqs, local_blocks_per_seq)

    # ---- this step's new rows, positions, and destination slots ---- #
    # Each sequence sits at the same absolute position for reproducibility; token j of a sequence is
    # at base + j.
    # Put the new positions on the newest block THIS rank owns, and block-align them so all `spec`
    # siblings share that block. Otherwise, under round-robin ownership, the block holding the very
    # newest positions belongs to one rank in cp_degree and the cache-update path is a no-op on the
    # other seven -- which would leave the write untested rather than tested.
    last_block = (global_context // block_size) - 1
    owned_block = last_block - ((last_block - cp_rank) % cp_degree)
    base_pos = owned_block * block_size
    assert spec <= block_size, "spec siblings must fit one block for this builder's placement"

    new_positions = np.zeros((num_seqs, spec), dtype=np.int32)
    for s in range(num_seqs):
        new_positions[s] = np.arange(base_pos, base_pos + spec, dtype=np.int32)
    # LOGICAL, unquantized, and bf16 by contract: the kernel quantizes and packs these itself.
    kv_row_new = rng.normal(0.0, 1.0, (num_seqs, spec, kv_row)).astype(ml_dtypes.bfloat16)

    # Write the new rows into whichever of this rank's rows the owning block would hold. A new
    # position whose global block belongs to another rank has no home here, so its slot is negative
    # and the write is skipped -- the appended in-band copy still makes it visible this step.
    new_slot_mapping = np.full((num_seqs, spec), -1, dtype=np.int32)
    for s in range(num_seqs):
        for j in range(spec):
            pos = int(new_positions[s, j])
            block_g = pos // block_size
            if block_g % cp_degree != cp_rank:
                continue
            block_l = block_g // cp_degree
            if block_l >= local_blocks_per_seq:
                continue
            new_slot_mapping[s, j] = int(block_table[s, block_l]) * block_size + (pos % block_size)

    positions = np.zeros((tokens,), dtype=np.int32)
    for s in range(num_seqs):
        positions[s * spec : (s + 1) * spec] = new_positions[s]

    # ---- the GLOBAL selection: [num_seqs, spec, num_prior], the reference's own shape ---- #
    # One top-k row per (sequence, speculative token), which is what HF computes. Each token therefore
    # gathers its own key set.
    gather_indices = _draw_selection(
        rng,
        num_seqs,
        spec,
        num_prior,
        base_pos,
        block_size,
        cp_degree,
        cp_rank,
        local_blocks_per_seq,
        resident_fraction,
        prior_limit,
        current_in_selection,
    )

    return {
        "q_absorbed": q_absorbed,
        "q_pe": q_pe,
        "kv_cache.must_alias_input": kv_cache,
        "kv_row_new": kv_row_new,
        "new_slot_mapping": new_slot_mapping,
        "gather_indices": gather_indices,
        "block_table": block_table,
        "positions": positions,
        # GLM5.3 is qk_head_dim ** -0.5 with qk_head_dim = qk_nope + qk_rope = 192 + 64 = 256, i.e.
        # exactly 0.0625. There is NO yarn mscale factor: the shipped rope_type is "default", which
        # short-circuits the mscale path entirely. A DeepSeek-style ~0.1352 here would be a 2.16x bug.
        "softmax_scale": 256.0**-0.5,
        # Per-tensor latent dequant. 1.0 is a true no-op and is right for a layernorm-output latent,
        # which the float8_e4m3 cache covers without saturating.
        "kv_scale": kv_scale,
        "spec": spec,
        "kv_lora_rank": kv_lora_rank,
        "cp_degree": cp_degree,
        "cp_rank": cp_rank,
    }


def _draw_selection(
    rng,
    num_seqs: int,
    spec: int,
    num_prior: int,
    base_pos: int,
    block_size: int,
    cp_degree: int,
    cp_rank: int,
    local_blocks_per_seq: int,
    resident_fraction,
    prior_limit: int | None = None,
    current_in_selection: str | None = None,
) -> np.ndarray:
    """
    Draw each QUERY TOKEN's selected GLOBAL positions, shaped [num_seqs, spec, num_prior].

    Two properties the kernel depends on:

    * Positions are drawn WITHOUT REPLACEMENT. A duplicate would be gathered twice and its key would
      carry double weight in the softmax -- a silent accuracy bug rather than a crash.
    * Positions are strictly BELOW ``base_pos``, this step's first new position, UNLESS
      ``current_in_selection`` is set. An exact top-k selector may return this step's own positions,
      and then the kernel must supply them from SBUF instead of from the cache rows it just wrote. See
      ``_plant_current_positions``.
    """
    addressable = local_blocks_per_seq * cp_degree * block_size
    limit = min(base_pos, addressable)
    if prior_limit is not None:
        limit = min(limit, prior_limit)

    resident = np.array([p for p in range(limit) if (p // block_size) % cp_degree == cp_rank], dtype=np.int64)
    off_rank = np.array([p for p in range(limit) if (p // block_size) % cp_degree != cp_rank], dtype=np.int64)

    out = np.zeros((num_seqs * spec, num_prior), dtype=np.int32)
    for t in range(num_seqs * spec):
        if resident_fraction is None:
            chosen = rng.choice(limit, size=min(num_prior, limit), replace=False)
            if chosen.size < num_prior:
                # Short context: the selector has fewer candidates than slots and pads with -1.
                chosen = np.concatenate([chosen, np.full((num_prior - chosen.size,), -1, dtype=np.int64)])
                rng.shuffle(chosen)
            out[t] = chosen.astype(np.int32)
            continue
        n_res = min(int(round(num_prior * resident_fraction)), resident.size)
        n_off = num_prior - n_res
        picks = []
        if n_res > 0:
            picks.append(rng.choice(resident, size=n_res, replace=False))
        if n_off > 0:
            picks.append(rng.choice(off_rank, size=min(n_off, off_rank.size), replace=False))
        chosen = np.concatenate(picks) if picks else np.zeros((0,), dtype=np.int64)
        if chosen.size < num_prior:
            # Pad with an explicit "not selected" sentinel rather than repeating a real position.
            pad = np.full((num_prior - chosen.size,), -1, dtype=np.int64)
            chosen = np.concatenate([chosen, pad])
        rng.shuffle(chosen)
        out[t] = chosen.astype(np.int32)
    if current_in_selection is not None:
        _plant_current_positions(rng, out, num_seqs, spec, num_prior, base_pos, current_in_selection)
    return out.reshape(num_seqs, spec, num_prior)


def _plant_current_positions(
    rng,
    out: np.ndarray,
    num_seqs: int,
    spec: int,
    num_prior: int,
    base_pos: int,
    mode: str,
) -> None:
    """
    Overwrite slots of each token's top-k row with THIS step's own positions, in place.

    An exact top-k selector scores current keys alongside the priors, so a sibling competes for the
    same slots and only a SELECTED one may be attended -- ``causal AND owned`` becomes
    ``causal AND owned AND selected``, and only a selection containing current positions separates them.

    * ``causal``: own position plus all earlier siblings. The ordinary verification step.
    * ``mixed``: own position (must be attended exactly once, though the cache also holds that row),
      every OTHER earlier sibling (so some causal siblings are unselected), and one FUTURE sibling
      (selected but must stay masked). Gaps only start at ``j == 2``; below that the selected set
      already covers every causal sibling.

    Random slots, not leading ones: the slot index fixes which partition and key tile a sibling lands
    on, so fixed placement would exercise one tile of 16.
    """
    for t in range(num_seqs * spec):
        j = t % spec
        if mode == "causal":
            picks = list(range(base_pos, base_pos + j + 1))
        elif mode == "mixed":
            picks = [base_pos + j] + [base_pos + e for e in range(0, j, 2)]
            if j + 1 < spec:
                picks.append(base_pos + j + 1)
        else:
            raise ValueError(f"unknown current_in_selection {mode!r}")
        slots = rng.choice(num_prior, size=len(picks), replace=False)
        out[t, slots] = np.array(picks, dtype=np.int32)


def selection_key_major(gather_indices: np.ndarray, block: int = P_MAX) -> np.ndarray:
    """
    ``gather_indices`` [num_seqs, spec, num_prior] in the key-major layout ``mla_decode_attention`` takes
    as ``positions_km``: ``[num_seqs * P_MAX, spec * num_prior / P_MAX]`` with slot ``i * P_MAX + p`` of
    token ``j`` at ``[s * P_MAX + p, j * tiles + i]``, one ``[P_MAX, spec, tiles]`` block per sequence.
    """
    num_seqs, spec, num_prior = gather_indices.shape
    tiles = num_prior // block
    g = gather_indices.reshape(num_seqs, spec, tiles, block)
    return np.ascontiguousarray(g.transpose(0, 3, 1, 2).reshape(num_seqs * block, spec * tiles)).astype(np.int32)
