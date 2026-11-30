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
Torch reference for the GLM5.3 absorbed-MLA decode attention core.

Written to be read as a SPECIFICATION, in the same six steps the kernel performs:

    0. quantize + pack this step's new rows          -> pack_kv_rows
    1. scatter them into the paged cache             -> _scatter
    2. resolve each QUERY TOKEN's GLOBAL selection to local cache rows, dequantizing as we go
                                                     -> _gather_token_keys
    3. scores = scale * (q_absorbed . kv_latent + q_pe . k_pe)
    4. mask: keep a key iff key_pos <= this token's position
    5. softmax, then ctx = probs . kv_latent, and lse = max + log(sum)

It QUANTIZES exactly as the kernel does -- same clamp, same fp8 round, same per-tensor scale, same
packed byte order -- so the only remaining kernel-vs-oracle difference is fp32 accumulation order.
That is deliberate: a reference that skipped quantization would measure the quantization budget
instead of kernel bugs, and this kernel's dangerous failure modes (a gather index permutation, a
transpose parity swap) are exactly the ones that stay in range and survive a loose tolerance.
"""

import ml_dtypes
import numpy as np
import torch

from .kv_row_layout import LATENT_MAX, ROPE_BYTES, ROW_BYTES, latent_byte_offset


def mla_decode_attention_torch_ref(
    q_absorbed: torch.Tensor,  # [P_MAX, nC, T, Nh]      feature-major, W_UK already folded in
    q_pe: torch.Tensor,  # [P_MAX, T, Nh]          feature-major, RoPE'd
    kv_cache: torch.Tensor,  # [n_blocks, 1, block_size, ROW_BYTES] uint8, PACKED
    kv_row_new: torch.Tensor,  # [num_seqs, spec, R + C]  bf16, LOGICAL (unquantized)
    new_slot_mapping: torch.Tensor,  # [num_seqs, spec]  int32, flat local row, or < 0 to skip
    gather_indices: torch.Tensor,  # [num_seqs, spec, num_prior] int32, GLOBAL, per (seq, spec tok)
    block_table: torch.Tensor,  # [num_seqs, max_blocks] int32, LOCAL logical -> physical block
    positions: torch.Tensor,  # [T] int32, absolute position of each query token
    softmax_scale: float,
    kv_scale: float,
    spec: int,
    kv_lora_rank: int,
    cp_degree: int,
    cp_rank: int,
    pos_offset: torch.Tensor = None,
    # The same selection as gather_indices, already key-major; a pure layout, so it carries nothing new.
    positions_km=None,  # noqa: ARG001
    tok_start: int = 0,
    tok_count: int = -1,
    write_kv_cache: bool = True,
    ctx_out: torch.Tensor = None,
    lse_out: torch.Tensor = None,
    selection_carry=None,  # noqa: ARG001 -- reuses gather tables across a share group, same result
    ctx_pack: torch.Tensor = None,
    zero_engine=None,  # noqa: ARG001 -- engine choice only
) -> dict[str, torch.Tensor]:
    """
    One CP rank of absorbed-MLA decode. Returns ``ctx`` [T, Nh, C], ``lse`` [T, Nh], ``kv_cache``.

    Shapes use T = num_seqs * spec query tokens, C = kv_lora_rank, R = qk_rope_dim, Nh heads.

    Under a token window only rows ``[tok_start, tok_start + tok_count)`` of ``ctx``/``lse`` are
    computed; the others are ``ctx_out``/``lse_out``'s, or zero when those are not given. The whole step
    is still the key set, so a window's rows equal the whole-step rows.
    """
    if ctx_pack is not None:
        raise ValueError("the reference returns ctx, not the packed SBUF layout")
    p_max, n_c, tokens, heads = q_absorbed.shape
    c_dim = kv_lora_rank
    r_dim = kv_row_new.shape[2] - c_dim
    block_size = kv_cache.shape[2]
    out_dtype = q_absorbed.dtype

    # ---- queries: undo the feature-major partition tiling -> [T, Nh, feature] ---- #
    # Feature f lives at [f % P_MAX, f // P_MAX], so move the tile axis in front before flattening.
    q_abs = q_absorbed.permute(1, 0, 2, 3).reshape(n_c * p_max, tokens, heads)
    q_abs = q_abs[0:c_dim].permute(1, 2, 0).float()  # [T, Nh, C]
    q_rope = q_pe[0:r_dim].permute(1, 2, 0).float()  # [T, Nh, R]

    # ---- 0 + 1) quantize this step's rows, then scatter them, before any read ---- #
    packed_new = pack_kv_rows(kv_row_new.reshape(-1, r_dim + c_dim), kv_scale, r_dim, c_dim)
    # Nothing this step scores reads the rows it writes, so the gather sees the same cache either way.
    cache = _scatter(kv_cache, packed_new, new_slot_mapping) if write_kv_cache else kv_cache.clone()
    cache_rows = cache.reshape(-1, ROW_BYTES).cpu().numpy()

    # The kernel folds this shift into the resolve, which it documents as bit-identical to being handed
    # a pre-shifted selection -- so applying it here is the whole of the reference's obligation. A dead
    # slot stays -1: every validity test downstream reads it.
    if pos_offset is not None:
        shift = int(pos_offset.reshape(-1)[0])
        gather_indices = torch.where(gather_indices >= 0, gather_indices + shift, gather_indices)

    # ---- 2) per QUERY TOKEN: gather its OWN key set, dequantized ---- #
    # The selection is the reference's [B, S, topk], so every one of the T query tokens has its own
    # top-k row and therefore its own gathered key set.
    num_prior = gather_indices.shape[2]
    n_keys = num_prior + spec
    keys_t = torch.zeros((tokens, n_keys, r_dim + c_dim), dtype=torch.float32)
    key_pos_t = torch.full((tokens, n_keys), float(1 << 30), dtype=torch.float32)
    packed_new_np = packed_new.cpu().numpy()
    for t in range(tokens):
        s, j = divmod(t, spec)
        keys_t[t], key_pos_t[t] = _gather_token_keys(
            gather_indices[s, j],
            block_table[s],
            cache_rows,
            packed_new_np[s * spec : (s + 1) * spec],
            positions[s * spec : (s + 1) * spec],
            kv_scale,
            r_dim,
            c_dim,
            block_size,
            cp_degree,
            cp_rank,
            positions[t],
        )
    k_pe, kv_latent = keys_t[..., :r_dim], keys_t[..., r_dim:]

    # ---- 3) scores. The rope half is a separate contraction only because it was never absorbed. ---- #
    scores = softmax_scale * (
        torch.einsum("thc,tsc->ths", q_abs, kv_latent) + torch.einsum("thr,tsr->ths", q_rope, k_pe)
    )

    # ---- 4) mask: NON-STRICT, matching the kernel and the model ---- #
    # key_pos <= pos keeps a token's own row and its EARLIER speculative siblings, and drops later
    # ones. Non-resident and unselected slots carry position 2**30, so they always fail.
    keep = key_pos_t <= positions.float().unsqueeze(1)
    scores = scores.masked_fill(~keep.unsqueeze(1), float("-inf"))

    # ---- 5) softmax -> normalized context, plus the log-sum-exp for the CP combine ---- #
    row_max = scores.amax(dim=-1, keepdim=True)
    shifted = torch.exp(scores - row_max)
    row_sum = shifted.sum(dim=-1, keepdim=True)
    ctx = torch.einsum("ths,tsc->thc", shifted / row_sum, kv_latent)
    lse = (row_max.squeeze(-1) + torch.log(row_sum.squeeze(-1))).float()

    if tok_count < 0:
        tok_count = tokens - tok_start
    window = slice(tok_start, tok_start + tok_count)
    ctx_full = torch.zeros_like(ctx) if ctx_out is None else ctx_out.float().clone()
    lse_full = torch.zeros_like(lse) if lse_out is None else lse_out.float().clone()
    ctx_full[window] = ctx[window]
    lse_full[window] = lse[window]
    return {"ctx": ctx_full.to(out_dtype), "lse": lse_full, "kv_cache": cache}


def _gather_token_keys(
    sel: torch.Tensor,  # [num_prior] int32 GLOBAL positions, THIS query token's own top-k
    table: torch.Tensor,  # [max_blocks] int32 this sequence's LOCAL block table
    cache_rows: np.ndarray,  # [n_cache_rows, ROW_BYTES] uint8
    own_rows: np.ndarray,  # [spec, ROW_BYTES] uint8, this step's own packed rows
    own_pos: torch.Tensor,  # [spec] int32
    kv_scale: float,
    r_dim: int,
    c_dim: int,
    block_size: int,
    cp_degree: int,
    cp_rank: int,
    query_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Resolve one query token's selection to dequantized key vectors, plus each key's absolute position.

    A slot is UNUSABLE -- position 2**30 so the mask drops it -- when any of these holds, which is
    exactly the kernel's three-way validity test:
      * the selector left it empty                  (pos < 0)
      * another CP rank owns the block              (block % cp_degree != cp_rank)
      * the block is outside or unallocated in this rank's table
    """
    num_prior = sel.shape[0]
    spec = own_rows.shape[0]
    max_blocks = table.shape[0]
    n_rows = cache_rows.shape[0]

    keys = torch.zeros((num_prior + spec, r_dim + c_dim), dtype=torch.float32)
    pos_out = torch.full((num_prior + spec,), float(1 << 30), dtype=torch.float32)
    own_pos_set = {int(pos) for pos in own_pos}
    selected = {int(pos) for pos in sel if int(pos) >= 0}

    for k in range(num_prior):
        pos = int(sel[k])
        if pos < 0:
            continue
        if pos in own_pos_set:
            # Selected current rows come from own_rows below. Never read a cache row this same
            # invocation just published, and never count the selected position twice.
            continue
        block_g, intra = divmod(pos, block_size)
        if block_g % cp_degree != cp_rank:
            continue  # another rank holds this block
        block_l = block_g // cp_degree
        if block_l >= max_blocks:
            continue  # outside this rank's window
        block_id = int(table[block_l])
        if block_id < 0:
            continue  # unallocated
        row = block_id * block_size + intra
        if not (0 <= row < n_rows):
            continue
        keys[k] = torch.from_numpy(unpack_kv_row(cache_rows[row], kv_scale, r_dim, c_dim))
        pos_out[k] = float(pos)

    # This step's own rows, appended out of band rather than gathered -- so a sibling is never read
    # back through HBM from a row this same kernel just wrote. Read from the PACKED bytes, so an
    # appended key carries exactly the same quantization error as a gathered one.
    #
    # The residency test is the SAME one a gathered prior gets, and it is load-bearing rather than
    # tidy: the siblings are appended on every CP rank, so without it each is scored cp_degree times
    # and the CP combine -- which sums the ranks' weighted partials -- over-weights it by that factor.
    for i in range(spec):
        keys[num_prior + i] = torch.from_numpy(unpack_kv_row(own_rows[i], kv_scale, r_dim, c_dim))
        pos = int(own_pos[i])
        selected_here = pos in selected and pos <= int(query_pos)
        if selected_here and (pos // block_size) % cp_degree == cp_rank:
            pos_out[num_prior + i] = float(pos)
    return keys, pos_out


def _scatter(kv_cache: torch.Tensor, packed_new: torch.Tensor, new_slot_mapping: torch.Tensor) -> torch.Tensor:
    """Write the packed new rows into a copy of the cache. A negative slot skips its row."""
    cache = kv_cache.clone()
    flat = cache.reshape(-1, ROW_BYTES)
    slots = new_slot_mapping.reshape(-1).long()
    for i in range(slots.numel()):
        if 0 <= slots[i] < flat.shape[0]:
            flat[slots[i]] = packed_new[i]
    return cache


def pack_kv_rows(
    rows: torch.Tensor,
    kv_scale: float,
    r_dim: int,
    c_dim: int,
) -> torch.Tensor:
    """
    Quantize and pack logical bf16 rows into the cache's byte layout. Mirrors ``mla_decode_cache_write.quantize_new_rows``.

    Returns [n, ROW_BYTES] uint8: bf16 k_pe at bytes [0, ROPE_BYTES), then the fp8 latent in the
    permuted byte order of ``kv_row_layout.latent_byte_offset``.

    The latent is Trn2's float8_e4m3: sign bit 7, four-bit exponent with bias 7, three-bit mantissa,
    exponent 0 for signed zero/subnormals, exponent 15 for infinity/NaN, and finite encodings through
    0x77/0xF7 (``+/-240``). ``ml_dtypes.float8_e4m3`` is used when available; the fallback helper below
    implements the same round-to-nearest-even byte mapping exactly.

    The clamp precedes the cast so it cannot produce a non-finite overflow encoding, which would destroy
    a whole softmax row.

    Public because the test builder packs the initial cache with it -- the byte layout must live in
    exactly one place.
    """
    n = rows.shape[0]
    vals = rows.float().cpu().numpy()
    out = np.zeros((n, ROW_BYTES), dtype=np.uint8)

    rope = (vals[:, :r_dim] / kv_scale).astype(ml_dtypes.bfloat16)
    out[:, :ROPE_BYTES] = rope.view(np.uint8).reshape(n, r_dim * 2)

    lat = np.clip(vals[:, r_dim : r_dim + c_dim] / kv_scale, -LATENT_MAX, LATENT_MAX)
    out[:, _latent_byte_map(c_dim)] = _encode_fp8(lat)
    return torch.from_numpy(out)


def unpack_kv_row(
    row: np.ndarray,
    kv_scale: float,
    r_dim: int,
    c_dim: int,
) -> np.ndarray:
    """Dequantize one packed uint8 cache row to [r_dim + c_dim] fp32 logical values."""
    rope = row[:ROPE_BYTES].view(ml_dtypes.bfloat16).astype(np.float32) * kv_scale
    lat = _decode_fp8(row[_latent_byte_map(c_dim)]) * kv_scale
    return np.concatenate([rope, lat]).astype(np.float32)


def _latent_byte_map(c_dim: int) -> np.ndarray:
    """Byte offset of each latent dim, as an index array. Derived, never restated."""
    return np.array([latent_byte_offset(c) for c in range(c_dim)], dtype=np.int64)


def _encode_fp8(values: np.ndarray) -> np.ndarray:
    """Encode finite, pre-clamped fp32 values to float8_e4m3 bytes."""
    legacy_dtype = getattr(ml_dtypes, "float8_e4m3", None)
    if legacy_dtype is not None:
        return values.astype(legacy_dtype).view(np.uint8)
    return _encode_legacy_e4m3_fallback(values)


def _decode_fp8(encoded: np.ndarray) -> np.ndarray:
    """Decode float8_e4m3 bytes to fp32."""
    legacy_dtype = getattr(ml_dtypes, "float8_e4m3", None)
    if legacy_dtype is not None:
        return encoded.view(legacy_dtype).astype(np.float32)
    return _decode_legacy_e4m3_fallback(encoded)


def _encode_legacy_e4m3_fallback(values: np.ndarray) -> np.ndarray:
    """Exact finite legacy E4M3 RNE encoder for ml_dtypes versions without ``float8_e4m3``."""
    values = np.asarray(values, dtype=np.float32)
    magnitude = np.abs(values)
    sign = np.signbit(values).astype(np.uint8) << 7
    encoded = np.zeros(values.shape, dtype=np.uint8)

    subnormal = (magnitude > 0.0) & (magnitude < 2.0**-6)
    sub_mantissa = np.rint(magnitude * 2.0**9).astype(np.int32)
    encoded[subnormal] = np.minimum(sub_mantissa[subnormal], 8).astype(np.uint8)

    normal = magnitude >= 2.0**-6
    exponent = np.floor(np.log2(np.where(normal, magnitude, 1.0))).astype(np.int32)
    mantissa = np.rint((magnitude / np.exp2(exponent) - 1.0) * 8.0).astype(np.int32)
    carry = normal & (mantissa == 8)
    exponent[carry] += 1
    mantissa[carry] = 0
    encoded[normal] = (((exponent[normal] + 7) << 3) | mantissa[normal]).astype(np.uint8)
    return encoded | sign


def _decode_legacy_e4m3_fallback(encoded: np.ndarray) -> np.ndarray:
    """Exact legacy E4M3 decoder, including signed zero, subnormals, infinity, and NaN."""
    encoded = np.asarray(encoded, dtype=np.uint8)
    sign = np.where(encoded & 0x80, -1.0, 1.0).astype(np.float32)
    exponent = (encoded >> 3) & 0x0F
    mantissa = encoded & 0x07
    out = np.empty(encoded.shape, dtype=np.float32)

    zero_or_subnormal = exponent == 0
    out[zero_or_subnormal] = mantissa[zero_or_subnormal].astype(np.float32) * 2.0**-9
    normal = (exponent > 0) & (exponent < 15)
    out[normal] = (1.0 + mantissa[normal].astype(np.float32) / 8.0) * np.exp2(exponent[normal].astype(np.int32) - 7)
    special = exponent == 15
    out[special & (mantissa == 0)] = np.inf
    out[special & (mantissa != 0)] = np.nan
    return out * sign
