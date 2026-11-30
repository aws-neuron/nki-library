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

"""Host regressions for the HF half-split layout of GLM MLA RoPE fields."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_decode_attention_torch import (
    pack_kv_rows,
    unpack_kv_row,
)
from nkilib.models.glm53_trn2.giga_kernel.core.attention.mla_tkg.mla_proj_torch import _rope_hf_halfsplit

_ROPE_DIM = 64
_LATENT_DIM = 512


def _installed_hf_rope():
    modeling = pytest.importorskip("transformers.models.glm_moe_dsa.modeling_glm_moe_dsa")
    return modeling.apply_rotary_pos_emb_interleave


def _duplicated_tables(angles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the full-width cos/sin tensors accepted by the installed HF helper."""
    cos_half = angles.cos()
    sin_half = angles.sin()
    return torch.cat((cos_half, cos_half), dim=-1), torch.cat((sin_half, sin_half), dim=-1)


def _to_interleaved_output(x_halfsplit: torch.Tensor) -> torch.Tensor:
    """Reproduce the former NKI output packing from an HF half-split result."""
    half = x_halfsplit.shape[-1] // 2
    return torch.stack((x_halfsplit[..., :half], x_halfsplit[..., half:]), dim=-1).flatten(-2)


def _metrics(reference: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    reference_flat = reference.flatten().double()
    actual_flat = actual.flatten().double()
    cosine = F.cosine_similarity(reference_flat, actual_flat, dim=0).item()
    relative_l2 = ((reference_flat - actual_flat).norm() / reference_flat.norm()).item()
    return cosine, relative_l2


def test_mla_torch_rope_matches_installed_hf_halfsplit():
    """Multiple batches, heads, and tokens match HF exactly, including output ordering."""
    apply_rotary_pos_emb_interleave = _installed_hf_rope()
    torch.manual_seed(20260920)

    batches, heads, tokens = 2, 4, 3
    x = torch.randn(batches, heads, tokens, _ROPE_DIM)
    angles = torch.linspace(
        -1.3,
        2.1,
        batches * tokens * (_ROPE_DIM // 2),
        dtype=torch.float32,
    ).reshape(batches, tokens, _ROPE_DIM // 2)
    cos, sin = _duplicated_tables(angles)

    hf, _ = apply_rotary_pos_emb_interleave(x, x, cos, sin)
    actual = _rope_hf_halfsplit(
        x,
        cos[..., : _ROPE_DIM // 2].unsqueeze(1),
        sin[..., : _ROPE_DIM // 2].unsqueeze(1),
    )

    torch.testing.assert_close(actual, hf, rtol=0, atol=0)


def test_hf_halfsplit_cache_pack_and_attention_relationship():
    """Packing preserves layout; matching permutations cancel, but a mixed q/k layout does not."""
    apply_rotary_pos_emb_interleave = _installed_hf_rope()
    torch.manual_seed(20260920)

    tokens, heads, keys = 3, 4, 256
    raw_q = torch.randn(1, heads, tokens, _ROPE_DIM)
    raw_k = torch.randn(1, 1, keys, _ROPE_DIM)
    q_cos, q_sin = _duplicated_tables(torch.randn(1, tokens, _ROPE_DIM // 2) * 1.7)
    k_cos, k_sin = _duplicated_tables(torch.randn(1, keys, _ROPE_DIM // 2) * 1.7)

    q_hf, _ = apply_rotary_pos_emb_interleave(raw_q, raw_q, q_cos, q_sin)
    k_hf, _ = apply_rotary_pos_emb_interleave(raw_k, raw_k, k_cos, k_sin)
    q_hf = q_hf.squeeze(0).permute(1, 0, 2).contiguous()
    k_hf = k_hf[0, 0]
    q_interleaved = _to_interleaved_output(q_hf)
    k_interleaved = _to_interleaved_output(k_hf)

    latent = (torch.randn(keys, _LATENT_DIM) * 0.7).to(torch.bfloat16)
    rows_hf = torch.cat((k_hf.to(torch.bfloat16), latent), dim=-1)
    rows_interleaved = torch.cat((k_interleaved.to(torch.bfloat16), latent), dim=-1)

    packed_hf = pack_kv_rows(rows_hf, 1.0, _ROPE_DIM, _LATENT_DIM)
    packed_interleaved = pack_kv_rows(rows_interleaved, 1.0, _ROPE_DIM, _LATENT_DIM)
    unpacked_hf = torch.from_numpy(
        np.stack([unpack_kv_row(row.numpy(), 1.0, _ROPE_DIM, _LATENT_DIM) for row in packed_hf])
    )
    unpacked_interleaved = torch.from_numpy(
        np.stack([unpack_kv_row(row.numpy(), 1.0, _ROPE_DIM, _LATENT_DIM) for row in packed_interleaved])
    )

    torch.testing.assert_close(unpacked_hf[:, :_ROPE_DIM], rows_hf[:, :_ROPE_DIM].float(), rtol=0, atol=0)
    torch.testing.assert_close(
        unpacked_interleaved[:, :_ROPE_DIM],
        rows_interleaved[:, :_ROPE_DIM].float(),
        rtol=0,
        atol=0,
    )

    k_hf_cached = unpacked_hf[:, :_ROPE_DIM]
    k_interleaved_cached = unpacked_interleaved[:, :_ROPE_DIM]
    latent_cached = unpacked_hf[:, _ROPE_DIM:]
    score_scale = 0.35
    scores_hf = torch.einsum("thr,sr->ths", q_hf.float(), k_hf_cached) * score_scale
    scores_interleaved = torch.einsum("thr,sr->ths", q_interleaved.float(), k_interleaved_cached) * score_scale
    scores_mixed = torch.einsum("thr,sr->ths", q_hf.float(), k_interleaved_cached) * score_scale

    ctx_hf = torch.einsum("ths,sc->thc", scores_hf.softmax(-1), latent_cached)
    ctx_interleaved = torch.einsum("ths,sc->thc", scores_interleaved.softmax(-1), latent_cached)
    ctx_mixed = torch.einsum("ths,sc->thc", scores_mixed.softmax(-1), latent_cached)

    score_same_cos, score_same_rel_l2 = _metrics(scores_hf, scores_interleaved)
    score_mixed_cos, score_mixed_rel_l2 = _metrics(scores_hf, scores_mixed)
    ctx_same_cos, ctx_same_rel_l2 = _metrics(ctx_hf, ctx_interleaved)
    ctx_mixed_cos, ctx_mixed_rel_l2 = _metrics(ctx_hf, ctx_mixed)

    assert score_same_cos > 0.999999
    assert score_same_rel_l2 < 1e-5
    assert ctx_same_cos > 0.999999
    assert ctx_same_rel_l2 < 1e-5
    assert score_mixed_cos < 0.2
    assert score_mixed_rel_l2 > 1.0
    assert ctx_mixed_cos < 0.2
    assert ctx_mixed_rel_l2 > 1.0
