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

"""Golden test for the EAGLE3 draft decode kernel (GPT-OSS-120B draft head, LNC 1).

Compares ``eagle3_draft_decode_kernel`` with ``eagle3_draft_decode_torch_ref`` on every rank.
One call runs the whole draft step of a decode step: the ``fc`` fold of the target's three
padded aux hidden states, pass 0 over every token of the step, ``n_rec`` recurrent passes of
one token per sequence, the d2t map and the next pass's embedding ids on chip. The layer
shapes are the GPT-OSS-120B EAGLE3 draft head's: H 3072 padded / 2880 real, 8 q heads and 1
kv head per rank at TP 8, head_dim 64, intermediate 2880 -> 360 per rank, tokens replicated
across TP. The embedding shards the 201088-entry target vocabulary over the 8 TP ranks.

Cases:

- ``fp8_dp2``: TP 8 x lm_head DP 2 (16 ranks), B_attn 8, S_tkg 4, n_rec 2, packed fp8 KV with
  scales, the 64000-entry draft vocabulary sharded over all 16 ranks with a d2t map, bonus
  ids. The padding columns of the aux hidden states hold inf and NaN, which the fc norm must
  drop. These are the serving layer shapes, but with lm_head DP 2 the tail scores 16 rows per
  pass; serving runs lm_head DP 16 (128 rows, 500 vocabulary columns per rank), which no case
  here covers.
- ``full_vocab``: TP 8 without lm_head DP, B_attn 16, S_tkg 4, n_rec 2, bf16 KV, no bonus ids,
  and the 201088-entry vocabulary with an identity d2t. Its 25136-column shard is wider than
  one max8 call, so the chunked argmax runs.
- ``B1_S9``: TP 8, B_attn 1, S_tkg 9 (a token count that is not a multiple of TP), n_rec 1,
  bf16 KV, which takes the non-swapped QK attention path. It uses epsilon 1.0 (0.9375 in the
  norms that divide by the padded width), large enough that a kernel that left it out of the
  input norms fails the cache gate. At the model's 1e-5 no gate can see the epsilon.

Every slot the step writes starts out holding a large constant. A recurrent pass that read
such a slot before the earlier pass wrote it would attend to the constant, and the cache
check catches a write to a wrong slot.

The gates are the draft ids (and bonus-first stacked ids) on every rank, and per-token
cosine >= 0.99 and relative L2 <= 0.10 on the K and V cache rows, after a check that every
cache element is finite. A draft id must equal the reference's, except at a reference
near-tie: the kernel computes in bf16 and the reference in fp32, and with tens of thousands of
candidates per row a top-2 gap below the bf16 resolution of the logits is common. An id whose
reference logit is within ``_TIE_REL`` (relative) of the maximum is accepted. A sequence that
takes such an id is not checked after that pass, because its later passes start from a
different token. For the same reason the cache rows a sequence writes after a pass with a
reference near-tie are not checked.
"""

from dataclasses import dataclass

import ml_dtypes
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.models.gpt_oss.draft_giga_kernel.experimental.gpt_oss.draft_decode_layer import (
    eagle3_draft_decode_kernel,
)
from nkilib_src.nkilib.models.gpt_oss.draft_giga_kernel.experimental.gpt_oss.draft_decode_layer_torch import (
    eagle3_draft_decode_torch_ref,
)

from test.utils.common_dataclasses import (
    CompilerArgs,
    CustomValidator,
    CustomValidatorWithOutputTensorData,
    InferenceArgs,
    Platforms,
)
from test.utils.pytest_test_metadata import pytest_marks, pytest_test_metadata
from test.utils.test_orchestrator import Orchestrator
from test.utils.unit_test_collective_framework import CollectiveUnitTestFramework

# ── model shapes ─────────────────────────────────────────────────────────────
_TP = 8
_H = 3072
_H_ACTUAL = 2880
_H3 = 3 * _H
_Q_HEADS = 64 // _TP
_KV_HEADS = 8 // _TP
_D_HEAD = 64
_I_LOCAL = 2880 // _TP
_I_QKV = _D_HEAD * (_Q_HEADS + 2 * _KV_HEADS)
_FC_LOCAL = _H // _TP

# The target vocabulary shards over the embedding (TP) group.
_VOCAB = 201088
_VOCAB_LOCAL = _VOCAB // _TP
_DRAFT_VOCAB = 64000

# The aux hidden states arrive in the target's padded layout: each of _PAD_GROUPS groups of
# a 3072 chunk holds 360 real columns, then 24 padding columns.
_PAD_GROUPS = 8

_BLOCK_LEN = 128
_N_ACTIVE_BLOCKS = 16
_K_SCALE = 0.5
_V_SCALE = 0.5
# Stored value of every slot the step writes, before the step.
_STALE_KV = 8.0
_ROPE_THETA = 10000.0

_EPS = 1e-5

_COS_MIN = 0.99
_REL_L2_MAX = 0.10
# Near-tie tolerance of the draft-id gate, relative to the reference's maximum logit. On the
# nki CPU simulator, after three chained bf16 passes over fp8 caches, the kernel's ids sat up
# to 0.6 % (relative) below the fp32 reference's maximum logit; the tolerance is 2.5x that.
_TIE_REL = 2.0**-6
_TIE_TOPK = 8
_TIE_KEY = "_ref_tail_topk"
_SLOTS_KEY = "_ref_rec_slots"

_NP_DTYPE = ml_dtypes.bfloat16
_FP8_DTYPE = ml_dtypes.float8_e4m3fn
_SEED = 4242


@dataclass(frozen=True)
class _Case:
    """One draft step configuration."""

    name: str
    dp: int  # lm_head data-parallel replicas of the TP group
    B_attn: int
    S_tkg: int
    n_rec: int
    draft_vocab: int  # the lm_head vocabulary; the full target vocabulary uses an identity d2t
    kv_fp8: bool  # packed fp8 KV with scales, else bf16 KV
    bonus: bool
    eps: float = _EPS
    nonfinite_aux_padding: bool = False

    @property
    def ranks(self) -> int:
        return _TP * self.dp

    @property
    def T0(self) -> int:
        return self.B_attn * self.S_tkg

    @property
    def n_blocks(self) -> int:
        return self.B_attn * _N_ACTIVE_BLOCKS

    @property
    def v_local(self) -> int:
        return self.draft_vocab // self.ranks

    @property
    def softmax_scale(self) -> float:
        # The fp8 caches store K * k_scale, so 1 / k_scale folds into the softmax scale.
        return (1.0 / _D_HEAD**0.5) / (_K_SCALE if self.kv_fp8 else 1.0)

    @property
    def output_keys(self) -> list:
        return ["drafts"] + (["stacked"] if self.bonus else []) + ["K_cache", "V_cache"]


_CASES = (
    _Case(
        "fp8_dp2",
        dp=2,
        B_attn=8,
        S_tkg=4,
        n_rec=2,
        draft_vocab=_DRAFT_VOCAB,
        kv_fp8=True,
        bonus=True,
        nonfinite_aux_padding=True,
    ),
    _Case("full_vocab", dp=1, B_attn=16, S_tkg=4, n_rec=2, draft_vocab=_VOCAB, kv_fp8=False, bonus=False),
    _Case(
        "B1_S9",
        dp=1,
        B_attn=1,
        S_tkg=9,
        n_rec=1,
        draft_vocab=_DRAFT_VOCAB,
        kv_fp8=False,
        bonus=True,
        eps=1.0,
    ),
)
# The input generator and the reference are module-level functions that the harness calls
# itself, so the parametrized case reaches them through module state; see _set_case.
_CASE = _CASES[0]


def _set_case(case: _Case) -> None:
    global _CASE
    _CASE = case


def _bf16(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.to(torch.float32).numpy().astype(_NP_DTYPE))


def _f32(a) -> torch.Tensor:
    """A numpy array of any dtype (bf16, fp8 included) as an fp32 torch tensor."""
    return torch.from_numpy(np.asarray(a).astype(np.float32))


def _randn(seed: int, *shape, scale: float = 1.0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * scale


def _real_cols_mask() -> np.ndarray:
    """``[3H]`` uint8, 1 on a real column of the three aux chunks in the target layout."""
    group = _H // _PAD_GROUPS
    col = np.arange(group)
    return np.tile((col < _H_ACTUAL // _PAD_GROUPS).astype(np.uint8), 3 * _PAD_GROUPS)


def _zero_pad_cols(t: torch.Tensor) -> torch.Tensor:
    """Zero the draft's own (tail) padding columns of a hidden-last-axis tensor."""
    t = t.clone()
    t[..., _H_ACTUAL:] = 0.0
    return t


def _tp_weights(tp_rank: int) -> dict:
    """This TP rank's weight shards, bf16. Every DP replica holds the same copy."""
    s = _SEED + 100 * tp_rank
    fc = _randn(s + 1, _H3, _FC_LOCAL, scale=0.02)
    fc[torch.from_numpy(_real_cols_mask()) == 0] = 0.0
    # The fc output columns at the draft's padding positions are zero, so the residual
    # stream's padding stays zero.
    out_cols = torch.arange(tp_rank * _FC_LOCAL, (tp_rank + 1) * _FC_LOCAL)
    fc[:, out_cols >= _H_ACTUAL] = 0.0
    return {
        "fc_weight": _bf16(fc),
        "W_qkv": _bf16(_randn(s + 2, 2 * _H, _I_QKV, scale=0.01)),
        "W_out": _bf16(_zero_pad_cols(_randn(s + 3, _Q_HEADS * _D_HEAD, _H, scale=0.05))),
        "gate_proj_weight": _bf16(_randn(s + 4, _H, _I_LOCAL, scale=0.05)),
        "up_proj_weight": _bf16(_randn(s + 5, _H, _I_LOCAL, scale=0.05)),
        "down_proj_weight": _bf16(_zero_pad_cols(_randn(s + 6, _I_LOCAL, _H, scale=0.05))),
        "embed_weight": _bf16(_zero_pad_cols(_randn(s + 7, _VOCAB_LOCAL, _H, scale=0.05))),
    }


def _lm_head(rank: int) -> np.ndarray:
    """``[H, V_local]`` lm_head shard of global rank ``rank``, padded rows zero."""
    w = _randn(_SEED + 5000 + rank, _H, _CASE.v_local, scale=0.05)
    w[_H_ACTUAL:] = 0.0
    return _bf16(w)


def _shared() -> dict:
    """The gammas, the fc norm mask and the d2t table, the same on every rank."""
    mask = _real_cols_mask()
    rng = np.random.default_rng(_SEED)
    if _CASE.draft_vocab == _VOCAB:
        d2t = np.arange(_VOCAB, dtype=np.int32)
    else:
        # Draft id -> target id, increasing, spread over every embedding shard.
        d2t = np.sort(rng.choice(_VOCAB, size=_CASE.draft_vocab, replace=False)).astype(np.int32)
    return {
        "fc_norm_weight": _bf16(_randn(_SEED + 11, 1, _H3) * torch.from_numpy(mask.astype(np.float32))),
        "fc_norm_mask": np.ascontiguousarray(mask.reshape(1, _H3)),
        "post_attn_layernorm_weight": _bf16(_zero_pad_cols(_randn(_SEED + 12, 1, _H))),
        "input_norm_weight": _bf16(_zero_pad_cols(_randn(_SEED + 13, 1, _H))),
        "hidden_norm_weight": _bf16(_zero_pad_cols(_randn(_SEED + 14, 1, _H))),
        "final_norm_weight": _bf16(_zero_pad_cols(_randn(_SEED + 15, 1, _H))),
        "d2t_table": d2t,
    }


def _rope(pos: np.ndarray) -> tuple:
    """``(cos, sin)`` ``[half_d, *pos.shape]`` for positions ``pos``."""
    inv_freq = 1.0 / (_ROPE_THETA ** (np.arange(0, _D_HEAD, 2, dtype=np.float64) / _D_HEAD))
    ang = inv_freq.reshape((-1,) + (1,) * pos.ndim) * pos[None]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def _replica(d: int) -> dict:
    """The per-replica step inputs: aux states, ids, accepted rows and the cache layout.

    Each sequence owns its blocks and has a random prior length. Pass 0 writes positions
    ``prior + s``; the tail samples row ``a`` (the accepted count) of each sequence, and
    recurrent pass k writes position ``prior + a + k``, as serving computes them.
    """
    c = _CASE
    B, S, n_rec = c.B_attn, c.S_tkg, c.n_rec
    rng = np.random.default_rng(_SEED + 31 * (d + 1))
    blocks = rng.permutation(c.n_blocks).reshape(B, _N_ACTIVE_BLOCKS).astype(np.int32)
    ctx = _N_ACTIVE_BLOCKS * _BLOCK_LEN
    prior = rng.integers(0, ctx - S - n_rec + 1, size=(B,))
    accepted = rng.integers(0, S, size=(B,))
    pos0 = prior[:, None] + np.arange(S)[None, :]
    pos_r = (prior + accepted)[None, :] + np.arange(1, n_rec + 1)[:, None]  # [n_rec, B]

    def slot(p, b_idx):
        return blocks[b_idx, p // _BLOCK_LEN] * _BLOCK_LEN + p % _BLOCK_LEN

    slots0 = slot(pos0, np.arange(B)[:, None])
    slots_r = slot(pos_r, np.arange(B)[None, :])
    cos0, sin0 = _rope(pos0.astype(np.float64))  # [half_d, B, S]
    cos_r, sin_r = _rope(pos_r.astype(np.float64))  # [half_d, n_rec, B]
    causal = np.triu(np.ones((S, S), dtype=np.uint8))

    aux = _randn(_SEED + 700 + d, c.T0, _H3)
    pad = torch.from_numpy(_real_cols_mask()) == 0
    if c.nonfinite_aux_padding:
        # What the target's padding columns can hold in serving. A mask multiply would keep it.
        aux[0::2, pad] = float("nan")
        aux[1::2, pad] = float("inf")
    else:
        # Finite, non-zero padding: the fc norm must still drop it.
        aux[:, pad] = 3.0
    return {
        "aux0": _bf16(aux),
        "input_ids0": rng.integers(0, _VOCAB, size=(c.T0,)).astype(np.int32),
        "tail_row_idx": (np.arange(B) * S + accepted).astype(np.int32),
        "bonus_ids": rng.integers(0, _VOCAB, size=(B,)).astype(np.int32),
        "active_blocks_table": blocks,
        "cos0": _bf16(torch.from_numpy(cos0)),
        "sin0": _bf16(torch.from_numpy(sin0)),
        "attention_mask0": np.ascontiguousarray(np.broadcast_to(causal.reshape(S, 1, 1, S), (S, B, _Q_HEADS, S))),
        "kv_cache_update_idx0": slots0.astype(np.uint32),
        "pos_ids0": pos0.astype(np.float32),
        "cos_r": _bf16(torch.from_numpy(np.ascontiguousarray(cos_r.transpose(1, 0, 2))[..., None])),
        "sin_r": _bf16(torch.from_numpy(np.ascontiguousarray(sin_r.transpose(1, 0, 2))[..., None])),
        "attention_mask_r": np.ones((1, B, _Q_HEADS, 1), dtype=np.uint8),
        "kv_cache_update_idx_r": slots_r.reshape(n_rec, B, 1).astype(np.uint32),
        "pos_ids_r": pos_r.reshape(n_rec, B, 1).astype(np.float32),
        "written_slots": np.unique(np.concatenate([slots0.reshape(-1), slots_r.reshape(-1)])),
    }


def _caches(rank: int, written_slots: np.ndarray) -> tuple:
    """This rank's ``(K_cache, V_cache)``, stored values. The slots the step writes hold _STALE_KV.

    Packed fp8: K is ``[blocks, kv_heads, block_len / 2, d_head, 2]`` (token pairs on the last
    axis) and V ``[blocks, kv_heads, block_len, d_head]``. bf16: both are
    ``[blocks, kv_heads, block_len, d_head]``.
    """
    n_slots = _CASE.n_blocks * _BLOCK_LEN
    k = _randn(_SEED + 9000 + rank, n_slots, _D_HEAD, scale=0.4)
    v = _randn(_SEED + 9500 + rank, n_slots, _D_HEAD, scale=0.4)
    k[torch.from_numpy(written_slots.astype(np.int64))] = _STALE_KV
    v[torch.from_numpy(written_slots.astype(np.int64))] = _STALE_KV
    v = v.reshape(_CASE.n_blocks, _KV_HEADS, _BLOCK_LEN, _D_HEAD)
    if not _CASE.kv_fp8:
        k = k.reshape(_CASE.n_blocks, _KV_HEADS, _BLOCK_LEN, _D_HEAD)
        return _bf16(k), _bf16(v)
    k = k.reshape(_CASE.n_blocks, _KV_HEADS, _BLOCK_LEN // 2, 2, _D_HEAD).permute(0, 1, 2, 4, 3)
    to_fp8 = lambda t: np.ascontiguousarray(t.contiguous().numpy().astype(_FP8_DTYPE))  # noqa: E731
    return to_fp8(k), to_fp8(v)


def _tp_mesh() -> tuple:
    return tuple(tuple(range(d * _TP, (d + 1) * _TP)) for d in range(_CASE.dp))


def create_inputs(rank_id: int) -> dict:
    """Every argument the kernel takes, for one rank, as numpy arrays (bf16 and fp8 via ml_dtypes)."""
    c = _CASE
    tp_rank, dp_rank = rank_id % _TP, rank_id // _TP
    w = _tp_weights(tp_rank)
    sh = _shared()
    rep = _replica(dp_rank)
    K, V = _caches(rank_id, rep["written_slots"])
    lo = tp_rank * _VOCAB_LOCAL
    return {
        "aux0": rep["aux0"],
        "fc_weight": w["fc_weight"],
        "fc_norm_weight": sh["fc_norm_weight"],
        "fc_norm_mask": sh["fc_norm_mask"],
        "input_ids0": rep["input_ids0"],
        "embed_weight": w["embed_weight"],
        "vocab_bounds": np.array([lo, lo + _VOCAB_LOCAL], dtype=np.int32),
        "input_norm_weight": sh["input_norm_weight"],
        "hidden_norm_weight": sh["hidden_norm_weight"],
        "W_qkv": w["W_qkv"],
        "W_out": w["W_out"],
        "K_cache.must_alias_input": K,
        "V_cache.must_alias_input": V,
        "active_blocks_table": rep["active_blocks_table"],
        "cos0": rep["cos0"],
        "sin0": rep["sin0"],
        "attention_mask0": rep["attention_mask0"],
        "kv_cache_update_idx0": rep["kv_cache_update_idx0"],
        "pos_ids0": rep["pos_ids0"],
        "cos_r": rep["cos_r"],
        "sin_r": rep["sin_r"],
        "attention_mask_r": rep["attention_mask_r"],
        "kv_cache_update_idx_r": rep["kv_cache_update_idx_r"],
        "pos_ids_r": rep["pos_ids_r"],
        "post_attn_layernorm_weight": sh["post_attn_layernorm_weight"],
        "gate_proj_weight": w["gate_proj_weight"],
        "up_proj_weight": w["up_proj_weight"],
        "down_proj_weight": w["down_proj_weight"],
        "final_norm_weight": sh["final_norm_weight"],
        "lm_head_weight": _lm_head(rank_id),
        "tail_row_idx": rep["tail_row_idx"],
        "d2t_table": sh["d2t_table"],
        "dp_row_offset": np.array([dp_rank * c.B_attn], dtype=np.int32),
        "tp_replica_ranks": _tp_mesh(),
        "embed_replica_ranks": _tp_mesh(),
        "lm_head_replica_ranks": (tuple(range(c.ranks)),),
        "lm_head_dp_replica_ranks": tuple(tuple(t + d * _TP for d in range(c.dp)) for t in range(_TP))
        if c.dp > 1
        else (),
        "eps": c.eps,
        "hidden_actual": _H_ACTUAL,
        "softmax_scale": c.softmax_scale,
        "k_scale": np.full((1, 1), _K_SCALE, dtype=np.float32) if c.kv_fp8 else None,
        "v_scale": np.full((1, 1), _V_SCALE, dtype=np.float32) if c.kv_fp8 else None,
        "bonus_ids": rep["bonus_ids"] if c.bonus else None,
    }


def draft_torch_ref(
    *,
    # The harness checks that this signature names every kernel parameter.
    aux0,
    fc_weight,
    fc_norm_weight,
    fc_norm_mask,
    input_ids0,
    embed_weight,
    vocab_bounds,
    input_norm_weight,
    hidden_norm_weight,
    W_qkv,
    W_out,
    K_cache,
    V_cache,
    active_blocks_table,
    cos0,
    sin0,
    attention_mask0,
    kv_cache_update_idx0,
    pos_ids0,
    cos_r,
    sin_r,
    attention_mask_r,
    kv_cache_update_idx_r,
    pos_ids_r,
    post_attn_layernorm_weight,
    gate_proj_weight,
    up_proj_weight,
    down_proj_weight,
    final_norm_weight,
    lm_head_weight,
    tail_row_idx,
    d2t_table,
    dp_row_offset,
    tp_replica_ranks,
    embed_replica_ranks,
    lm_head_replica_ranks,
    lm_head_dp_replica_ranks,
    eps,
    hidden_actual,
    softmax_scale,
    k_scale=None,
    v_scale=None,
    bonus_ids=None,
) -> dict:
    """Per-rank golden.

    The reference needs every rank's shards and every replica's inputs, and the harness
    hands it only this rank's, so it rebuilds them from the seeds. This rank comes from its
    own inputs: ``vocab_bounds`` gives the TP rank and ``dp_row_offset`` the DP rank. The
    rebuilt inputs of this rank must equal the ones passed in, which catches a drift
    between ``create_inputs`` and this function.
    """
    c = _CASE
    tp_rank = int(np.asarray(vocab_bounds).reshape(-1)[0]) // _VOCAB_LOCAL
    dp_rank = int(np.asarray(dp_row_offset).reshape(-1)[0]) // c.B_attn
    rank = dp_rank * _TP + tp_rank
    mine = create_inputs(rank)
    for name, given in (("aux0", aux0), ("K_cache", K_cache), ("lm_head_weight", lm_head_weight)):
        rebuilt = mine[name if name != "K_cache" else "K_cache.must_alias_input"]
        assert np.array_equal(np.asarray(given).view(np.uint8), np.asarray(rebuilt).view(np.uint8)), (
            f"{name} of rank {rank} differs from create_inputs: the reference and the inputs drifted apart"
        )

    w = [_tp_weights(r) for r in range(_TP)]
    replicas = []
    for d in range(c.dp):
        rep = _replica(d)
        kv = [_caches(d * _TP + r, rep["written_slots"]) for r in range(_TP)]
        replicas.append(
            {
                "aux0": _f32(rep["aux0"]),
                "input_ids0": torch.from_numpy(rep["input_ids0"]),
                "tail_row_idx": torch.from_numpy(rep["tail_row_idx"]),
                "bonus_ids": torch.from_numpy(rep["bonus_ids"]) if bonus_ids is not None else None,
                "active_blocks_table": torch.from_numpy(rep["active_blocks_table"]),
                "cos0": _f32(rep["cos0"]),
                "sin0": _f32(rep["sin0"]),
                "attention_mask0": torch.from_numpy(rep["attention_mask0"]),
                "kv_cache_update_idx0": torch.from_numpy(rep["kv_cache_update_idx0"].astype(np.int64)),
                "pos_ids0": torch.from_numpy(rep["pos_ids0"]),
                "cos_r": _f32(rep["cos_r"]),
                "sin_r": _f32(rep["sin_r"]),
                "attention_mask_r": torch.from_numpy(rep["attention_mask_r"]),
                "kv_cache_update_idx_r": torch.from_numpy(rep["kv_cache_update_idx_r"].astype(np.int64)),
                "pos_ids_r": torch.from_numpy(rep["pos_ids_r"]),
                "K_cache_ranks": [_f32(k) for k, _ in kv],
                "V_cache_ranks": [_f32(v) for _, v in kv],
            }
        )
    golden = eagle3_draft_decode_torch_ref(
        rank=rank,
        replicas=replicas,
        fc_weight_ranks=[_f32(x["fc_weight"]) for x in w],
        W_qkv_ranks=[_f32(x["W_qkv"]) for x in w],
        W_out_ranks=[_f32(x["W_out"]) for x in w],
        gate_proj_ranks=[_f32(x["gate_proj_weight"]) for x in w],
        up_proj_ranks=[_f32(x["up_proj_weight"]) for x in w],
        down_proj_ranks=[_f32(x["down_proj_weight"]) for x in w],
        embed_weight_ranks=[torch.from_numpy(x["embed_weight"].astype(np.float32)).to(torch.bfloat16) for x in w],
        vocab_bounds_ranks=[(r * _VOCAB_LOCAL, (r + 1) * _VOCAB_LOCAL) for r in range(_TP)],
        lm_head_ranks=[torch.from_numpy(_lm_head(r).astype(np.float32)).to(torch.bfloat16) for r in range(c.ranks)],
        fc_norm_weight=_f32(fc_norm_weight),
        fc_norm_mask=torch.from_numpy(np.asarray(fc_norm_mask)),
        post_attn_layernorm_weight=_f32(post_attn_layernorm_weight),
        input_norm_weight=_f32(input_norm_weight),
        hidden_norm_weight=_f32(hidden_norm_weight),
        final_norm_weight=_f32(final_norm_weight),
        d2t_table=torch.from_numpy(np.asarray(d2t_table).astype(np.int64)),
        eps=eps,
        hidden_actual=hidden_actual,
        softmax_scale=softmax_scale,
        kv_store_dtype=torch.float8_e4m3fn if c.kv_fp8 else torch.bfloat16,
        k_scale=_f32(k_scale) if k_scale is not None else None,
        v_scale=_f32(v_scale) if v_scale is not None else None,
    )
    # Keep the reference's top-k per pass and row (from the tail logits, which the kernel
    # does not return), its ids mapped to the target vocabulary as the kernel's drafts are,
    # and the slots the recurrent passes write. The comparator removes both keys before the
    # outputs are named.
    top_vals, top_ids = torch.topk(golden.pop("logits_full"), _TIE_TOPK, dim=-1)
    d2t = np.asarray(d2t_table).astype(np.int64)
    kv_dtype = _FP8_DTYPE if c.kv_fp8 else _NP_DTYPE
    out = {}
    for k, v in golden.items():
        arr = v.detach().cpu().numpy()
        out[k] = np.ascontiguousarray(arr.astype(kv_dtype if k in ("K_cache", "V_cache") else np.int32))
    out[_TIE_KEY] = (top_vals.numpy().astype(np.float32), d2t[top_ids.numpy()])
    out[_SLOTS_KEY] = np.asarray(kv_cache_update_idx_r).astype(np.int64).reshape(c.n_rec, c.B_attn)
    return out


def _tie_tol(top_vals: np.ndarray) -> np.ndarray:
    """The near-tie tolerance of every reference maximum."""
    return _TIE_REL * np.maximum(np.abs(top_vals[..., 0]), 1.0)


def _first_ambiguous_pass(top_vals: np.ndarray) -> np.ndarray:
    """``[B]``: the first pass whose reference top-2 gap is within the tolerance, else n_pass."""
    amb = (top_vals[..., 0] - top_vals[..., 1]) <= _tie_tol(top_vals)  # [n_pass, B]
    return np.where(amb.any(axis=0), amb.argmax(axis=0), amb.shape[0])


def _make_draft_validator(golden_out, name, tie_topk, first_pass_col):
    """The draft ids, one column per pass from ``first_pass_col``; earlier columns exact.

    Per sequence and pass: equal to the reference id, or a reference near-tie, after which
    the sequence's later passes are not checked. Anything else fails.
    """
    g = np.asarray(golden_out)
    top_vals, top_ids = tie_topk
    tol = _tie_tol(top_vals)

    class _V(CustomValidator):
        def validate(self, inference_output):
            a = np.asarray(inference_output).view(g.dtype).reshape(g.shape)
            fails, ties = [], []
            for b in range(g.shape[0]):
                if not np.array_equal(a[b, :first_pass_col], g[b, :first_pass_col]):
                    fails.append(f"row {b}: {a[b].tolist()} vs {g[b].tolist()}")
                    continue
                for k in range(g.shape[1] - first_pass_col):
                    got, want = int(a[b, first_pass_col + k]), int(g[b, first_pass_col + k])
                    if got == want:
                        continue
                    hit = np.flatnonzero(top_ids[k, b] == got)
                    deficit = float(top_vals[k, b, 0] - top_vals[k, b, hit[0]]) if hit.size else float("inf")
                    if deficit <= tol[k, b]:
                        ties.append(f"row {b} pass {k}: {got} vs {want}, deficit {deficit:.3e}")
                    else:
                        fails.append(f"row {b} pass {k}: {got} vs {want}, deficit {deficit:.3e}")
                    break
            ok = not fails
            self._print_with_log(
                f"[draft:{name}] {g.shape[0] - len(fails) - len(ties)}/{g.shape[0]} rows exact, "
                f"{len(ties)} near-tie ({'; '.join(ties) or '-'}), {len(fails)} mismatch "
                f"({'; '.join(fails[:5]) or '-'}) -> {'PASS' if ok else 'FAIL'}"
            )
            return ok

    return CustomValidatorWithOutputTensorData(validator=_V, output_ndarray=g)


def _make_cache_validator(golden_out, name, skip_slots):
    """Every element finite, then per-token cosine and relative L2 over each cache row.

    A row is one token's ``d_head`` values. ``skip_slots`` are the slots that sequences past a
    reference near-tie write later.
    """
    g = np.asarray(golden_out)

    def rows(x):
        x = x.astype(np.float64)
        if x.ndim == 5:  # packed K: [blocks, heads, pairs, d_head, 2] -> token rows
            x = np.moveaxis(x, -1, -2)
        return x.reshape(-1, _D_HEAD)

    class _V(CustomValidator):
        def validate(self, inference_output):
            a = rows(np.asarray(inference_output).view(g.dtype).reshape(g.shape))
            n_bad = int(a.size - np.count_nonzero(np.isfinite(a)))
            if n_bad:
                self._print_with_log(f"[draft:{name}] {n_bad} non-finite elements -> FAIL")
                return False
            b = rows(g)
            na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            live = (na > 1e-12) | (nb > 1e-12)
            live[skip_slots] = False
            if not live.any():
                self._print_with_log(f"[draft:{name}] no row to compare -> FAIL")
                return False
            cos = np.min((a * b).sum(axis=1)[live] / (na[live] * nb[live] + 1e-12))
            rel = np.max(np.linalg.norm(a - b, axis=1)[live] / (nb[live] + 1e-12))
            ok = bool(cos >= _COS_MIN and rel <= _REL_L2_MAX)
            self._print_with_log(
                f"[draft:{name}] rows={int(live.sum())} (skipped {len(skip_slots)}) "
                f"worst_cosine={cos:.6f} (min {_COS_MIN}) "
                f"worst_relL2={rel:.4f} (max {_REL_L2_MAX}) -> {'PASS' if ok else 'FAIL'}"
            )
            return ok

    return CustomValidatorWithOutputTensorData(validator=_V, output_ndarray=g)


def _comparator(rank_id, golden_dict):
    golden_dict = dict(golden_dict)
    tie_topk = golden_dict.pop(_TIE_KEY)
    rec_slots = golden_dict.pop(_SLOTS_KEY)
    first_amb = _first_ambiguous_pass(tie_topk[0])
    n_pass = tie_topk[0].shape[0]
    # Recurrent pass j (1..n_rec) writes rec_slots[j - 1]; skip it after an ambiguous pass.
    skip = [int(rec_slots[j - 1, b]) for b in range(rec_slots.shape[1]) for j in range(1, n_pass) if j > first_amb[b]]
    skip_slots = np.unique(np.asarray(skip, dtype=np.int64))
    validators = {}
    for k, v in golden_dict.items():
        if k in ("K_cache", "V_cache"):
            validators[k] = _make_cache_validator(v, k, skip_slots)
        else:
            validators[k] = _make_draft_validator(v, k, tie_topk, first_pass_col=1 if k == "stacked" else 0)
    return validators


# The metadata name becomes a pipeline step name and may only contain [A-Za-z0-9-_ ].
@pytest_test_metadata(name="GPT-OSS EAGLE3 draft decode kernel vs golden")
@pytest_marks(["collectives"])
@pytest.mark.high_rank
@pytest.mark.skip_simulation
@pytest.mark.platforms(exclude=[Platforms.TRN1, Platforms.TRN2])
class TestEagle3DraftDecodeGolden:
    """EAGLE3 draft decode kernel (LNC 1, TRN3) vs its fp32 torch reference."""

    @pytest.mark.parametrize("lnc", [1], ids=["lnc-1"])
    @pytest.mark.parametrize("case", _CASES, ids=[c.name for c in _CASES])
    def test_eagle3_draft_decode_vs_golden(
        self, test_manager: Orchestrator, platform_target: Platforms, case: _Case, lnc: int
    ):
        """One whole draft step per lm_head DP replica, on every rank (see the module docstring)."""
        _set_case(case)
        CollectiveUnitTestFramework(
            test_manager=test_manager,
            kernel_entry=eagle3_draft_decode_kernel,
            torch_ref=draft_torch_ref,
            per_rank_input_generator=create_inputs,
            collective_ranks=case.ranks,
        ).run_test(
            test_config={
                "ranks": case.ranks,
                "tp": _TP,
                "dp": case.dp,
                "B_attn": case.B_attn,
                "S_tkg": case.S_tkg,
                "n_rec": case.n_rec,
            },
            compiler_args=CompilerArgs(logical_nc_config=lnc, platform_target=platform_target),
            output_keys=case.output_keys,
            inference_args=InferenceArgs(collective_ranks=case.ranks),
            custom_comparator=_comparator,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "-x"])
