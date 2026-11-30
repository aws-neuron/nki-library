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

"""CPU tests for the active-KV append semantics, against an independent torch oracle.

These run on the torch reference only (no compiler, no device), so they pin the append semantics
in seconds:

* With s_active spare slots in the window - the contract the tail overwrite needs - append and
  overwrite agree, and both match the oracle. This is the "nothing changes where the old contract
  held" claim.
* With the window full, only append matches the oracle. Overwrite loses the last s_active prior
  slots, which is the defect the append removes; the test asserts that gap is present, so it
  fails if either formulation silently changes.

The oracle is built here from plain torch ops over an explicitly concatenated prior+active KV, so it
does not share code with the reference it judges.
"""

from dataclasses import replace
from typing import Optional, cast
from unittest import mock

import nki.language as nl
import numpy as np
import pytest
import torch
from nkilib_src.nkilib.core.attention.attention_tkg_torch import attention_tkg_torch_ref
from nkilib_src.nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
from nkilib_src.nkilib.core.attention.gen_mask_tkg_torch import build_full_attention_mask
from nkilib_src.nkilib.core.utils.allocator import SbufManager

BS = 2
Q_HEAD = 2
D_HEAD = 32
CURR_SPRIOR = 256


def _make_cfg(s_active: int) -> AttnTKGConfig:
    return AttnTKGConfig(
        bs=BS,
        q_head=Q_HEAD,
        s_active=s_active,
        curr_sprior=CURR_SPRIOR,
        full_sprior=CURR_SPRIOR,
        d_head=D_HEAD,
        block_len=0,
        tp_k_prior=True,
        strided_mm1=False,
        use_pos_id=True,
        qk_in_sb=True,
    )


def _make_inputs(s_active: int, valid_len: int):
    """Random inputs in the layouts the torch reference expects, plus the active mask."""
    torch.manual_seed(42)
    np.random.seed(42)
    q = torch.randn(D_HEAD, BS * Q_HEAD * s_active, dtype=torch.float32)
    k_active = torch.randn(D_HEAD, BS * s_active, dtype=torch.float32)
    v_active = torch.randn(BS, 1, s_active, D_HEAD, dtype=torch.float32)
    k_prior = torch.randn(BS, 1, CURR_SPRIOR, D_HEAD, dtype=torch.float32)
    v_prior = torch.randn(BS, 1, CURR_SPRIOR, D_HEAD, dtype=torch.float32)
    # use_pos_id: `mask` is the causal active mask [s_active(key), B, H, s_active(query)].
    causal = torch.tril(torch.ones(s_active, s_active, dtype=torch.float32))
    mask = causal[None, None, :, :].expand(BS, Q_HEAD, -1, -1).permute(3, 0, 1, 2).contiguous()
    rope_pos_ids = torch.full((BS, s_active), float(valid_len), dtype=torch.float32) + torch.arange(
        s_active, dtype=torch.float32
    )
    return q, k_active, v_active, k_prior, v_prior, mask, rope_pos_ids


def _run_ref(cfg: AttnTKGConfig, inputs, append_active_kv: bool, valid_len: int) -> torch.Tensor:
    """Run the torch reference on the requested arm.

    Outside DBG_TENSORS the reference appends whenever use_pos_id is set, so the overwrite arm is
    reached the way a caller reaches it: a pre-generated mask whose tail carries the active section,
    and no active_mask.
    """
    q, k_active, v_active, k_prior, v_prior, mask, rope_pos_ids = inputs
    if not append_active_kv:
        cfg = replace(cfg, use_pos_id=False)
        mask = _pregenerated_mask(valid_len, cfg.s_active, include_active_mask=True)
    out = torch.zeros(BS, Q_HEAD, D_HEAD, cfg.s_active, dtype=torch.float32)
    attn_out, _ = attention_tkg_torch_ref[1](
        q=q,
        k_active=k_active,
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        mask=mask,
        out=out,
        cfg=cfg,
        sbm=None,
        rope_pos_ids=rope_pos_ids,
    )
    return attn_out


def _pregenerated_mask(valid_len: int, s_active: int, include_active_mask: bool) -> torch.Tensor:
    """Kernel-layout pre-generated mask; with include_active_mask its tail is the causal active section."""
    return (
        build_full_attention_mask(
            cache_lens=torch.full((BS,), float(valid_len)),
            batch=BS,
            num_heads=Q_HEAD,
            s_active=s_active,
            s_ctx=CURR_SPRIOR,
            include_active_mask=include_active_mask,
            transposed=True,
        )
        .to(torch.uint8)
        .contiguous()
    )


def _oracle(inputs, s_active: int, valid_len: int, drop_prior_tail: bool = False) -> torch.Tensor:
    """Attention over prior[0:valid_len] concatenated with the active KV, from plain torch ops.

    Deliberately independent of attention_tkg_torch: it never overwrites, and its mask is written
    from absolute positions rather than from a window layout.
    """
    q, k_active, v_active, k_prior, v_prior, _, _ = inputs
    q_bnds = q.reshape(D_HEAD, BS, Q_HEAD, s_active).permute(1, 2, 0, 3)  # [b, n, d, query]
    k_act = k_active.reshape(D_HEAD, BS, s_active).permute(1, 2, 0)  # [b, s_active, d]
    k_all = torch.cat([k_prior[:, 0, :valid_len, :], k_act], dim=1)  # [b, key, d]
    v_all = torch.cat([v_prior[:, 0, :valid_len, :], v_active[:, 0]], dim=1)  # [b, key, d]

    scores = torch.einsum("bndq,bkd->bnkq", q_bnds, k_all)  # [b, n, key, query]
    key_idx = torch.arange(valid_len + s_active)[None, :, None]
    query_idx = torch.arange(s_active)[None, None, :]
    # Prior keys are unconditionally visible; active key j is visible to query i iff j <= i.
    keep = (key_idx < valid_len) | ((key_idx - valid_len) <= query_idx)
    if drop_prior_tail:
        # The regression: the last s_active PRIOR keys lose their prior validity.
        keep = keep & ((key_idx < valid_len - s_active) | (key_idx >= valid_len))
    scores = scores.masked_fill(~keep[:, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=2)
    return torch.einsum("bnkq,bkd->bndq", probs, v_all)  # [b, n, d, query]


@pytest.mark.parametrize("s_active", [1, 4], ids=["decode", "spec4"])
def test_append_equals_overwrite_when_window_has_slack(s_active: int):
    """The window keeps s_active spare slots, so both formulations see the same positions."""
    valid_len = CURR_SPRIOR - s_active
    inputs = _make_inputs(s_active, valid_len)
    oracle = _oracle(inputs, s_active, valid_len)

    overwrite = _run_ref(_make_cfg(s_active), inputs, append_active_kv=False, valid_len=valid_len)
    append = _run_ref(_make_cfg(s_active), inputs, append_active_kv=True, valid_len=valid_len)

    torch.testing.assert_close(overwrite, oracle, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(append, oracle, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("s_active", [1, 4], ids=["decode", "spec4"])
def test_only_append_is_correct_when_window_is_full(s_active: int):
    """The window is full, so the tail overwrite has to destroy real prior KV and append does not."""
    valid_len = CURR_SPRIOR
    inputs = _make_inputs(s_active, valid_len)
    oracle = _oracle(inputs, s_active, valid_len)

    append = _run_ref(_make_cfg(s_active), inputs, append_active_kv=True, valid_len=valid_len)
    torch.testing.assert_close(append, oracle, rtol=1e-5, atol=1e-5)

    # The overwrite path drops the last s_active prior slots. Assert the gap is real, so this test
    # fails if either formulation stops behaving as documented.
    overwrite = _run_ref(_make_cfg(s_active), inputs, append_active_kv=False, valid_len=valid_len)
    deviation = (overwrite - oracle).abs().max().item()
    scale = oracle.abs().max().item()
    assert deviation > 0.01 * scale, (
        f"Expected the tail overwrite to deviate from the oracle on a full window, but the largest "
        f"deviation was {deviation:.3e} against a scale of {scale:.3e}. Either the overwrite stopped "
        f"displacing prior KV, or this input no longer exercises the saturated case."
    )


@pytest.mark.parametrize("s_active", [1, 4], ids=["decode", "spec4"])
def test_prior_tail_must_stay_valid_under_append(s_active: int):
    """The prior tail must keep its prior mask; masking it out again reproduces the defect.

    In the kernel this is the `and not atp.append_active_kv` conjunct that stops gen_mask_tkg from
        re-placing the active mask over the prior tail; here it is the same semantics at the reference level.
        Deleting it does not displace the active KV -- the appended tile still carries it -- it just drops
        s_active real prior tokens, and an output-level test whose sensitivity comes from V_active alone
        cannot see that. Other tests in this file also fail on that mutant; what this one adds is the
        direction, by asserting against an oracle built with the tail deliberately dropped, so a failure
        says which way the semantics moved.
    """
    valid_len = CURR_SPRIOR
    inputs = _make_inputs(s_active, valid_len)
    oracle = _oracle(inputs, s_active, valid_len)
    append = _run_ref(_make_cfg(s_active), inputs, append_active_kv=True, valid_len=valid_len)
    torch.testing.assert_close(append, oracle, rtol=1e-5, atol=1e-5)

    # Same run with the prior tail masked out, i.e. the regression this guards against.
    oracle_tail_dropped = _oracle(inputs, s_active, valid_len, drop_prior_tail=True)
    deviation = (append - oracle_tail_dropped).abs().max().item()
    scale = oracle.abs().max().item()
    assert deviation > 1e-3 * scale, (
        f"Masking the prior tail out again moved the output by only {deviation:.3e} against a scale of "
        f"{scale:.3e}. Either the tail is not being attended in the first place, or these inputs no "
        f"longer distinguish the two, and the guard on that mask term is not doing anything."
    )


def _run_ref_pregen(cfg: AttnTKGConfig, inputs, valid_len: int, active_mask) -> torch.Tensor:
    """Run the reference with a pre-generated prior-only mask plus a separate active_mask."""
    q, k_active, v_active, k_prior, v_prior, _, rope_pos_ids = inputs
    # Derive the pre-generated-mask variant rather than mutating the shared config.
    cfg = replace(cfg, use_pos_id=False)
    out = torch.zeros(BS, Q_HEAD, D_HEAD, cfg.s_active, dtype=torch.float32)
    attn_out, _ = attention_tkg_torch_ref[1](
        q=q,
        k_active=k_active,
        v_active=v_active,
        k_prior=k_prior,
        v_prior=v_prior,
        mask=_pregenerated_mask(valid_len, cfg.s_active, include_active_mask=False),
        out=out,
        cfg=cfg,
        sbm=None,
        rope_pos_ids=rope_pos_ids,
        active_mask=active_mask,
    )
    return attn_out


@pytest.mark.parametrize("s_active", [1, 4], ids=["decode", "spec4"])
def test_append_with_a_supplied_active_mask_is_correct_on_a_full_window(s_active: int):
    """A caller that supplies active_mask instead of use_pos_id must append correctly.

    Every other case here drives the append through `mask` under use_pos_id; this is the only one that
    exercises the active_mask argument.
    """
    valid_len = CURR_SPRIOR
    inputs = _make_inputs(s_active, valid_len)
    oracle = _oracle(inputs, s_active, valid_len)
    # Same causal active mask the use_pos_id path passes as `mask`, supplied separately here.
    causal = torch.tril(torch.ones(s_active, s_active, dtype=torch.float32))
    active_mask = causal[None, None, :, :].expand(BS, Q_HEAD, -1, -1).permute(3, 0, 1, 2).contiguous()

    append = _run_ref_pregen(_make_cfg(s_active), inputs, valid_len, active_mask)
    torch.testing.assert_close(append, oracle, rtol=1e-5, atol=1e-5)

    # And the overwrite formulation on the same inputs must still be wrong here, so this test cannot
    # pass by the two formulations having quietly converged.
    overwrite = _run_ref(_make_cfg(s_active), inputs, append_active_kv=False, valid_len=valid_len)
    deviation = (overwrite - oracle).abs().max().item()
    scale = oracle.abs().max().item()
    assert deviation > 0.01 * scale, (
        f"With a supplied active mask on a full window the overwrite formulation deviated from the "
        f"oracle by only {deviation:.3e} against a scale of {scale:.3e}, so these inputs no longer "
        f"distinguish appending from overwriting and this test proves nothing."
    )


def _append_refusal_for(
    use_fa: bool = False,
    max_context_len: Optional[object] = None,
    use_pos_id: bool = True,
    active_mask: Optional[object] = None,
    dbg_tensors: Optional[tuple] = None,
    qk_swapped: bool = False,
    fa_n_sprior_tile: int = 2,
    bs_per_nc: int = 2,
    pv_array_tiled: bool = False,
    pv_swapped: bool = False,
) -> Optional[str]:
    """Ask the kernel's refusal predicate directly whether it would refuse the append.

    The two PV-layout helpers read a dozen AttnTileParams fields only a real trace populates, so they
    are replaced by stubs that answer `pv_array_tiled` / `pv_swapped`; replacing the dispatch helper is
    also exactly how a caller installs its own PV-swap gate. Every other branch runs for real. Defaults
    are the append-available config, so a caller sets only the axis it is testing.
    """
    from dataclasses import replace

    from nkilib_src.nkilib.core.attention import attention_tkg as tkg
    from nkilib_src.nkilib.core.attention.attention_tkg_utils import TileConstants

    cfg = replace(_make_cfg(1), use_pos_id=use_pos_id)
    atp = tkg.AttnTileParams()
    atp.use_fa = use_fa
    atp.qk_swapped = qk_swapped
    atp.fa_tile_s_prior = cfg.curr_sprior
    atp.fa_n_sprior_tile = fa_n_sprior_tile
    atp.bs_per_nc = bs_per_nc
    atp.io_type = nl.bfloat16
    atp.s_prior = cfg.curr_sprior
    atp.block_len = 0
    atp.sprior_n_prgs = 1
    atp.sprior_prg_id = 0
    atp.num_fa_tiles = 1
    atp.interleaved_fa_tiles = False
    with (
        mock.patch.object(tkg, "_pv_array_tiling_factors", return_value=(2, 1) if pv_array_tiled else (1, 1)),
        mock.patch.object(tkg, "_use_pv_swapped_layout", return_value=pv_swapped),
    ):
        # sbm, max_context_len and active_mask are stand-ins: sbm is only read by the stubbed
        # PV-layout helpers, and the branches under test compare their argument against None and
        # format it into the reason string, so any non-None object exercises them. Cast to the
        # declared types so the type checker sees the real signature rather than the stand-ins.
        return tkg._append_active_kv_unsupported_reason(
            cfg,
            atp,
            cast(SbufManager, None),
            TileConstants.get_tile_constants(),
            cast(Optional[nl.NkiTensor], active_mask),
            cast(Optional[nl.NkiTensor], max_context_len),
            dbg_tensors,
        )


def test_max_context_len_only_refuses_the_append_when_flash_attention_engages():
    """max_context_len alone must not refuse: with FA off it drives no codegen at all.

    The refusal used to test `max_context_len != None` on its own, while the codegen it guards tests
    `max_context_len is not None and atp.use_fa`. So a caller passing max_context_len was refused the
    append wherever FA does not engage -- the common decode case, since use_fa is False whenever
    enable_fa_s_prior_tiling is off or s_prior is at or below the 8K FA tile size. With FA off,
    num_non_last_tiles_reg stays None and every consumer of it branches on that, so the argument
    cannot interact with the appended tile and refusing only cost usability.

    This is the region that narrowing newly permits, and nothing else exercises it: the torch
    reference implements no max_context_len refusal, so the output-level tests above cannot reach it.
    """
    # FA engaged: the refusal is real and must still fire.
    refused = _append_refusal_for(use_fa=True, max_context_len="a-non-None-max-context-len")
    assert refused is not None and "dynamic FA early exit" in refused, (
        f"With FA engaged, max_context_len must still refuse the append; got {refused!r}."
    )

    # FA off: same argument, and now it must NOT refuse.
    allowed = _append_refusal_for(use_fa=False, max_context_len="a-non-None-max-context-len")
    assert allowed is None, (
        f"With FA off, max_context_len drives no codegen, so it must not refuse the append; got "
        f"{allowed!r}. If this is the dynamic-FA reason, the refusal has been widened back to "
        f"testing max_context_len on its own and no longer mirrors its codegen predicate."
    )

    # Control: FA engaged but no max_context_len also allows the append, so the refusal needs BOTH and
    # the first assertion above cannot be passing on use_fa alone.
    assert _append_refusal_for(use_fa=True, max_context_len=None) is None


def test_each_stub_reachable_refusal_branch_fires_on_its_own_trigger():
    """Pin each refusal branch on its own trigger, so deleting one fails a test rather than passing.

    max_context_len has its own test above; the other six are here, the two PV-layout ones through
    the helper stubs _append_refusal_for installs.
    """
    # Branch 1 -- a pre-generated mask (use_pos_id False) carries no active section, so with no
    # active_mask supplied there is nothing to put in the appended tile.
    refused = _append_refusal_for(use_pos_id=False, active_mask=None)
    assert refused is not None and "active_mask argument" in refused, (
        f"A pre-generated mask with no active_mask must refuse the append; got {refused!r}."
    )
    assert _append_refusal_for(use_pos_id=False, active_mask="a-non-None-active-mask") is None, (
        "Supplying active_mask must lift exactly that refusal -- otherwise the assertion above "
        "passes because this config refuses for some unrelated reason."
    )

    # Branch 3 -- DBG_TENSORS are sized from the prior s_prior tile count and would not cover the
    # appended tile.
    refused = _append_refusal_for(dbg_tensors=("one-debug-tensor",))
    assert refused is not None and "DBG_TENSORS" in refused, f"DBG_TENSORS must refuse the append; got {refused!r}."

    # The QK-swap MM1 layout implements the appended tile, so on its own it must not refuse.
    assert _append_refusal_for(qk_swapped=True) is None

    # Sum-reduction PSUM: one fp32 column per s_prior tile of the FA tile, so the appended tile must fit.
    from nkilib_src.nkilib.core.attention.attention_tkg_utils import TileConstants

    TC = TileConstants.get_tile_constants()
    refused = _append_refusal_for(fa_n_sprior_tile=TC.psum_f_max)
    assert refused is not None and "psum_fmax" in refused, f"A full sum-reduction bank must refuse; got {refused!r}."
    assert _append_refusal_for(fa_n_sprior_tile=TC.psum_f_max - 1) is None, "One free PSUM column must allow it."

    # Batch tiling: the appended tile must never change it, so refuse as soon as EITHER sizing would tile. The
    # boundary is the largest batch the appended-tile sizing still fits in one tile.
    from nkilib_src.nkilib.core.attention.attention_tkg_utils import uses_batch_tiling

    fa_tile = _make_cfg(1).curr_sprior
    _, fits_with_append = uses_batch_tiling(10**6, Q_HEAD, 1, fa_tile + TC.p_max, True, dtype_size=2)
    _, fits_without = uses_batch_tiling(10**6, Q_HEAD, 1, fa_tile, True, dtype_size=2)
    assert fits_with_append < fits_without, "fixture guard: the appended tile must lower the batch-tile size here"
    refused = _append_refusal_for(bs_per_nc=fits_with_append + 1)
    assert refused is not None and "batch tiling" in refused, (
        f"A batch that tiles only once the appended tile is counted must refuse; got {refused!r}."
    )
    assert _append_refusal_for(bs_per_nc=fits_with_append) is None, "A batch that fits one tile either way must append."

    # PV layouts. The swapped one is decided by calling the dispatch helper itself, so a gate a caller
    # installs over it (vllm-neuron's VLLM_NEURON_ATTN_PV_SWAP admits d_head 128) refuses too.
    refused = _append_refusal_for(pv_array_tiled=True)
    assert refused is not None and "array tiling" in refused, f"PV array tiling must refuse; got {refused!r}."
    refused = _append_refusal_for(pv_swapped=True)
    assert refused is not None and "swapped column-tiled PV" in refused, f"Swapped PV must refuse; got {refused!r}."

    # Control: with every trigger absent the predicate allows the append, so each assertion above is
    # attributable to the axis it set rather than to a config that refuses unconditionally.
    assert _append_refusal_for() is None


# --- Boundary pins for the appended tile: extents and ownership, where an off-by-one is silent.


def _fa_ctx(tile_s_prior: int, tile_n_sprior: int, n_sprior_append: int):
    """Build a FATileContext directly; _tile_totals reads only these four fields."""
    from nkilib_src.nkilib.core.attention import attention_tkg as tkg

    return tkg.FATileContext(
        fa_tile_idx=0,
        tile_s_prior=tile_s_prior,
        tile_n_sprior=tile_n_sprior,
        tile_offset=0,
        is_last_fa_tile=True,
        n_sprior_append=n_sprior_append,
    )


def test_tile_totals_extent_is_exactly_prior_plus_append_times_p_max():
    """Pin the EXACT appended extent and tile count, not merely that they grew.

    Dies under: `_tile_totals` p_max -> p_max - 1 (extent off by n_sprior_append), and under
    appended-tile addition -> subtraction (count collapses). Both mutations leave every other gate
    green, and an off-by-one extent silently truncates or over-reads the appended tile.
    """
    from nkilib_src.nkilib.core.attention import attention_tkg as tkg
    from nkilib_src.nkilib.core.attention.attention_tkg_utils import TileConstants

    TC = TileConstants.get_tile_constants()

    # Two appended p_max tiles on top of one prior tile: extent and count are both exact.
    s_prior, n_sprior = tkg._tile_totals(_fa_ctx(TC.p_max, 1, 2), TC)
    assert s_prior == TC.p_max + 2 * TC.p_max, (
        f"appended extent must be tile_s_prior + n_sprior_append * p_max = {TC.p_max + 2 * TC.p_max}, "
        f"got {s_prior}. A p_max that is off by one silently mis-sizes every qk/mask buffer and every "
        f"softmax reduction over the s_prior axis."
    )
    assert n_sprior == 1 + 2, (
        f"appended tile COUNT must be tile_n_sprior + n_sprior_append = 3, got {n_sprior}. If the "
        f"append term is subtracted rather than added the count collapses and the appended tile is "
        f"never indexed."
    )

    # Zero append must be an exact identity -- no spare extent, no spare tile.
    assert tkg._tile_totals(_fa_ctx(256, 2, 0), TC) == (256, 2), (
        "with n_sprior_append == 0 the totals must equal the prior tile exactly; any spare extent "
        "means a non-appending config pays for, and may read, a tile that was never written."
    )


def test_append_is_owned_by_the_FINAL_fa_tile_only():
    """Pin that the appended active KV rides the LAST FA tile, not the first.

    Dies under: `_compute_fa_tile_context` last-tile `==` -> `!=`. That inversion moves the append to
    the first FA tile, so the active KV is attended before the prior context it must follow -- wrong
    numerics with no error, and invisible when num_fa_tiles == 1.
    """
    from nkilib_src.nkilib.core.attention import attention_tkg as tkg
    from nkilib_src.nkilib.core.attention.attention_tkg_utils import TileConstants

    TC = TileConstants.get_tile_constants()
    atp = tkg.AttnTileParams()
    atp.num_fa_tiles = 3
    atp.use_fa = True
    atp.s_prior = 3 * TC.p_max
    atp.fa_tile_s_prior = TC.p_max
    atp.fa_n_sprior_tile = 1
    atp.interleaved_fa_tiles = False
    atp.sprior_prg_id = 0
    atp.sprior_n_prgs = 1
    atp.append_active_kv = True

    ownership = [tkg._compute_fa_tile_context(i, atp, TC).n_sprior_append for i in range(3)]
    assert ownership == [0, 0, 1], (
        f"only the FINAL FA tile may own the appended active KV; got per-tile {ownership}. "
        f"[1, 0, 0] means the last-tile predicate is inverted and the active KV is attended on the "
        f"first tile instead of after the prior window."
    )
    flags = [tkg._compute_fa_tile_context(i, atp, TC).is_last_fa_tile for i in range(3)]
    assert flags == [False, False, True], f"is_last_fa_tile must be true only at the final index; got {flags}."


def test_append_ownership_requires_the_owning_sprior_program():
    """A non-owning s_prior program must not also append -- otherwise the active KV lands twice.

    Dies under: dropping or inverting the `sprior_prg_id == sprior_n_prgs - 1` conjunct.
    """
    from nkilib_src.nkilib.core.attention import attention_tkg as tkg
    from nkilib_src.nkilib.core.attention.attention_tkg_utils import TileConstants

    TC = TileConstants.get_tile_constants()
    atp = tkg.AttnTileParams()
    atp.num_fa_tiles = 1
    atp.use_fa = False
    atp.s_prior = TC.p_max
    atp.fa_tile_s_prior = TC.p_max
    atp.fa_n_sprior_tile = 1
    atp.interleaved_fa_tiles = False
    atp.sprior_n_prgs = 2
    atp.append_active_kv = True

    atp.sprior_prg_id = 0
    assert tkg._compute_fa_tile_context(0, atp, TC).n_sprior_append == 0, (
        "a non-final s_prior program must NOT append; if it does, two programs each add an active-KV "
        "tile and the active token is attended twice."
    )
    atp.sprior_prg_id = 1
    assert tkg._compute_fa_tile_context(0, atp, TC).n_sprior_append == 1, (
        "the final s_prior program must own the append; if it does not, no program appends and the "
        "fix silently reverts to the tail overwrite."
    )


def test_block_wrapper_forwards_the_active_mask_to_the_reference():
    """Pin that the block torch ref actually FORWARDS the active mask, not `None`.

    Dies under: `AttentionBlockTkgTorchRef._run_attention` forwarding `active_mask=None`. That
    mutation makes the reference silently model the OVERWRITE arm while the caller believes it asked
    for the append -- so every golden produced through the block wrapper would encode the defect this
    change fixes, and no shape or dtype error would surface.
    """
    from nkilib_src.nkilib.experimental.transformer import attention_block_tkg_torch as blk_torch

    batch, num_heads, d_head, s_tkg, s_ctx = 2, 2, 8, 1, 4
    recorded: dict = {}

    class _Recorder:
        def __getitem__(self, _lnc):
            def _call(**kwargs):
                recorded.update(kwargs)

            return _call

    ref = blk_torch.AttentionBlockTkgTorchRef.__new__(blk_torch.AttentionBlockTkgTorchRef)
    ref.lnc = 1
    active_mask = torch.ones(s_tkg, batch, num_heads, s_tkg, dtype=torch.uint8)

    with mock.patch.object(blk_torch, "attention_tkg_torch_ref", _Recorder()):
        ref._run_attention(
            # _run_attention unpacks Q as [d_head, batch, num_heads, S_tkg].
            Q=torch.zeros(d_head, batch, num_heads, s_tkg),
            K_active=torch.zeros(batch, 1, s_tkg, d_head),
            V_active=torch.zeros(batch, 1, s_tkg, d_head),
            K_cache=torch.zeros(batch, 1, s_ctx, d_head),
            V_cache=torch.zeros(batch, 1, s_ctx, d_head),
            attention_mask=torch.ones(s_ctx, batch, num_heads, s_tkg, dtype=torch.uint8),
            active_blocks_table=None,
            K_cache_transposed=False,
            block_len=0,
            S_ctx=s_ctx,
            S_max_ctx=s_ctx,
            softmax_scale=None,
            num_heads=num_heads,
            active_attention_mask=active_mask,
        )

    assert "active_mask" in recorded, "the reference must be called with an active_mask keyword at all."
    forwarded = recorded["active_mask"]
    assert forwarded is not None, (
        "the block wrapper must FORWARD the active mask, not None. Forwarding None makes the reference "
        "model the tail-overwrite arm while the caller asked for the append, so goldens produced "
        "through this wrapper would encode the very defect this change fixes -- silently."
    )
    assert forwarded.dtype == torch.uint8, f"the forwarded active mask must be uint8; got {forwarded.dtype}."
    assert tuple(forwarded.shape) == (s_tkg, batch, num_heads, s_tkg), (
        f"the forwarded active mask must keep its [s_active, bs, q_head, s_active] shape; got {tuple(forwarded.shape)}."
    )
    assert int(forwarded.sum()) == s_tkg * batch * num_heads * s_tkg, (
        "the forwarded mask must carry its values, not a zeroed or empty tensor of the right shape."
    )
    # The prior mask must still be forwarded separately -- the two are different arguments.
    assert recorded.get("mask") is not None and recorded["mask"].dtype == torch.uint8, (
        "the prior `mask` argument must still be forwarded independently of the active mask."
    )
