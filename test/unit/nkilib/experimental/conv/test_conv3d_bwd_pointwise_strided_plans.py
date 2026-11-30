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

"""SBUF planners of the 1x1 stride>1 conv3d_bwd dx and staged dw, swept over shrinking budgets."""

import math

import nki
import nki.language as nl
import pytest
from nkilib_src.nkilib.experimental.conv.conv3d_bwd_helpers import (
    _SBUF_HEADROOM,
    BwdStrategy,
    Conv3dBwdConfig,
    DwFastVariant,
    DwUnitVariant,
    DwXLoadMethod,
    DxMethod,
    _plan_dw_pointwise_strided,
    _plan_dx_pointwise_strided,
)

_F_MAX = 512


def _cfg(B, C_in, C_out, D, H, W, stride, dtype_size=4, n_prgs=1, compute_db=False):
    sd, sh, sw = stride
    return Conv3dBwdConfig(
        B=B,
        C_in=C_in,
        C_out=C_out,
        D=D,
        H=H,
        W=W,
        K_d=1,
        K_h=1,
        K_w=1,
        D_out=(D - 1) // sd + 1,
        H_out=(H - 1) // sh + 1,
        W_out=(W - 1) // sw + 1,
        stride_d=sd,
        stride_h=sh,
        stride_w=sw,
        pad_d_left=0,
        pad_d_right=0,
        pad_h_top=0,
        pad_h_bottom=0,
        pad_w_left=0,
        pad_w_right=0,
        dilation_d=1,
        dilation_h=1,
        dilation_w=1,
        compute_dx=True,
        compute_dw=True,
        compute_db=compute_db,
        grid_ndim=1,
        n_prgs=n_prgs,
        prg_id=0,
        dtype_size=dtype_size,
        interleave={},
        dw_x_load_method=DwXLoadMethod.POINTWISE,
        dx_method=DxMethod.POINTWISE_STRIDED,
        strategy=BwdStrategy.PER_GRADIENT,
        dw_fast_variant=DwFastVariant.GENERAL,
        dw_unit_variant=DwUnitVariant.BASELINE,
    )


def _in_backend(fn):
    """Run fn under a simulator backend (nl.tile_size needs one) and return its result."""
    out = []

    def traced():
        out.append(fn())
        return nl.ndarray(shape=(1, 1), dtype=nl.float32, buffer=nl.shared_hbm)

    nki.simulate(traced)()
    return out[0]


def _sweep(plan_fn, budgets):
    return _in_backend(lambda: [(free, plan_fn(free)) for free in budgets])


def _sbuf_bytes():
    return _in_backend(lambda: nl.tile_size.total_available_sbuf_size)


def _check_dx_plan(cfg, plan, free, fold_db):
    # The plan accounts for every buffer it allocates, within the budget it was given (live_bytes
    # rounds each weight tile up to the 32-byte SBUF alignment).
    align_slack = plan["ci_grp"] * cfg.n_co * 32
    assert plan["live_bytes"] + plan["db_bytes"] <= free - _SBUF_HEADROOM + align_slack
    assert plan["n_dy"] in (1, 2) and 2 <= plan["n_plane"] <= 8
    assert 1 <= plan["ci_grp"] <= cfg.n_ci
    # Every matmul's moving width stays within one PSUM bank.
    if plan["whole"]:
        assert plan["size"] * cfg.spatial_out <= _F_MAX
    elif cfg.W_out <= _F_MAX:
        assert plan["size"] * cfg.W_out <= _F_MAX
    else:
        assert plan["size"] == 1
    if fold_db:
        assert plan["db_bytes"] > 0


@pytest.mark.fast
@pytest.mark.parametrize("fold_db", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        # (B, C_in, C_out, D, H, W, stride)
        (6, 256, 512, 1, 108, 192, (1, 2, 2)),  # row bands
        (6, 1024, 2048, 1, 14, 14, (1, 2, 2)),  # whole images packed side by side
        (1, 32, 64, 1, 4, 1040, (1, 2, 2)),  # W_out > 512: one row per band, column chunks
        (1, 2048, 4096, 1, 4, 4, (1, 2, 2)),  # weights larger than SBUF: C_in groups
    ],
)
def test_dx_plan_fits_its_budget_and_falls_back(shape, fold_db):
    """Shrinking the budget walks every fallback (n_dy = 1, smaller units, C_in groups) down to None."""
    cfg = _cfg(*shape, compute_db=fold_db)
    full = _sbuf_bytes()
    budgets = list(range(full, 0, -max(1, full // 400)))
    results = _sweep(lambda free: _plan_dx_pointwise_strided(cfg, fold_db, free), budgets)
    plans = [(free, p) for free, p in results if p is not None]
    assert plans, "no budget produced a plan"
    for free, plan in plans:
        _check_dx_plan(cfg, plan, free, fold_db)
    assert results[-1][1] is None, "a tiny budget must return None so the dispatcher falls back to COL2IM"
    assert any(p["n_dy"] == 1 for _, p in plans), "the single-buffered dy fallback never ran"
    largest = plans[0][1]
    if largest["size"] > 1 or largest["ci_grp"] > 1:
        assert any(p["size"] < largest["size"] or p["ci_grp"] < largest["ci_grp"] for _, p in plans)


@pytest.mark.fast
def test_dx_plan_groups_weights_that_do_not_fit():
    """2048x4096 fp32 transposed weights exceed SBUF, so the full-budget plan splits C_in into groups."""
    cfg = _cfg(1, 2048, 4096, 1, 4, 4, (1, 2, 2))
    plan = _in_backend(lambda: _plan_dx_pointwise_strided(cfg, False))
    assert plan is not None and plan["ci_grp"] < cfg.n_ci


@pytest.mark.fast
@pytest.mark.parametrize(
    "shape, expect_pack",
    [
        ((6, 512, 128, 1, 108, 192, (1, 2, 2)), False),  # whole image, then row bands
        ((32, 512, 512, 1, 14, 14, (1, 2, 2)), True),  # small planes packed in batch groups
    ],
)
def test_dw_plan_shrinks_to_none(shape, expect_pack):
    """The staged dw plan shrinks its slab (rows or batch group) as the budget drops, then returns None."""
    cfg = _cfg(*shape)
    full = _sbuf_bytes()
    budgets = list(range(full, 0, -max(1, full // 400)))
    results = _sweep(lambda free: _plan_dw_pointwise_strided(cfg, free), budgets)
    plans = [p for _, p in results if p is not None]
    assert plans and all(p["pack"] == expect_pack for p in plans)
    assert results[-1][1] is None
    sizes = [p["size"] for p in plans]
    if expect_pack:
        assert sizes[0] == cfg.B and min(sizes) < cfg.B, "batch groups smaller than B never planned"
    else:
        banded = [s for s in sizes if s > 0]
        assert banded, "row bands never planned"
        step_rows = 128 // math.gcd(cfg.W_out, 128)
        assert any(s < step_rows for s in banded), "the unrounded small-band case never planned"
        assert all(s % step_rows == 0 for s in banded if s >= step_rows)
