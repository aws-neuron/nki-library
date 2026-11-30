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

"""Host checks of the grouped_mm planner: the plan trn2 picks for each device test shape, the SBUF byte counts and
budgets, plans without DMA transposes, rejected calls, and the host checks' answers."""

from typing import final

import nki.language as nl
import numpy as np
import pytest
from nkilib_src.nkilib.core.utils.kernel_helpers import div_ceil
from nkilib_src.nkilib.experimental.grouped_mm._plan import (
    MOVING_FMAX,
    PLAN_SIZE_BUDGET,
    SBUF_FMAX_BYTES,
    SBUF_RESERVE,
    Target,
    _flat_2d2d_bytes,
    _flat_2d2d_shard,
    _flat_2d3d_bytes,
    _flat_item_bytes,
    plan_2d_2d,
    plan_2d_3d,
)
from nkilib_src.nkilib.experimental.grouped_mm.grouped_mm import (
    grouped_mm_2d_2d_output_shape,
    grouped_mm_2d_2d_supported,
    grouped_mm_2d_3d_supported,
)

from test.integration.nkilib.experimental.grouped_mm.grouped_mm_cases import (
    FAST_2D_2D,
    FAST_2D_2D_PLANS,
    FAST_2D_3D,
    FAST_2D_3D_PE,
    FAST_2D_3D_PLANS,
    PLAN_ONLY_REJECTED,
    REJECTED,
)


@final
class TestGroupedMmPlan:
    """The plan trn2 picks for each device test shape, and the host checks' answers."""

    def test_plan_kernels(self) -> None:
        for case, expected in zip(FAST_2D_3D, FAST_2D_3D_PLANS, strict=True):
            rows, d, d2, e, _, dtype, lnc, b_t = case
            target = Target(lnc, False, dma_transpose=True)
            plan, reason = plan_2d_3d(rows, d, d2, e, 4 if dtype == "float32" else 2, target, b_t)
            assert plan is not None, (case, reason)
            unrolled = bool(plan.k_block or plan.k_tile)
            assert (plan.kernel, plan.use_block, bool(plan.col_chunk), unrolled) == expected, (case, plan)
        for case, (kernel, passes) in zip(FAST_2D_2D, FAST_2D_2D_PLANS, strict=True):
            rows, d1, d2, e, _, dtype, lnc = case
            plan, reason = plan_2d_2d(rows, d1, d2, e, 4 if dtype == "float32" else 2, Target(lnc, False))
            assert plan is not None, (case, reason)
            assert (plan.kernel, bool(plan.row_chunk or plan.col_chunk)) == (kernel, passes), (case, plan)

    def test_flat_item_bytes(self) -> None:
        """A row's only tile item splits its tiles over the two buffer sets, each holding the expert's weights; tiles
        loaded by DMA transpose hold no copy of the token rows."""
        d, cols, tiles = 2048, 2048, 8
        weights = 2 * (d // 128) * cols
        base = _flat_item_bytes(d, cols, tiles, 2)
        assert _flat_item_bytes(d, cols, tiles, 2, lone_x2=True) == base + weights
        assert _flat_item_bytes(d, cols, tiles, 2, a_t=True) == base - 2 * tiles * d
        assert _flat_item_bytes(d, cols, tiles, 2, a_t=True, lone_x2=True) == 192 * 1024

    def test_plan_budget(self) -> None:
        """Plans are sized at the plan-size cap with the counts they were tuned with, and kept only if they fit the
        device's budget counted exactly. The (16384, 2048) x (16, 2048, 4096) forward on trn3 at LNC=2 keeps its
        lone 8-tile item, which holds 192 KiB; under a budget below that, the per-expert kernel takes it."""
        call = (16384, 2048, 4096, 16, 2)
        trn3 = Target(2, True, dma_transpose=True)
        assert Target(2, False).sbuf_budget == SBUF_FMAX_BYTES["trn2"] - SBUF_RESERVE
        assert trn3.sbuf_budget == SBUF_FMAX_BYTES["trn3"] - SBUF_RESERVE
        assert [budget for budget, _ in trn3.plans] == [PLAN_SIZE_BUDGET, PLAN_SIZE_BUDGET, 237560]
        plan, reason = plan_2d_3d(*call, trn3)
        assert plan is not None and (plan.kernel, plan.ut, plan.p_tile, plan.col_chunk) == ("flat", 8, 1, 0), reason
        assert _flat_2d3d_bytes(2048, 4096, 2, trn3, plan) == 192 * 1024
        plan, reason = plan_2d_3d(*call, Target(2, True, True, sbuf_bytes=192 * 1024 - 1 + SBUF_RESERVE))
        assert plan is not None and plan.kernel == "ragged", (plan, reason)

    def test_plan_over_device_budget(self) -> None:
        """A plan sized at the cap whose exact count exceeds the device's budget is planned again with exact counts:
        a lone tile item with two weight copies of 1024 x 5760 does not fit trn3, so its weights load in chunks."""
        target = Target(1, True, dma_transpose=True)
        plan, reason = plan_2d_3d(128, 1024, 5760, 1, 2, target)
        assert plan is not None and plan.col_chunk, (plan, reason)
        assert _flat_2d3d_bytes(1024, 5760, 2, target, plan) <= target.sbuf_budget

    def test_plan_pe_transposes(self) -> None:
        """Without DMA transposes the plans transpose tokens on the PE and reject transposed weights, and the host
        check agrees; with 7 usable PSUM banks a 2Dx2D round holds at most 7 accumulators."""
        for rows, d, d2, e, _, dtype, lnc, b_t in FAST_2D_3D + FAST_2D_3D_PE:
            itemsize = 4 if dtype == "float32" else 2
            for platform, trn3 in (("trn2", False), ("trn3", True)):
                plan, reason = plan_2d_3d(rows, d, d2, e, itemsize, Target(lnc, trn3, False, psum_banks=7), b_t)
                case = (rows, d, d2, e, dtype, lnc, b_t, platform)
                if b_t:
                    assert plan is None and "DMA transposes" in reason, (case, plan)
                else:
                    assert plan is not None and not plan.a_t, (case, plan, reason)
                b_shape = (e, d2, d) if b_t else (e, d, d2)
                supported = grouped_mm_2d_3d_supported((rows, d), b_shape, e, dtype, platform, lnc, b_t, False)
                assert supported == (plan is not None, reason), case
        for rows, d1, d2, e, _, dtype, lnc in FAST_2D_2D:
            plan, reason = plan_2d_2d(rows, d1, d2, e, 4 if dtype == "float32" else 2, Target(lnc, False, psum_banks=7))
            assert plan is not None, reason
            if plan.kernel == "flat":
                _, cols = _flat_2d2d_shard(d1, d2, lnc)
                assert plan.psum_banks == 7 and plan.store_rows * div_ceil(cols, MOVING_FMAX) <= 7, plan
        plan, _ = plan_2d_2d(2048, 1024, 1024, 8, 2, Target(2, False, psum_banks=8))
        assert plan is not None and (plan.store_rows, plan.psum_banks) == (4, 8), plan
        plan, _ = plan_2d_2d(2048, 1024, 1024, 8, 2, Target(2, False, psum_banks=7))
        assert plan is not None and (plan.store_rows, plan.psum_banks) == (3, 7), plan

    def test_plan_2d_2d_many_experts(self) -> None:
        """The flat 2Dx2D kernel takes a call its own SBUF count fits, whatever the per-expert kernel's count of the
        experts' schedule: bf16 (32768, 4096) x (32768, 512) at LNC=1 holds 140,288 bytes with one 512-column tile
        staged, for up to 1024 experts."""
        assert _flat_2d2d_bytes(4096, 512, 2, 0) == 140288
        for e in (2, 864, 865, 1000, 1024):
            for trn3 in (False, True):
                plan, reason = plan_2d_2d(32768, 4096, 512, e, 2, Target(1, trn3))
                assert plan is not None and plan.kernel == "flat" and not plan.row_chunk, (e, trn3, plan, reason)

    def test_plan_rejects(self) -> None:
        for kernel, rows, d, d2, e, lnc in REJECTED + PLAN_ONLY_REJECTED:
            target = Target(lnc=lnc, trn3=False)
            plan, reason = (plan_2d_3d if kernel == "2d_3d" else plan_2d_2d)(rows, d, d2, e, 2, target)
            assert plan is None and reason, (kernel, rows, d, d2, e, lnc)

    def test_supported_host_checks(self) -> None:
        a, b = (2048, 512), (8, 512, 1024)
        assert grouped_mm_2d_3d_supported(a, b, 8, np.float16, "trn3_a0", 2) == (True, "")
        assert grouped_mm_2d_3d_supported(a, b, 8, nl.bfloat16, "trn2", 2) == (True, "")
        assert not grouped_mm_2d_3d_supported(a, b, 8, "float64", "trn2", 2)[0]
        assert not grouped_mm_2d_3d_supported(a, b, 8, "bfloat16", "trn1", 1)[0]
        assert not grouped_mm_2d_3d_supported(a, b, 7, "bfloat16", "trn2", 1)[0]
        assert not grouped_mm_2d_3d_supported((1 << 24, 128), (4, 128, 256), 4, "bfloat16", "trn2", 1)[0]
        assert not grouped_mm_2d_3d_supported((1024, 16384), (2, 16384, 131072), 2, "bfloat16", "trn2", 1)[0]
        assert not grouped_mm_2d_2d_supported((2048, 32768), (2048, 65536), 2, "bfloat16", "trn2", 1)[0]
        assert grouped_mm_2d_2d_output_shape((2048, 512), (2048, 1024), 8, "bfloat16", "trn2", 2) == (9, 512, 1024)
        assert grouped_mm_2d_2d_output_shape((512, 128), (512, 256), 4, "bfloat16", "trn2", 2) == (4, 128, 256)
        assert grouped_mm_2d_3d_supported(a, b, 8, "bfloat16", "trn2", 0) == (False, "lnc=0 must be at least 1")
        assert not grouped_mm_2d_2d_supported((2048, 512), (2048, 1024), 8, "bfloat16", "trn2", 0)[0]
        with pytest.raises(ValueError):
            grouped_mm_2d_2d_output_shape((64, 128), (64, 256), 4, "bfloat16", "trn2", 1)
