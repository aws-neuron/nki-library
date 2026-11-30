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

"""KV-parallel prefill attention as one walk over all Q rows (interleaved KV).

Q rows go in superchunks of R = plan.rows rows (G * seg, capped at S and halved while one superchunk's fp32 output
accumulator exceeds 64 KiB per partition), whose softmax state stays in SBUF while rolled loops walk this rank's
visible keys.
"""

from typing import Any, Callable, Sequence

import nki.isa as nisa
import nki.language as nl

from ..utils.kernel_assert import kernel_assert
from ..utils.kernel_helpers import div_ceil, get_ceil_aligned_size, get_floor_aligned_size, is_trn3_b1
from ..utils.modular_allocator import ModularAllocator
from .attention_cte import (
    _D_TILE_SIZE,
    _K_TILE_SIZE,
    _V_D_TILE_SIZE,
    _V_TILE_SIZE,
    AttnConfig,
    AttnInternalBuffers,
    AttnTileParams,
    SectionParams,
    _kvp_range_mask_enabled,
    _sbuf_scratch_budget,
    _setup_kvp_interleaved_mask,
    _setup_range_select_bounds,
)
from .attention_kv_parallel_plan import KvpWalkPlan
from .attention_segmented_cte import _load_kv_cache_kvp, _pad_block_tables
from .fused_segmented_attention import _kvp_pass_bufs, _kvp_pass_config, _kvp_segment_pass

P_MAX = nl.tile_size.pmax


class _PeakAllocator(ModularAllocator):
    """ModularAllocator that records the highest address any allocation reached (the SBUF high-water)."""

    def __init__(self):
        super().__init__()
        self.peak = 0

    def alloc_sbuf_tensor(self, *args: Any, **kwargs: Any):
        tensor = super().alloc_sbuf_tensor(*args, **kwargs)
        self.peak = max(self.peak, self.get_current_address())
        return tensor


def _sc_frontier(
    q0: "int | nisa.NkiScalar",
    rank: "int | nisa.NkiScalar",
    sc: "int | nisa.NkiScalar",
    plan: KvpWalkPlan,
    tail_keys: int,
):
    """Device scalars of superchunk sc (register arithmetic); mirrors the plan's _frontier."""
    G, bs, Lkv = plan.group_size, plan.block_size, plan.local_kv_len
    st = G * bs

    def visible(x: int | nisa.NkiScalar):
        # x is a device scalar: it has // and % but no divmod.
        part = nisa.scalar_alu(nisa.scalar_alu(x % st - rank * bs, 0, nl.maximum), bs, nl.minimum)
        return nisa.scalar_alu((x // st) * bs + part, Lkv, nl.minimum)

    p0 = q0 + sc * plan.rows
    e_keys = visible(p0 + 1)
    f_keys = visible(p0 + plan.rows)
    top = nisa.scalar_alu(
        get_ceil_aligned_size(f_keys, _K_TILE_SIZE), get_ceil_aligned_size(Lkv, _K_TILE_SIZE), nl.minimum
    )
    band_start = top - plan.band_tiles * _K_TILE_SIZE
    deep_vis = get_floor_aligned_size(nisa.scalar_alu(band_start, e_keys, nl.minimum), _K_TILE_SIZE)
    n_main = deep_vis // plan.seg_size  # device scalars have // and % but no divmod
    n_tail = (deep_vis - n_main * plan.seg_size) // tail_keys if tail_keys else 0
    junc_start = n_main * plan.seg_size + n_tail * tail_keys
    n_junc = (band_start - junc_start) // _K_TILE_SIZE
    return p0, band_start, n_main, n_tail, junc_start, n_junc


def _at(
    view: nl.NkiTensor,
    pattern: list[list[int]],
    idx: "int | nisa.NkiScalar",
    static_view: Callable[[], nl.NkiTensor],
):
    """``pattern`` at row ``idx`` of dim 0 of ``view``: ``static_view()`` when idx is a Python int.

    A device-scalar row needs .ap with scalar_offset; ``static_view`` addresses the same elements as a view.
    """
    if isinstance(idx, int):
        return static_view()
    return view.ap(pattern=pattern, offset=0, scalar_offset=idx, indirect_dim=0)


def _section(atp: AttnTileParams, section_idx: int):
    return SectionParams(
        section_idx=section_idx,
        section_offset=0,
        section_offset_active=0,
        next_section_offset_active=atp.section_len,
        section_contains_prefix=False,
        next_section_contains_prefix=False,
        kv_section_idx=0,
    )


def _finalize(
    state: AttnInternalBuffers,
    v_scale_sb: nl.NkiTensor | None,
    allocator: ModularAllocator,
    num_groups: int,
    head_dim: int,
    out_dtype: nl.DType,
    writes: list[tuple[nl.NkiTensor, int, int]],
):
    """o * (1 / sum) [* v_scale] into one SBUF block, one Q group per Vector or Scalar instruction.

    Each (destination, first group, groups) of writes is one DMA, issued once its last group is normalized, on the
    Act queue: the Sync queue carries the next Q stage-in.
    """
    nisa.reciprocal(state.exp_sum_reciprocal, state.exp_running_sum)
    scale_cols = state.exp_sum_reciprocal
    if v_scale_sb is not None:
        scale_cols = allocator.alloc_sbuf_tensor(shape=(P_MAX, num_groups), dtype=nl.float32)
        nisa.tensor_scalar(dst=scale_cols, data=state.exp_sum_reciprocal, op0=nl.multiply, operand0=v_scale_sb)
    d_tile = min(head_dim, _V_D_TILE_SIZE)
    blk = allocator.alloc_sbuf_tensor(shape=(P_MAX, num_groups, head_dim), dtype=out_dtype)
    pending = sorted(writes, key=lambda w: w[1])
    for group in range(num_groups):
        for d_idx in range(div_ceil(head_dim, d_tile)):
            dst = blk[:, group, nl.ds(d_idx * d_tile, d_tile)]
            src = state.o_acc_sb[group][d_idx]
            if group % 2 == 0:
                nisa.tensor_scalar(
                    dst=dst, data=src, op0=nl.multiply, operand0=scale_cols[:, group], engine=nisa.engine.vector
                )
            else:
                nisa.activation(dst=dst, op=nl.copy, data=src, scale=scale_cols[:, group])
        while pending and pending[0][1] + pending[0][2] == group + 1:
            dst, g0, n = pending.pop(0)
            nisa.dma_copy(dst=dst, src=blk[:, nl.ds(g0, n), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)


def kvp_walk(
    q_full: nl.NkiTensor,
    head0: int,
    plan: KvpWalkPlan,
    k_cache: nl.NkiTensor,
    v_cache: nl.NkiTensor,
    block_tables: nl.NkiTensor,
    kvp_q_offset: nl.NkiTensor,
    kvp_rank_id: nl.NkiTensor,
    scale: float,
    k_scale: nl.NkiTensor | None,
    v_scale: nl.NkiTensor | None,
    fp8_packed: bool,
    allow_vector_exp: bool,
    partial: Sequence[nl.NkiTensor],
    neg_max: Sequence[nl.NkiTensor],
    sum_recip: Sequence[nl.NkiTensor],
) -> None:
    """
    Attention of heads [head0, head0 + plan.heads_per_nc) of q_full over this rank's interleaved KV.

    Args:
        q_full (nl.NkiTensor): [total_heads, S, D], all ranks' Q heads (rank-major), HBM.
        head0 (int): first head of this NeuronCore.
        plan (KvpWalkPlan): trace-time plan (attention_kv_parallel_plan.plan_kvp_walk); R = plan.rows.
        k_cache, v_cache, block_tables: this rank's paged KV cache and block table row 0.
        kvp_q_offset (nl.NkiTensor): [1, 1] int32, global position of Q row 0.
        kvp_rank_id (nl.NkiTensor): [1, 1] int32, this rank's index in the KV-parallel group.
        scale (float): softmax scale.
        k_scale, v_scale (Optional[nl.NkiTensor]): [128, 1] fp32 KV dequantization scales, or None.
        fp8_packed (bool): K uses the packed FP8 layout.
        allow_vector_exp (bool): allow the Vector Engine exp on trn3.
        partial (Sequence[nl.NkiTensor]): two [total_heads, S // 2, D] q.dtype tensors, the normalized partial
            output (times v_scale). Part p holds half p of every superchunk: with B = R / 2, its row r is
            row (r // B) * R + p * B + r % B.
        neg_max, sum_recip (Sequence[nl.NkiTensor]): two [total_heads, 128, S // 256] fp32 tensors, -max and
            1 / sum; element [h, i, g] of part p is part row 128 * g + i of head h.

    Returns:
        None: partial, neg_max and sum_recip are written in place.

    Notes:
        - Precondition, as on every path: the cache covers what the last row sees, N_r(q0 + S) <= local_kv_len.
        - Per superchunk, rank r's visible local keys end at the frontier F = N_r(p0 + R), computed on device from
          kvp_q_offset and kvp_rank_id. The band, the last band_tiles 512-key tiles below T = 512 * ceil(F / 512),
          holds the superchunk's diagonal and is the only masked part; every older key is visible to every row.
          The band pass seeds the softmax state, rolled unmasked loops over the older keys update it, and the
          finalize writes the normalized partial and the stats once per (superchunk, head).
        - The band's static bounds plan.skip_adj and plan.vis_adj are derived in the KvpWalkPlan
          docstring (attention_kv_parallel_plan).
    """
    G, bs, D, seg = (plan.group_size, plan.block_size, plan.head_dim, plan.seg_size)
    R, n_sc, band_t, heads = (plan.rows, plan.num_superchunks, plan.band_tiles, plan.heads_per_nc)
    total_heads = q_full.shape[0]
    num_groups = R // P_MAX
    seg_t = seg // _K_TILE_SIZE
    tail_t = seg_t // 2
    # Resident window: with no prior (G * Lkv == S) and two superchunks, all local K/V stay in SBUF and every pass is
    # static.
    resident = plan.resident_window
    deep = not resident and (plan.emit_main or plan.emit_tail or plan.emit_junction)
    deep_t = max(seg_t if plan.emit_main else 0, tail_t if plan.emit_tail else 0, 1 if plan.emit_junction else 0)
    v_per_k = _K_TILE_SIZE // _V_TILE_SIZE
    num_d_tiles = div_ceil(D, _D_TILE_SIZE)
    d_par = min(D, _D_TILE_SIZE)
    num_d_free = div_ceil(D, _V_D_TILE_SIZE)
    d_free = min(D, _V_D_TILE_SIZE)

    allocator = _PeakAllocator()
    k_scale_sb = None
    if k_scale is not None:
        k_scale_sb = allocator.alloc_sbuf_tensor(shape=(P_MAX, 1), dtype=nl.float32)
        nisa.dma_copy(dst=k_scale_sb, src=k_scale)
    v_scale_sb = None
    if v_scale is not None:
        v_scale_sb = allocator.alloc_sbuf_tensor(shape=(P_MAX, 1), dtype=nl.float32)
        nisa.dma_copy(dst=v_scale_sb, src=v_scale)

    # Runtime frontier inputs and the (1, 1) offsets the gathers (SBUF) and mask setups (HBM) read.
    q0_sb = allocator.alloc_sbuf_tensor((1, 1), nl.int32)
    nisa.dma_copy(dst=q0_sb, src=kvp_q_offset)
    rank_sb = allocator.alloc_sbuf_tensor((1, 1), nl.int32)
    nisa.dma_copy(dst=rank_sb, src=kvp_rank_id)
    q0 = nisa.scalar_load(q0_sb)
    rank = nisa.scalar_load(rank_sb)
    p0_sb = allocator.alloc_sbuf_tensor((1, 1), nl.int32)
    band_blk_sb = allocator.alloc_sbuf_tensor((1, 1), nl.int32)
    deep_blk_sb = allocator.alloc_sbuf_tensor((1, 1), nl.int32)
    junc_blk_sb = allocator.alloc_sbuf_tensor((1, 1), nl.int32)
    p0_hbm = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.private_hbm, name="kvp_walk_p0")
    band_blk_hbm = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.private_hbm, name="kvp_walk_band_blk")
    junc_blk_hbm = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.private_hbm, name="kvp_walk_junc_blk")

    # A gather reads at most up to the frontier rounded up to a K tile, which stays within the padding.
    bt = _pad_block_tables(block_tables=block_tables, num_blocks_per_seg=seg // bs, allocator=allocator)

    # Softmax state of one (superchunk, head), at static addresses below every pass's scratch.
    state = AttnInternalBuffers()
    state.zero_bias_tensor = allocator.alloc_sbuf_tensor(shape=(P_MAX, 1), dtype=nl.float32)
    nisa.memset(state.zero_bias_tensor, 0.0)
    # A static write into each exchange buffer before the loops: writes at runtime offsets inside a loop do not
    # count toward an HBM tensor's live range, so the allocator could otherwise place it over loop temporaries.
    for p in range(2):
        nisa.dma_copy(
            dst=partial[p][head0, nl.ds(0, 1), :],
            src=q_full[head0, nl.ds(0, 1), :],
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.sync,
        )
        for out in (neg_max[p], sum_recip[p]):
            nisa.dma_copy(
                dst=out[head0, nl.ds(0, 1), nl.ds(0, 1)],
                src=state.zero_bias_tensor[nl.ds(0, 1), :],
                dge_mode=nisa.dge_mode.hwdge,
                engine=nisa.engine.sync,
            )
    state.mm1_running_max = allocator.alloc_sbuf_tensor(shape=(P_MAX, num_groups), dtype=nl.float32)
    state.mm1_running_max_pos = None
    if allow_vector_exp and is_trn3_b1():
        state.mm1_running_max_pos = allocator.alloc_sbuf_tensor(shape=(P_MAX, num_groups), dtype=nl.float32)
    state.exp_running_sum = allocator.alloc_sbuf_tensor(shape=(P_MAX, num_groups), dtype=nl.float32)
    state.exp_sum_reciprocal = allocator.alloc_sbuf_tensor(shape=(P_MAX, num_groups), dtype=nl.float32)
    state.o_acc_sb = allocator.alloc_sbuf_tensor(
        shape=(P_MAX, d_free),
        dtype=nl.float32,
        block_dim=[num_groups, num_d_free],
        num_free_tiles=[num_groups, num_d_free],
    )

    def kv_bufs(num_k_tiles: int):
        k_sb = allocator.alloc_sbuf_tensor(
            shape=(d_par, _K_TILE_SIZE),
            dtype=k_cache.dtype,
            block_dim=[num_k_tiles, num_d_tiles],
            num_free_tiles=[num_k_tiles, num_d_tiles],
            align_to=32,
        )
        v_sb = allocator.alloc_sbuf_tensor(
            shape=(_V_TILE_SIZE, d_free),
            dtype=v_cache.dtype,
            block_dim=[num_k_tiles * v_per_k, num_d_free],
            num_free_tiles=[num_k_tiles * v_per_k, num_d_free],
        )
        return k_sb, v_sb

    # Band K/V of one superchunk; in the resident window, tiles [sc * band_t, (sc + 1) * band_t) are superchunk sc's.
    k_band, v_band = kv_bufs(n_sc * band_t if resident else band_t)
    k_deep, v_deep = kv_bufs(deep_t) if deep else (None, None)
    junc_ubs = (
        allocator.alloc_sbuf_tensor(shape=(P_MAX, num_groups), dtype=nl.float32)
        if deep and plan.emit_junction
        else None
    )

    q_stage = nl.ndarray((1, R, D), dtype=q_full.dtype, buffer=nl.private_hbm, name="kvp_walk_q_stage")

    def pass_cfg(
        num_k_tiles: int,
        v_sb: list[list[nl.NkiTensor]],
        masked: bool,
        seg_hbm: nl.NkiTensor | None = None,
        skip_adj: int | None = None,
        vis_adj: int | None = None,
    ):
        """(ac, atp, bufs) of one pass into the SBUF state; the finalize normalizes and writes the output."""
        ac, atp = _kvp_pass_config(
            seqlen_q=R,
            num_k_tiles=num_k_tiles,
            v_sbuf=v_sb[: num_k_tiles * v_per_k],
            head_dim=D,
            dtype=q_full.dtype,
            scale=scale,
            masked=masked,
            block_size=bs,
            kvp_rank_id=kvp_rank_id if masked else None,
            kvp_group_size=G if masked else 0,
            kvp_seg_block_offset=seg_hbm,
            allow_vector_exp=allow_vector_exp,
            kvp_skip_adj=skip_adj,
            kvp_vis_adj=vis_adj,
        )
        return ac, atp, _kvp_pass_bufs(state, k_scale_sb)

    def band_cfg():
        return pass_cfg(
            num_k_tiles=band_t,
            v_sb=v_band,
            masked=True,
            seg_hbm=band_blk_hbm,
            skip_adj=plan.skip_adj,
            vis_adj=plan.vis_adj,
        )

    if resident:
        # Superchunk 0: the band alone. Superchunk 1: the band, then a static deep pass over superchunk 0's keys.
        bands = [band_cfg(), band_cfg()]
        main = pass_cfg(num_k_tiles=band_t, v_sb=v_band, masked=False)
        tail = junc = None
    else:
        bands = [band_cfg()]
        main = pass_cfg(num_k_tiles=seg_t, v_sb=v_deep, masked=False) if deep and plan.emit_main else None
        tail = pass_cfg(num_k_tiles=tail_t, v_sb=v_deep, masked=False) if deep and plan.emit_tail else None
        junc = (
            pass_cfg(num_k_tiles=1, v_sb=v_deep, masked=True, seg_hbm=junc_blk_hbm)
            if deep and plan.emit_junction
            else None
        )
    sp_band = _section(bands[0][1], 0)
    sp_deep = _section(bands[0][1], 1)
    if junc is not None:
        # The junction steps its own key-index bounds down per trip, which only the range-select mask reads.
        kernel_assert(
            _kvp_range_mask_enabled(G, bs), f"the junction pass needs the range-select mask (G {G}, block_size {bs})"
        )
        junc_base = _kvp_pass_bufs(state, k_scale_sb)
        junc[2].range_sel_ubs = junc_ubs

    o_head_pat = [[D, R], [1, D]]
    last_q_idx = total_heads * n_sc - 1
    q_view = q_full.reshape((total_heads * n_sc, R, D))
    hwdge = nisa.dge_mode.hwdge

    def run_pass(
        cfg: tuple[AttnConfig, AttnTileParams, AttnInternalBuffers],
        k_sb: list[list[nl.NkiTensor]],
        v_sb: list[list[nl.NkiTensor]],
        sp: SectionParams,
        scratch_addr: int,
        first_tile: int = 0,
    ):
        ac, atp, bufs = cfg
        n = atp.num_k_tiles_per_section
        _kvp_segment_pass(
            ac=ac,
            atp=atp,
            sp=sp,
            bufs=bufs,
            k_sbuf=k_sb[first_tile : first_tile + n],
            v_sbuf=v_sb[first_tile * v_per_k : (first_tile + n) * v_per_k],
            q=q_stage,
            allocator=allocator,
            scratch_addr=scratch_addr,
            seed_acc=sp.section_idx == 0,
        )

    def gather(
        k_sb: list[list[nl.NkiTensor]],
        v_sb: list[list[nl.NkiTensor]],
        blk_sb: nl.NkiTensor,
        num_keys: int,
        scratch_addr: int,
    ):
        allocator.set_current_address(scratch_addr)
        _load_kv_cache_kvp(
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=bt,
            k_sbuf=k_sb,
            v_sbuf=v_sb,
            b_i=0,
            h_i=0,
            block_table_offset=blk_sb,
            num_blocks=num_keys // bs,
            allocator=allocator,
            k_pre_transposed=False,
            fp8_packed=fp8_packed,
        )

    def stage_q(q_idx: int | nisa.NkiScalar):
        nisa.dma_copy(
            dst=q_stage[0],
            src=_at(view=q_view, pattern=o_head_pat, idx=q_idx, static_view=lambda: q_view[q_idx]),
            dge_mode=hwdge,
            engine=nisa.engine.sync,
        )

    def out_slots(sc: int | nisa.NkiScalar, h: int | nisa.NkiScalar):
        """(partial destination, first Q group, groups) of this (superchunk, head), and its stats (destination, source).

        Half p of the superchunk's rows goes to part p at part rows [sc * R / 2, (sc + 1) * R / 2).
        """
        half = num_groups // 2
        o_pat = [[D, P_MAX], [P_MAX * D, half], [1, D]]
        st_pat = [[n_sc * half, P_MAX], [1, half]]
        stats = (state.mm1_running_max, state.exp_sum_reciprocal)
        o_slots, st_slots = [], []
        for p in range(2):
            part_view = partial[p].reshape((total_heads * n_sc, R // 2, D))
            o_idx = (head0 + h) * n_sc + sc
            o_dst = _at(
                view=part_view,
                pattern=o_pat,
                idx=o_idx,
                static_view=lambda: part_view[o_idx].reshape_dim(0, (half, P_MAX)).permute((1, 0, 2)),
            )
            o_slots.append((o_dst, p * half, half))
            for out, src in zip((neg_max, sum_recip), stats):
                out_view = out[p].reshape((total_heads * P_MAX * n_sc, half))
                st_idx = (head0 + h) * P_MAX * n_sc + sc
                dst = _at(
                    view=out_view,
                    pattern=st_pat,
                    idx=st_idx,
                    static_view=lambda: out[p][head0 + h, :, nl.ds(sc * half, half)],
                )
                st_slots.append((dst, src[:, nl.ds(p * half, half)]))
        return o_slots, st_slots

    def write_stats(sc: int | nisa.NkiScalar, h: int | nisa.NkiScalar):
        """This (superchunk, head)'s -max and 1 / sum, from SBUF into the exchange buffers."""
        for dst, src in out_slots(sc, h)[1]:
            nisa.dma_copy(dst=dst, src=src, dge_mode=hwdge)

    def setup_superchunk(sc: int | nisa.NkiScalar, band: tuple[AttnConfig, AttnTileParams, AttnInternalBuffers]):
        """Frontier scalars of superchunk sc, its band K/V (unless resident) and mask bounds, outside the head loop."""
        p0, band_start, n_main, n_tail, junc_start, n_junc = _sc_frontier(
            q0=q0, rank=rank, sc=sc, plan=plan, tail_keys=tail_t * _K_TILE_SIZE
        )
        nisa.scalar_store(p0_sb, p0)
        nisa.dma_copy(dst=p0_hbm, src=p0_sb, dge_mode=hwdge, engine=nisa.engine.sync)
        nisa.scalar_store(band_blk_sb, band_start // bs)
        nisa.dma_copy(dst=band_blk_hbm, src=band_blk_sb, dge_mode=hwdge, engine=nisa.engine.sync)
        if not resident:
            sc_addr = allocator.get_current_address()
            gather(k_sb=k_band, v_sb=v_band, blk_sb=band_blk_sb, num_keys=band_t * _K_TILE_SIZE, scratch_addr=sc_addr)
            allocator.set_current_address(sc_addr)
        _setup_range_select_bounds(
            ac=band[0],
            atp=band[1],
            bufs=band[2],
            allocator=allocator,
            cp_offset=p0_hbm,
            prior_used_len=None,
            bound_min=None,
            bound_max=None,
            batch_id=0,
        )
        _setup_kvp_interleaved_mask(ac=band[0], atp=band[1], bufs=band[2], allocator=allocator)
        junc_blk = None
        if junc is not None:
            junc_blk = junc_start // bs
            nisa.scalar_store(junc_blk_sb, junc_blk)
            nisa.dma_copy(dst=junc_blk_hbm, src=junc_blk_sb, dge_mode=hwdge, engine=nisa.engine.sync)
            _setup_range_select_bounds(
                ac=junc[0],
                atp=junc[1],
                bufs=junc_base,
                allocator=allocator,
                cp_offset=p0_hbm,
                prior_used_len=None,
                bound_min=None,
                bound_max=None,
                batch_id=0,
            )
            _setup_kvp_interleaved_mask(ac=junc[0], atp=junc[1], bufs=junc_base, allocator=allocator)
        return n_main, n_tail, junc_blk, n_junc

    def head_body(
        sc: int | nisa.NkiScalar,
        h: int | nisa.NkiScalar,
        band: tuple[AttnConfig, AttnTileParams, AttnInternalBuffers],
        trips: tuple[nisa.NkiScalar, int | nisa.NkiScalar, nisa.NkiScalar | None, nisa.NkiScalar],
        scratch_addr: int,
    ):
        """One (superchunk, head): band pass, deep passes, the next Q stage-in, finalize, stats."""
        n_main, n_tail, junc_blk, n_junc = trips
        allocator.set_current_address(scratch_addr)
        run_pass(
            cfg=band,
            k_sb=k_band,
            v_sb=v_band,
            sp=sp_band,
            scratch_addr=scratch_addr,
            first_tile=sc * band_t if resident else 0,
        )
        if resident and sc == 1:
            run_pass(cfg=main, k_sb=k_band, v_sb=v_band, sp=sp_deep, scratch_addr=scratch_addr)
        if main is not None and not resident:

            def main_trip(t: nisa.NkiScalar):
                nisa.scalar_store(deep_blk_sb, t * (seg // bs))
                gather(k_sb=k_deep, v_sb=v_deep, blk_sb=deep_blk_sb, num_keys=seg, scratch_addr=scratch_addr)
                run_pass(cfg=main, k_sb=k_deep, v_sb=v_deep, sp=sp_deep, scratch_addr=scratch_addr)

            nl.fori_loop(0, n_main, main_trip)
        if tail is not None:

            def tail_trip(t: nisa.NkiScalar):
                nisa.scalar_store(deep_blk_sb, n_main * (seg // bs) + t * (tail_t * _K_TILE_SIZE // bs))
                gather(
                    k_sb=k_deep,
                    v_sb=v_deep,
                    blk_sb=deep_blk_sb,
                    num_keys=tail_t * _K_TILE_SIZE,
                    scratch_addr=scratch_addr,
                )
                run_pass(cfg=tail, k_sb=k_deep, v_sb=v_deep, sp=sp_deep, scratch_addr=scratch_addr)

            nl.fori_loop(0, n_tail, tail_trip)
        if junc is not None:
            nisa.tensor_copy(dst=junc_ubs, src=junc_base.range_sel_ubs)

            def junc_trip(t: nisa.NkiScalar):
                nisa.scalar_store(deep_blk_sb, junc_blk + t * (_K_TILE_SIZE // bs))
                gather(k_sb=k_deep, v_sb=v_deep, blk_sb=deep_blk_sb, num_keys=_K_TILE_SIZE, scratch_addr=scratch_addr)
                run_pass(cfg=junc, k_sb=k_deep, v_sb=v_deep, sp=sp_deep, scratch_addr=scratch_addr)
                nisa.tensor_scalar(dst=junc_ubs, data=junc_ubs, op0=nl.subtract, operand0=float(_K_TILE_SIZE))

            nl.fori_loop(0, n_junc, junc_trip)
        # This head's passes are done with q_stage: stage the next (superchunk, head)'s Q under the finalize.
        nxt = h + 1
        wrap = nxt // heads  # device scalars have // and % but no divmod
        nxt_idx = (head0 + nxt - wrap * heads) * n_sc + sc + wrap
        stage_q(nisa.scalar_alu(nxt_idx, last_q_idx, nl.minimum))
        allocator.set_current_address(scratch_addr)
        _finalize(
            state=state,
            v_scale_sb=v_scale_sb,
            allocator=allocator,
            num_groups=num_groups,
            head_dim=D,
            out_dtype=partial[0].dtype,
            writes=out_slots(sc, h)[0],
        )
        write_stats(sc, h)

    def head_loop(body: Callable[[int | nisa.NkiScalar], None]):
        if heads == 1:
            body(0)
        else:
            nl.fori_loop(0, heads, body)

    stage_q(head0 * n_sc)
    if resident:
        k_blk0 = allocator.alloc_sbuf_tensor((1, 1), nl.int32)
        nisa.memset(k_blk0, 0)
        gather(
            k_sb=k_band,
            v_sb=v_band,
            blk_sb=k_blk0,
            num_keys=n_sc * band_t * _K_TILE_SIZE,
            scratch_addr=allocator.get_current_address(),
        )
    sc_addr = allocator.get_current_address()

    def superchunk(sc: int | nisa.NkiScalar):
        allocator.set_current_address(sc_addr)
        band = bands[sc] if resident else bands[0]
        trips = setup_superchunk(sc, band)
        scratch_addr = allocator.get_current_address()
        head_loop(lambda h: head_body(sc=sc, h=h, band=band, trips=trips, scratch_addr=scratch_addr))

    if resident or n_sc == 1:
        # The resident window's two superchunks run different passes, so they are static.
        for sc in range(n_sc):
            superchunk(sc)
    else:
        nl.fori_loop(0, n_sc, superchunk)

    budget = _sbuf_scratch_budget()
    kernel_assert(
        allocator.peak <= budget, f"KVP walk SBUF high-water {allocator.peak} B exceeds the budget {budget} B"
    )
