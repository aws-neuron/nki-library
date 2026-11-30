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

"""Table-driven hot-expert copies (EPLB) for the shard-on-I DLoC MoE of the c512 decode kernel.

With VLLM_NEURON_MEGA_MOE_ZHT=1 every MoE layer traces the copy support and the runtime input ``eplb_table`` alone
places the copies, so one NEFF serves every placement (an all-ordinary table means no copies)."""

import os as _os

import nki.isa as nisa
import nki.language as nl

from ...utils.dma_names import dma_name, inst_name
from ...utils.kernel_assert import kernel_assert
from .projection_mx_constants import (
    GATE_FUSED_IDX,
    SBUF_QUADRANT_SIZE,
    SCALE_P_ELEM_PER_QUADRANT,
    UP_FUSED_IDX,
    _q_width,
)

# Shapes: T = 512 (one 128-token static block and up to 3 dynamic overflow blocks), E_L = 1 (expert id = rank id),
# LNC = 1.
#
# eplb_table [L, 1, 16] int32 per rank and layer (the m = 1 layout, "zht16"):
#   [0] role (0 ordinary, 1 home of a hot expert e, 2 host of e), [1] cx (home: its host; host: e; ordinary: own id),
#   [4] element offset of cx's affinity column in the gathered affinities (cx * T_shard), or ZHT_OOB on an ordinary
#       rank (the DGE then skips the column load),
#   fp32 [8] 8 * is_home, [9] 64 * is_host, [10] 1024 * is_host, [11] host: (e * T_shard - ZHT_OOB) / 1024 (else 0),
#   [12] ZHT_OOB; the other words are 0.
# A host's expert_* weight stacks hold e's weights at that layer (pack data); eplb_own_* hold its own weights.
#
# Runtime rule (home and host derive it from the same gathered affinities, so they always agree):
#   - the home e skips its first overflow block when its host is valid: fori_loop(k, n_ov), k = [count(host) == 0];
#   - a valid host (count(own) == 0) takes e's list[128:256] into its static row and e's affinity column into its own
#     column slice (zht_aff_overwrite);
#   - an invalid host (count(own) > 0) reloads its own weights in a 0/1-trip loop and runs as an ordinary rank.
# Every routed (token, expert) pair is computed exactly once, with its expert's weights and affinity, for any table and
# any routing; a stale table costs time only. Same-chip copies are bit-exact; a copy on another chip changes only the
# summation order of the EP ReduceScatter.
_ZHT_RAW = _os.environ.get("VLLM_NEURON_MEGA_MOE_ZHT", "").strip()
kernel_assert(_ZHT_RAW in ("", "0", "1"), f"VLLM_NEURON_MEGA_MOE_ZHT must be 0 or 1, got {_ZHT_RAW!r}")
_ZHT = _ZHT_RAW == "1"
# element offset past the gathered affinity tensor ([T, W] = 512 x 128): the DGE skips the DMA
ZHT_OOB = 65536
ZHT_TAB_W = 16

# VLLM_NEURON_MEGA_MOE_ZHT_M2=1 (with MOE_ZHT=1): up to two hosts per hot expert. The m = 2 table layout ("zht16m2")
# adds words 2, 5, 6, 7, 13, 14, 15 to zht16 (a plan with at most one host per expert can be written in it too):
#   [2] cx2 (home: its second host; second host: the first host), [5] cx2 * T_shard or ZHT_OOB (loaded into partition
#   64 of the routing tile like cx into 32), fp32 [6] 1024 + 1024 is_host2, [7] 2048 - 1024 is_host2 (the stage
#   offsets, on every rank), [13] 1.0 is_home2, [14] 128 j on host j (the hosted block's list offset), [15] 32 is_host2.
# Rule (prefix): host 1 takes e's list[128:256] when it is empty; host 2 takes list[256:384] when it and host 1 are
# empty; the home skips k = v1 + v1 v2 overflow blocks. The packed loop word is n_ov + 8 k + 32 x + 64 inv, with x =
# [host 1 not empty] on a second host (it then does not take), so the loops read k = (p // 8) % 4. Three more slots of
# the decision row hold the terms, so the reduce adds them (no add ops).
# Table contract: a build with MOE_ZHT_M2=1 needs zht16m2 tables, and a build without it needs zht16 tables (or zht16m2
# tables with at most one host per expert, which read the same there). The kernel cannot detect a mismatch, so whatever
# produces eplb_table must match the build. On a build without MOE_ZHT_M2, a zht16m2 second host runs as another first
# host and e's list[128:256] is computed twice. On an MOE_ZHT_M2 build, a zht16 table has zero stage offsets and take
# thresholds, so the hosts' static rows fall out of range while the home still skips the hosted blocks, and those
# tokens are dropped.
_ZHT_M2_RAW = _os.environ.get("VLLM_NEURON_MEGA_MOE_ZHT_M2", "").strip()
kernel_assert(_ZHT_M2_RAW in ("", "0", "1"), f"VLLM_NEURON_MEGA_MOE_ZHT_M2 must be 0 or 1, got {_ZHT_M2_RAW!r}")
kernel_assert(
    _ZHT_M2_RAW != "1" or _ZHT, f"VLLM_NEURON_MEGA_MOE_ZHT_M2=1 needs VLLM_NEURON_MEGA_MOE_ZHT=1, got {_ZHT_RAW!r}"
)
_ZHT_M2 = _ZHT_M2_RAW == "1" and _ZHT

# per-layer context, set by the mega kernel around each layer's _decode_layer_body (None = no copy support)
EPLB = [None]


def zht_extra_slots() -> int:
    """Decision-row slots beyond the m = 1 layout (MOE_ZHT_M2: the s + 1 .. s + 3 terms)."""
    return 3 if _ZHT_M2 and EPLB[0] is not None else 0


def zht_on() -> bool:
    """MOE_ZHT knob (the mega kernel sets the per-layer context only when it is on and eplb_table is given)."""
    return _ZHT


def zht_layer_on() -> bool:
    """MOE_ZHT copy support is traced in the current layer."""
    return _ZHT and EPLB[0] is not None


def _uq(base):
    from .all_expert_mx_impl import _uniq_name

    return _uniq_name(base)


def _ts(dst, data, op0, operand0, name, op1=None, operand1=None):
    kw = dict(dst=dst, data=data, op0=op0, operand0=operand0, engine=nisa.engine.vector, name=inst_name(name))
    if op1 is not None:
        kw.update(op1=op1, operand1=operand1)
    nisa.tensor_scalar(**kw)


def _tt(dst, a, b, op, name):
    nisa.tensor_tensor(dst=dst, data1=a, data2=b, op=op, engine=nisa.engine.vector, name=inst_name(name))


def eplb_prepare_affinity(expert_affinities, T, T_shard, n_experts, col_offset):
    """Called by the expert-major affinity slice: loads the layer's table row and sets the cx column register and the
    fp32 weights F. Depends on the table only, so it runs off the routing chain."""
    ctx = EPLB[0]
    W = expert_affinities.shape[1]
    tw = ctx["tab"].shape[-1]
    kernel_assert(tw == ZHT_TAB_W, f"MOE_ZHT: eplb_table width {tw} must be {ZHT_TAB_W}")
    tab_sb = nl.ndarray((1, tw), dtype=nl.int32, buffer=nl.sbuf, name=_uq("eplb_tab_sb"))
    nisa.dma_copy(
        src=ctx["tab"],
        dst=tab_sb,
        engine=nisa.engine.sync,
        dge_mode=nisa.dge_mode.hwdge,
        name=dma_name("eplb_tab_load"),
    )
    ctx["aff"] = (expert_affinities, W, T_shard, T // T_shard)
    ctx["col_offset"] = col_offset
    kernel_assert(
        W == n_experts and T_shard == 4, f"MOE_ZHT: needs the flat affinity layout and T_shard 4, got W={W}, {T_shard=}"
    )
    kernel_assert(T * W <= ZHT_OOB, f"MOE_ZHT: ZHT_OOB={ZHT_OOB} must lie past the gathered affinities ({T} x {W})")
    ctx["reg_x"] = nisa.scalar_load(tab_sb[0:1, 4:5])  # cx column offset, or ZHT_OOB (skip) on an ordinary rank
    # F = [8 is_home, 64 is_host, 1024 is_host, host: (e T_shard - OOB) / 1024, OOB, 0, 0, 0]
    ctx["F"] = tab_sb.view(nl.float32)[0:1, 8:16]
    if _ZHT_M2:
        ctx["reg_x2"] = nisa.scalar_load(tab_sb[0:1, 5:6])  # cx2 column offset, or ZHT_OOB
        ctx["K"] = tab_sb.view(nl.float32)[0:1, 6:8]  # stage offsets [1024 + 1024 is_host2, 2048 - 1024 is_host2]


def eplb_find_loads(dst_f32_sb, T, col_offset):
    """Routing search: the cx expert column -> partition 32 of the [pmax, T] fp32 tile (same pattern as the own column's
    direct load), so one nonzero_with_count yields both lists. The tile is zero-filled, so the load that the DGE skips
    on an ordinary rank leaves an empty p32 list. Issued on ACT, which is idle there; on Sync it delayed the static IO
    triggers that the loop-boundary drain waits for."""
    ctx = EPLB[0]
    aff, W, T_shard, n_ranks = ctx["aff"]
    kernel_assert(
        tuple(dst_f32_sb.shape[1:]) == (T,) and T == n_ranks * T_shard,
        f"MOE_ZHT: find rows need T = n_ranks * T_shard, got {dst_f32_sb.shape}, {T=}, {n_ranks=}, {T_shard=}",
    )
    ctx["find_loaded"] = True
    nisa.dma_copy(
        src=aff.ap(
            pattern=[[W * T, 1], [W * T_shard, n_ranks], [1, T_shard]],
            offset=col_offset,
            scalar_offset=ctx["reg_x"],
            indirect_dim=1,
        ),
        dst=dst_f32_sb[32:33, :].reshape((1, n_ranks, T_shard)),
        oob_mode=nisa.oob_mode.skip,
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.scalar,
        name=dma_name("eplb_find_affinity_p32"),
    )
    if _ZHT_M2:
        nisa.dma_copy(
            src=aff.ap(
                pattern=[[W * T, 1], [W * T_shard, n_ranks], [1, T_shard]],
                offset=col_offset,
                scalar_offset=ctx["reg_x2"],
                indirect_dim=1,
            ),
            dst=dst_f32_sb[64:65, :].reshape((1, n_ranks, T_shard)),
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.hwdge,
            engine=nisa.engine.scalar,
            name=dma_name("eplb_find_affinity_p64"),
        )


def zht_bounds(dims, dynamism_cfg, routed_sb, dec_sb, name_tag):
    """After the routing search and before the overflow-block reduce: ext = 8 k + 64 inv goes into the last slot of
    the own decision row dec_sb[0, n_dyn] (the routing search leaves that slot free), so the reduce yields the packed
    loop-bounds word n_ov + 8 k + 64 inv. k = [count(cx) == 0] on a home, inv = [count(own) > 0] on a host; both are
    0 on an ordinary rank (table weights 0). MOE_ZHT_M2: the row has three more spare slots, and the four terms 8 v1,
    64 inv, 8 v1 v2 and 32 x go into dec_sb[0, n_dyn : n_dyn + 4], so the reduce yields n_ov + 8 k + 32 x + 64 inv."""
    ctx = EPLB[0]
    kernel_assert(
        ctx.get("find_loaded", False), "MOE_ZHT needs DIRECT_AFF_FIND_EM (the cx column load of the routing search)"
    )
    F = ctx["F"]
    T = dims.T
    nd = dynamism_cfg.n_dynamic_blocks
    xs = zht_extra_slots()
    kernel_assert(
        dynamism_cfg.n_dynamic_blocks_plus_1 == nd + 1 and dec_sb.shape[-1] == nd + 1 + xs,
        f"MOE_ZHT: the decision row needs {1 + xs} spare slots after the {nd} dynamic-block flags, got {dec_sb.shape}",
    )
    t = name_tag
    V = nl.ndarray((1, 8), dtype=nl.float32, buffer=nl.sbuf, name=_uq(f"eplb_V_{t}"))
    if _ZHT_M2:
        # the reduce adds the four terms: 8 v1 | 64 inv | 8 v1 v2 (home with two hosts) | 32 x (second host)
        d = dec_sb[0:1, nd : nd + 4]
        _ts(
            d[:, 0:1], routed_sb[32:33, T : T + 1], nl.equal, 0.0, f"eplb_k8_{t}", op1=nl.multiply, operand1=F[0:1, 0:1]
        )
        _ts(
            d[:, 1:2],
            routed_sb[0:1, T : T + 1],
            nl.greater,
            0.0,
            f"eplb_inv_{t}",
            op1=nl.multiply,
            operand1=F[0:1, 1:2],
        )
        _ts(V[0:1, 5:6], d[:, 0:1], nl.multiply, F[0:1, 5:6], f"eplb_k8h2_{t}")
        _ts(
            d[:, 2:3],
            routed_sb[64:65, T : T + 1],
            nl.equal,
            0.0,
            f"eplb_k8v2_{t}",
            op1=nl.multiply,
            operand1=V[0:1, 5:6],
        )
        _ts(
            d[:, 3:4],
            routed_sb[64:65, T : T + 1],
            nl.greater,
            0.0,
            f"eplb_x_{t}",
            op1=nl.multiply,
            operand1=F[0:1, 7:8],
        )
    else:
        _ts(
            V[0:1, 1:2],
            routed_sb[32:33, T : T + 1],
            nl.equal,
            0.0,
            f"eplb_k8_{t}",
            op1=nl.multiply,
            operand1=F[0:1, 0:1],
        )
        _ts(
            V[0:1, 2:3],
            routed_sb[0:1, T : T + 1],
            nl.greater,
            0.0,
            f"eplb_inv_{t}",
            op1=nl.multiply,
            operand1=F[0:1, 1:2],
        )
        _tt(dec_sb[0:1, nd : nd + 1], V[0:1, 1:2], V[0:1, 2:3], nl.add, f"eplb_ext_{t}")
    ctx["V"] = V
    # read by the m = 1 zht_decide only (with MOE_ZHT_M2 this slot holds just the 8 v1 term)
    ctx["ext"] = dec_sb[0:1, nd : nd + 1]


def zht_decide(dims, dynamism_cfg, routed_sb, dyn_iter_count_sb, name_tag):
    """After the reduce (dyn_iter_count_sb = the packed word n_ov + 8 k + 64 inv, see zht_bounds): the static row.
    take = [count(cx) > 128] * [ext == 0] * 1024 is_host (ext = inv on a host; the weight is 0 elsewhere),
    stage = e's list[128:256] + take - 1024 (p32 -> p0), static row = max(stage, own list[0:128]): the own row on every
    rank but a taking host (stage <= -513 < -1, the padding value), the hosted block there (its own row is all
    padding). Every static-row op reads ext, so the bounds terms run first on DVE. The static row is a separate
    [1, T + 1] tile, so the expert's row copy stays unwritten. MOE_ZHT_M2: b = [p < 32] * 1024 is_host reads the packed
    word, take = [count(cx) > 128 j] * b on host j, and the static row is max(stage, stage2, own list[0:128]) with stage
    = e's list[128:256] + take - K_0 and stage2 = e's list[256:384] + take - K_1 (table words 6 and 7). Returns
    (packed word, static row)."""
    ctx = EPLB[0]
    F = ctx["F"]
    V = ctx["V"]
    T = dims.T
    bs = dynamism_cfg.block_size
    ndp = dynamism_cfg.n_dynamic_blocks_plus_1
    kernel_assert(
        bs == 128 and dynamism_cfg.n_static_blocks == 1 and dims.E_L == 1 and T == bs * ndp and ndp <= 8,
        f"MOE_ZHT: needs one 128-token static block, E_L = 1, T = 128 * (n_dynamic_blocks + 1) and fewer than 8 "
        f"dynamic blocks, got block_size={bs}, n_static_blocks={dynamism_cfg.n_static_blocks}, E_L={dims.E_L}, T={T}",
    )
    kernel_assert(
        not _ZHT_M2 or ndp >= 3,
        f"MOE_ZHT_M2: the second host's block is e's list[256:384], so T must be at least 384, got T={T}",
    )
    t = name_tag
    if _ZHT_M2:
        # b = [p < 32] * 1024 is_host on the packed word (a host's k is 0, so p < 32 <=> inv = x = 0), take = [count(cx) >
        # 128 j] * b, stage_j = e's list[128 j : 128 (j + 1)] + take - K_j (K selects the host's block), row = max
        K = ctx["K"]
        _ts(V[0:1, 3:4], dyn_iter_count_sb, nl.less, 32.0, f"eplb_b_{t}", op1=nl.multiply, operand1=F[0:1, 2:3])
        _ts(
            V[0:1, 4:5],
            routed_sb[32:33, T : T + 1],
            nl.greater,
            F[0:1, 6:7],
            f"eplb_take_{t}",
            op1=nl.multiply,
            operand1=V[0:1, 3:4],
        )
        stage = nl.ndarray((1, bs), dtype=nl.int32, buffer=nl.sbuf, name=_uq(f"eplb_xrow_{t}"))
        _ts(
            stage,
            routed_sb[32:33, bs : 2 * bs],
            nl.add,
            V[0:1, 4:5],
            f"eplb_xrow_{t}",
            op1=nl.subtract,
            operand1=K[0:1, 0:1],
        )
        stage2 = nl.ndarray((1, bs), dtype=nl.int32, buffer=nl.sbuf, name=_uq(f"eplb_xrow2_{t}"))
        _ts(
            stage2,
            routed_sb[32:33, 2 * bs : 3 * bs],
            nl.add,
            V[0:1, 4:5],
            f"eplb_xrow2_{t}",
            op1=nl.subtract,
            operand1=K[0:1, 1:2],
        )
        _tt(stage, stage, stage2, nl.maximum, f"eplb_xrowmax_{t}")
    else:
        # b = [ext == 0] * 1024 is_host first (it reads ext, so the scheduler keeps every static-row op behind the bounds
        # terms on DVE), then take = [count(cx) > 128] * b
        _ts(V[0:1, 3:4], ctx["ext"], nl.equal, 0.0, f"eplb_b_{t}", op1=nl.multiply, operand1=F[0:1, 2:3])
        _ts(
            V[0:1, 4:5],
            routed_sb[32:33, T : T + 1],
            nl.greater,
            float(bs),
            f"eplb_take_{t}",
            op1=nl.multiply,
            operand1=V[0:1, 3:4],
        )
        stage = nl.ndarray((1, bs), dtype=nl.int32, buffer=nl.sbuf, name=_uq(f"eplb_xrow_{t}"))
        _ts(
            stage,
            routed_sb[32:33, bs : 2 * bs],
            nl.add,
            V[0:1, 4:5],
            f"eplb_xrow_{t}",
            op1=nl.subtract,
            operand1=1024.0,
        )
    srow = nl.ndarray((1, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf, name=_uq(f"eplb_srow_{t}"))
    _tt(srow[0:1, 0:bs], stage, routed_sb[0:1, 0:bs], nl.maximum, f"eplb_row_{t}")
    ctx["take"] = V[0:1, 4:5]
    ctx["tag"] = t
    return dyn_iter_count_sb, srow


def zht_loop_bounds(bounds):
    """(reload trip, dynamic-loop lower bound, dynamic-loop upper bound) from the packed word n_ov + 8 k + 64 inv
    (MOE_ZHT_M2: n_ov + 8 k + 32 x + 64 inv)."""
    p = nisa.scalar_load(bounds)
    if _ZHT_M2:
        return p // 64, (p // 8) % 4, p % 8  # bit 5 (32 x) is not a bound
    return p // 64, (p // 8) % 8, p % 8  # not divmod(): NkiScalar (a register) has no __divmod__


def zht_aff_overwrite(dst_col_hbm):
    """After the dynamic loop: on a taking host, e's affinity column over this rank's own column slice (the static
    block's affinity source; a valid host has no own tokens and no dynamic blocks, so nothing else reads it). The
    offset take * (e T_shard - OOB) / 1024 + OOB is e * T_shard there and ZHT_OOB elsewhere, where the DGE skips the
    copy. Issued on ACT, so it does not delay the Sync queue's next-layer loads."""
    ctx = EPLB[0]
    aff, W, T_shard, n_ranks = ctx["aff"]
    F = ctx["F"]
    offb = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uq(f"eplb_offb_{ctx['tag']}"))
    _ts(offb, ctx["take"], nl.multiply, F[0:1, 3:4], f"eplb_offb_{ctx['tag']}", op1=nl.add, operand1=F[0:1, 4:5])
    off = nisa.scalar_load(offb.view(nl.int32))
    nisa.dma_copy(
        src=aff.ap(
            pattern=[[W * T_shard, n_ranks], [1, T_shard]], offset=ctx["col_offset"], scalar_offset=off, indirect_dim=1
        ),
        dst=dst_col_hbm.ap(pattern=[[T_shard, n_ranks], [1, T_shard]], offset=0),
        oob_mode=nisa.oob_mode.skip,
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.scalar,
        name=dma_name(f"eplb_aff_overwrite_{ctx['tag']}"),
    )


def eplb_reload_own(weights, dims):
    """Invalid-host fallback body (runs only when the 0/1-trip loop runs, i.e. on an invalid host): this layer's own
    expert arrays from eplb_own_* into the weight / scale / bias buffers, with the same layouts as the up-front
    loaders (load_gate_up_weight_scale_bias / load_broadcast_down_weight_scale_bias, PACK64 + S4b, LNC = 1). All
    loads are on the Sync HWDGE queue."""
    from .split_weight_sb import SplitWeightSB

    ctx = EPLB[0]
    own = ctx["own"]
    li = ctx["layer"]
    dma_kw = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

    for b in (weights.gate_weight_sb, weights.up_weight_sb, weights.down_weight_sb):
        kernel_assert(not isinstance(b, SplitWeightSB), "MOE_ZHT reload does not support SPLIT_WEIGHT_LOADS")
    kernel_assert(dims.n_prgs == 1, f"MOE_ZHT reload supports LNC = 1 only, got n_prgs={dims.n_prgs}")
    gw = own["gate_up_weights"][li]  # [1, 128, 2, H/512, I]
    gs = own["gate_up_weights_scale"][li]  # [1, 2, 64, H/512, I/4] (PACK64)
    gb = own["gate_up_bias"][li]  # [1, 128, 2, I/512, 4]
    dw = own["down_weights"][li]  # [1, 128, I/512, H]
    ds = own["down_weights_scale"][li]  # [1, 16, I/512, H]
    db = own["down_bias"][li]  # [1, H]
    I_local, I_off = dims.I_local, dims.I_offset
    tile_offset = I_off // 512
    n_I512 = dims.n_I512_tiles_local
    n_pack_p = SCALE_P_ELEM_PER_QUADRANT * _q_width
    kernel_assert(
        gs.shape[1] == 2 and gs.shape[2] == 4 * n_pack_p, f"MOE_ZHT reload: needs the PACK64 scale, {gs.shape}"
    )
    H = dw.shape[-1]
    th = weights.down_weight_scale_sb.shape[-1]
    n_h, r_h = divmod(H, th)
    kernel_assert(th < H and r_h == 0 and n_h <= 3, f"MOE_ZHT reload: needs the S4b-folded down scale, got {th=}, {H=}")

    def _gu_w(g, wbuf, tg):
        kernel_assert(wbuf.shape[-1] == I_local, f"MOE_ZHT reload: padded I not supported, {wbuf.shape} vs {I_local=}")
        nisa.dma_copy(
            src=gw.select(dim=0, index=0).select(dim=1, index=g).slice(dim=2, start=I_off, end=I_off + I_local),
            dst=wbuf[...],
            name=dma_name(f"eplb_reload_{tg}w"),
            **dma_kw,
        )

    def _gu_sb(g, sbuf, bbuf, tg):
        for q in range(4):
            nisa.dma_copy(
                src=gs.select(dim=0, index=0)
                .select(dim=0, index=g)
                .slice(dim=0, start=n_pack_p * q, end=n_pack_p * (q + 1)),
                dst=sbuf[nl.ds(SBUF_QUADRANT_SIZE * q, n_pack_p), :, :],
                name=dma_name(f"eplb_reload_{tg}s_q{q}"),
                **dma_kw,
            )
        nisa.dma_copy(
            src=gb.select(dim=0, index=0)
            .select(dim=1, index=g)
            .slice(dim=1, start=tile_offset, end=tile_offset + n_I512),
            dst=bbuf[: gb.shape[1], :, :],
            name=dma_name(f"eplb_reload_{tg}b"),
            **dma_kw,
        )

    for g, wbuf, sbuf, bbuf, tg in (
        (GATE_FUSED_IDX, weights.gate_weight_sb, weights.gate_weight_scale_sb, weights.gate_bias_sb, "g"),
        (UP_FUSED_IDX, weights.up_weight_sb, weights.up_weight_scale_sb, weights.up_bias_sb, "u"),
    ):
        _gu_w(g, wbuf, tg)
        _gu_sb(g, sbuf, bbuf, tg)
    nisa.dma_copy(
        src=dw.select(dim=0, index=0).slice(dim=1, start=dims.tile_start, end=dims.tile_start + n_I512),
        dst=weights.down_weight_sb[...],
        name=dma_name("eplb_reload_dw"),
        **dma_kw,
    )
    for q in range(ds.shape[1] // SCALE_P_ELEM_PER_QUADRANT):
        for h in range(n_h):
            nisa.dma_copy(
                src=ds.select(dim=0, index=0)
                .slice(dim=0, start=SCALE_P_ELEM_PER_QUADRANT * q, end=SCALE_P_ELEM_PER_QUADRANT * (q + 1))
                .slice(dim=1, start=dims.tile_start, end=dims.tile_start + n_I512)
                .slice(dim=2, start=th * h, end=th * (h + 1)),
                dst=weights.down_weight_scale_sb[
                    nl.ds(SBUF_QUADRANT_SIZE * q + SCALE_P_ELEM_PER_QUADRANT * (h + 1), SCALE_P_ELEM_PER_QUADRANT),
                    :,
                    :,
                ],
                name=dma_name(f"eplb_reload_ds_q{q}_h{h}"),
                **dma_kw,
            )
    tT = weights.down_bias_sb.shape[0]
    nisa.dma_copy(
        src=db.slice(dim=0, start=0, end=1).broadcast(dim=0, size=tT),
        dst=weights.down_bias_sb[...],
        name=dma_name("eplb_reload_db"),
        **dma_kw,
    )
