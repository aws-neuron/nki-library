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

"""Static zero-host hot-expert replicas (VLLM_NEURON_MEGA_MOE_EPLB, r21_eplb "ZH") for the EP_RS_SPLIT DLoC MoE.

A calibration-built table names host ranks for the hot experts of each replica layer; a host whose own expert gets no
routed tokens takes part of its hot expert's overflow blocks, and a host that does get tokens reloads its own weights.
"""

import os as _os

import nki.isa as nisa
import nki.language as nl

from ...utils.dma_names import dma_name, inst_name
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import scratch_hbm

# Knob value: "+"-separated layer list (or "all") = the replica layers; "" (default) = off (code unchanged).
_EPLB_RAW = _os.environ.get("VLLM_NEURON_MEGA_MOE_EPLB", "").strip()
# reload DMA queues for the invalid-host own-weight reload: "split" (weights Sync, scales / biases ACT), "sync" / "scalar" / "swdge", "off"
_EPLB_RELOAD = _os.environ.get("VLLM_NEURON_MEGA_MOE_EPLB_RELOAD", "split").strip() or "split"
# MOE_EPLB_K2=1 (r27): BOTH hosts of a hot expert take blocks when valid (k <= 2): the first valid host runs the half-blocks
# A[128:256] / B[128:256], the second host A[256:384] / B[256:384] when the first one is valid (else the 128:256 ones);
# the home's overflow then starts at s = 128 (1 + k). Default off = r21e14 (k <= 1: the second host is a backup only).
_EPLB_K2 = _os.environ.get("VLLM_NEURON_MEGA_MOE_EPLB_K2", "0").strip() == "1"
# per-layer context, set by the mega kernel around each replica layer's _decode_layer_body (None = layer off).
# Needs the kernel inputs eplb_table [L, 1, 4] int32 (per rank: role, cx, cy, -) and the eplb_own_* stacks (the host's
# ORIGINAL expert arrays / SBUF images, which the pack converter adds); without eplb_table the knob is inert.
# Per replica layer and rank (E_L = 1, expert id = rank id), from the CALIBRATION-built static table:
#   role 0: ordinary rank; role 1 ("home"): its expert e has a first host cx and a second host cy; role 2 ("host"): hosts
#   expert e = cx (cy = the host before it, if any), its pack expert_* arrays at this layer hold e's weights (converter)
#   and its own ones are in eplb_own_*.
# Runtime rule (every rank derives it from the same gathered affinities, so home and host always agree):
#   a host is VALID iff its own expert has 0 routed tokens. A valid host takes half-blocks of e's overflow (eplb_merge):
#   the half-A block A[128 j : 128 (j + 1)] as static block 0 and the half-B block B[128 j : ...] as static block 1, with
#   j = 1, or 2 when the host before it is also valid (MOE_EPLB_K2=1). The home's dynamic overflow skips the first k
#   half-blocks of each half (k = its valid hosts; k <= 1 by default, the second host being a backup only). An INVALID
#   host runs all of its own tokens in the dynamic loop (at least one trip) and reloads its own weights inside the loop
#   body (eplb_reload_own: 9 DGE DMAs from eplb_own_*, out of bounds and skipped on every other rank). Every block is
#   computed exactly once for any table / routing (a stale table costs time, never correctness). Per-token math is
#   unchanged; a moved block's contribution enters the EP RS from another rank (bit-identical when the host is on the
#   home's chip, r20_help).
EPLB = [None]


def eplb_layer_on(i: int) -> bool:
    if not _EPLB_RAW:
        return False
    if _EPLB_RAW == "all":
        return True
    return str(i) in {s.strip() for s in _EPLB_RAW.split("+") if s.strip()}


def _ts(dst, data, op0, operand0, name, op1=None, operand1=None):
    kw = dict(dst=dst, data=data, op0=op0, operand0=operand0, engine=nisa.engine.vector, name=inst_name(name))
    if op1 is not None:
        kw.update(op1=op1, operand1=operand1)
    nisa.tensor_scalar(**kw)


def _tt(dst, a, b, op, name):
    nisa.tensor_tensor(dst=dst, data1=a, data2=b, op=op, engine=nisa.engine.vector, name=inst_name(name))


def _f32(name):
    return nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=name)


def _ts_eng(eng):
    def f(dst, data, op0, operand0, name, op1=None, operand1=None):
        kw = dict(dst=dst, data=data, op0=op0, operand0=operand0, engine=eng, name=inst_name(name))
        if op1 is not None:
            kw.update(op1=op1, operand1=operand1)
        nisa.tensor_scalar(**kw)

    return f


def eplb_prepare_affinity(expert_affinities, rank_id_sbuf, T, T_shard, n_experts, io_dtype, col_offset):
    """Called by the expert-major affinity slice (moe_tkg_affinity_masking) in a replica layer, right after the own
    column slice: table row, the cx / cy expert columns (HWDGE, same slice pattern), and everything that does not depend
    on this layer's routing (role flags, the cy zero flag, offsets, reload-slot coefficients) -- off the routing chain."""
    ctx = EPLB[0]
    from .all_expert_mx_impl import _uniq_name

    W = expert_affinities.shape[1]
    n_ranks = T // T_shard
    epr = n_experts // T_shard
    epr_shift = epr.bit_length() - 1
    tab_sb = nl.ndarray((1, 4), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name("eplb_tab_sb"))
    nisa.dma_copy(
        src=ctx["tab"],
        dst=tab_sb,
        engine=nisa.engine.sync,
        dge_mode=nisa.dge_mode.hwdge,
        name=dma_name("eplb_tab_load"),
    )

    def _off(src_u32, tag):
        off = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"eplb_off_{tag}"))
        if W == n_experts:
            # affinity-only buffer: a rank's block is the [n_experts, T_shard] tile, element offset e * T_shard
            nisa.tensor_scalar(
                dst=off, data=src_u32, op0=nl.multiply, operand0=T_shard, name=inst_name(f"eplb_off_{tag}")
            )
            return off
        hi = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"eplb_off_hi_{tag}"))
        lo = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"eplb_off_lo_{tag}"))
        nisa.tensor_scalar(
            dst=hi, data=src_u32, op0=nl.right_shift, operand0=epr_shift, name=inst_name(f"eplb_off_hi_{tag}")
        )
        nisa.tensor_scalar(dst=hi, data=hi, op0=nl.multiply, operand0=W, name=inst_name(f"eplb_off_hi_mul_{tag}"))
        nisa.tensor_scalar(
            dst=lo, data=src_u32, op0=nl.bitwise_and, operand0=epr - 1, name=inst_name(f"eplb_off_lo_{tag}")
        )
        nisa.tensor_scalar(dst=lo, data=lo, op0=nl.multiply, operand0=T_shard, name=inst_name(f"eplb_off_lo_mul_{tag}"))
        nisa.tensor_tensor(dst=off, data1=hi, data2=lo, op=nl.add, name=inst_name(f"eplb_off_{tag}"))
        return off

    def _col(j, tag):
        c = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"eplb_c{tag}_u32"))
        nisa.tensor_copy(
            dst=c, src=tab_sb.view(nl.uint32)[0:1, j : j + 1], engine=nisa.engine.vector, name=inst_name(f"eplb_c{tag}")
        )
        return c

    def _slice(off, tag):
        col = nl.ndarray((T, 1), dtype=io_dtype, buffer=scratch_hbm(), name=_uniq_name(f"eplb_aff_{tag}"))
        nisa.dma_copy(
            src=expert_affinities.ap(
                pattern=[[W * T_shard, n_ranks], [1, T_shard]],
                offset=col_offset,
                scalar_offset=off,
                indirect_dim=1,
            ),
            dst=col.ap(pattern=[[T_shard, n_ranks], [1, T_shard]], offset=0),
            dge_mode=nisa.dge_mode.unknown,  # HBM -> HBM register-offset slice (as the own column): DGE type left to the compiler
            name=dma_name(f"eplb_affinity_load_{tag}"),
        )
        return col

    off_x = _off(_col(1, "x"), "x")
    off_y = _off(_col(2, "y"), "y")
    off_own = _off(rank_id_sbuf, "own")
    ctx["aff_x"] = _slice(off_x, "x")
    aff_y = _slice(off_y, "y")
    ctx["slice"] = _slice
    # constants: F = [h, s, zy, -zy, vh2, dxo, offown, A, B]  (h / s = role flags, zy = cy has no routed token)
    F = nl.ndarray((1, 12), dtype=nl.float32, buffer=nl.sbuf, name=_uniq_name("eplb_F"))
    nisa.tensor_copy(dst=F[0:1, 10:11], src=tab_sb[0:1, 0:1], engine=nisa.engine.vector, name=inst_name("eplb_role"))
    _ts(F[0:1, 0:1], F[0:1, 10:11], nl.equal, 1.0, "eplb_ishome")
    _ts(F[0:1, 1:2], F[0:1, 10:11], nl.equal, 2.0, "eplb_ishost")
    yrow = nl.ndarray((1, T), dtype=nl.float32, buffer=nl.sbuf, name=_uniq_name("eplb_yrow"))
    nisa.dma_copy(
        src=aff_y.reshape((1, T)),
        dst=yrow,
        dge_mode=nisa.dge_mode.none,
        name=dma_name("eplb_yrow_load"),
    )
    _ts(yrow, yrow, nl.equal, 0.0, "eplb_yeq")
    nisa.tensor_reduce(F[0:1, 2:3], nl.add, yrow, axis=1, name=inst_name("eplb_ysum"))
    _ts(F[0:1, 2:3], F[0:1, 2:3], nl.equal, float(T), "eplb_zy")
    _ts(F[0:1, 3:4], F[0:1, 2:3], nl.multiply, -1.0, "eplb_nzy")
    _tt(F[0:1, 4:5], F[0:1, 0:1], F[0:1, 2:3], nl.multiply, "eplb_vh2")
    nisa.tensor_copy(dst=F[0:1, 6:7], src=off_own, engine=nisa.engine.vector, name=inst_name("eplb_ofo"))
    nisa.tensor_copy(dst=F[0:1, 11:12], src=off_x, engine=nisa.engine.vector, name=inst_name("eplb_ofx"))
    _tt(F[0:1, 5:6], F[0:1, 11:12], F[0:1, 6:7], nl.subtract, "eplb_dxo")
    # reload slot = A + B * z_own: layer (invalid host: s = 1, z_own = 0) or L (out of bounds: skipped)
    L, li = ctx["own"]["gate_up_weights"].shape[0], ctx["layer"]
    _ts(F[0:1, 7:8], F[0:1, 1:2], nl.multiply, -float(L - li), "eplb_slotA", op1=nl.add, operand1=float(L))
    _ts(F[0:1, 8:9], F[0:1, 1:2], nl.multiply, float(L - li), "eplb_slotB")
    ctx["tab_sb"] = tab_sb
    ctx["F"] = F
    # -1 padded scratch rows of the replica merge (data-independent memsets, off the routing chain)
    BX = nl.ndarray((1, 3 * T // 4 + T // 2 - T // 8), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name("eplb_BX"))
    nisa.memset(BX, -1, engine=nisa.vector_engine, name=inst_name("eplb_BX_memset"))
    ctx["BX"] = BX
    # F[9] = 1 - vh2 (for k = vh1 (1 - vh2) + vh2)
    _ts(F[0:1, 9:10], F[0:1, 4:5], nl.multiply, -1.0, "eplb_nvh2", op1=nl.add, operand1=1.0)


def eplb_merge(dims, dynamism_cfg, routed_sb, local_sb, name_tag):
    """MOE_EPLB replacement of the EPRS2 merge in a replica layer ("half-block" hosting). routed_sb: nonzero_with_count
    output (p0 / p32 = own half-A / half-B lists, p64 / p96 = the cx expert's; -1 padded, count in column T).
    A valid host takes its hot expert's half-A block A[128 j : 128 (j + 1)] into static block 0 and the half-B block
    B[128 j : ...] into static block 1 (j = 1, or 2 when the host before it is valid); the home's dynamic overflow skips the
    first k half-blocks of each half (k = its valid hosts; k <= 1 by default, the second host being a backup only;
    MOE_EPLB_K2=1: k <= 2, the second host taking A[256:384] / B[256:384] when the first one is valid):
      local_sb[0] = [A0 (or hosted A) | B0 (or hosted B) | A[s:] ++ B[s:] (-1 padded) | 256 + ovA + ovB],  s = 128 (1 + k).
    Returns the [1, n_dyn + 1] decision row. Also sets ctx col_b (static-block affinity column) and ro (reload slot)."""
    from .all_expert_mx_impl import _uniq_name

    ctx = EPLB[0]
    F = ctx["F"]
    T = dims.T
    bs = dynamism_cfg.block_size
    half = T // 2
    dyn_len = T - 2 * bs
    ndp = dynamism_cfg.n_dynamic_blocks_plus_1
    kernel_assert(
        bs == 128 and dynamism_cfg.n_static_blocks == 2 and half == 4 * bs,
        f"MOE_EPLB: needs T = 1024, 2 static 128-blocks; got T={T}, block_size={bs}, "
        f"n_static_blocks={dynamism_cfg.n_static_blocks}",
    )
    t = name_tag
    # consume the unique name the replaced EPRS2 merge allocates, so later layers' tensor names (pins) do not shift
    _uniq_name(f"eprs2_bpad_{t}")
    V = nl.ndarray((1, 24), dtype=nl.float32, buffer=nl.sbuf, name=_uniq_name(f"eplb_V_{t}"))
    # counts [cA, cB, cAx, cBx] (DVE: cross-partition)
    for j, p in enumerate((0, 32, 64, 96)):
        nisa.tensor_copy(
            dst=V[0:1, j : j + 1],
            src=routed_sb[p : p + 1, T : T + 1],
            engine=nisa.engine.vector,
            name=inst_name(f"eplb_c{j}_{t}"),
        )
    _ts(V[0:1, 4:5], V[0:1, 0:1], nl.add, V[0:1, 1:2], f"eplb_zo_{t}", op1=nl.equal, operand1=0.0)  # own count == 0
    _ts(V[0:1, 5:6], V[0:1, 2:3], nl.add, V[0:1, 3:4], f"eplb_zx_{t}", op1=nl.equal, operand1=0.0)  # cx count == 0
    # reload slot first (its DMAs gate block 0): invalid host -> this layer, else L (out of bounds -> skipped)
    _ts(V[0:1, 6:7], V[0:1, 4:5], nl.multiply, F[0:1, 8:9], f"eplb_slot_{t}", op1=nl.add, operand1=F[0:1, 7:8])
    ro_u = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"eplb_ro_u_{t}"))
    nisa.tensor_copy(dst=ro_u, src=V[0:1, 6:7], engine=nisa.engine.vector, name=inst_name(f"eplb_ro_u_{t}"))
    ctx["ro"] = ro_u
    _tt(V[0:1, 7:8], F[0:1, 1:2], V[0:1, 4:5], nl.multiply, f"eplb_vs_{t}")  # valid host
    # home: k = [a valid host] = vh1 + vh2 - vh1 vh2 (k <= 1: a second host is a backup), s = 128 (1 + k)
    # (MOE_EPLB_K2: k = vh1 + vh2, both valid hosts take blocks)
    _ts(V[0:1, 8:9], V[0:1, 5:6], nl.multiply, F[0:1, 0:1], f"eplb_vh1_{t}")
    if _EPLB_K2:
        _tt(V[0:1, 17:18], V[0:1, 8:9], F[0:1, 4:5], nl.add, f"eplb_vk_{t}")
    else:
        _ts(V[0:1, 17:18], V[0:1, 8:9], nl.multiply, F[0:1, 9:10], f"eplb_vk_{t}", op1=nl.add, operand1=F[0:1, 4:5])
    _ts(V[0:1, 9:10], V[0:1, 17:18], nl.multiply, float(bs), f"eplb_s_{t}", op1=nl.add, operand1=float(bs))
    # ov' = max([cA, cB] - s, 0) ; cnt = 256 + ovA' + ovB'
    _ts(V[0:1, 10:12], V[0:1, 0:2], nl.subtract, V[0:1, 9:10], f"eplb_ov_{t}", op1=nl.maximum, operand1=0.0)
    _tt(V[0:1, 18:19], F[0:1, 1:2], V[0:1, 7:8], nl.subtract, f"eplb_iv_{t}")  # invalid host = s - vs
    # invalid host: at least one loop trip (the in-loop own-weight reload); its static blocks then run on its own weights
    _ts(V[0:1, 19:20], V[0:1, 18:19], nl.add, float(2 * bs), f"eplb_iv256_{t}")
    _ts(V[0:1, 12:13], V[0:1, 10:11], nl.add, V[0:1, 11:12], f"eplb_cnt_{t}", op1=nl.add, operand1=float(2 * bs))
    _tt(V[0:1, 12:13], V[0:1, 12:13], V[0:1, 19:20], nl.maximum, f"eplb_cnt_iv_{t}")
    nisa.tensor_copy(
        dst=local_sb[0:1, T : T + 1], src=V[0:1, 12:13], engine=nisa.engine.vector, name=inst_name(f"eplb_cnt_i_{t}")
    )
    dec = nl.ndarray((1, ndp), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_dec_{t}"))
    nisa.iota(dst=dec, pattern=[[bs, ndp]], offset=2 * bs, name=inst_name(f"eplb_cond_iota_{t}"))
    nisa.tensor_scalar(data=dec, op0=nl.less, operand0=V[0:1, 12:13], dst=dec, name=inst_name(f"eplb_cond_less_{t}"))
    # overflow region = max(A[s : s + dyn_len], bsh), bsh[i] = B[s + i - ovA'] for i >= ovA' (else -1):
    # pa straight from the own half-A row (s <= 256: positions < 1024, past the count all -1), B2 = B list [0 : 768]
    # (past the count all -1), BX = [-1 x 384 | B[s : s + 384] | -1 ...], bsh = BX[384 - ovA' : +dyn_len]
    ovmax = half - bs
    B2 = nl.ndarray((1, dyn_len), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_B2_{t}"))
    nisa.tensor_copy(dst=B2, src=routed_sb[32:33, 0:dyn_len], engine=nisa.engine.vector, name=inst_name(f"eplb_b2_{t}"))
    _ts(V[0:1, 13:14], V[0:1, 10:11], nl.multiply, -1.0, f"eplb_offb_f_{t}", op1=nl.add, operand1=float(ovmax))
    oo = nl.ndarray((1, 2), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"eplb_oo_{t}"))
    nisa.tensor_copy(dst=oo[0:1, 0:1], src=V[0:1, 13:14], engine=nisa.engine.vector, name=inst_name(f"eplb_oob_{t}"))
    nisa.tensor_copy(dst=oo[0:1, 1:2], src=V[0:1, 9:10], engine=nisa.engine.vector, name=inst_name(f"eplb_ooa_{t}"))

    def _rc(dst, src, o, n, p=0):  # register-offset copy (unnamed: lowers to more than one BIR instruction; DVE only)
        nisa.tensor_copy(
            dst=dst,
            src=src.ap(
                pattern=[[src.shape[1], 1], [1, 1], [1, n]], offset=p * src.shape[1], scalar_offset=o, indirect_dim=1
            ),
            engine=nisa.engine.vector,
        )

    pa = nl.ndarray((1, dyn_len), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_pa_{t}"))
    pb = nl.ndarray((1, dyn_len), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_pb_{t}"))
    BX = ctx["BX"]
    if _EPLB_K2:
        # s can be 384: read only the possible half-A overflow (<= half - 128 = ovmax entries; the A list is -1 past its
        # count, so this equals the full-length read for s <= 256) and keep the read inside the T-wide row
        nisa.memset(pa[0:1, ovmax:dyn_len], -1, engine=nisa.vector_engine, name=inst_name(f"eplb_pa_tail_memset_{t}"))
        _rc(pa[0:1, 0:ovmax], routed_sb, oo[0:1, 1:2], ovmax)
    else:
        _rc(pa, routed_sb, oo[0:1, 1:2], dyn_len)
    _rc(BX[0:1, ovmax : 2 * ovmax], B2, oo[0:1, 1:2], ovmax)
    _rc(pb, BX, oo[0:1, 0:1], dyn_len)
    _tt(local_sb[0:1, 2 * bs : T], pa, pb, nl.maximum, f"eplb_ov_merge_{t}")
    # static rows: own A0 / B0, or (valid host, and the host before it not valid) the cx half-blocks A[128:256], B[128:256]
    _ts(V[0:1, 14:15], F[0:1, 2:3], nl.multiply, -1.0, f"eplb_np_{t}", op1=nl.add, operand1=1.0)
    _tt(V[0:1, 14:15], V[0:1, 14:15], V[0:1, 7:8], nl.multiply, f"eplb_take_{t}")
    m = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_m_{t}"))
    _ts(m, V[0:1, 14:15], nl.subtract, 1.0, f"eplb_m_{t}")
    if _EPLB_K2:
        # second-block take (valid host whose previous host is valid): the half-blocks A[256:384] / B[256:384]
        _tt(V[0:1, 15:16], F[0:1, 2:3], V[0:1, 7:8], nl.multiply, f"eplb_take2_{t}")
        m2 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_m2_{t}"))
        _ts(m2, V[0:1, 15:16], nl.subtract, 1.0, f"eplb_m2_{t}")
    for b, src_p in ((0, 0), (1, 32)):
        nisa.tensor_copy(
            dst=local_sb[0:1, b * bs : (b + 1) * bs],
            src=routed_sb[src_p : src_p + 1, 0:bs],
            engine=nisa.engine.vector,
            name=inst_name(f"eplb_own{b}_{t}"),
        )
        hx = nl.ndarray((1, bs), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_hx{b}_{t}"))
        nisa.tensor_copy(
            dst=hx,
            src=routed_sb[64 + 32 * b : 65 + 32 * b, bs : 2 * bs],
            engine=nisa.engine.vector,
            name=inst_name(f"eplb_hx{b}_{t}"),
        )
        _ts(hx, hx, nl.bitwise_or, m, f"eplb_hxm{b}_{t}")
        if _EPLB_K2:
            hx2 = nl.ndarray((1, bs), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eplb_hx2{b}_{t}"))
            nisa.tensor_copy(
                dst=hx2,
                src=routed_sb[64 + 32 * b : 65 + 32 * b, 2 * bs : 3 * bs],
                engine=nisa.engine.vector,
                name=inst_name(f"eplb_hx2{b}_{t}"),
            )
            _ts(hx2, hx2, nl.bitwise_or, m2, f"eplb_hx2m{b}_{t}")
            _tt(hx, hx, hx2, nl.maximum, f"eplb_hxx{b}_{t}")
        _tt(
            local_sb[0:1, b * bs : (b + 1) * bs],
            local_sb[0:1, b * bs : (b + 1) * bs],
            hx,
            nl.maximum,
            f"eplb_row{b}_{t}",
        )
    # static blocks' affinity column: cx's on a valid host, own elsewhere (offset select)
    _ts(V[0:1, 16:17], V[0:1, 7:8], nl.multiply, F[0:1, 5:6], f"eplb_ofb_{t}", op1=nl.add, operand1=F[0:1, 6:7])
    off_b = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"eplb_offb_{t}"))
    nisa.tensor_copy(dst=off_b, src=V[0:1, 16:17], engine=nisa.engine.vector, name=inst_name(f"eplb_offb_{t}"))
    ctx["col_b"] = ctx["slice"](off_b, "b")
    return dec


def eplb_reload_own(weights, dims):
    """Invalid-host fallback: reload this rank's own expert into the weight buffers (9 DGE DMAs; the slot offset is 1
    = out of bounds, i.e. skipped, on every rank except an invalid host). Sources: eplb_own_* [1, ...] per layer."""
    from .split_weight_sb import SplitWeightSB

    if _EPLB_RELOAD == "off":
        return  # DIAGNOSTIC: no fallback reload (wrong output if a host is invalid)
    ctx = EPLB[0]
    own = ctx["own"]
    ro = ctx["ro"]  # uint32 slot along dim 0 of the [L, 1, ...] stacks: this layer, or L (out of bounds -> skipped)

    # queues: "<eng>" for all, or the default "split": weights on Sync, scales / biases on ACT (HWDGE)
    def _kw(big):
        if _EPLB_RELOAD == "swdge":
            return dict(dge_mode=nisa.dge_mode.swdge)
        e = _EPLB_RELOAD if _EPLB_RELOAD != "split" else ("sync" if big else "scalar")
        return dict(dge_mode=nisa.dge_mode.hwdge, engine=getattr(nisa.engine, e))

    def _ld(dst, src, pattern, offset, tag):
        nisa.dma_copy(
            src=src.ap(pattern=pattern, offset=offset, scalar_offset=ro, indirect_dim=0),
            dst=dst,
            oob_mode=nisa.oob_mode.skip,
            name=dma_name(f"eplb_reload_{tag}"),
            **_kw(tag in ("gw", "uw", "dw")),
        )

    for b in (weights.gate_weight_sb, weights.up_weight_sb, weights.down_weight_sb):
        kernel_assert(
            not isinstance(b, SplitWeightSB),
            f"MOE_EPLB reload does not support SPLIT_WEIGHT_LOADS (got a {type(b).__name__} weight buffer)",
        )
    gw = own["gate_up_weights"]  # [L, 1, 128, 2, nH, I]
    _, _, P, G, nH, I = gw.shape
    kernel_assert(
        tuple(weights.gate_weight_sb.shape) == (P, nH, I),
        f"MOE_EPLB: gate weight buffer shape {tuple(weights.gate_weight_sb.shape)} != eplb_own_gate_up_weights "
        f"{(P, nH, I)}",
    )
    for gi, buf, tg in ((0, weights.gate_weight_sb, "gw"), (1, weights.up_weight_sb, "uw")):
        _ld(buf, gw, [[G * nH * I, P], [I, nH], [1, I]], gi * nH * I, tg)
    gs = own["gate_up_scale_img"]  # [L, 1, 2, 128, nH, I/4]: SBUF images of the two scale buffers
    _, _, _, P2, nH2, I4 = gs.shape
    for gi, buf, tg in ((0, weights.gate_weight_scale_sb, "gs"), (1, weights.up_weight_scale_sb, "us")):
        kernel_assert(
            tuple(buf.shape) == (P2, nH2, I4),
            f"MOE_EPLB: gate/up scale buffer ({tg}) shape {tuple(buf.shape)} != eplb_own_gate_up_scale_img "
            f"{(P2, nH2, I4)}",
        )
        _ld(buf, gs, [[nH2 * I4, P2], [I4, nH2], [1, I4]], gi * P2 * nH2 * I4, tg)
    gb = own["gate_up_bias"]  # [L, 1, 128, 2, nI, 4]
    _, _, Pb, Gb, nI, I_4 = gb.shape
    for gi, buf, tg in ((0, weights.gate_bias_sb, "gb"), (1, weights.up_bias_sb, "ub")):
        kernel_assert(
            tuple(buf.shape) == (Pb, nI, I_4),
            f"MOE_EPLB: gate/up bias buffer ({tg}) shape {tuple(buf.shape)} != eplb_own_gate_up_bias {(Pb, nI, I_4)}",
        )
        _ld(buf, gb, [[Gb * nI * I_4, Pb], [I_4, nI], [1, I_4]], gi * nI * I_4, tg)
    dw = own["down_weights"]  # [L, 1, 128, nI, H]
    _, _, Pd, nId, Hd = dw.shape
    kernel_assert(
        tuple(weights.down_weight_sb.shape) == (Pd, nId, Hd),
        f"MOE_EPLB: down weight buffer shape {tuple(weights.down_weight_sb.shape)} != eplb_own_down_weights "
        f"{(Pd, nId, Hd)}",
    )
    _ld(weights.down_weight_sb, dw, [[nId * Hd, Pd], [Hd, nId], [1, Hd]], 0, "dw")
    ds = own["down_scale_img"]  # [L, 1, 128, nI, Wd]
    _, _, Ps, nIs, Wd = ds.shape
    kernel_assert(
        tuple(weights.down_weight_scale_sb.shape) == (Ps, nIs, Wd),
        f"MOE_EPLB: down scale buffer shape {tuple(weights.down_weight_scale_sb.shape)} != "
        f"eplb_own_down_scale_img {(Ps, nIs, Wd)}",
    )
    _ld(weights.down_weight_scale_sb, ds, [[nIs * Wd, Ps], [Wd, nIs], [1, Wd]], 0, "ds")
    db = own["down_bias_img"]  # [L, 1, tile_T, H] (the PE-broadcast bias rows)
    _, _, Tt, Hb = db.shape
    kernel_assert(
        tuple(weights.down_bias_sb.shape) == (Tt, Hb),
        f"MOE_EPLB: down bias buffer shape {tuple(weights.down_bias_sb.shape)} != eplb_own_down_bias_img {(Tt, Hb)}",
    )
    _ld(weights.down_bias_sb, db, [[Hb, Tt], [1, Hb]], 0, "db")
