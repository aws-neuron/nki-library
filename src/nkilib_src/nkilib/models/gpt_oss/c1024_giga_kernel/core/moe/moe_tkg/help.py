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

"""Runtime-chosen same-chip helpers (VLLM_NEURON_MEGA_MOE_HELP, r29, option A) for the EP_RS_SPLIT DLoC MoE.

Per enabled layer, the chip ranks with no routed tokens take the last merged-overflow blocks of the chip's hot expert
from bit-identical chip copies of its weights, so the hot expert's rank runs that many fewer dynamic blocks.
"""

import os as _os

import nki.isa as nisa
import nki.language as nl

from ...utils.dma_names import dma_name, inst_name
from ...utils.kernel_assert import kernel_assert

# Knob value: "all" or a "+"-separated layer list; "" (default) = off (code unchanged).
_HELP_RAW = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP", "").strip()
# MOE_HELP_RELOAD: queue of the decision-dependent DMAs (hot rows, hot column, 9 reloads): "sync" (default, Sync HWDGE:
# after the own slice it carries nothing else in the routing window), "scalar" (ACT HWDGE: shares its ring with the gate /
# up weight stream), "split" (weights / scales Sync, rest ACT; hot rows / column on Sync)
_HELP_RELOAD = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_RELOAD", "sync").strip() or "sync"
_DEP_ENG = getattr(nisa.engine, _HELP_RELOAD if _HELP_RELOAD in ("sync", "scalar") else "sync")
# MOE_HELP_LISTS: where the hot expert's compact half lists are built (GpSimd nonzero_with_count, ~5 us): "body" (default)
# = inside the 0/1-trip help loop, i.e. on helpers only (the hot rank's in-order GpSimd queue never runs it); "pre" =
# before the dynamic loop on every rank, after the own dynamic-iteration-count reduce
_HELP_LISTS = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_LISTS", "body").strip() or "body"
# MOE_HELP_RELOAD_AT: where the decision-dependent DMAs (hot rows, 9 reloads, hot column) are issued:
#   "split" (default): hot rows + gate w / s / b + hot column at the top of the 0/1-trip help loop body (helpers only),
#       up w / s / b + down w / s / b at the start of the static blocks (every rank, out of bounds -> skipped): the help loop
#       body's end-of-block drain then waits for the 5 MB gate part only, and the up / down parts stream under static
#       block 0's gate matmuls (r29_p1: with all 14 MB in the body, the helper's block 0 waited for the whole reload)
#   "body": all of them at the top of the help loop body (helpers only)
#   "pre": before the dynamic loop on every rank (r29_m1: the pre-loop block's end-of-block DMA drain held the helper's loop
#       entry 32 us for the reload)
_HELP_RELOAD_AT = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_RELOAD_AT", "split").strip() or "split"
_RELOAD_TAGS = ("gw", "gs", "gb", "uw", "us", "ub", "dw", "ds", "db")
# MOE_HELP_FAST=1 (helper-delay cuts, r29 X study): the decision-dependent DMAs of one site take their row offset from ONE
# virtual register (one register load instead of one per DMA: r29_bsA's helper spent ~1 us of Sync issue per reload DMA,
# so block 0's up / down reloads landed 6 / 7 us after block 0 needed them), and the help loop's row math is trimmed
# (fused scalar ops, 3-op token-id conversion, additive half-B mask). Default 0 = b24.
_HELP_FAST = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_FAST", "0").strip() == "1"
# MOE_HELP_COUNT: how the chip block's routed-token counts are summed over the 128 source ranks: "pool" (default, b24) =
# Vector slot sums + a GpSimd partition reduce of [128, 16] in the late window (2.0 us on the critical path); "dma" =
# (block != 0) on Vector right after the own half masks (it runs when the own nonzero frees the shared SBUF port), then two
# static dma_compute adds (16 -> 8 partitions -> 1 row) on the DMA engines while the own chain runs; the late decision
# starts from the [1, 64] row (one Vector reduce). (ACT cannot make the 0/1 indicator: no min / (multiply, min) there.)
# (r30 tried Vector-transpose counts, 4 variants: wrong decisions on hardware although nki.simulate is exact -> removed;
# the dma adds' 2nd stage waits for the quant-AG traffic on some ranks, r30 all-rank capture.)
_HELP_COUNT = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_COUNT", "pool").strip() or "pool"
# MOE_HELP_DEC=fast (r30): shorter pre-loop decision (it is on the critical path of most ranks: r30 all-rank capture, the
# median rank's block 0 starts +4.5 us later than in b22): the helper-only offset math (reload slot, hot-column offset,
# 5 Vector ops) moved into the help-loop body (helpers only; every other rank keeps out-of-bounds presets written with the
# per-rank constants) + a trip-count clamp at 0. (A fused scalar_tensor_tensor hot-slot op was dropped: STT ops are kept
# in program order by the compiler, so the late lock placement cycles, r30gL.) Default "" = b25.
_HELP_DEC = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_DEC", "").strip()
# MOE_HELP_DEC=fast2 (r37): only the reload slot (2 helper-only ops, + MOE_HELP_SPEC's hit gate) moves into the help-loop
# body, after the hot half loads; the hot-column offset stays in the decision (the body's first DMAs need it, and post_sched
# interleaves unlocked body ops: with all 5 ops in the body the halves issued ~2 us late on every helper, r37b); the trip
# clamp is fused into the trip adjust (one op, trip = max(own - kme, 0), kme kept in fp32). Decision chain: 2 ops shorter
# (on 6 of 8 ranks per chip the pre-loop block's drain starts right at the decision's last op, b27L all-rank capture).
_DEC_BODY = _HELP_DEC in ("fast", "fast2")
# MOE_HELP_SPEC=1 (r37): speculative helper weights through the pack. Input help_spec [L, 16] int32 per rank: [0:8] = the chip
# slot of the expert whose arrays each of the chip's 8 ranks' OWN expert inputs hold (= the rank's own slot unless the plan
# spec'd it: a spec'd cold rank's own inputs hold the predicted hot expert's arrays, so the normal static weight loads bring
# the hot's weights long before the decision), [8] = e = 8 L - (8 l + me) for a spec'd rank (else 0), [9] = 1, [10] = 8 L.
#   hit : a helper whose own inputs hold the hot o skips its reload (slot out of bounds); computed in the help-loop body
#         (helpers only, so it needs MOE_HELP_DEC=fast|fast2)
#   miss: a spec'd rank with own tokens reloads its own expert from the chip copy, slot 8 L - e min(max(cA, cB), 1) (4 tiny
#         same-dtype int32 GpSimd ops in its idle gap after the own dynamic-count reduce; out of bounds = skipped on every
#         other rank), by 9 DMAs at the post-loop site (after the helper's up / down reloads; Sync idles there) for its static
#         blocks, and by 9 DMAs at the top of the dynamic-loop body for its dynamic blocks (a cold rank that overflows; Sync
#         idles during trips; an MOE_EPLB invalid host reloads there the same way).
# The routing (router columns) and every product are unchanged: bit-exact vs the same placement without the table.
_SPEC_MODE = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_SPEC", "").strip()
# MOE_HELP_SPEC=ud (r37, supersedes =1 whose 9 skipped gate+up+down miss reloads at the post-loop site delayed EVERY rank's
# block-0 gate matmuls ~4.4 us: a skipped DMA still orders every reader of its destination buffer): speculate only the
# up / down part. A spec'd rank keeps its OWN gate arrays (the hit helper still reloads the hot's gate part in the help body,
# which overlaps the body's ~20 us chain) and its own inputs hold the predicted hot's up / down arrays. The 6 existing
# post-loop up / down reload DMAs read a per-rank slot: the miss slot (4 GpSimd ops, pre-loop) on every rank, overwritten in
# the help body on a helper (out of bounds on a hit, 8 l + o otherwise); the dynamic-loop body reloads only up / down (a cold
# rank that overflows). Nothing touches the gate buffers, nothing is added at the post-loop site, b29's decision unchanged.
# MOE_HELP_SPEC=w (r37, supersedes =ud): speculate only the up / down WEIGHT arrays (the gate part and every scale / bias stay
# the rank's own), and keep SP out of the dynamic loop. =ud measured +96 vs the same placement (r37 all-rank captures): (1) the
# 6 dynamic-body reloads put SP into every hot rank's dynamic loop (the trip's first matmuls waited on SP's loop increment,
# ~+2.6 us per trip); (2) the slot arena read by the post-loop reload DMAs (help_ms) was pinned under block 0's qmx tiles, so
# qmx waited for the reload DMAs' COMPLETION (ANTI edge, r35 finding 1; ~+5 us per helper-critical layer). =w: a spec'd rank
# with own tokens gets its own up / down weights back by 2 DMAs in the PRE-loop block (SP idles there between the count
# triggers and the loop-register loads; skipped on every other rank), before both its dynamic and static blocks; the post-loop
# reloads keep b29's slot for the 4 scale / bias arrays and read a hit-gated slot (help_ms "uds": out of bounds on a hit and on
# every non-helper) for the 2 weight arrays; the arena is re-pinned (r35 repin35, regex help_ms) so its next writer comes after
# block 0's last down matmul. The dynamic-loop body is b29's.
_HELP_SPEC = _SPEC_MODE in ("1", "ud", "w")
_SPEC_UD = _SPEC_MODE == "ud"
_SPEC_W = _SPEC_MODE == "w"
_MISS_ENG = dict.fromkeys(("gw", "gs", "gb", "uw", "us", "ub", "dw", "ds", "db"), "sync")
# MOE_HELP_DBIAS: "bcast" = down-bias reload as a partition-broadcast DMA of the raw [H] row (help_down_bias [L, 8, H]);
# "img" = from a [L, 8, tile_T, H] SBUF image
_HELP_DBIAS = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_DBIAS", "bcast").strip() or "bcast"
# MOE_HELP_EARLY=h (MOE_HELP_RELOAD_AT=split): the hot's half rows are loaded at the decision, in the pre-loop block after the
# own miss reloads (every rank; out of bounds -> skipped on every non-helper), instead of at the top of the help-loop body, so
# they land during the loop entries and a helper's hot-list nonzero starts with its body. "" (default) = unchanged.
_EARLY = set(_os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_EARLY", "").strip())
# MOE_HELP_EARLY_ENG: queue of the MOE_HELP_EARLY loads, "sync" (default) or "scalar".
_EARLY_ENG = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_EARLY_ENG", "sync").strip() or "sync"
# MOE_HELP_POS_XPOSE=1: a helper's static-block positions go from the help-loop row (one partition) to the [128, 1] column
# through the PE (int32 -> fp32 numeric copy, nc_transpose into PSUM, fp32 -> int32 copy on ACT; the positions are -1 .. T-1,
# exact in fp32) instead of the two-DMA bounce through private HBM. "" / "0" (default) = the HBM bounce.
_POS_XPOSE = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_POS_XPOSE", "0").strip() == "1"
# MOE_HELP_UD_ENG=sync|scalar: issuing queue of the split-site up / down reloads only (default: MOE_HELP_RELOAD's).
_UD_ENG = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_UD_ENG", "").strip()
# MOE_HELP_UD_GATE=raw: at the end of the help-loop body (helpers only, after the block-0 regather) the reload slot and the
# SPEC-W up / down slot are rewritten in place as slot | (regathered word & 0) on Vector, so the split-site up / down reloads
# (unchanged instructions, same block) read them only after the regather's data has landed. "" (default) = unchanged.
_UD_GATE = _os.environ.get("VLLM_NEURON_MEGA_MOE_HELP_UD_GATE", "").strip()
# per-layer context, set by the mega kernel around each enabled layer's _decode_layer_body (None = layer off).
# Needs the kernel inputs help_*: chip-identical [L, 8, ...] copies of the arrays of the 8 experts of this rank's chip
# (rank r's chip = r // 8, slot = expert % 8; built by the replay test from the pack's per-rank expert arrays). Without
# them the knob is inert.
HELP = [None]
_NCHIP = 8  # ranks per chip (= TP group); the same-chip EP-RS invariance holds inside this group
_BS = 128  # DLoC block size (asserted at use)
# The per-layer state lives in a few "arena" tiles (named help_<arena>[_<k>]) so a pin map can place them in SBUF bytes
# that are free in every layer's routing window (no new WAR / WAW edges against frozen-order instructions). All
# single-partition DVE operands of one op sit in one arena (= one partition): fd (fp32), fu (uint32), fi (int32) for the
# decision; bw / br / bl / bv / bvi / bs for the help-loop rows.
_FD = dict(  # fp32 decision arena columns (pairs that one op reads / writes together are adjacent)
    c16=(0, 16),  # routed tokens per (chip expert e, half h), index 2 e + h
    ov=(16, 32),  # max(c16 - 128, 0): overflow per (e, h)
    tot=(32, 40),  # cA + cB per e       } one reduce of [c16 | ov] over h
    ovt=(40, 48),  # ovA + ovB per e     }
    cmp=(48, 96),  # [8, 6] ovt > block threshold
    nblk=(96, 104),  # merged-overflow blocks per e
    zero8=(104, 112),
    t8=(112, 120),
    iota8=(120, 128),
    thr=(128, 134),
    lt8=(136, 144),  # e < me   } [lt8 | eq8] x zero8 -> [zm | izm]
    eq8=(144, 152),  # e == me  }
    zm=(152, 160),
    izm=(160, 168),
    oh=(168, 176),
    prod=(176, 184),
    me_f=(184, 185),
    nmax=(185, 186),
    o=(186, 187),
    nz=(187, 188),
    k=(188, 189),
    j=(189, 190),  # my index among the chip's zero-token ranks   } one reduce of [zm | izm]
    iz=(190, 191),  # am I a zero-token rank                       }
    helper=(192, 193),
    kme_f=(193, 194),  # MOE_HELP_DEC=fast2: kme in fp32 (operand of the fused trip adjust)
    slot_f=(195, 196),
    offc_f=(196, 197),
    offh_f=(197, 198),
    offs_f=(198, 199),
    m=(199, 200),
    hv=(200, 201),
    sA=(201, 202),
    sB=(202, 203),
    lenB=(203, 204),
    m128=(204, 205),
)
_FD_W = 208
_FU = dict(me_u=0, e0_u=1, offc=2, slot=3, offh=4, offs=5, sA=6, sB=7)  # uint32 arena
_FI = dict(kme_i=0, help_i=1, trip=2)  # int32 arena
# MOE_HELP_SPEC tiles (one partition each): help_spi = the int32 help_spec row, help_spf = fp32 hit scratch, help_ms = int32
# miss scratch (m, t, slot)
_SPI = dict(w8=(0, 8), e=(8, 9), one=(9, 10), oob=(10, 11))
_SPF = dict(sp8=(0, 8), wme=(8, 9), hr=(9, 10), udf=(10, 11))
_MS = dict(
    m=(0, 1), t=(1, 2), slot=(2, 3), uds=(3, 4), cnt=(4, 6)
)  # cnt = the own merge's (cA, cB) (written by eprs2_cnt*_copy)


def help_layer_on(i: int) -> bool:
    if not _HELP_RAW:
        return False
    if _HELP_RAW == "all":
        return True
    return str(i) in {s.strip() for s in _HELP_RAW.split("+") if s.strip()}


def _t(shape, dtype, name, buffer=nl.sbuf):
    from .all_expert_mx_impl import _uniq_name

    return nl.ndarray(shape, dtype=dtype, buffer=buffer, name=_uniq_name(name))


def _ts(dst, data, op0, operand0, name, op1=None, operand1=None, **extra):
    kw = dict(dst=dst, data=data, op0=op0, operand0=operand0, engine=nisa.engine.vector, name=inst_name(name), **extra)
    if op1 is not None:
        kw.update(op1=op1, operand1=operand1)
    nisa.tensor_scalar(**kw)


def _tt(dst, a, b, op, name):
    nisa.tensor_tensor(dst=dst, data1=a, data2=b, op=op, engine=nisa.engine.vector, name=inst_name(name))


def _red(dst, op, data, name, axis=1):
    nisa.tensor_reduce(dst, op, data, axis=axis, name=inst_name(name))


def _cp(dst, src, name):
    nisa.tensor_copy(dst=dst, src=src, engine=nisa.engine.vector, name=inst_name(name))


class _Arena:
    """Named column slices of one single-partition arena tile."""

    def __init__(self, tile, cols):
        self.t, self.cols = tile, cols

    def __getitem__(self, k):
        c = self.cols[k]
        a, b = (c, c + 1) if isinstance(c, int) else c
        return self.t[0:1, a:b]

    def ap(self, k, pattern, extra=0):
        c = self.cols[k]
        a = c if isinstance(c, int) else c[0]
        return self.t.ap(pattern=pattern, offset=a + extra)


def help_prepare(expert_affinities, rank_id_sbuf, T, T_shard, n_experts, io_dtype, col_offset, own_col):
    """Called by the expert-major affinity slice (moe_tkg_affinity_masking) of an enabled layer right after the own column
    slice: chip affinity block, counts, assignment, reload slot, and the hot's compact half rows (helpers only).
    (The hot column slice for a helper's static blocks is issued by help_lists, after the own routing chain.)
    Program order = the lock-insert order (mkins29l): constants, then the chip-block load right behind the own slice, then
    counts + assignment (~22 short Vector ops) BEFORE the own half masks: Vector and GpSimd share the SBUF read port, so
    Vector work cannot overlap the own nonzero_with_count (r29_g1: a decision placed there stretched to the nonzero's
    5.4 us; a GpSimd partition reduce of [128, 64] fp32 took 7.4 us -> now [128, 16] bf16 after a Vector slot sum).

    Per enabled layer, every rank, from the gathered affinities (no calibration, no table):
      1. reads its chip's [128 source ranks, 8 experts x 8 token slots] affinity block (one DMA) and counts, per chip
         expert, its routed tokens per EPRS2 half (cA, cB): (block != 0) summed over the half's 4 slots (Vector), then
         over the 128 source ranks (GpSimd partition reduce of [128, 16]). No PE / PSUM: any PSUM use here changes the
         PSUM colouring of the frozen order (r29k: the affinity transpose's tile reused -> b22 PSUM pairs re-coloured ->
         lock cycles);
      2. computes the assignment, identically on the 8 ranks of a chip: the hot expert o = the chip expert with the most
         merged-overflow blocks n = ceil((max(cA - 128, 0) + max(cB - 128, 0)) / 128) (lowest index on ties); helpers =
         the chip ranks with ZERO routed tokens, in index order; k = min(#helpers, n). Helper j < k takes the hot's
         merged-overflow block m = n - 1 - j (O = A[128:] ++ B[128:], 128-token blocks): the block's half-A tokens
         A[128 + 128 m : 256 + 128 m] go to its static block 0, its half-B tokens to its static block 1. The hot's
         dynamic loop runs n - k blocks;
      3. a helper reloads its expert weight / scale / bias buffers with the hot expert's arrays (9 slot-indexed DMAs;
         the slot is out of bounds -> skipped on every other rank) and its static blocks' affinity column with the hot's
         column (out-of-bounds slice elsewhere); its static rows / positions are rewritten in a 0/1-trip loop after the
         dynamic loop (non-helpers skip the body, so they never wait for the hot-list chain).
    Every (token, expert) product is computed exactly once, by the expert's own rank or by a rank of the same chip with
    bit-identical copies of its weights (the EP RS is bit-invariant for moves inside a chip, r20_help); a helper has no
    own token, so no output row is written twice. Per-token math is unchanged -> bit-exact vs the knob-off program."""
    ctx = HELP[0]
    f32, i32, u32 = nl.float32, nl.int32, nl.uint32
    W = expert_affinities.shape[1]
    n_ranks = T // T_shard
    epr = n_experts // T_shard
    G8 = _NCHIP * T_shard  # one chip's experts x slots per source rank (64 contiguous values)
    kernel_assert(
        n_ranks == 128 and T_shard == 8 and epr & (epr - 1) == 0 and (W == n_experts or epr % _NCHIP == 0),
        f"MOE_HELP: needs 128 ranks x 8 tokens and chip-aligned expert-major affinity rows; got {n_ranks} ranks x "
        f"{T_shard} tokens, {epr} experts per rank, affinity width {W} for {n_experts} experts",
    )
    fd = _Arena(_t((1, _FD_W), f32, "help_fd"), _FD)
    fu = _Arena(_t((1, 8), u32, "help_fu"), _FU)
    fi = _Arena(_t((1, 4), i32, "help_fi"), _FI)
    # --- per-rank constants (rank id only) ---
    _ts(fu["me_u"], rank_id_sbuf, nl.bitwise_and, _NCHIP - 1, "help_me_u")
    _cp(fd["me_f"], fu["me_u"], "help_me_f")
    _ts(fu["e0_u"], rank_id_sbuf, nl.right_shift, 3, "help_e0_u", op1=nl.left_shift, operand1=3)  # first chip expert
    if W == n_experts:
        _ts(fu["offc"], fu["e0_u"], nl.multiply, T_shard, "help_offc")
    else:
        # (e0 >> log2 EPR) * W + (e0 & (EPR - 1)) * T_shard, in the (otherwise unused) sA / sB slots
        _ts(fu["sA"], fu["e0_u"], nl.right_shift, epr.bit_length() - 1, "help_offc_hi", op1=nl.multiply, operand1=W)
        _ts(fu["sB"], fu["e0_u"], nl.bitwise_and, epr - 1, "help_offc_lo", op1=nl.multiply, operand1=T_shard)
        _tt(fu["offc"], fu["sA"], fu["sB"], nl.add, "help_offc")
    _cp(fd["offc_f"], fu["offc"], "help_offc_f")  # (fp32: tile operands of tensor_scalar must be fp32)
    # hot's compact half rows: p0 = half A, p32 = half B (nonzero reads partitions 0 / 16 / 32 ..; DVE 1-partition reads
    # need a start partition in {0, 32, 64, 96})
    hf = _t((33, T // 2), f32, "help_find")
    nisa.memset(hf, 0.0, engine=nisa.vector_engine, name=inst_name("help_find_memset"))
    nisa.iota(fd["iota8"], [[1, _NCHIP]], offset=0, name=inst_name("help_iota8"))
    if _DEC_BODY:
        # the non-helper (out-of-bounds) reload slot / hot-column offset presets (fast2: the offset stays in the decision)
        nisa.memset(fu["slot"], ctx["L"] * _NCHIP, engine=nisa.vector_engine, name=inst_name("help_slot_pre"))
        if _HELP_DEC == "fast":
            nisa.memset(fu["offs"], T * W, engine=nisa.vector_engine, name=inst_name("help_offs_pre"))
    nisa.iota(fd["thr"], [[_BS, 6]], offset=0, name=inst_name("help_thr"))  # block thresholds 0, 128, ..., 640
    if _HELP_SPEC:
        kernel_assert(
            (_SPEC_UD or _SPEC_W or _DEC_BODY) and ctx.get("spec") is not None,
            f"MOE_HELP_SPEC=1 needs MOE_HELP_DEC=fast|fast2; both need help_spec; got MOE_HELP_SPEC={_SPEC_MODE!r}, "
            f"MOE_HELP_DEC={_HELP_DEC!r}, help_spec given: {ctx.get('spec') is not None}",
        )
        spi = _Arena(_t((1, 16), i32, "help_spi"), _SPI)
        nisa.dma_copy(
            src=ctx["spec"].ap(pattern=[[16, 1], [1, 16]], offset=ctx["layer"] * 16),
            dst=spi.t[0:1, 0:16],
            dge_mode=nisa.dge_mode.none,
            name=dma_name("help_spec_load"),
        )
        ms = _Arena(_t((1, 8), i32, "help_ms"), _MS)
        ctx.update(spi=spi, spf=_Arena(_t((1, 16), f32, "help_spf"), _SPF), ms=ms)
        # the own merge writes its (cA, cB) here instead of a short-lived tile (the miss slot re-reads them later)
        ctx["own_cnt"] = (ms["cnt"], ms.t[0:1, 4:5], ms.t[0:1, 5:6])
    _ts(fd["lt8"], fd["iota8"], nl.less, fd["me_f"], "help_lt8")
    _ts(fd["eq8"], fd["iota8"], nl.equal, fd["me_f"], "help_eq8")
    # --- chip block of the gathered affinities: [128 source ranks, 8 experts x 8 slots] (one DMA, 128 descriptors) ---
    G = _t((n_ranks, G8), io_dtype, "help_aff_g")
    nisa.dma_copy(
        src=expert_affinities.ap(
            pattern=[[W * T_shard, n_ranks], [1, G8]], offset=col_offset, scalar_offset=fu["offc"], indirect_dim=1
        ),
        dst=G,
        dge_mode=nisa.dge_mode.hwdge,
        engine=nisa.engine.sync,
        name=dma_name("help_aff_g_load"),
    )
    # --- counts per (chip expert, half): (G != 0) summed over the half's 4 slots, then over the 128 source ranks ---
    gnz = _t((n_ranks, G8), nl.bfloat16, "help_aff_nz")
    _ts(gnz, G, nl.not_equal, 0.0, "help_aff_nz")
    if _HELP_COUNT == "dma":
        # source-rank sums on the DMA engines: 16 x [8, 64] -> [8, 64] -> 8 x [1, 64] -> [1, 64]
        c8 = _t((8, G8), f32, "help_cnt8")
        nisa.dma_compute(
            dst=c8,
            srcs=[gnz[8 * i : 8 * i + 8, :] for i in range(n_ranks // 8)],
            reduce_op=nl.add,
            name=dma_name("help_cnt8"),
        )
        c1 = _t((1, G8), f32, "help_cnt1")
        nisa.dma_compute(
            dst=c1, srcs=[c8[q : q + 1, :] for q in range(8)], reduce_op=nl.add, name=dma_name("help_cnt1")
        )
        _red(fd["c16"], nl.add, c1.ap(pattern=[[G8, 1], [4, 2 * _NCHIP], [1, 4]], offset=0), "help_c16", axis=2)
    else:
        g16 = _t((n_ranks, 2 * _NCHIP), nl.bfloat16, "help_aff_n16")
        _red(g16, nl.add, gnz.ap(pattern=[[G8, n_ranks], [4, 2 * _NCHIP], [1, 4]], offset=0), "help_aff_n16", axis=2)
        nisa.tensor_partition_reduce(dst=fd["c16"], op=nl.add, data=g16, name=inst_name("help_c16"))
    # --- assignment ([1, 8] vectors, fp32) ---
    _ts(fd["ov"], fd["c16"], nl.subtract, float(_BS), "help_ov", op1=nl.maximum, operand1=0.0)
    # [c16 | ov] reduced over the half -> [tot | ovt]
    _red(fd.t[0:1, 32:48], nl.add, fd.t.ap(pattern=[[_FD_W, 1], [2, 2 * _NCHIP], [1, 2]], offset=0), "help_ovt", axis=2)
    _tt(
        fd.t.ap(pattern=[[_FD_W, 1], [6, _NCHIP], [1, 6]], offset=_FD["cmp"][0]),
        fd.ap("ovt", [[_FD_W, 1], [1, _NCHIP], [0, 6]]),
        fd.ap("thr", [[_FD_W, 1], [0, _NCHIP], [1, 6]]),
        nl.greater,
        "help_cmp",
    )
    _red(
        fd["nblk"],
        nl.add,
        fd.t.ap(pattern=[[_FD_W, 1], [6, _NCHIP], [1, 6]], offset=_FD["cmp"][0]),
        "help_nblk",
        axis=2,
    )  # merged-overflow blocks / expert
    _ts(fd["zero8"], fd["tot"], nl.equal, 0.0, "help_zero8")
    _red(fd["nmax"], nl.maximum, fd["nblk"], "help_nmax")
    _ts(fd["t8"], fd["nblk"], nl.not_equal, fd["nmax"], "help_t8", op1=nl.multiply, operand1=16.0)
    _tt(fd["t8"], fd["t8"], fd["iota8"], nl.add, "help_t8i")
    _red(fd["o"], nl.minimum, fd["t8"], "help_o")  # hot chip slot (lowest index with the most blocks)
    _red(fd["nz"], nl.add, fd["zero8"], "help_nz")
    _ts(fd["k"], fd["nz"], nl.minimum, fd["nmax"], "help_k")
    # [zm | izm] = zero8 x [e < me | e == me] -> [j | iz] (my index among the zero-token ranks | am I one)
    _tt(
        fd.t.ap(pattern=[[_FD_W, 1], [8, 2], [1, _NCHIP]], offset=_FD["zm"][0]),
        fd.ap("zero8", [[_FD_W, 1], [0, 2], [1, _NCHIP]]),
        fd.ap("lt8", [[_FD_W, 1], [8, 2], [1, _NCHIP]]),
        nl.multiply,
        "help_zm",
    )
    _red(
        fd.t[0:1, 189:191],
        nl.add,
        fd.t.ap(pattern=[[_FD_W, 1], [8, 2], [1, _NCHIP]], offset=_FD["zm"][0]),
        "help_j",
        axis=2,
    )
    _ts(fd["helper"], fd["j"], nl.less, fd["k"], "help_helper", op1=nl.multiply, operand1=fd["iz"])  # (j < k) * iz
    # hot: k fewer dynamic trips
    if _HELP_DEC == "fast2":
        _ts(fd["kme_f"], fd["o"], nl.equal, fd["me_f"], "help_kme_i", op1=nl.multiply, operand1=fd["k"])
    else:
        _ts(fi["kme_i"], fd["o"], nl.equal, fd["me_f"], "help_kme_i", op1=nl.multiply, operand1=fd["k"])
    _cp(fi["help_i"], fd["helper"], "help_helper_i")
    ctx.update(dict(fd=fd, fu=fu, fi=fi, hf=hf, T=T, T_shard=T_shard, W=W))
    if not _DEC_BODY:
        _help_offsets(ctx, "")
    elif _HELP_DEC == "fast2":
        _help_offsets(ctx, "", part="offs")  # the hot-column offset (the help body's first DMAs read it)
    ctx["slice"] = dict(src=expert_affinities, col_offset=col_offset, own_col=own_col, W=W, n_ranks=n_ranks)
    ctx["slot"] = fu["slot"]
    if _HELP_RELOAD_AT == "pre":
        _emit_hot_halves(ctx)


def _help_offsets(ctx, sfx, part="all"):
    """Reload slot (helper -> 8 * layer + o in the [L * 8, ...] copy stacks, else L * 8: out of bounds -> skipped) and the
    helper-gated hot-column offset (offc + o * T_shard on a helper, past the buffer elsewhere). MOE_HELP_DEC=fast: emitted in
    the help-loop body (helpers only; the other ranks keep the out-of-bounds presets). part="offs" / "slot" (fast2): the
    hot-column offset alone (first in the body, so the hot half loads issue at once) / the reload slot alone (while they fly)."""
    fd, fu, T, W, T_shard = ctx["fd"], ctx["fu"], ctx["T"], ctx["W"], ctx["T_shard"]
    L, li = ctx["L"], ctx["layer"]
    if part in ("all", "slot"):
        _help_slot(ctx, sfx)
    if part in ("all", "offs"):
        big = float(T * W)
        _ts(fd["offh_f"], fd["o"], nl.multiply, float(T_shard), "help_offh_f" + sfx, op1=nl.add, operand1=fd["offc_f"])
        _ts(fd["offs_f"], fd["offh_f"], nl.subtract, big, "help_offs_f" + sfx, op1=nl.multiply, operand1=fd["helper"])
        _ts(fu["offs"], fd["offs_f"], nl.add, big, "help_offs" + sfx)


def _help_slot(ctx, sfx):
    fd, fu = ctx["fd"], ctx["fu"]
    L, li = ctx["L"], ctx["layer"]
    oob = float(L * _NCHIP)
    hk = fd["helper"]
    if _SPEC_MODE == "1":
        # hit: my own inputs already hold the hot's arrays (wslot[me] == o) -> no reload (helpers only: help-loop body)
        # (MOE_HELP_SPEC=1 only: =ud / =w keep b29's slot here and gate only their weight reloads in the help body)
        spi, spf = ctx["spi"], ctx["spf"]
        _tt(spf["sp8"], spi["w8"], fd["eq8"], nl.multiply, "help_sp_w" + sfx)
        _red(spf["wme"], nl.add, spf["sp8"], "help_sp_wme" + sfx)
        _ts(spf["hr"], spf["wme"], nl.not_equal, fd["o"], "help_sp_hr" + sfx, op1=nl.multiply, operand1=fd["helper"])
        hk = spf["hr"]
    _ts(fd["slot_f"], fd["o"], nl.add, float(_NCHIP * li) - oob, "help_slot_f" + sfx, op1=nl.multiply, operand1=hk)
    _ts(fu["slot"], fd["slot_f"], nl.add, oob, "help_slot" + sfx)


def _offs(ctx):
    """The helper-gated hot-column offset as a DMA scalar offset (MOE_HELP_FAST: one register for the site's DMAs)."""
    if not _HELP_FAST:
        return ctx["fu"]["offs"]
    if ctx.get("offs_reg") is None:
        ctx["offs_reg"] = nisa.register_alloc()
        nisa.register_load(dst=ctx["offs_reg"], src=ctx["fu"]["offs"])
    return ctx["offs_reg"]


def _emit_hot_halves(ctx, eng=None):
    """The hot's compact half rows (token t' = 4 r + s of half h; 128 descriptors each) -> help_find p0 / p32 (helper-gated
    offset: past the buffer -> skipped on non-helpers). eng: issuing queue (None = _DEP_ENG)."""
    sl, hf, T, T_shard = ctx["slice"], ctx["hf"], ctx["T"], ctx["T_shard"]
    for h, p in ((0, 0), (1, 32)):
        nisa.dma_copy(
            src=sl["src"].ap(
                pattern=[[sl["W"] * T_shard, sl["n_ranks"]], [1, T_shard // 2]],
                offset=sl["col_offset"] + h * (T_shard // 2),
                scalar_offset=_offs(ctx),
                indirect_dim=1,
            ),
            dst=hf.ap(pattern=[[T // 2, 1], [T_shard // 2, sl["n_ranks"]], [1, T_shard // 2]], offset=p * (T // 2)),
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.hwdge,
            engine=_DEP_ENG if eng is None else eng,
            name=dma_name(f"help_hot_half{h}_load"),
        )


def help_reload(weights):
    """Helper: reload the weight / scale / bias buffers with the hot expert's arrays (9 DMAs, slot out of bounds ->
    skipped on every other rank). Sources: the chip copies [L, 8, ...] viewed as [L * 8, ...]; the images are the bytes the
    normal load path puts into the SBUF buffers (PACK64 gate/up scales, S4b-folded down scales)."""
    ctx = HELP[0]
    if _HELP_RELOAD_AT in ("body", "split"):
        ctx["weights"] = weights  # emitted in the help-loop body (helpers only) / before the static blocks
        return
    _emit_reloads(ctx, weights)


def help_static_reload():
    """MOE_HELP_RELOAD_AT=split: the up / down reloads, right before the static blocks (skipped on every rank but a helper)."""
    ctx = HELP[0]
    ud_map = dict.fromkeys(_RELOAD_TAGS, _UD_ENG) if _UD_ENG else None
    if _SPEC_W:
        # weights at the hit-gated slot, scales / biases at b29's helper slot (b29's issue order)
        kernel_assert(
            _HELP_RELOAD_AT == "split", f"MOE_HELP_SPEC=w needs MOE_HELP_RELOAD_AT=split, got {_HELP_RELOAD_AT!r}"
        )
        a, b = _MS["uds"]
        uds = ctx["ms"].t.view(nl.uint32)[0:1, a:b]
        for tags, slot in ((("uw",), uds), (("us", "ub"), None), (("dw",), uds), (("ds", "db"), None)):
            _emit_reloads(ctx, ctx["weights"], tags, slot=slot, engmap=ud_map)
        return
    if _SPEC_UD:
        # up / down at the per-rank slot: a helper's (body), else the miss slot (own expert back on a spec'd rank with tokens)
        kernel_assert(
            _HELP_RELOAD_AT == "split", f"MOE_HELP_SPEC=ud needs MOE_HELP_RELOAD_AT=split, got {_HELP_RELOAD_AT!r}"
        )
        a, b = _MS["slot"]
        _emit_reloads(ctx, ctx["weights"], _RELOAD_TAGS[3:], slot=ctx["ms"].t.view(nl.uint32)[0:1, a:b])
        return
    if _HELP_RELOAD_AT == "split":
        _emit_reloads(ctx, ctx["weights"], _RELOAD_TAGS[3:], engmap=ud_map)
    if _HELP_SPEC:
        _miss_reloads(ctx, ctx["weights"], "help_mreload_")  # a spec'd rank with own tokens: its own arrays back


def _emit_reloads(ctx, weights, tags=_RELOAD_TAGS, slot=None, pfx="help_reload_", engmap=None):
    from .split_weight_sb import SplitWeightSB

    w, s = ctx["w"], (ctx["slot"] if slot is None else slot)
    if _HELP_FAST:
        # one register load of the slot for all the DMAs of this site
        s0 = s
        s = nisa.register_alloc()
        nisa.register_load(dst=s, src=s0)

    def _kw(eng, tag):
        e = engmap[tag] if engmap is not None else (eng if _HELP_RELOAD == "split" else _HELP_RELOAD)
        if e == "swdge":
            return dict(dge_mode=nisa.dge_mode.swdge)
        return dict(dge_mode=nisa.dge_mode.hwdge, engine=getattr(nisa.engine, e))

    todo = {}

    def _ld(dst, src, pattern, offset, tag, eng):
        todo[tag] = None
        if tag in tags:  # (dma_name registers the name: only for the DMAs this call emits)
            todo[tag] = dict(
                src=src.ap(pattern=pattern, offset=offset, scalar_offset=s, indirect_dim=0),
                dst=dst,
                oob_mode=nisa.oob_mode.skip,
                name=dma_name(f"{pfx}{tag}"),
                **_kw(eng, tag),
            )

    def _flat(x):  # [L, 8, ...] -> [L * 8, ...]
        return x.reshape((x.shape[0] * x.shape[1],) + tuple(x.shape[2:]))

    for b in (weights.gate_weight_sb, weights.up_weight_sb, weights.down_weight_sb):
        kernel_assert(
            not isinstance(b, SplitWeightSB),
            f"MOE_HELP reload does not support SPLIT_WEIGHT_LOADS (got a {type(b).__name__} weight buffer)",
        )
    gw = _flat(w["gate_up_weights"])  # [L8, 128, 2, nH, I]
    _, P, G, nH, I = gw.shape
    kernel_assert(
        tuple(weights.gate_weight_sb.shape) == (P, nH, I),
        f"MOE_HELP: gate weight buffer shape {tuple(weights.gate_weight_sb.shape)} != help_gate_up_weights "
        f"{(P, nH, I)}",
    )
    for gi, buf, tg, eng in (
        (0, weights.gate_weight_sb, "gw", "sync"),
        (1, weights.up_weight_sb, "uw", "scalar"),
    ):
        _ld(buf, gw, [[G * nH * I, P], [I, nH], [1, I]], gi * nH * I, tg, eng)
    gs = _flat(w["gate_up_scale_img"])  # [L8, 2, 128, nH, I/4]
    _, _, P2, nH2, I4 = gs.shape
    for gi, buf, tg in (
        (0, weights.gate_weight_scale_sb, "gs"),
        (1, weights.up_weight_scale_sb, "us"),
    ):
        kernel_assert(
            tuple(buf.shape) == (P2, nH2, I4),
            f"MOE_HELP: gate/up scale buffer ({tg}) shape {tuple(buf.shape)} != help_gate_up_scale_img {(P2, nH2, I4)}",
        )
        _ld(
            buf,
            gs,
            [[nH2 * I4, P2], [I4, nH2], [1, I4]],
            gi * P2 * nH2 * I4,
            tg,
            "sync",
        )
    gb = _flat(w["gate_up_bias"])  # [L8, 128, 2, nI, 4]
    _, Pb, Gb, nI, I_4 = gb.shape
    for gi, buf, tg in ((0, weights.gate_bias_sb, "gb"), (1, weights.up_bias_sb, "ub")):
        kernel_assert(
            tuple(buf.shape) == (Pb, nI, I_4),
            f"MOE_HELP: gate/up bias buffer ({tg}) shape {tuple(buf.shape)} != help_gate_up_bias {(Pb, nI, I_4)}",
        )
        _ld(
            buf,
            gb,
            [[Gb * nI * I_4, Pb], [I_4, nI], [1, I_4]],
            gi * nI * I_4,
            tg,
            "scalar",
        )
    dw = _flat(w["down_weights"])  # [L8, 128, nI, H]
    _, Pd, nId, Hd = dw.shape
    kernel_assert(
        tuple(weights.down_weight_sb.shape) == (Pd, nId, Hd),
        f"MOE_HELP: down weight buffer shape {tuple(weights.down_weight_sb.shape)} != help_down_weights "
        f"{(Pd, nId, Hd)}",
    )
    _ld(
        weights.down_weight_sb,
        dw,
        [[nId * Hd, Pd], [Hd, nId], [1, Hd]],
        0,
        "dw",
        "sync",
    )
    ds = _flat(w["down_scale_img"])  # [L8, 128, nI, W]
    _, Ps, nIs, Wd = ds.shape
    kernel_assert(
        tuple(weights.down_weight_scale_sb.shape) == (Ps, nIs, Wd),
        f"MOE_HELP: down scale buffer shape {tuple(weights.down_weight_scale_sb.shape)} != help_down_scale_img "
        f"{(Ps, nIs, Wd)}",
    )
    _ld(
        weights.down_weight_scale_sb,
        ds,
        [[nIs * Wd, Ps], [Wd, nIs], [1, Wd]],
        0,
        "ds",
        "sync",
    )
    db = _flat(w["down_bias"])  # bcast: [L8, H]; img: [L8, tile_T, H]
    Tt, Hb = weights.down_bias_sb.shape
    if _HELP_DBIAS == "img":
        kernel_assert(
            tuple(db.shape[1:]) == (Tt, Hb),
            f"MOE_HELP: down bias image shape {tuple(db.shape[1:])} != {(Tt, Hb)} (the down bias buffer)",
        )
        _ld(weights.down_bias_sb, db, [[Hb, Tt], [1, Hb]], 0, "db", "scalar")
    else:
        kernel_assert(
            tuple(db.shape[1:]) == (Hb,),
            f"MOE_HELP: down bias row shape {tuple(db.shape[1:])} != {(Hb,)} (the down bias buffer's rows)",
        )
        _ld(weights.down_bias_sb, db, [[0, Tt], [1, Hb]], 0, "db", "scalar")
    # issue order = the order a helper's static blocks need them: gate w / s / b, up w / s / b, down w / s / b
    kernel_assert(sorted(todo) == sorted(_RELOAD_TAGS), f"MOE_HELP: unexpected reloads {sorted(todo)}")
    for tag in tags:
        nisa.dma_copy(**todo[tag])


def _raw_gate_slots(ctx):
    """MOE_HELP_UD_GATE=raw (help-loop body, helpers only, after the regather): the reload slot and the SPEC-W up / down slot
    rewritten in place as slot | (one word of the regathered block-0 rows & 0) (exact), so the split-site up / down reloads'
    slot-register loads wait for the regather's data."""
    rd = ctx.get("regather_dst")
    kernel_assert(
        rd is not None,
        "MOE_HELP_UD_GATE=raw needs static block 0's pre-gather (MOE_S0_PREGATHER=1 without MOE_STATIC_FIRST); "
        f"layer {ctx['layer']} has none",
    )
    u32 = nl.uint32
    z = _t((1, 1), u32, "help_rg_zero")
    _ts(z, rd.view(u32)[0:1, 0:1], nl.bitwise_and, 0, "help_rg_zero")
    _tt(ctx["slot"], z, ctx["slot"], nl.bitwise_or, "help_rg_slot")
    if _SPEC_W:
        a, b = _MS["uds"]
        uds = ctx["ms"].t.view(u32)[0:1, a:b]
        _tt(uds, z, uds, nl.bitwise_or, "help_rg_uds")


def _emit_early(ctx):
    """MOE_HELP_EARLY=h: the hot's half rows at the decision (pre-loop block, every rank, skipped off-helper)."""
    kernel_assert(
        _HELP_RELOAD_AT == "split" and _EARLY <= {"h"} and _EARLY_ENG in ("sync", "scalar") and _HELP_DEC != "fast",
        f"MOE_HELP_EARLY needs h, MOE_HELP_RELOAD_AT=split, MOE_HELP_EARLY_ENG sync|scalar and MOE_HELP_DEC != fast; got "
        f"MOE_HELP_EARLY={''.join(sorted(_EARLY))!r}, MOE_HELP_RELOAD_AT={_HELP_RELOAD_AT!r}, MOE_HELP_EARLY_ENG="
        f"{_EARLY_ENG!r}, MOE_HELP_DEC={_HELP_DEC!r}",
    )
    ctx["offs_reg"] = None  # (one register load for this site's hot-offset DMAs)
    _emit_hot_halves(ctx, getattr(nisa.engine, _EARLY_ENG))


def help_lists():
    """The helper's hot affinity column (MOE_HELP_RELOAD_AT=pre) + (MOE_HELP_LISTS=pre) the hot expert's compact half lists
    (help_find p0 / p32 -> help_routed p0 / p32, -1 padded, count at T / 2). Emitted after the own merge, so it follows
    the own routing chain (own_col reads; the in-order GpSimd queue). With "body" both are built inside the help loop."""
    ctx = HELP[0]
    if _HELP_RELOAD_AT == "pre":
        _emit_col_slice(ctx)
    if _HELP_LISTS == "pre":
        ctx["hr"] = _help_nonzero(ctx)


def _emit_col_slice(ctx):
    """Helper's static-block affinity column <- the hot's column (out of bounds -> skipped on every other rank). After the
    own merge in program order: the own find loads have read own_col (WAR), and only the static blocks read it later."""
    T_shard, sl = ctx["T_shard"], ctx["slice"]
    nisa.dma_copy(
        src=sl["src"].ap(
            pattern=[[sl["W"] * T_shard, sl["n_ranks"]], [1, T_shard]],
            offset=sl["col_offset"],
            scalar_offset=_offs(ctx),
            indirect_dim=1,
        ),
        dst=sl["own_col"].ap(pattern=[[T_shard, sl["n_ranks"]], [1, T_shard]], offset=0),
        oob_mode=nisa.oob_mode.skip,
        dge_mode=nisa.dge_mode.hwdge,
        engine=_DEP_ENG,
        name=dma_name("help_hot_col_slice"),
    )


def _help_nonzero(ctx):
    hf = ctx["hf"]
    hr = _t((33, hf.shape[1] + 1), nl.int32, "help_routed")
    nisa.nonzero_with_count(src=hf[...], padding_val=-1, dst=hr[...], name=inst_name("help_nonzero"))
    return hr


def help_trip_adjust(cnt_sb):
    """Hot rank with k helpers: its dynamic loop runs k fewer blocks (the helpers take its last k merged-overflow blocks).
    Returns the adjusted [1, 1] int32 trip count (in the int32 arena: two-operand DVE ops need equal partitions) for the
    loop's register load. Also loads the help loop's 0/1 trip count into a register here, before the dynamic loop, so the
    basic block between the two loops holds loop control only (no end-of-block drain / barrier with
    --r24-elide-syncfree-bb-barriers)."""
    ctx = HELP[0]
    fi = ctx["fi"]
    _cp(fi["trip"], cnt_sb, "help_trip_copy")
    if _HELP_DEC == "fast2":
        # trip = max(own - kme, 0) in one op (a wrong decision can never become an endless dynamic loop)
        _ts(fi["trip"], fi["trip"], nl.subtract, ctx["fd"]["kme_f"], "help_trip_adj", op1=nl.maximum, operand1=0.0)
    else:
        _tt(fi["trip"], fi["trip"], fi["kme_i"], nl.subtract, "help_trip_adj")
    if _HELP_DEC == "fast":
        # guard: never a negative trip count (a wrong decision must not become an endless dynamic loop)
        _ts(fi["trip"], fi["trip"], nl.maximum, 0, "help_trip_clamp")
    if _HELP_SPEC:
        _miss_slot(ctx)
        if _SPEC_W:
            # a spec'd rank with own tokens: its own up / down weights back before its dynamic and static blocks (2 DMAs, out
            # of bounds -> skipped on every other rank)
            _miss_reloads(ctx, ctx["weights"], "help_mreload_")
    if _EARLY:
        _emit_early(ctx)
    reg = nisa.register_alloc()
    nisa.register_load(src=fi["help_i"], dst=reg)
    ctx["help_reg"] = reg
    return fi["trip"]


def _miss_slot(ctx):
    """MOE_HELP_SPEC miss slot = 8 L - e min(max(cA, cB), 1) (e = 0 unless spec'd): 4 same-dtype int32 GpSimd ops (GpSimd is
    idle between the own dynamic-count reduce and block 0's gather on every rank class)."""
    spi, ms = ctx["spi"], ctx["ms"]
    _, c_a, c_b = ctx["own_cnt"]  # the own merge's (cA, cB)
    g = nisa.engine.gpsimd
    nisa.tensor_tensor(dst=ms["m"], data1=c_a, data2=c_b, op=nl.maximum, engine=g, name=inst_name("help_ms_any"))
    nisa.tensor_tensor(
        dst=ms["m"], data1=ms["m"], data2=spi["one"], op=nl.minimum, engine=g, name=inst_name("help_ms_min")
    )
    nisa.tensor_tensor(
        dst=ms["t"], data1=ms["m"], data2=spi["e"], op=nl.multiply, engine=g, name=inst_name("help_ms_e")
    )
    nisa.tensor_tensor(
        dst=ms["slot"], data1=spi["oob"], data2=ms["t"], op=nl.subtract, engine=g, name=inst_name("help_ms_slot")
    )
    if _SPEC_W:
        # the post-loop weight-reload slot: out of bounds unless a helper's body overwrites it
        nisa.tensor_copy(dst=ms["uds"], src=spi["oob"], engine=g, name=inst_name("help_ms_uds"))


def _miss_reloads(ctx, weights, pfx):
    """MOE_HELP_SPEC: the own expert's reloads from the chip copy at the miss slot (out of bounds -> skipped): all 9 for
    MOE_HELP_SPEC=1, the 6 up / down ones for =ud (the gate arrays stay the rank's own)."""
    a, b = _MS["slot"]
    tags = ("uw", "dw") if _SPEC_W else (_RELOAD_TAGS[3:] if _SPEC_UD else _RELOAD_TAGS)
    _emit_reloads(ctx, weights, tags, slot=ctx["ms"].t.view(nl.uint32)[0:1, a:b], pfx=pfx, engmap=_MISS_ENG)


def _ud_slot_body(ctx, sfx):
    """MOE_HELP_SPEC=ud, help-loop body (helpers only): the up / down reload slot = 8 l + o, or out of bounds when my own
    inputs already hold the hot's up / down arrays (wslot[me] == o: hit). Overwrites the pre-loop miss slot (a helper has
    no own token, so its miss slot is out of bounds anyway)."""
    fd, spi, spf, ms = ctx["fd"], ctx["spi"], ctx["spf"], ctx["ms"]
    L, li = ctx["L"], ctx["layer"]
    oob = float(L * _NCHIP)
    _tt(spf["sp8"], spi["w8"], fd["eq8"], nl.multiply, "help_sp_w" + sfx)
    _red(spf["wme"], nl.add, spf["sp8"], "help_sp_wme" + sfx)
    _ts(spf["hr"], spf["wme"], nl.not_equal, fd["o"], "help_sp_hr" + sfx, op1=nl.multiply, operand1=fd["helper"])
    _ts(spf["udf"], fd["o"], nl.add, float(_NCHIP * li) - oob, "help_sp_udf" + sfx, op1=nl.multiply, operand1=spf["hr"])
    _ts(ms["uds" if _SPEC_W else "slot"], spf["udf"], nl.add, oob, "help_sp_uds" + sfx)


def help_dyn_reload(weights):
    """MOE_HELP_SPEC, top of the dynamic-loop body: a spec'd rank whose own (cold) expert overflowed reloads its own arrays
    before its dynamic blocks (every trip; skipped on every other rank)."""
    ctx = HELP[0]
    if _HELP_SPEC and not _SPEC_W:
        _miss_reloads(ctx, weights, "help_dreload_")


def help_loop(static_pos, dynamism_cfg, name_tag, regather=None):
    """0/1-trip loop (helpers only): the helper's static rows = the hot's block m = nmax - 1 - j split by half, written into
    the static blocks' position tiles (built before the dynamic loop from the helper's own, empty, lists).
    regather (MOE_S0_PREGATHER, r30): emitted at the end of the body = block 0's row gather with the rewritten positions
    into the tile pre-gathered before the dynamic loop (helpers only; every other rank keeps its pre-gathered rows)."""
    ctx = HELP[0]
    f32, i32 = nl.float32, nl.int32
    bs = dynamism_cfg.block_size
    kernel_assert(
        bs == _BS
        and dynamism_cfg.n_static_blocks == 2
        and dynamism_cfg.blk_n_T_tiles == 1
        and set(static_pos) == {0, 1},
        f"MOE_HELP: needs 2 static 128-token blocks with precomputed positions (MOE_STATIC_POS_EARLY); got "
        f"block_size={bs}, n_static_blocks={dynamism_cfg.n_static_blocks}, blk_n_T_tiles={dynamism_cfg.blk_n_T_tiles}, "
        f"static positions for blocks {sorted(static_pos)}",
    )
    fd, fu = ctx["fd"], ctx["fu"]
    Wc = ctx["hf"].shape[1]  # compact half length (T / 2)
    WP = Wc + bs  # padded row: a 128-read at a clamped start <= Wc stays inside; past the list it is -1
    t = name_tag
    reg = ctx["help_reg"]
    # help-loop row arenas (single partition each; ops between them stay on one partition)
    bw = _t((1, 2 * WP), i32, f"help_bw_{t}")  # padded A | B lists
    br = _t((1, 2 * bs), i32, f"help_br_{t}")  # the two rows
    bl = _t((1, bs), i32, f"help_bl_{t}")  # low bits
    bv = _t((1, bs), f32, f"help_bv_{t}")  # B mask (fp32)
    bvi = _t((1, bs), i32, f"help_bvi_{t}")  # B mask (int32)
    bsc = _t((1, 4), f32, f"help_bs_{t}")  # lenB next to the B mask
    hpos = _t((2, bs), i32, f"help_hpos_{t}", buffer=nl.private_hbm)  # row -> column bounce

    def _body(_it):
        ctx["offs_reg"] = None  # (a register load per site: this loop body)
        if _HELP_DEC == "fast":
            _help_offsets(ctx, f"_{t}")
        if _HELP_RELOAD_AT in ("body", "split"):
            # helpers only: the hot's half rows, its weight / scale / bias arrays (split: gate part only), its affinity
            # column (the reload streams while the lists / positions below are built)
            if "h" not in _EARLY:
                _emit_hot_halves(ctx)
            if _HELP_DEC == "fast2":
                _help_offsets(ctx, f"_{t}", part="slot")  # (SPEC hit gate + reload slot while the halves fly)
            _emit_reloads(ctx, ctx["weights"], _RELOAD_TAGS if _HELP_RELOAD_AT == "body" else _RELOAD_TAGS[:3])
            _emit_col_slice(ctx)
            if _SPEC_UD or _SPEC_W:
                _ud_slot_body(ctx, f"_{t}")  # (after the body's DMAs; read by the post-loop up / down reloads)
        # the hot's compact half lists (helpers only with MOE_HELP_LISTS=body)
        hr = ctx["hr"] if _HELP_LISTS == "pre" else _help_nonzero(ctx)
        kernel_assert(_UD_GATE in ("", "raw"), f"MOE_HELP_UD_GATE must be raw or unset; got {_UD_GATE!r}")
        # block m = nmax - 1 - j and the hot's half-A overflow ovA
        if _HELP_FAST:
            _ts(fd["m"], fd["j"], nl.subtract, fd["nmax"], f"help_m_{t}", op1=nl.subtract, operand1=1.0, reverse0=True)
        else:
            _ts(fd["m"], fd["j"], nl.multiply, -1.0, f"help_m_{t}", op1=nl.add, operand1=fd["nmax"])
            _ts(fd["m"], fd["m"], nl.subtract, 1.0, f"help_m1_{t}")
        _ts(fd["oh"], fd["iota8"], nl.equal, fd["o"], f"help_oh_{t}")
        _tt(fd["prod"], fd.ap("ov", [[_FD_W, 1], [2, 8]]), fd["oh"], nl.multiply, f"help_pa_{t}")
        _red(fd["hv"], nl.add, fd["prod"], f"help_hv_{t}")
        # sA = min(128 + 128 m, Wc): the block's half-A part = A[sA : sA + 128] (past cA all -1)
        _ts(fd["sA"], fd["m"], nl.multiply, float(bs), f"help_sa_{t}", op1=nl.add, operand1=float(bs))
        _ts(fd["sA"], fd["sA"], nl.minimum, float(Wc), f"help_sa2_{t}")
        # sB = min(128 + max(128 m - ovA, 0), Wc); lenB = clamp(128 (m + 1) - ovA, 0, 128)
        if _HELP_FAST:
            _ts(fd["sB"], fd["m"], nl.multiply, float(bs), f"help_sb0_{t}", op1=nl.subtract, operand1=fd["hv"])
            _ts(fd["lenB"], fd["sB"], nl.add, float(bs), f"help_lb2_{t}", op1=nl.minimum, operand1=float(bs))
            _ts(fd["lenB"], fd["lenB"], nl.maximum, 0.0, f"help_lb3_{t}")
            _ts(fd["sB"], fd["sB"], nl.maximum, 0.0, f"help_sb1_{t}", op1=nl.add, operand1=float(bs))
            _ts(fd["sB"], fd["sB"], nl.minimum, float(Wc), f"help_sb2_{t}")
        else:
            _ts(fd["m128"], fd["m"], nl.multiply, float(bs), f"help_mb_{t}")
            _tt(fd["sB"], fd["m128"], fd["hv"], nl.subtract, f"help_sb0_{t}")
            _ts(fd["sB"], fd["sB"], nl.maximum, 0.0, f"help_sb1_{t}", op1=nl.add, operand1=float(bs))
            _ts(fd["sB"], fd["sB"], nl.minimum, float(Wc), f"help_sb2_{t}")
            _tt(fd["lenB"], fd["m128"], fd["hv"], nl.subtract, f"help_lb1_{t}")
            _ts(fd["lenB"], fd["lenB"], nl.add, float(bs), f"help_lb2_{t}", op1=nl.minimum, operand1=float(bs))
            _ts(fd["lenB"], fd["lenB"], nl.maximum, 0.0, f"help_lb3_{t}")
        _cp(fu.t[0:1, 6:8], fd.t[0:1, 201:203], f"help_so_{t}")  # [sA, sB] -> uint32
        _cp(bsc[0:1, 0:1], fd["lenB"], f"help_lenb_{t}")
        nisa.memset(bw, -1, engine=nisa.vector_engine, name=inst_name(f"help_bw_memset_{t}"))
        for h, p in ((0, 0), (1, 32)):
            _cp(bw[0:1, h * WP : h * WP + Wc], hr[p : p + 1, 0:Wc], f"help_pad{h}_{t}")
            row = br[0:1, h * bs : (h + 1) * bs]
            # register-offset copy (unnamed: lowers to more than one BIR instruction; DVE only)
            nisa.tensor_copy(
                dst=row,
                src=bw.ap(
                    pattern=[[2 * WP, 1], [1, 1], [1, bs]],
                    offset=h * WP,
                    scalar_offset=fu["sA" if h == 0 else "sB"],
                    indirect_dim=1,
                ),
                engine=nisa.engine.vector,
            )
            if _HELP_FAST:
                # compact id t' = 4 r + s -> token id 8 r + s + 4 h = t' + (t' & -4) + 4 h (padding -1 -> -5 + 4 h); half B:
                # entries past lenB (they belong to block m + 1) get -2^20 added; max(., -1) maps both to -1
                _ts(bl, row, nl.bitwise_and, -4, f"help_hi{h}_{t}")
                _tt(row, row, bl, nl.add, f"help_id{h}_{t}")
                if h == 1:
                    nisa.iota(bv, [[1, bs]], offset=0, name=inst_name(f"help_bv_iota_{t}"))
                    _ts(bvi, bv, nl.greater_equal, bsc[0:1, 0:1], f"help_bv_{t}", op1=nl.multiply, operand1=-1048576.0)
                    _tt(row, row, bvi, nl.add, f"help_rb2_{t}")
                _ts(row, row, nl.add, 4 * h, f"help_neg{h}_{t}", op1=nl.maximum, operand1=-1)
            else:
                if h == 1:
                    # half-B part of block m: only the first lenB entries (the rest belong to block m + 1)
                    nisa.iota(bv, [[1, bs]], offset=0, name=inst_name(f"help_bv_iota_{t}"))
                    _ts(bv, bv, nl.less, bsc[0:1, 0:1], f"help_bv_{t}")
                    _cp(bvi, bv, f"help_bvi_{t}")
                    _ts(row, row, nl.add, 1, f"help_rb1_{t}")
                    _tt(row, row, bvi, nl.multiply, f"help_rb2_{t}")
                    _ts(row, row, nl.subtract, 1, f"help_rb3_{t}")
                # compact id t' = 4 r + s -> token id 8 r + s (+ 4 for half B); padding stays negative -> -1
                _ts(bl, row, nl.bitwise_and, 3, f"help_lo{h}_{t}", op1=nl.bitwise_or, operand1=4 * h)
                _ts(row, row, nl.right_shift, 2, f"help_hi{h}_{t}", op1=nl.left_shift, operand1=3)
                _tt(row, row, bl, nl.bitwise_or, f"help_id{h}_{t}")
                _ts(row, row, nl.maximum, -1, f"help_neg{h}_{t}")
            # positions tile [128, 1] of static block h <- row
            if _POS_XPOSE:
                # MOE_HELP_POS_XPOSE=1: row -> column through the PE (exact: |positions| < 2^24 in fp32). The new PSUM
                # tile changes the PSUM allocation, so a recipe's address pins must be made with the knob on.
                rf = _t((1, bs), f32, f"help_prf{h}_{t}")
                _cp(rf, row, f"help_prf{h}_{t}")
                pp = _t((bs, 1), f32, f"help_ppos{h}_{t}", buffer=nl.psum)
                nisa.nc_transpose(data=rf, dst=pp, name=inst_name(f"help_pxpose{h}_{t}"))
                nisa.activation(dst=static_pos[h][1], op=nl.copy, data=pp, name=inst_name(f"help_pcol{h}_{t}"))
                continue
            # default: SBUF row -> private HBM -> SBUF column (two plain DGE DMAs in the loop body; no PE transpose: a new
            # PSUM tile would re-colour b22's PSUM allocation)
            # (ACT queue for both halves: the in-order Sync queue carries the reloads here, and a position store waiting for
            # the rows held them, r29_p1)
            pos_eng = nisa.engine.scalar if _HELP_RELOAD_AT != "pre" or h == 1 else nisa.engine.sync
            nisa.dma_copy(
                src=row,
                dst=hpos[h : h + 1, 0:bs],
                dge_mode=nisa.dge_mode.hwdge,
                engine=pos_eng,
                name=dma_name(f"help_pos_store{h}_{t}"),
            )
            nisa.dma_copy(
                src=hpos.ap(pattern=[[1, bs], [1, 1]], offset=h * bs),
                dst=static_pos[h][1],
                dge_mode=nisa.dge_mode.hwdge,
                engine=pos_eng,
                name=dma_name(f"help_pos_load{h}_{t}"),
            )
        if regather is not None:
            regather()
        if _UD_GATE == "raw":
            _raw_gate_slots(ctx)

    nl.fori_loop(0, reg, _body)
