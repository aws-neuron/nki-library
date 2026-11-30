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

"""All-expert MoE token generation implementation with MX (microscaling) quantization support."""

import os as _os
import re as _re
from typing import Optional, Union

import nki
import nki.isa as nisa
import nki.language as nl

# PROFILING HACK (opt-in): when set, keep all DLoC decision/condition-check overhead in the trace
# but force the dynamic while-loop to run ZERO iterations (only the static block executes). With
# fake/random profiling weights, token->expert routing is uneven, so one rank can be handed many
# dynamic blocks and every other rank stalls at the EP collective waiting for it -- a load-imbalance
# artifact of the fake weights, NOT the real distribution. With real weights and global T=512, each
# expert sees ~T*K/E = 512*4/128 ~ 16 tokens, which fit the static block, so the dynamic loop is
# effectively never entered. This gate makes the profile reflect that real, balanced, static-only
# case while preserving the per-block condition-check cost that is always paid.
_DLOC_SKIP_DYNAMIC_BLOCKS = bool(_os.environ.get("VLLM_NEURON_MEGA_DLOC_STATIC_ONLY"))
_MOE_W_STATIC_ANCHOR = _os.environ.get("VLLM_NEURON_MEGA_MOE_W_STATIC_ANCHOR", "0") == "1"
# DIAGNOSTIC (accuracy bisect, not a perf feature). Deferring the gate/up weight makes the kernel
# produce all-zero match; deferring only the down weight (MOE_WEIGHTS_UPFRONT=up) passes. The
# deferred up weight is DMA'd at two sites: inside the dynamic fori_loop via HW DGE, and after the
# loop as a plain static DMA. This flag issues the up-weight DMA ONCE before the loop with
# dge_mode.none and suppresses it at both deferred sites. The bytes loaded are identical; only the
# program point and the DMA path change. A pass therefore implicates the in-loop HW DGE DMA, and a
# failure implicates the deferred up weight itself.
_MOE_UPW_PRELOOP = _os.environ.get("VLLM_NEURON_MEGA_MOE_UPW_PRELOOP", "0") == "1"
# DIAGNOSTIC. Overrides the DGE path of the IN-LOOP up-weight DMA only ("hwdge" | "swdge"); the
# in-loop down-weight DMA stays on HW DGE. The up read is strided (partition stride 36864 for 18432
# elements, because gate and up are fused along dim 1) while the down read is contiguous, and only
# the strided one fails in-loop under HW DGE. "swdge" keeps the DMA inside the loop and keeps the
# strided pattern, changing only the descriptor-generation path, so it separates the two.
# dge_mode.none is not usable here: a static input-queue DMA in a fori_loop body is rejected
# (NCC_ISQI001), which is why the pre-loop flag above exists as the non-DGE comparison.
_MOE_UPW_DGE = _os.environ.get("VLLM_NEURON_MEGA_MOE_UPW_DGE", "")
# DIAGNOSTIC. Defers the GATE weight to the compute sites, exactly as the up weight is deferred by
# default. Gate has the SAME strided source pattern as up, but is normally loaded up front and never
# fails. Combined with MOE_WEIGHTS_UPFRONT=up (up loaded up front, down deferred) this gives
# "gate + down in the loop, up up front", which separates "any strided weight DMA in the loop fails"
# from "the up weight specifically fails".
_MOE_DEFER_GATE = _os.environ.get("VLLM_NEURON_MEGA_MOE_DEFER_GATE", "0") == "1"
# DIAGNOSTIC. Issues the deferred UP weight as TWO DMAs over disjoint halves of ONE buffer.
# Separates "number of DMAs in the loop body" from "number of live weight buffers", which
# SPLIT_WEIGHT_LOADS conflates because it allocates one buffer per part.
_MOE_UPW_2DMA = _os.environ.get("VLLM_NEURON_MEGA_MOE_UPW_2DMA", "0") == "1"
# DIAGNOSTIC. Keeps expert_affinities_masked_T_f32_sb live past the dynamic loop.
# Measured: with two deferred weight buffers the allocator places a weight buffer ON TOP of
# that affinity buffer (affinity addr 154368 len 8192 inside weight addr 151520 len 36864),
# while with one deferred buffer it does not (weight at 188384). The reuse is legal only if a
# write-after-read edge orders the in-loop weight DMA after find_routed_nonzero, and that DMA
# carries no dependencies and no waits at all. Extending the live range removes the overlap
# without touching the compiler, so a pass here confirms the overlap is the cause.
_MOE_PIN_AFFINITY = _os.environ.get("VLLM_NEURON_MEGA_MOE_PIN_AFFINITY", "0") == "1"
# Build the static blocks' token position vectors (PE transpose + copy, no DMA) before the dynamic
# loop instead of after it, so the static block's hidden gather can issue right after the loop
# boundary. Only compute moves: a DMA issued before the loop delays the boundary drain.
_MOE_STATIC_POS_EARLY = _os.environ.get("VLLM_NEURON_MEGA_MOE_STATIC_POS_EARLY", "0") == "1"
# Build ALL dynamic blocks' [128, 1] token position vectors before the dynamic loop (n_dynamic PE
# transposes of the SBUF index row + one copy, compute only, hidden under the quant AllGather). The loop
# body then selects its column with one register-offset tensor_copy instead of the per-iteration HBM
# index reload (HWDGE) + PE transpose + PSUM copy (+ the dead 4_H broadcast path for the fp8 prequant
# input, which never reads it). Same index values, bit-exact. fp8 (prequant) hidden_input only.
_MOE_DYN_POS_PRELOOP = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_POS_PRELOOP", "0") == "1"
# Software-pipelined dynamic loop (implies MOE_DYN_POS_PRELOOP). Dynamic block 0's hidden rows are
# gathered and its quant/scale transposed BEFORE the loop into loop-carried SBUF buffers; iteration k then runs
# its matmuls straight from those buffers, gathers block k+1 (position column k+1; the column after the last
# dynamic block is all -1 -> skipped DMAs) while its matmuls run, and transposes block k+1 after its own
# gate/up matmuls (PE is idle in the eviction/scatter tail). Same per-token instructions, bit-exact.
# MOE_DYN_PIPELINE=2: same pipeline, but no register-offset compute copies (each lowers to an IV TENSOR_STORE on all
# five engines + a TENSOR_LOAD, ~1.7 us, measured on MOE_DYN_POS_PRELOOP). Block k+1's positions are reloaded from a
# private-HBM index table (one padded all -1 row at the end) by the loop's own HWDGE scalar-offset DMA + PE transpose
# while block k computes, and carried to iteration k+1 in a loop-carried [128, 1] tile (block k-1's as well, for the
# deferred scatter). No pre-built position table.
_MOE_DYN_PIPELINE_MODE = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_PIPELINE", "0")
_MOE_DYN_PIPELINE = _MOE_DYN_PIPELINE_MODE in ("1", "2")
# With MOE_DYN_PIPELINE: block k's output scatter is issued at the start of iteration k+1 (from a loop-carried
# fp8 tile, overlapping block k+1's matmuls) instead of at the end of iteration k, where the back-edge drain waits
# for it. The last block is scattered after the loop (position column = trip count; column 0 is all -1, so a
# zero-trip loop scatters nothing). Same bytes to the same rows, bit-exact.
_MOE_DYN_DEFER_SCATTER = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_DEFER_SCATTER", "0") == "1"
# MOE_STATIC_FIRST=1: compute the static blocks BEFORE the dynamic fori_loop (default: after it).
_MOE_STATIC_FIRST = _os.environ.get("VLLM_NEURON_MEGA_MOE_STATIC_FIRST", "0") == "1"
# MOE_DYN_PIPE3=1: software-pipelined dynamic loop without a pre-loop transpose prologue. Dynamic block 0's packed rows
# are gathered before the loop into a loop-carried SBUF tile (with MOE_STATIC_FIRST: inside the static blocks' basic
# block); iteration k transposes the carried rows of block k, then prefetch-gathers block k+1's rows into the same tile
# (column k+1 of the pre-built position table; the table's last column is all -1 -> skipped DMA), overlapping k's matmuls.
# MOE_DYN_PIPE3=2: + deferred scatter: block k's fp8 output stays in a loop-carried tile and is scattered at the start of
# iteration k+1 (block n-1's after the loop; carried positions all -1 on ranks without dynamic blocks).
# MOE_DYN_PIPE3=3 ("lite", no row prefetch, nothing extra after the quant AllGather): iteration k gathers its own rows,
# but with the positions carried from iteration k-1 (column k+1 of the table is selected AFTER block k's work, off the
# critical path; column 0 is copied before the loop) + the deferred scatter of =2. MOE_DYN_PIPE3=4: =3 without the
# deferred scatter.
# PREQUANT_SCALE_GROUPS=<n> (r4_dyn): the prequant block's MX-scale path (compact-scale expand copy, PE transposes,
# PSUM->SBUF copy) in n groups of H512 tiles, so the first gate matmuls (H512 tile 0..) need only group 0's chain.
_PREQUANT_SCALE_GROUPS = int(_os.environ.get("VLLM_NEURON_MEGA_PREQUANT_SCALE_GROUPS", "1") or "1")
# PREQUANT_QUANT_GROUPS=<n>: the same for the quant transposes' PSUM groups (default 4 + 2 H512 tiles).
_PREQUANT_QUANT_GROUPS = int(_os.environ.get("VLLM_NEURON_MEGA_PREQUANT_QUANT_GROUPS", "1") or "1")
# R4_PROBE (r4_dyn, compile-schedule probes only; not for arms): "pad" = position table with the pad column alone.
_R4_PROBE = _os.environ.get("VLLM_NEURON_MEGA_R4_PROBE", "")
_ACT_TABLE_WARM = _os.environ.get("VLLM_NEURON_MEGA_ACT_TABLE_WARM", "0") == "1"
# ACT_BODY_SPLIT=1|store (r6_tail): one [1, 1] exp activation at the start of the dynamic loop body. The body then needs
# two ACT tables (exp set, then the MLP's gelu_apprx_sigmoid set), so the compiler's ACT-control pass no longer lifts
# the body's table load into the LoopEntry block (where every engine's LoopEntry barrier waits ~1.3 us for it, in every
# layer on every rank): both loads stay in the body, where ACT is idle while the block's rows are gathered.
# The dummy is kept alive (the compiler drops writes nobody reads) by OR-ing (its bits & 0) into the loop-carried
# deferred-scatter positions after this iteration's carry copy (exact no-op on int32; off the gather / matmul chain).
# "store": instead a [1, 1] HWDGE store to a private HBM scratch (compile probe: the compiler removes it -> no split).
_ACT_BODY_SPLIT = _os.environ.get("VLLM_NEURON_MEGA_ACT_BODY_SPLIT", "")
_MOE_DYN_LAST_SCATTER_AT = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_LAST_SCATTER_AT", "post0")
_MOE_DYN_PIPE3_MODE = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_PIPE3", "0")
# MOE_DYN_PIPE3=5 (r4_dyn): the deferred scatter of =3 alone (positions selected at the start of the body as in the base).
# MOE_DYN_PIPE3=6 (r4_dyn): carried positions WITHOUT a new loop-carried tile or pre-loop copy: column 0 of the
# pre-built position table is the "current block" slot (block 0's positions by construction). Iteration k copies column 0
# into a local tile for its gathers, and after block k's work writes block k+1's column (register offset, table pad column
# for the last block) into column 0. The register-offset select leaves the front of the body.
# MOE_DYN_PIPE3=7: =6 with block k+1's select emitted right after the column-0 copy (start of the body, program order)
# instead of after block k's work; the gathers depend only on the copy.
# MOE_DYN_PIPE3=8: =7 + the deferred scatter of =5 (place the last block's scatter with MOE_DYN_LAST_SCATTER_AT).
_MOE_DYN_PIPE3 = _MOE_DYN_PIPE3_MODE in ("1", "2", "3", "4", "5", "6", "7", "8")
_MOE_DYN_PIPE3_CPOS2 = _MOE_DYN_PIPE3_MODE in ("6", "7", "8")
_MOE_DYN_PIPE3_EARLY_NEXT = _MOE_DYN_PIPE3_MODE in ("7", "8")
_MOE_DYN_PIPE3_PREFETCH = _MOE_DYN_PIPE3_MODE in ("1", "2")
_MOE_DYN_PIPE3_DEFER = _MOE_DYN_PIPE3_MODE in ("2", "3", "5", "8")
_MOE_DYN_PIPE3_CPOS = _MOE_DYN_PIPE3_MODE in ("3", "4")
# MOE_DYN_ROW_PF (r27, with MOE_DYN_PIPE3=7|8): dynamic-block hidden-row prefetch into a loop-carried [blk_tile_T, H_pack]
# tile; iteration k gathers block k+1's rows (block k+1's column, selected at the start of the body; the pad column for
# the last block -> skipped DMA) right after its own input transposes, so iteration k+1 finds its rows in SBUF.
#   "pre":  block 0's rows are gathered before the loop (r25 "P"; the pre-loop gather runs on every rank).
#   "body": no pre-loop gather: the body first gathers its own rows with a loop-carried position column that is set to -1
#           right after, so only iteration 0's own gather moves data (r25 "P'"). Same rows / math as the base: bit-exact.
_MOE_DYN_ROW_PF = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_ROW_PF", "").strip()
# MOE_DYN_POS_REGAP=1 (with MOE_DYN_POS_PRELOOP): the dynamic block's hidden-row gather reads its indices straight from the
# pre-built position table through a loop-register-offset AP (no select copy in front of it).
_MOE_DYN_POS_REGAP = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_POS_REGAP", "0") == "1"
# MOE_S0_PREGATHER=1: static block 0's hidden-row gather before the dynamic fori_loop (needs MOE_STATIC_POS_EARLY).
# With MOE_HELP (r30): helpers re-gather block 0's rows inside the 0/1-trip help loop (their positions are rewritten there).
# r2_moe measured +68 on a base whose pre-loop block ended right after the own routing chain; on b25 the option-A decision
# holds the pre-loop block end ~4-7 us after the quant AllGather on 6 of 8 ranks per chip, which covers the gather.
_MOE_S0_PREGATHER = _os.environ.get("VLLM_NEURON_MEGA_MOE_S0_PREGATHER", "0") == "1"
# MOE_S0_EXPAND_ENGINE=pool|dve|act (r32 "PG2", with MOE_S0_PREGATHER): engine of the pre-gathered static block 0's
# prequant scale-expand copies. Its rows are already in SBUF when the dynamic / help loops exit, so on ACT (the
# QUANT_AG_COMPACT_SCALE default) the post-loop chain first waits for the post-loop block's ACT_TABLE_LOAD (1.28 us,
# odd layers) or the next layer's rope table load + rope ops (even layers). Unset = the QUANT_AG_COMPACT_SCALE engine.
_MOE_S0_EXPAND_ENGINE = _os.environ.get("VLLM_NEURON_MEGA_MOE_S0_EXPAND_ENGINE", "").strip()
# MOE_DYN_EXPAND_ENGINE=dve|pool|act (r32, for MOE_DYN_ROW_PF=pre): engine of the DYNAMIC blocks' scale-expand copies.
# With the rows already in SBUF at the body head, the ACT expands wait for the body's ACT table load + ACT_BODY_SPLIT's
# dummy exp (~1.5 us), while Vector is idle until the first quant transpose lands. Unset = the QUANT_AG_COMPACT_SCALE engine.
_MOE_DYN_EXPAND_ENGINE = _os.environ.get("VLLM_NEURON_MEGA_MOE_DYN_EXPAND_ENGINE", "").strip()
# EP_RS_SPLIT=1 (r16_tbo EPRS2): static block 0 holds only "half A" tokens (token t of rank r = t % T_shard < T_shard / 2),
# static block 1 only half-B tokens (128 each; the combined overflow of both halves runs in the dynamic loop as before), and
# the MoE output is written as two dense [T / 2, H] tensors (row u = (t // T_shard) * T_shard / 2 + t % (T_shard / 2)), so the
# layer can ReduceScatter half A while static block 1 computes. Per-token math is unchanged (bit-exact; RS split verified
# bit-identical on 128 ranks). The decode layer sets _EPRS2_OUT = [(out_A, out_B), T_shard] before calling the MoE.
_EP_RS_SPLIT = _os.environ.get("VLLM_NEURON_MEGA_EP_RS_SPLIT", "0") == "1"
# MOE_STATIC_SCATTER_PER_H=b0|b1|all (r18_K K1): the selected static blocks scatter their fp8 output per evicted H tile
# (down_projection_mx per-h scatter path) instead of once after the last tile, so the EP RS trigger waits only on the last
# (1/3-size) scatter. Same bytes to the same rows -> bit-identical. "" (default) = one scatter per block (unchanged).
_MOE_STATIC_SCATTER_PER_H = _os.environ.get("VLLM_NEURON_MEGA_MOE_STATIC_SCATTER_PER_H", "")
_EPRS2_OUT = [None, None]


def _eprs2_half_index(pos_sb, half, name_tag):
    """[n, 1] int32 token ids (-1 = none) -> row index into the half-`half` output (-1 / OOB = skip).

    u = (t >> log2(TS)) << log2(TS/2) | (t & (TS/2 - 1)); h = (t >> log2(TS/2)) & 1. Row = u if h == half else -1.
    For t = -1 every op keeps the value negative (arithmetic shifts / or), i.e. skipped."""
    ts = _EPRS2_OUT[1]
    kernel_assert(ts is not None and ts >= 2 and ts & (ts - 1) == 0, "EP_RS_SPLIT needs a power-of-two T_shard")
    lg = ts.bit_length() - 1
    n = pos_sb.shape[0]
    hi = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=hi,
        data=pos_sb,
        op0=nl.right_shift,
        operand0=lg,
        op1=nl.left_shift,
        operand1=lg - 1,
        engine=nisa.engine.vector,
        name=inst_name(f"eprs2_hi_{name_tag}"),
    )
    u = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(
        dst=u,
        data=pos_sb,
        op0=nl.bitwise_and,
        operand0=ts // 2 - 1,
        op1=nl.bitwise_or,
        operand1=hi,
        name=inst_name(f"eprs2_u_{name_tag}"),
    )
    if half is None:
        return u
    h = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
    # half 0: mask = -h (0 / -1); half 1: mask = h - 1 (-1 / 0); row = u | mask
    nisa.tensor_scalar(
        dst=h,
        data=pos_sb,
        op0=nl.right_shift,
        operand0=lg - 1,
        op1=nl.bitwise_and,
        operand1=1,
        engine=nisa.engine.vector,
        name=inst_name(f"eprs2_h_{name_tag}"),
    )
    m = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
    if half == 0:
        nisa.tensor_scalar(
            dst=m,
            data=h,
            op0=nl.multiply,
            operand0=-1,
            engine=nisa.engine.vector,
            name=inst_name(f"eprs2_m_{name_tag}"),
        )
    else:
        nisa.tensor_scalar(
            dst=m, data=h, op0=nl.subtract, operand0=1, engine=nisa.engine.vector, name=inst_name(f"eprs2_m_{name_tag}")
        )
    r = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=r, data1=u, data2=m, op=nl.bitwise_or, engine=nisa.engine.vector, name=inst_name(f"eprs2_r_{name_tag}")
    )
    return r


from ...moe_block.moe_block_tkg_utils import _SBUF_USABLE_PER_PARTITION, _dtype_size
from ...quantization.fp8_quantize import pre_combine_dequant_scales, row_quantization, static_quantization
from ...utils.common_types import MoEAllToAllVStrategy, MoELNCShardingStrategy
from ...utils.dma_names import dma_name, get_dma_name_scope, inst_name
from ...utils.engine_pin import chain_cut, freeze_engine, reduce_engine_kw, ref_dge_mode, ref_engine
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil, get_nl_act_fn_from_type, get_verified_program_sharding_info
from .all_expert_mx_utils import (
    BF16_PER_FP32,
    BF16_PER_INT32,
    FP8_PER_BF16,
    FP8_PER_FP8X4,
    FP8_PER_FP32,
    FP8_PER_INT32,
    FP8X4_TP_VIEW_DTYPE,
    NONZERO_WITH_COUNT_PAD_VAL,
    NUM_H4_FOLDS_PER_COLUMN,
    UINT8_TP_VIEW_DTYPE,
    AllExpertMXDimensions,
    AllExpertMXDynamismConfig,
    AllExpertMXInputTensors,
    AllExpertMXKernelConfig,
    ExpertWeightsSBUF,
    alloc_dummy_scale_tile,
    init_all_expert_mx_configs,
    validate_all_expert_mx_inputs,
)
from .down_projection_mx import (
    _DOWN_PREFETCH_FIFO,
    down_projection_mx,
    load_broadcast_down_weight_scale_bias,
)
from .eplb import EPLB as _EPLB
from .eplb import eplb_merge, eplb_reload_own
from .gate_up_projection_mx import (
    gate_up_projection_mx,
    gate_up_weight_dma_kwargs,
    load_gate_up_weight_scale_bias,
)
from .help import HELP as _HELP
from .help import help_dyn_reload, help_lists, help_loop, help_reload, help_static_reload, help_trip_adjust
from .mlp_parameters import MLPParameters
from .projection_mx_constants import (
    GATE_FUSED_IDX,
    MX_SCALE_DTYPE,
    MXFP8_UNPACKED_PACKED_MAP,
    SUPPORTED_QMX_OUTPUT_DTYPES,
    UP_FUSED_IDX,
    _q_width,
)
from .split_weight_sb import SplitWeightSB, dma_weight_sb

# Newer NKI (mlir_tracer) rejects duplicate tensor/op names; older NKI de-duplicated them silently by
# appending "_<k>" to the k-th repeat (e.g. dynamic_block_token_indices_hbm_e0_8 for the 9th use). This
# reproduces that renaming exactly, so names -- and anything keyed on them (pins, schedules, profiles) --
# are unchanged across NKI versions. Counter is per base name, reset per trace by _reset_uniq_names().
_UNIQ_NAME_COUNT: dict = {}


def _uniq_name(base: str) -> str:
    k = _UNIQ_NAME_COUNT.get(base, 0)
    _UNIQ_NAME_COUNT[base] = k + 1
    return base if k == 0 else f"{base}_{k}"


def _reset_uniq_names() -> None:
    _UNIQ_NAME_COUNT.clear()


@nki.jit
def _all_expert_moe_tkg_mx(
    mlp_params: MLPParameters,
    output: nl.NkiTensor,
    output_t_offset: int = 0,
    routed_token_counter: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """
    Perform all-expert MoE MLP on input using microscaling format (MX) weights.

    Shards compute on intermediate dimension when run with LNC=2.

    Dimensions:
        B: Batch size
        S: Sequence length
        T: Total number of input tokens (equivalent to B*S)
        H: Hidden dimension size of the model
        I: Intermediate dimension size of the model after tensor parallelism
        E_L: Number of local experts after expert parallelism

    Args:
        mlp_params (MLPParameters): MLPParameters containing all input tensors and configuration, including:
        output (nl.NkiTensor): [min(T, 128), ⌈T/128⌉, H] in SBUF or [T, H] in HBM output tensor.

    Returns:
        output (nl.NkiTensor): [T, H] in HBM or [min(T, 128), ⌈T/128⌉, H] in SBUF, Output tensor with MoE results.

    Pseudocode:
        # Step 1: Load and quantize input (skipped if hidden_input_scale provided)
        input_quant, input_scale = layout_adapter(input)

        # Step 2: Process each expert sequentially
        for expert_idx in range(E_L):
            # Load expert weights
            gate_w, up_w, down_w = load_one_expert(expert_idx)

            # --- Static algorithm (is_all_expert_dynamic=False) ---
            # Compute gate/up projection and activation
            act = gate_up_projection(input_quant, gate_w, up_w)

            # Compute down projection with affinity scaling
            expert_out = down_projection(act, down_w)
            if affinity_scaling_mode == POST_SCALE:
                expert_out *= expert_affinities[expert_idx]

            # Accumulate results
            if expert_idx == 0:
                output = expert_out
            else:
                output += expert_out

            # --- Dynamic algorithm (is_all_expert_dynamic=True) ---
            # Find indices of tokens routed to this expert
            routed_indices, dynamic_decision = nonzero_with_count(expert_affinities[expert_idx])

            # Compute static blocks (always executed)
            for block_idx in range(n_static_blocks):
                block_input = gather(input, routed_indices[block_idx])
                block_out = expert_mlp(block_input, gate_w, up_w, down_w)
                scatter(output, routed_indices[block_idx], block_out)

            # Compute dynamic blocks (skipped at runtime if no routed tokens)
            dynamic_block_idx = 0
            while dynamic_decision[dynamic_block_idx]:
                block_input = gather(input, routed_indices[n_static_blocks + dynamic_block_idx])
                block_out = expert_mlp(block_input, gate_w, up_w, down_w)
                scatter(output, routed_indices[n_static_blocks + dynamic_block_idx], block_out)
                dynamic_block_idx += 1
    """

    # Initialize configs and validate inputs
    input_tensors, kernel_cfg, dims, dynamism_cfg = init_all_expert_mx_configs(
        mlp_params=mlp_params,
        output=output,
    )
    validate_all_expert_mx_inputs(input_tensors, kernel_cfg, dims, dynamism_cfg)

    # Dispatch to expert MLP implementation
    if dynamism_cfg.is_all_expert_dynamic:
        kernel_assert(not kernel_cfg.is_static_quant, "STATIC_MX is not supported with dynamic all-expert mode")
        kernel_assert(not kernel_cfg.is_row_quant, "ROW_MX is not supported with dynamic all-expert mode")
        """
        The DLoC currently have the restriction that both PNC in LNC=2 must
        execute the same control flow logic.

        When shard on I, we would need to pay the DLoC overhead for each expert, while
        shard on E, we would need to pay the DLoC overhead E_L // 2, half that of shard-on-I.
        The trade off is that each core would load twice the amount of weight than shard-on-I.

        The DLoC loop's overhead is around 15us at the moment, making shard on E more efficient.
        """

        if (dims.E_L % 2 == 0) and dims.T >= 128:
            # Force reinitialize with SHARD_E
            input_tensors, kernel_cfg, dims, dynamism_cfg = init_all_expert_mx_configs(
                mlp_params=mlp_params, output=output, sharding_strategy=MoELNCShardingStrategy.SHARD_E
            )
            _all_expert_mx_dynamic_shard_on_E(
                input_tensors=input_tensors,
                kernel_cfg=kernel_cfg,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                routed_token_counter=routed_token_counter,
            )
        else:
            _all_expert_mx_dynamic_shard_on_I(
                input_tensors=input_tensors,
                kernel_cfg=kernel_cfg,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                routed_token_counter=routed_token_counter,
            )
    elif kernel_cfg.is_static_quant:
        # STATIC_MX keeps bf16 in SBUF, per-expert quantization in the loop (no pre-quantization).
        # TODO: For E_L=1, optimize by using pre-quantization.

        # If T is too large for SHARD_I, force SHARD_T.
        needs_shard_on_T = _static_mx_needs_shard_t(
            dims.T,
            dims.H,
            dims.E_L,
            dims.I,
            input_tensors.gate_up_weights.dtype,
            input_tensors.hidden_input.dtype,
        )
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_I and needs_shard_on_T:
            input_tensors, kernel_cfg, dims, _ = init_all_expert_mx_configs(
                mlp_params=mlp_params, output=output, sharding_strategy=MoELNCShardingStrategy.SHARD_T
            )
        _all_expert_static_mx(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            output_t_offset=output_t_offset,
        )
    else:
        _all_expert_mx_and_row_mx(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            output_t_offset=output_t_offset,
        )

    return output


def _all_expert_mx_and_row_mx(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    output_t_offset: int = 0,
) -> nl.NkiTensor:
    """
    Static all-expert MoE computation without dynamic loop on chip (DLoC).

    Processes all experts sequentially, computing MLP(all tokens) for each expert
    before moving to the next. This is preferred for small batch sizes where
    dynamic control flow overhead (nonzero_with_count, indirect DMAs, and dynamic
    branch checking) would exceed the potential savings from skipping unrouted blocks.
    For reference, with GPT-OSS and EP-only sharding, the crossover is around
    T=128-256, but the optimal threshold is model-dependent and should be tuned
    for peak performance.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """

    # Step 1: Process inputs
    # Step 1.1: Optional load + swizzle + QMX hidden states
    if kernel_cfg.input_in_sbuf:
        # Input is already swizzled + MX quantized upstream (SBUF or pre-quantized HBM)
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
            T_load = dims.T_local
            if input_tensors.hidden_input.buffer != nl.sbuf:
                # Pre-quantized HBM: DMA copy T-shard to SBUF
                n_h512 = input_tensors.hidden_input.shape[1]
                input_quant_sb = nl.ndarray(
                    (dims.pmax, n_h512, T_load), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                )
                input_scale_sb = nl.ndarray((dims.pmax, n_h512, T_load), dtype=nl.uint8, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=input_quant_sb,
                    src=input_tensors.hidden_input[:, :, nl.ds(dims.T_offset, T_load)],
                    name=dma_name("mx_input_quant_load"),
                )
                nisa.dma_copy(
                    dst=input_scale_sb,
                    src=input_tensors.hidden_input_scale[:, :, nl.ds(dims.T_offset, T_load)],
                    name=dma_name("mx_input_scale_load"),
                )
            else:
                input_quant_sb = input_tensors.hidden_input[:, :, nl.ds(dims.T_offset, T_load)]
                input_scale_sb = input_tensors.hidden_input_scale[:, :, nl.ds(dims.T_offset, T_load)]
        else:
            if input_tensors.hidden_input.buffer != nl.sbuf:
                # Pre-quantized HBM: DMA copy T_physical to padded SBUF buffer
                n_h512 = input_tensors.hidden_input.shape[1]
                input_quant_sb = nl.ndarray(
                    (dims.pmax, n_h512, dims.T), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                )
                input_scale_sb = nl.ndarray(
                    (dims.pmax, n_h512, dims.T),
                    dtype=input_tensors.hidden_input_scale.dtype,
                    buffer=nl.sbuf,
                )
                nisa.dma_copy(
                    dst=input_quant_sb[:, :, : dims.T_physical],
                    src=input_tensors.hidden_input,
                    name=dma_name("mx_input_quant_load"),
                )
                nisa.dma_copy(
                    dst=input_scale_sb[:, :, : dims.T_physical],
                    src=input_tensors.hidden_input_scale,
                    name=dma_name("mx_input_scale_load"),
                )
            else:
                if dims.T_physical < dims.T:
                    n_h512 = input_tensors.hidden_input.shape[1]
                    input_quant_sb = nl.ndarray(
                        (dims.pmax, n_h512, dims.T), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                    )
                    input_scale_sb = nl.ndarray(
                        (dims.pmax, n_h512, dims.T), dtype=input_tensors.hidden_input_scale.dtype, buffer=nl.sbuf
                    )
                    nisa.tensor_copy(
                        dst=input_quant_sb[:, :, : dims.T_physical],
                        src=input_tensors.hidden_input,
                        name=inst_name("mx_input_quant_pad_copy"),
                    )
                    nisa.tensor_copy(
                        dst=input_scale_sb[:, :, : dims.T_physical],
                        src=input_tensors.hidden_input_scale,
                        name=inst_name("mx_input_scale_pad_copy"),
                    )
                else:
                    input_quant_sb = input_tensors.hidden_input
                    input_scale_sb = input_tensors.hidden_input_scale

            # Zero-pad trailing T rows if T was padded
            if dims.T_physical < dims.T:
                nisa.memset(input_quant_sb[:, :, dims.T_physical :], 0, name=inst_name("mx_input_quant_pad_memset"))
                nisa.memset(input_scale_sb[:, :, dims.T_physical :], 0, name=inst_name("mx_input_scale_pad_memset"))
    else:
        input_quant_sb, input_scale_sb = _layout_adapter_qmx_hbm(
            input=input_tensors.hidden_input,
            dims=dims,
        )

    # ROW_MX: hoist a single 2D dummy scale tile [128, free_dim] outside the expert loop
    # instead of allocating per-expert 3D scale buffers [P, n_tiles, F]
    scale_sb = None
    if kernel_cfg.is_row_quant:
        scale_sb = alloc_dummy_scale_tile(free_dim=nl.tile_size.psum_fmax * 2)

    # Step 1.2: View expert_affinities_masked and output_hbm based on sharding decision
    # When output_t_offset > 0 (tiling), pass the full output tensor and let down_projection_mx
    # handle the absolute T offset. When output_t_offset == 0, use the original sliced view.
    hbm_t_offset_for_down_proj = output_t_offset
    if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
        T_eff = dims.T_local
        T_hbm_offset = dims.T_offset
        if output_t_offset > 0:
            output_hbm_view = input_tensors.output
            hbm_t_offset_for_down_proj = output_t_offset + dims.T_offset
        else:
            output_hbm_view = input_tensors.output[nl.ds(dims.T_offset, dims.T_local), :]
        if len(input_tensors.expert_affinities_masked.shape) == 3:
            # 3D tiled layout [pmax, n_T128_tiles, E_L]
            tile_start = T_hbm_offset // dims.pmax
            n_local_tiles = div_ceil(T_eff, dims.pmax)
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[:, nl.ds(tile_start, n_local_tiles), :]
        else:
            # 2D layout [T, E_L]
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[nl.ds(T_hbm_offset, T_eff), :]
    else:
        output_hbm_view = input_tensors.output
        if dims.T_physical < dims.T:
            affinities_padded = nl.ndarray(
                (dims.T, input_tensors.expert_affinities_masked.shape[1]),
                dtype=input_tensors.expert_affinities_masked.dtype,
                buffer=nl.sbuf,
            )
            nisa.memset(affinities_padded, 0, name=inst_name("mx_affinities_padded_memset"))
            nisa.dma_copy(
                dst=affinities_padded[: dims.T_physical, :],
                src=input_tensors.expert_affinities_masked,
                name=dma_name("mx_affinities_padded_load"),
            )
            expert_affinities_masked_sb = affinities_padded
        else:
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked

    # Step 2: Allocate output
    output_shape = (dims.tile_T, dims.n_tiles_in_T, dims.H)
    output_sb = nl.ndarray(output_shape, dtype=kernel_cfg.activation_compute_dtype, buffer=nl.sbuf)

    # Step 3: Compute expert MLPs sequentially
    for expert_idx in nl.sequential_range(dims.E_L):
        # Step 3.1: Load weights for this expert
        weights = _load_expert(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            expert_idx=expert_idx,
        )

        # ROW_MX: override per-expert 3D scale tensors with the shared 2D dummy tile [128, F].
        # matmul callers index as [:, :F] instead of [:, tile_h, slice].
        if kernel_cfg.is_row_quant:
            weights.gate_weight_scale_sb = scale_sb
            weights.up_weight_scale_sb = scale_sb
            weights.down_weight_scale_sb = scale_sb
            weights.dummy_scale_tile_sb = scale_sb

        # Step 3.2: Compute MLP for this expert
        _compute_expert_mlp(
            input_quant=input_quant_sb,
            input_scale=input_scale_sb,
            weights=weights,
            kernel_cfg=kernel_cfg,
            expert_affinities_masked=expert_affinities_masked_sb,
            output_sb=output_sb[...],
            output_hbm=output_hbm_view if (not kernel_cfg.output_in_sbuf) else None,
            expert_idx=expert_idx,
            is_first_expert=(expert_idx == 0),
            is_last_expert=(expert_idx == dims.E_L - 1),
            sharding_strategy=dims.sharding_strategy,
            input_dequant_scale_sb=input_tensors.input_dequant_scale,
            output_t_offset=hbm_t_offset_for_down_proj,
            is_software_quant=kernel_cfg.is_row_quant,
            T_physical=dims.T_physical if dims.T_physical < dims.T else None,
            name_base=f"e{expert_idx}",
        )

    return input_tensors.output


def _all_expert_static_mx(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    output_t_offset: int = 0,
) -> nl.NkiTensor:
    """
    Static all-expert MoE computation with per-expert STATIC_MX quantization.

    Unlike _all_expert_mx_static which receives pre-quantized fp8_x4 input,
    this function receives bf16 input and performs swizzle + static_quantization
    per expert inside the loop using that expert's gate_up_in_scale.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
            hidden_input is bf16 [pmax, T, H_free] in SBUF (not pre-quantized).
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        output_t_offset (int): T offset for output writes (used in tiling).

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """
    # Compute dimensions for swizzle
    pmax = dims.pmax
    H_free = dims.H // pmax
    n_H512_tiles = dims.H // (pmax * _q_width)

    # Step 1: Load bf16 input into SBUF [pmax, T_load, H_free]
    # Input arrives as bf16 [pmax, T, H_free] in SBUF or [T, H] in HBM
    if input_tensors.hidden_input.buffer == nl.sbuf:
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
            T_load = dims.T_local
            input_bf16_sb = input_tensors.hidden_input[:, nl.ds(dims.T_offset, T_load), :]
        else:
            T_load = dims.T
            if dims.T_physical < dims.T:
                input_bf16_sb = nl.ndarray(
                    (pmax, dims.T, H_free), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
                )
                nisa.tensor_copy(
                    dst=input_bf16_sb[:, : dims.T_physical, :],
                    src=input_tensors.hidden_input,
                    name=inst_name("static_mx_input_pad_copy"),
                )
                nisa.memset(
                    dst=input_bf16_sb[:, dims.T_physical :, :], value=0, name=inst_name("static_mx_input_pad_memset")
                )
            else:
                input_bf16_sb = input_tensors.hidden_input
    else:
        # HBM input [T, H]: DMA copy to SBUF as [pmax, T_load, H_free]
        if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
            T_load = dims.T_local
            input_bf16_sb = nl.ndarray((pmax, T_load, H_free), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf)
            # dst[p, t, f] = hidden[t, f*pmax + p]
            nisa.dma_copy(
                dst=input_bf16_sb,
                src=input_tensors.hidden_input.ap(
                    pattern=[[1, pmax], [dims.H, T_load], [pmax, H_free]],
                    offset=dims.T_offset * dims.H,  # start at the T-shard
                ),
                name=dma_name("static_mx_input_load"),
            )
        else:
            T_load = dims.T
            input_bf16_sb = nl.ndarray((pmax, dims.T, H_free), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf)
            # dst[p, t, f] = hidden[t, f*pmax + p]
            nisa.dma_copy(
                dst=input_bf16_sb[:, : dims.T_physical, :],
                src=input_tensors.hidden_input.ap(
                    pattern=[[1, pmax], [dims.H, dims.T_physical], [pmax, H_free]],
                    offset=0,
                ),
                name=dma_name("static_mx_input_load"),
            )
            if dims.T_physical < dims.T:
                nisa.memset(
                    dst=input_bf16_sb[:, dims.T_physical :, :],
                    value=0,
                    name=inst_name("static_mx_input_hbm_pad_memset"),
                )

    # Hoist a single 2D dummy scale tile [128, free_dim] outside the expert loop
    scale_sb = alloc_dummy_scale_tile(free_dim=nl.tile_size.psum_fmax * 2)

    # Step 1.2: View expert_affinities_masked and output_hbm based on sharding decision
    hbm_t_offset_for_down_proj = output_t_offset
    if dims.sharding_strategy == MoELNCShardingStrategy.SHARD_T:
        T_eff = dims.T_local
        T_hbm_offset = dims.T_offset
        if output_t_offset > 0:
            output_hbm_view = input_tensors.output
            hbm_t_offset_for_down_proj = output_t_offset + dims.T_offset
        else:
            output_hbm_view = input_tensors.output[nl.ds(dims.T_offset, dims.T_local), :]
        if len(input_tensors.expert_affinities_masked.shape) == 3:
            tile_start = T_hbm_offset // dims.pmax
            n_local_tiles = div_ceil(T_eff, dims.pmax)
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[:, nl.ds(tile_start, n_local_tiles), :]
        else:
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked[nl.ds(T_hbm_offset, T_eff), :]
    else:
        output_hbm_view = input_tensors.output
        if dims.T_physical < dims.T:
            affinities_padded = nl.ndarray(
                (dims.T, input_tensors.expert_affinities_masked.shape[1]),
                dtype=input_tensors.expert_affinities_masked.dtype,
                buffer=nl.sbuf,
            )
            nisa.memset(affinities_padded, 0, name=inst_name("static_mx_affinities_padded_memset"))
            nisa.dma_copy(
                dst=affinities_padded[: dims.T_physical, :],
                src=input_tensors.expert_affinities_masked,
                name=dma_name("static_mx_affinities_padded_load"),
            )
            expert_affinities_masked_sb = affinities_padded
        else:
            expert_affinities_masked_sb = input_tensors.expert_affinities_masked

    # Step 2: Allocate output
    output_shape = (dims.tile_T, dims.n_tiles_in_T, dims.H)
    output_sb = nl.ndarray(output_shape, dtype=kernel_cfg.activation_compute_dtype, buffer=nl.sbuf)

    # Step 3: Compute expert MLPs sequentially
    for expert_idx in nl.sequential_range(dims.E_L):
        # Step 3.1: Load weights for this expert
        weights = _load_expert(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            expert_idx=expert_idx,
        )

        # Override per-expert 3D scale tensors with the shared 2D dummy tile [128, F]
        weights.gate_weight_scale_sb = scale_sb
        weights.up_weight_scale_sb = scale_sb
        weights.down_weight_scale_sb = scale_sb
        weights.dummy_scale_tile_sb = scale_sb

        # Step 3.2: Swizzle bf16 input from [pmax, T_load, H_free] → [pmax, n_H512, T_load, q_width]
        swizzled_sb = nl.ndarray((pmax, n_H512_tiles, T_load, _q_width), dtype=input_bf16_sb.dtype, buffer=nl.sbuf)
        for h512_tile_idx in nl.affine_range(n_H512_tiles):
            for q_idx in nl.affine_range(_q_width):
                nisa.tensor_copy(
                    dst=swizzled_sb[:, h512_tile_idx, :, q_idx],
                    src=input_bf16_sb[:, :, q_idx * n_H512_tiles + h512_tile_idx],
                    name=inst_name(f"static_mx_swizzle_copy_e{expert_idx}_h{h512_tile_idx}_q{q_idx}"),
                )

        # Step 3.3: Load per-expert gate_up_in_scale and quantize
        gate_up_in_scale_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        gate_up_in_view = (
            input_tensors.gate_up_in_scale.select(dim=0, index=expert_idx)
            .broadcast(dim=0, size=pmax)
            .reshape_dim(dim=0, shape=(pmax, 1))
        )
        nisa.dma_copy(
            dst=gate_up_in_scale_sb, src=gate_up_in_view, name=dma_name(f"static_mx_gate_up_in_scale_e{expert_idx}")
        )

        # Flatten swizzled bf16 and apply static_quantization (modifies in-place)
        total_free = n_H512_tiles * T_load * _q_width
        swizzled_flat = swizzled_sb.reshape((pmax, total_free))
        quantized_flat, input_dequant_scale = static_quantization(swizzled_flat, gate_up_in_scale_sb)

        # Cast bf16 → fp8, then reinterpret as fp8_x4
        quantized_fp8 = nl.ndarray(quantized_flat.shape, dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=quantized_fp8, src=quantized_flat, name=inst_name(f"static_mx_quant_fp8_copy_e{expert_idx}")
        )
        total_x4 = n_H512_tiles * T_load
        input_quant_sb = nl.ndarray((pmax, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=input_quant_sb.view(nl.uint32),
            src=quantized_fp8.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"static_mx_quant_x4_copy_e{expert_idx}"),
        )
        input_quant_sb = input_quant_sb.reshape((pmax, n_H512_tiles, T_load))

        # Dummy 127 MX scales
        input_scale_sb = nl.ndarray((pmax, n_H512_tiles, T_load), dtype=nl.uint8, buffer=nl.sbuf)
        nisa.memset(dst=input_scale_sb, value=127, name=inst_name(f"static_mx_input_scale_memset_e{expert_idx}"))

        # Step 3.4: Compute combined dequant scales (input_dequant * weight_dequant)
        gate_w_dequant_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        up_w_dequant_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        down_w_dequant_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        gate_w_view = input_tensors.gate_up_weights_scale.select(dim=0, index=expert_idx)
        nisa.dma_copy(
            dst=gate_w_dequant_sb,
            src=gate_w_view.slice(dim=0, start=0, end=1).broadcast(dim=0, size=pmax),
            name=dma_name(f"static_mx_gate_w_dequant_e{expert_idx}"),
        )
        nisa.dma_copy(
            dst=up_w_dequant_sb,
            src=gate_w_view.slice(dim=0, start=1, end=2).broadcast(dim=0, size=pmax),
            name=dma_name(f"static_mx_up_w_dequant_e{expert_idx}"),
        )
        down_w_view = (
            input_tensors.down_weights_scale.select(dim=0, index=expert_idx)
            .broadcast(dim=0, size=pmax)
            .reshape_dim(dim=0, shape=(pmax, 1))
        )
        nisa.dma_copy(dst=down_w_dequant_sb, src=down_w_view, name=dma_name(f"static_mx_down_w_dequant_e{expert_idx}"))

        weights.gate_dequant_scale_sb = pre_combine_dequant_scales(input_dequant_scale, gate_w_dequant_sb)
        weights.up_dequant_scale_sb = pre_combine_dequant_scales(input_dequant_scale, up_w_dequant_sb)

        # down: down_in_scale[expert_idx] * down_w_dequant
        down_in_scale_sb = nl.ndarray((pmax, 1), dtype=nl.float32, buffer=nl.sbuf)
        down_in_view = (
            input_tensors.down_in_scale.select(dim=0, index=expert_idx)
            .broadcast(dim=0, size=pmax)
            .reshape_dim(dim=0, shape=(pmax, 1))
        )
        nisa.dma_copy(dst=down_in_scale_sb, src=down_in_view, name=dma_name(f"static_mx_down_in_scale_e{expert_idx}"))
        weights.down_dequant_scale_sb = pre_combine_dequant_scales(down_in_scale_sb, down_w_dequant_sb)

        # Step 3.5: Compute MLP for this expert
        _compute_expert_mlp(
            input_quant=input_quant_sb,
            input_scale=input_scale_sb,
            weights=weights,
            kernel_cfg=kernel_cfg,
            expert_affinities_masked=expert_affinities_masked_sb,
            output_sb=output_sb[...],
            output_hbm=output_hbm_view if (not kernel_cfg.output_in_sbuf) else None,
            expert_idx=expert_idx,
            is_first_expert=(expert_idx == 0),
            is_last_expert=(expert_idx == dims.E_L - 1),
            sharding_strategy=dims.sharding_strategy,
            input_dequant_scale_sb=input_dequant_scale,
            output_t_offset=hbm_t_offset_for_down_proj,
            is_software_quant=True,
            T_physical=dims.T_physical if dims.T_physical < dims.T else None,
            down_in_scale_sb=down_in_scale_sb,
            name_base=f"e{expert_idx}",
        )

    return input_tensors.output


def _accumulate_routed_token_count(counter, routed_token_indices_with_count_sb, T, tag):
    """Instrumentation: add one expert's routed-token count (the count slot after the T token
    indices) to ``counter`` ([1, 1] uint32 SBUF). Not on the default path."""
    count_u32 = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf, name=_uniq_name(f"{tag}_sb"))
    nisa.tensor_copy(
        dst=count_u32, src=routed_token_indices_with_count_sb[0:1, T : T + 1], name=inst_name(f"{tag}_copy")
    )
    nisa.tensor_tensor(dst=counter, data1=counter, data2=count_u32, op=nl.add, name=inst_name(f"{tag}_add"))


def _all_expert_mx_dynamic_shard_on_I(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    routed_token_counter: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """
    All-expert MoE computation with dynamic control flow (DLoC), shard on I dimension.

    Please see the comment at the dispatch logic between shard on I and E for the trade
    offs of different sharding schemes.

    Processes all experts sequentially, with tokens split into blocks for each expert.
    When a block contains routed tokens, we compute MLP(block tokens).
    A portion of the blocks for each expert are dynamically skipped at runtime if none
    of the tokens in a dynamic block are routed to the expert.
    Dynamism can provide performance improvements relative to _all_expert_mx_static
    when T is large. For reference, with GPT-OSS and EP-only sharding, benefits start
    around T=128-256, but the optimal threshold is model-dependent and should be tuned
    for peak performance.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """

    # Step 1: Prepare buffers shared across all experts
    # Step 1.1: Memset output to 0, using u32 memset for 2x perf
    # FIXME[perf]: When we have K=1 or E_L=1, we can skip K reduction and reduce I on-chip.
    _, n_prgs, prg_id = get_verified_program_sharding_info()
    # uint32-per-output-row: derived from the output dtype's byte width so the memset covers
    # exactly H*bytes_per_elem bytes/row. For bf16 output this is H//2 (unchanged); for fp8
    # (1-byte) output it is H//4, so we do not stride/write past the (narrower) fp8 output row.
    H_u32 = dims.H * _dtype_size(input_tensors.output.dtype) // 4
    # VLLM_NEURON_MEGA_PREZERO_OUTPUT=1: the layer zeroed the output buffer before attention.
    _prezeroed = _os.environ.get("VLLM_NEURON_MEGA_PREZERO_OUTPUT") == "1"
    zero_sb = None if _prezeroed else nl.ndarray((dims.tile_T, H_u32), dtype=nl.uint32, buffer=nl.sbuf)
    if not _prezeroed:
        nisa.memset(zero_sb, 0, engine=nisa.vector_engine, name=inst_name("dloc_i_output_zero_memset"))
    # On the profile, the dma_copy is being moved around, causing ineffiency,
    # might need to remove this when running E2E.
    with nl.no_reorder():
        for t_tile in nl.sequential_range(0 if _prezeroed else dims.n_tiles_in_T):
            tile_T_actual = min(dims.tile_T, dims.T_local - dims.tile_T * t_tile)
            nisa.dma_copy(
                src=zero_sb[:tile_T_actual, :],
                dst=input_tensors.output.ap(
                    [[H_u32, tile_T_actual], [1, H_u32]],
                    offset=t_tile * dims.tile_T * H_u32,
                    dtype=nl.uint32,
                ),
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_i_output_zero_t{t_tile}"),
            )

    # Step 1.2: Arange [0, 1, 2, 3] for token indices broadcast, when input is not prequantized
    # MOE_NO_DEAD_4H: the 4_H-broadcast index path only feeds the bf16 hidden load; a prequant (fp8)
    # hidden_input never reads it. The new NKI keeps the dead iota/STT/transposes, and the GpSimd iota
    # then blocks the in-order GpSimd queue (RS 5L+1 trigger ~4 us late), so skip the whole path.
    _skip_4h = (
        _os.environ.get("VLLM_NEURON_MEGA_MOE_NO_DEAD_4H") == "1" and _dtype_size(input_tensors.hidden_input.dtype) == 1
    )
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        # Allocate even when skipped: unnamed SBUF tensors get counter names, so dropping an allocation
        # renumbers later tensors and breaks --sbuf-alloc-file pins.
        arange_4H = nl.ndarray((1, _q_width), dtype=nl.float32, buffer=nl.sbuf)
        if not _skip_4h:
            nisa.iota(arange_4H, [[1, _q_width]], offset=0, name=inst_name("dloc_i_arange_iota"))
    else:
        arange_4H = None

    # Step 1.3: When using A2A-v, copy token indices from input buffer to output buffer
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PACK_OUTPUT_ROWS:
        # When packing output rows, indices are copied with indirection, during index mapping
        output_indices_hbm = _build_output_indices(input_tensors, dims, dynamism_cfg)
    elif dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PRESERVE_ROW_ORDER:
        # When preserving row order, direct copy with sharding on T
        T_local = dims.T // dims.n_prgs
        T_offset = dims.prg_id * T_local
        num_input_fp8_cols = input_tensors.hidden_input.shape[1]
        input_int32_view = (
            input_tensors.hidden_input.slice(dim=0, start=T_offset, end=T_offset + T_local)
            .slice(dim=1, start=num_input_fp8_cols - FP8_PER_INT32, end=num_input_fp8_cols)
            .view(nl.bfloat16)
        )
        output_int32_view = input_tensors.output.slice(dim=0, start=T_offset, end=T_offset + T_local).slice(
            dim=1, start=dims.H, end=dims.H + BF16_PER_INT32
        )
        nisa.dma_copy(
            src=input_int32_view,
            dst=output_int32_view,
            dge_mode=nisa.dge_mode.none,
            name=dma_name("dloc_i_preserve_row_order_copy"),
        )
        output_indices_hbm = None
    else:
        output_indices_hbm = None

    # Process experts in groups of 4 to vectorize the _find_expert_routed_tokens
    for expert_grp in range(div_ceil(dims.E_L, 4)):
        # Step 2.2: (Vectorized) Find indices of tokens routed to current expert group
        # partition 0, 32, 64, 96 contains the results for experts 0-3 respectively.
        routed_token_indices_with_count_sb, dynamic_decision_sb, _aff_sb = _find_expert_routed_tokens(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            dynamism_cfg=dynamism_cfg,
            expert_4_tile_idx=expert_grp,
        )

        if _ACT_TABLE_WARM:
            # ACT_TABLE_WARM: one [1, 1] activation with the expert MLP's activation function, fed by the routing
            # result (so it issues after the router's exp on the in-order ACT queue, inside the quant-AllGather wait).
            # Probe for moving the ACT table load that otherwise sits in the dynamic loop's entry block.
            _act_warm_sb = nl.ndarray(
                (1, 1), dtype=nl.float32, buffer=nl.sbuf, name=_uniq_name(f"act_warm_g{expert_grp}")
            )
            nisa.activation(
                dst=_act_warm_sb,
                data=_aff_sb[0:1, 0:1],
                op=get_nl_act_fn_from_type(kernel_cfg.hidden_act_fn),
                name=inst_name(f"moe_act_table_warm_g{expert_grp}"),
            )

        # Step 2: Compute expert MLPs sequentially
        for expert_idx_local in nl.sequential_range(min(4, dims.E_L - 4 * expert_grp)):
            expert_idx = 4 * expert_grp + expert_idx_local
            # Step 2.1: Load expert weights. VLLM_NEURON_MEGA_MOE_WEIGHTS_UPFRONT selects how much
            # is loaded here vs. deferred to the compute sites (dynamic loop via DGE + before the
            # static block, see _dma_expert_weights):
            #   unset (default): gate up front; up + down deferred (original weight-split).
            #   "up":            gate + up up front; down deferred.
            #   "down":          gate + down up front; up deferred.   (DIAGNOSTIC, see below)
            #   "all":           gate + up + down up front; no deferred DMA.
            # "down" exists to fill the one missing cell of the accuracy bisect. The failure needs
            # the up weight deferred, but in every failing run BOTH weights are deferred, so the
            # evidence cannot yet separate "the in-loop up DMA breaks it" from "two weight DMAs in
            # the loop body break it". "down" defers only the up weight and so isolates it.
            _upfront = _os.environ.get("VLLM_NEURON_MEGA_MOE_WEIGHTS_UPFRONT", "")
            kernel_assert(
                _upfront in ("", "up", "down", "all"),
                f"VLLM_NEURON_MEGA_MOE_WEIGHTS_UPFRONT must be unset, 'up', 'down' or 'all', got {_upfront!r}",
            )
            _defer_up = _upfront in ("", "down")
            _defer_down = _upfront in ("", "up")
            # Cross-layer down-weight prefetch (VLLM_NEURON_MEGA_DOWN_W_XLAYER_PREFETCH): when the
            # previous layer already DMA'd this layer's down weight into SBUF (FIFO non-empty), the
            # loader pops that buffer and there is nothing to defer -- even with deferred-down mode.
            if _DOWN_PREFETCH_FIFO:
                _defer_down = False
            # With _MOE_UPW_PRELOOP the up weight is still skipped by _load_expert, but its DMA is
            # issued once before the fori_loop instead of at the two deferred sites.
            _defer_up_at_sites = _defer_up and not _MOE_UPW_PRELOOP
            weights = _load_expert(
                input_tensors=input_tensors,
                kernel_cfg=kernel_cfg,
                dims=dims,
                expert_idx=expert_idx,
                skip_up_weight_dma=_defer_up,
                skip_down_weight_dma=_defer_down,
                skip_gate_weight_dma=_MOE_DEFER_GATE,
            )
            if _HELP[0] is not None:
                # MOE_HELP: a helper reloads the hot expert's arrays (slot-indexed, skipped on every other rank)
                kernel_assert(
                    dims.E_L == 1 and _EP_RS_SPLIT and _EPLB[0] is None and _MOE_STATIC_POS_EARLY,
                    f"MOE_HELP needs E_L == 1, EP_RS_SPLIT, MOE_STATIC_POS_EARLY and MOE_EPLB off; got E_L={dims.E_L}, "
                    f"EP_RS_SPLIT={_EP_RS_SPLIT}, MOE_STATIC_POS_EARLY={_MOE_STATIC_POS_EARLY}, "
                    f"MOE_EPLB on={_EPLB[0] is not None}",
                )
                help_reload(weights)
            local_routed_token_indices_with_count_sb = nl.ndarray(
                (dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf
            )
            # CHAIN_CUT=lrc: the plain EP_RS_SPLIT merge below writes every element of this row (blocks, merged overflow,
            # count), so the copy is dead there; it ran on Vector in the routing chain
            _skip_lrc = chain_cut("lrc") and _EP_RS_SPLIT and _EPLB[0] is None and routed_token_counter is None
            if not _skip_lrc:
                nisa.tensor_copy(
                    local_routed_token_indices_with_count_sb[0, :],
                    routed_token_indices_with_count_sb[expert_idx_local * 32, :],
                    engine=freeze_engine(nisa.vector_engine),
                    name=inst_name(f"dloc_i_local_routed_copy_e{expert_idx}"),
                )
            if routed_token_counter is not None:
                _accumulate_routed_token_count(
                    routed_token_counter,
                    local_routed_token_indices_with_count_sb,
                    dims.T,
                    f"dloc_i_token_count_e{expert_idx}",
                )

            _dyn_dec_row = dynamic_decision_sb[expert_idx_local * 32 : expert_idx_local * 32 + 1, :]
            if _EP_RS_SPLIT:
                kernel_assert(routed_token_counter is None, "EP_RS_SPLIT does not support routed_token_counter")
                if _EPLB[0] is None:
                    _dyn_dec_row = _eprs2_merge_routed_row(
                        dims,
                        dynamism_cfg,
                        routed_token_indices_with_count_sb,
                        local_routed_token_indices_with_count_sb,
                        f"e{expert_idx}",
                    )
                    if _HELP[0] is not None:
                        help_lists()  # the hot expert's half lists (after the own merge on the in-order GpSimd queue)
                else:
                    # MOE_EPLB replica layer: own merge with the hosted half-blocks skipped, hosted rows into the static
                    # blocks, col_b, reload slot; then the invalid-host own-weight reload (skipped on every other rank)
                    _dyn_dec_row = eplb_merge(
                        dims,
                        dynamism_cfg,
                        routed_token_indices_with_count_sb,
                        local_routed_token_indices_with_count_sb,
                        f"e{expert_idx}",
                    )
            # Step 2.4: Compute dynamic blocks FIRST (moved ahead of the static block).
            # Static and dynamic blocks of an expert write disjoint token positions (static = the
            # first n_static_tokens, dynamic = the rest), so the order between them is numerically
            # neutral.
            # Step 2.4.1: Move index vector to HBM, so that each dynamic block's indices can be indirect reloaded
            n_static_tokens = dynamism_cfg.n_static_blocks * dynamism_cfg.block_size
            n_dynamic_tokens = dynamism_cfg.n_dynamic_blocks * dynamism_cfg.block_size
            dynamic_block_token_indices_hbm = nl.ndarray(
                (1, n_dynamic_tokens),
                dtype=routed_token_indices_with_count_sb.dtype,
                buffer=nl.private_hbm,
                name=_uniq_name(f'dynamic_block_token_indices_hbm_e{expert_idx}'),
            )
            nisa.dma_copy(
                src=local_routed_token_indices_with_count_sb[0, nl.ds(n_static_tokens, n_dynamic_tokens)],
                dst=dynamic_block_token_indices_hbm[0, :],
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_i_dyn_block_indices_store_e{expert_idx}"),
            )
            dynamic_block_token_indices_hbm = dynamic_block_token_indices_hbm.reshape(
                (dynamism_cfg.n_dynamic_blocks, dynamism_cfg.block_size)
            )

            # Step 2.4.2: Number of dynamic iterations for this expert = count of active dynamic
            # blocks. The decision flags are monotonic (1 for blocks [0, count), 0 after), so their
            # sum is the count and a count-based fori_loop is equivalent to the old
            # `while dynamic_decision[idx]`. Mirrors _all_expert_mx_dynamic_shard_on_E.
            dyn_iter_count_sb = nl.ndarray((1, 1), dtype=dynamic_decision_sb.dtype, buffer=nl.sbuf)
            nisa.tensor_reduce(
                dyn_iter_count_sb,
                nl.add,
                _dyn_dec_row,
                axis=1,
                name=inst_name(f"dloc_i_dyn_iter_count_reduce_e{expert_idx}"),
                **(reduce_engine_kw(nisa.engine.vector) if chain_cut("dve") and _EP_RS_SPLIT else {}),
            )
            if _HELP[0] is not None:
                # hot: its last k merged-overflow blocks run on its helpers (adjusted count in the help arena)
                dyn_iter_count_sb = help_trip_adjust(dyn_iter_count_sb)
            dynamic_iteration_count_reg = nisa.register_alloc()
            if _DLOC_SKIP_DYNAMIC_BLOCKS:
                # PROFILING HACK: force zero dynamic iterations (static-only) while keeping the
                # count/index overhead traced. See the module note.
                _dloc_zero_sb = nl.ndarray((1, 1), dtype=dynamic_decision_sb.dtype, buffer=nl.sbuf)
                nisa.memset(_dloc_zero_sb, 0, name=inst_name(f"dloc_i_dyn_skip_zero_memset_e{expert_idx}"))
                nisa.register_load(src=_dloc_zero_sb[0, 0], dst=dynamic_iteration_count_reg)
            else:
                if _ACT_TABLE_WARM:
                    # keep the warm-up activation alive with an exact no-op on the trip count: count | (bits & 0)
                    _warm_zero = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=_warm_zero,
                        data=_act_warm_sb.view(nl.int32),
                        op0=nl.bitwise_and,
                        operand0=0,
                        engine=nisa.engine.vector,
                        name=inst_name(f"moe_act_table_warm_zero_e{expert_idx}"),
                    )
                    nisa.tensor_tensor(
                        dst=dyn_iter_count_sb.view(nl.int32),
                        data1=dyn_iter_count_sb.view(nl.int32),
                        data2=_warm_zero,
                        op=nl.bitwise_or,
                        engine=nisa.engine.vector,
                        name=inst_name(f"moe_act_table_warm_or_e{expert_idx}"),
                    )
                nisa.register_load(src=dyn_iter_count_sb[0, 0], dst=dynamic_iteration_count_reg)

            # Step 2.4.3: Dynamic loop over dynamic blocks. A count-based fori_loop (not a
            # data-dependent while): the loop condition is `idx < count` with idx and count both
            # register-engine values, so there is NO per-iteration SBUF decision read. That removes
            # the compute-engine (TensorCopyDynamicSrc) -> register-engine (load_register) edge that
            # fed the loop CompareAndBranch and made it a cross-engine sync-descendent, which left a
            # SyncInfo on the branch -> neuronx-cc NCC_IEIL008 at expand_inst_late.
            _dyn_pos_all = None
            _dyn_pipe = None
            _pos_ok = (
                dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED
                and _dtype_size(input_tensors.hidden_input.dtype) == 1
            )
            _pipe3 = _MOE_DYN_PIPE3 and _pos_ok and not _MOE_DYN_PIPELINE
            if (_MOE_DYN_POS_PRELOOP or _MOE_DYN_PIPELINE_MODE == "1" or _pipe3) and _pos_ok:
                _dyn_pos_all = _build_dynamic_block_positions(
                    dynamism_cfg=dynamism_cfg,
                    routed_token_indices=local_routed_token_indices_with_count_sb,
                    name_tag=f"e{expert_idx}",
                    pad_col=_MOE_DYN_PIPELINE_MODE == "1" or _pipe3 or _R4_PROBE in ("pad", "lcw"),
                    lead_col=_MOE_DYN_PIPELINE_MODE == "1" and _MOE_DYN_DEFER_SCATTER,
                )
            if _MOE_DYN_PIPELINE and _pos_ok:
                kernel_assert(
                    not (_defer_up_at_sites or _defer_down or _MOE_DEFER_GATE),
                    "MOE_DYN_PIPELINE needs MOE_WEIGHTS_UPFRONT=all (no weight DMA in the loop body)",
                )
                kernel_assert(
                    input_tensors.hidden_input.shape[-1] != dims.H + dims.n_H512_tiles * _COMPACT_SCALES_PER_H512,
                    "MOE_DYN_PIPELINE does not support the QUANT_AG_COMPACT_SCALE row layout",
                )
                _dyn_pipe = _DynPipeBuffers(
                    input_tensors,
                    dims,
                    dynamism_cfg,
                    f"e{expert_idx}",
                    defer_scatter=_MOE_DYN_DEFER_SCATTER,
                    carried_pos=_MOE_DYN_PIPELINE_MODE == "2",
                )
                if _dyn_pipe.carried_pos:
                    _dyn_pipe.init_carried_positions(dynamism_cfg, local_routed_token_indices_with_count_sb)
                    _pre_pos = _dyn_pipe.pos_next.ap(pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]], offset=0)
                else:
                    _n_cols = _dyn_pos_all.shape[1]
                    _pre_pos = _dyn_pos_all.ap(
                        pattern=[[_n_cols, dynamism_cfg.blk_tile_T], [1, 1]], offset=_dyn_pipe.lead
                    )
                _dyn_pipe.gather(input_tensors, dims, dynamism_cfg, _pre_pos, expert_idx, "pre")
                _dyn_pipe.transpose(dims, dynamism_cfg, "pre")

            _abs_holder = [None]

            def _dynamic_block_body(dynamic_block_idx):
                if _EPLB[0] is not None:
                    # MOE_EPLB invalid-host fallback: an invalid host runs ALL its own tokens in this loop; its own
                    # weights are reloaded here (DGE DMAs, out-of-bounds -> skipped on every other rank / iteration count)
                    eplb_reload_own(weights, dims)
                if _HELP[0] is not None:
                    # MOE_HELP_SPEC (r37): a spec'd rank whose own expert overflowed gets its own arrays back here (no
                    # instruction unless MOE_HELP_SPEC=1; skipped on every other rank)
                    help_dyn_reload(weights)
                if _dyn_pipe is not None:
                    _pipelined_dynamic_block_body(
                        input_tensors=input_tensors,
                        kernel_cfg=kernel_cfg,
                        dims=dims,
                        dynamism_cfg=dynamism_cfg,
                        weights=weights,
                        expert_idx=expert_idx,
                        dynamic_block_idx=dynamic_block_idx,
                        pos_all_sb=_dyn_pos_all,
                        pipe=_dyn_pipe,
                        output_indices_hbm=output_indices_hbm,
                    )
                    return
                # Load the deferred (up and/or down) weights INSIDE the loop (via HW DGE) so the DMA
                # runs only when the dynamic loop executes. HW DGE routes through a DGE queue,
                # permitted in a fori_loop body (a static input-queue DMA is not -- NCC_ISQI001).
                # Nothing to do when everything was loaded up front by _load_expert.
                if _defer_up_at_sites or _defer_down or _MOE_DEFER_GATE:
                    _dma_expert_weights(
                        input_tensors=input_tensors,
                        dims=dims,
                        weights=weights,
                        expert_idx=expert_idx,
                        dma_dge_mode=nisa.dge_mode.hwdge,
                        load_up=_defer_up_at_sites,
                        load_down=_defer_down,
                        name_suffix="_dyn",
                        up_dge_mode=getattr(nisa.dge_mode, _MOE_UPW_DGE) if _MOE_UPW_DGE else None,
                        load_gate=_MOE_DEFER_GATE,
                    )
                if _pipe3 and _MOE_DYN_PIPE3_CPOS2:
                    _abs_dst = None
                    if _abs_holder[0] is not None and _abs_holder[0][0] is not None:
                        _abs_dst = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.activation(
                            dst=_abs_dst,
                            data=_abs_holder[0][0],
                            op=nl.exp,
                            name=inst_name(f"act_body_split_e{expert_idx}"),
                        )
                        if _abs_holder[0][1] is not None:
                            nisa.dma_copy(
                                dst=_abs_holder[0][1],
                                src=_abs_dst,
                                engine=nisa.engine.scalar,
                                dge_mode=nisa.dge_mode.hwdge,
                                name=dma_name(f"act_body_split_store_e{expert_idx}"),
                            )
                    _pos_k = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.int32, buffer=nl.sbuf)
                    nisa.tensor_copy(
                        dst=_pos_k,
                        src=_dyn_pos_all[:, 0:1],
                        engine=nisa.engine.vector,
                        name=inst_name(f"dynpipe3_pos_k_copy_e{expert_idx}"),
                    )
                    if _MOE_DYN_PIPE3_EARLY_NEXT:
                        # block k+1's column -> column 0 (the next iteration's slot); column k+1 >= 1 is never column 0
                        _select_dynamic_block_position(
                            dynamism_cfg,
                            _dyn_pos_all,
                            dynamic_block_idx,
                            name_tag=f"e{expert_idx}_bdyn1",
                            col_offset=1,
                            dst=_dyn_pos_all[:, 0:1],
                        )
                    if _MOE_DYN_PIPE3_DEFER:
                        # block k-1's output (carried tile + positions; all -1 for k = 0), then carry block k's positions
                        _pos_prev = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_copy(
                            dst=_pos_prev,
                            src=_pipe3_pprev[0],
                            engine=nisa.engine.vector,
                            name=inst_name(f"dynpipe3_pos_prev_copy_e{expert_idx}"),
                        )
                        _pipe3_scatter(_pos_prev, "prev")
                        nisa.tensor_copy(
                            dst=_pipe3_pprev[0],
                            src=_pos_k,
                            engine=nisa.engine.vector,
                            name=inst_name(f"dynpipe3_pos_carry_e{expert_idx}"),
                        )
                        if _abs_dst is not None and _abs_holder[0][1] is None:
                            _abs_zero = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.int32, buffer=nl.sbuf)
                            nisa.tensor_scalar(
                                dst=_abs_zero,
                                data=_abs_dst.view(nl.int32),
                                op0=nl.bitwise_and,
                                operand0=0,
                                engine=nisa.engine.vector,
                                name=inst_name(f"act_body_split_zero_e{expert_idx}"),
                            )
                            nisa.tensor_tensor(
                                dst=_pipe3_pprev[0],
                                data1=_pipe3_pprev[0],
                                data2=_abs_zero,
                                op=nl.bitwise_or,
                                engine=nisa.engine.vector,
                                name=inst_name(f"act_body_split_keep_e{expert_idx}"),
                            )
                    _pf_kw = {}
                    if _pf_rows[0] is not None:
                        _pf_cols = _dyn_pos_all.shape[1]
                        if _MOE_DYN_ROW_PF == "body":
                            # own rows (same name as the base gather): data only in iteration 0, -1 positions after
                            _prequant_gather_rows(
                                input_tensors,
                                dims,
                                dynamism_cfg,
                                None,
                                f"e{expert_idx}_bdyn",
                                0,
                                dst=_pf_rows[0],
                                pos_ap=_pf_own[0].ap(pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                                pad_memset=False,
                            )
                            nisa.memset(
                                _pf_own[0],
                                NONZERO_WITH_COUNT_PAD_VAL,
                                name=inst_name(f"dynpf_own_pos_clear_e{expert_idx}"),
                            )

                        def _pf_next():
                            # block k+1's rows (column 0 = block k+1's positions after the early select; pad column for
                            # the last block -> skipped), after this block's input transposes in program order
                            _prequant_gather_rows(
                                input_tensors,
                                dims,
                                dynamism_cfg,
                                None,
                                f"e{expert_idx}_bdyn_pf",
                                0,
                                dst=_pf_rows[0],
                                pos_ap=_dyn_pos_all.ap(pattern=[[_pf_cols, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                                pad_memset=False,
                            )

                        _pf_kw = dict(pregathered_rows=_pf_rows[0], after_inputs_fn=_pf_next)
                    _compute_block(
                        input_tensors=input_tensors,
                        kernel_cfg=kernel_cfg,
                        dims=dims,
                        dynamism_cfg=dynamism_cfg,
                        weights=weights,
                        output_local=input_tensors.output,
                        routed_token_indices=dynamic_block_token_indices_hbm,
                        arange_4H=arange_4H,
                        expert_idx=expert_idx,
                        block_idx=dynamic_block_idx,
                        is_dynamic_block=True,
                        output_indices_hbm=output_indices_hbm,
                        precomputed_pos=(None, _pos_k),
                        deferred_out_fp8=_pipe3_out[0],
                        **_pf_kw,
                    )
                    if not _MOE_DYN_PIPE3_EARLY_NEXT:
                        # block k+1's column -> column 0 (the next iteration's slot); column k+1 >= 1 is never column 0
                        _select_dynamic_block_position(
                            dynamism_cfg,
                            _dyn_pos_all,
                            dynamic_block_idx,
                            name_tag=f"e{expert_idx}_bdyn1",
                            col_offset=1,
                            dst=_dyn_pos_all[:, 0:1],
                        )
                    return
                if _pipe3:
                    if _MOE_DYN_PIPE3_CPOS and _R4_PROBE == "nokcopy":
                        _pos_k = _pipe3_pnext[0]
                    elif _MOE_DYN_PIPE3_CPOS:
                        _pos_k = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_copy(
                            dst=_pos_k,
                            src=_pipe3_pnext[0],
                            engine=nisa.engine.vector,
                            name=inst_name(f"dynpipe3_pos_k_copy_e{expert_idx}"),
                        )
                    else:
                        _, _pos_k = _select_dynamic_block_position(
                            dynamism_cfg, _dyn_pos_all, dynamic_block_idx, name_tag=f"e{expert_idx}_bdyn"
                        )
                    if _MOE_DYN_PIPE3_PREFETCH:
                        _, _pos_k1 = _select_dynamic_block_position(
                            dynamism_cfg,
                            _dyn_pos_all,
                            dynamic_block_idx,
                            name_tag=f"e{expert_idx}_bdyn1",
                            col_offset=1,
                        )

                    def _prefetch_next():
                        _prequant_gather_rows(
                            input_tensors,
                            dims,
                            dynamism_cfg,
                            None,
                            f"e{expert_idx}_bdyn_pf",
                            0,
                            dst=_pipe3_raw[0],
                            pos_ap=_pos_k1.ap(pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                            pad_memset=False,
                        )

                    if _MOE_DYN_PIPE3_DEFER:
                        # block k-1's output (carried tile + positions; all -1 for k = 0), then carry block k's positions
                        _pos_prev = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.int32, buffer=nl.sbuf)
                        nisa.tensor_copy(
                            dst=_pos_prev,
                            src=_pipe3_pprev[0],
                            engine=nisa.engine.vector,
                            name=inst_name(f"dynpipe3_pos_prev_copy_e{expert_idx}"),
                        )
                        _pipe3_scatter(_pos_prev, "prev")
                        nisa.tensor_copy(
                            dst=_pipe3_pprev[0],
                            src=_pos_k,
                            engine=nisa.engine.vector,
                            name=inst_name(f"dynpipe3_pos_carry_e{expert_idx}"),
                        )
                    _compute_block(
                        input_tensors=input_tensors,
                        kernel_cfg=kernel_cfg,
                        dims=dims,
                        dynamism_cfg=dynamism_cfg,
                        weights=weights,
                        output_local=input_tensors.output,
                        routed_token_indices=dynamic_block_token_indices_hbm,
                        arange_4H=arange_4H,
                        expert_idx=expert_idx,
                        block_idx=dynamic_block_idx,
                        is_dynamic_block=True,
                        output_indices_hbm=output_indices_hbm,
                        precomputed_pos=(None, _pos_k),
                        pregathered_rows=_pipe3_raw[0],
                        after_inputs_fn=_prefetch_next if _MOE_DYN_PIPE3_PREFETCH else None,
                        deferred_out_fp8=_pipe3_out[0],
                    )
                    if _MOE_DYN_PIPE3_CPOS and _R4_PROBE != "nonext":
                        # block k+1's positions for the next iteration (after block k's work in program order)
                        _, _pos_k1 = _select_dynamic_block_position(
                            dynamism_cfg,
                            _dyn_pos_all,
                            dynamic_block_idx,
                            name_tag=f"e{expert_idx}_bdyn1",
                            col_offset=1,
                        )
                        nisa.tensor_copy(
                            dst=_pipe3_pnext[0],
                            src=_pos_k1,
                            engine=nisa.engine.vector,
                            name=inst_name(f"dynpipe3_pos_next_copy_e{expert_idx}"),
                        )
                    return
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=dynamic_block_token_indices_hbm,
                    arange_4H=arange_4H,
                    expert_idx=expert_idx,
                    block_idx=dynamic_block_idx,
                    is_dynamic_block=True,
                    output_indices_hbm=output_indices_hbm,
                    precomputed_pos=(
                        None
                        if _dyn_pos_all is None
                        else _select_dynamic_block_position(
                            dynamism_cfg, _dyn_pos_all, dynamic_block_idx, name_tag=f"e{expert_idx}_bdyn"
                        )
                    ),
                    gather_pos_ap=(
                        _dyn_pos_all.ap(
                            pattern=[[_dyn_pos_all.shape[1], dynamism_cfg.blk_tile_T], [1, 1]],
                            offset=0,
                            scalar_offset=dynamic_block_idx,
                            indirect_dim=1,
                        )
                        if _MOE_DYN_POS_REGAP and _dyn_pos_all is not None
                        else None
                    ),
                )
                if _R4_PROBE == "lcw":
                    # probe: an in-loop write to a tensor read by every iteration (loop-carried), value unchanged
                    nisa.memset(
                        _dyn_pos_all[:, _dyn_pos_all.shape[1] - 1 : _dyn_pos_all.shape[1]],
                        NONZERO_WITH_COUNT_PAD_VAL,
                        name=inst_name(f"r4probe_lcw_memset_e{expert_idx}"),
                    )

            if _MOE_UPW_PRELOOP and _defer_up:
                _dma_expert_weights(
                    input_tensors=input_tensors,
                    dims=dims,
                    weights=weights,
                    expert_idx=expert_idx,
                    dma_dge_mode=nisa.dge_mode.none,
                    load_up=True,
                    load_down=False,
                    name_suffix="_preloop",
                )

            if _EP_RS_SPLIT:
                kernel_assert(
                    _MOE_STATIC_POS_EARLY
                    and not _MOE_STATIC_FIRST
                    and _pipe3
                    and _MOE_DYN_PIPE3_DEFER
                    and _EPRS2_OUT[0] is not None,
                    "EP_RS_SPLIT needs MOE_STATIC_POS_EARLY, MOE_DYN_PIPE3=8 (deferred scatter) and the layer's half outputs",
                )
            _static_pos = {}
            if _MOE_STATIC_POS_EARLY and dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
                for static_block_idx in range(dynamism_cfg.n_static_blocks):
                    _static_pos[static_block_idx] = _get_block_token_position_to_id(
                        dynamism_cfg=dynamism_cfg,
                        routed_token_indices=local_routed_token_indices_with_count_sb,
                        arange_4H=arange_4H,
                        block_idx=static_block_idx,
                        is_dynamic_block=False,
                        name_tag=f"e{expert_idx}_b{static_block_idx}",
                        skip_4h=_skip_4h,
                    )

            _s_pre = {}
            if _MOE_S0_PREGATHER and not _MOE_STATIC_FIRST and _pos_ok and 0 in _static_pos:
                # MOE_S0_PREGATHER: static block 0's packed-row gather issued in the pre-loop basic block (right after
                # the quant AllGather, overlapping the loop entry/exit barriers); its transposes stay after the loop.
                _s_pre[0] = _prequant_gather_rows(
                    input_tensors, dims, dynamism_cfg, _static_pos[0][1], f"e{expert_idx}_b0", 0
                )
            if _MOE_STATIC_FIRST:
                # MOE_STATIC_FIRST: the static blocks run before the dynamic loop, in the pre-loop basic block
                # (their gathers follow the quant AllGather directly instead of the loop entry/exit barriers).
                # Static and dynamic blocks write disjoint token rows, so the order is numerically neutral.
                for static_block_idx in nl.sequential_range(dynamism_cfg.n_static_blocks):
                    _compute_block(
                        input_tensors=input_tensors,
                        kernel_cfg=kernel_cfg,
                        dims=dims,
                        dynamism_cfg=dynamism_cfg,
                        weights=weights,
                        output_local=input_tensors.output,
                        routed_token_indices=local_routed_token_indices_with_count_sb,
                        arange_4H=arange_4H,
                        expert_idx=expert_idx,
                        block_idx=static_block_idx,
                        is_dynamic_block=False,
                        output_indices_hbm=output_indices_hbm,
                        precomputed_pos=_static_pos.get(static_block_idx),
                    )
            _pipe3_raw, _pipe3_out, _pipe3_pprev, _pipe3_pnext = [None], [None], [None], [None]
            _pf_rows, _pf_own = [None], [None]  # MOE_DYN_ROW_PF loop-carried rows / own-gather positions

            def _pipe3_scatter(pos_T_sb, stage):
                if _EP_RS_SPLIT:
                    for _h in (0, 1):
                        _idx = _eprs2_half_index(pos_T_sb, _h, f"e{expert_idx}_{stage}_h{_h}")
                        nisa.dma_copy(
                            src=_pipe3_out[0][:, 0:1, : dims.H],
                            dst=_EPRS2_OUT[0][_h].ap(
                                pattern=[[dims.H, dynamism_cfg.blk_tile_T], [1, dims.H]],
                                offset=0,
                                vector_offset=_idx.ap(pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                                indirect_dim=0,
                            ),
                            oob_mode=nisa.oob_mode.skip,
                            dge_mode=nisa.dge_mode.swdge,
                            name=dma_name(f"dynpipe3_scatter_e{expert_idx}_{stage}" + ("" if _h == 0 else "_eprs2b")),
                        )
                    return
                nisa.dma_copy(
                    src=_pipe3_out[0][:, 0:1, : dims.H],
                    dst=input_tensors.output.ap(
                        pattern=[[dims.H, dynamism_cfg.blk_tile_T], [1, dims.H]],
                        offset=0,
                        vector_offset=pos_T_sb.ap(pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.swdge,
                    name=dma_name(f"dynpipe3_scatter_e{expert_idx}_{stage}"),
                )

            if _pipe3 and _MOE_DYN_PIPE3_DEFER:
                kernel_assert(
                    _dtype_size(input_tensors.output.dtype) == 1
                    and _os.environ.get("VLLM_NEURON_MEGA_DOWN_FP8_EVICT") == "1",
                    "MOE_DYN_PIPE3=2 needs fp8 MoE output with DOWN_FP8_EVICT=1",
                )
                _pipe3_out[0] = nl.ndarray(
                    (dynamism_cfg.blk_tile_T, 1, dims.H),
                    dtype=input_tensors.output.dtype,
                    buffer=nl.sbuf,
                    name=_uniq_name(f"dynpipe3_out_e{expert_idx}"),
                )
                # loop-carried tiles need a def outside the loop (NCC_IGCA108); the k = 0 scatter skips every row
                nisa.memset(
                    _pipe3_out[0], 0, engine=nisa.vector_engine, name=inst_name(f"dynpipe3_out_memset_e{expert_idx}")
                )
                _pipe3_pprev[0] = nl.ndarray(
                    (dynamism_cfg.blk_tile_T, 1),
                    dtype=nl.int32,
                    buffer=nl.sbuf,
                    name=_uniq_name(f"dynpipe3_pos_prev_e{expert_idx}"),
                )
                nisa.memset(
                    _pipe3_pprev[0],
                    NONZERO_WITH_COUNT_PAD_VAL,
                    name=inst_name(f"dynpipe3_pos_prev_memset_e{expert_idx}"),
                )
            if _pipe3 and _MOE_DYN_PIPE3_CPOS:
                # dynamic block 0's positions -> loop-carried [blk_tile_T, 1] tile (before the quant AllGather ends)
                _pipe3_pnext[0] = nl.ndarray(
                    (dynamism_cfg.blk_tile_T, 1),
                    dtype=nl.int32,
                    buffer=nl.sbuf,
                    name=_uniq_name(f"dynpipe3_pos_next_e{expert_idx}"),
                )
                nisa.tensor_copy(
                    dst=_pipe3_pnext[0],
                    src=_dyn_pos_all[:, 0:1],
                    engine=nisa.engine.vector,
                    name=inst_name(f"dynpipe3_pos_next_init_e{expert_idx}"),
                )
            if _pipe3 and _MOE_DYN_PIPE3_PREFETCH:
                # dynamic block 0's rows -> loop-carried tile (all -1 positions on ranks without dynamic blocks:
                # skipped DMA). Written before the loop (a loop-carried tile needs a def outside the loop).
                _n_cols = _dyn_pos_all.shape[1]
                _pipe3_raw[0] = _prequant_gather_rows(
                    input_tensors,
                    dims,
                    dynamism_cfg,
                    None,
                    f"e{expert_idx}_bdyn_pre",
                    0,
                    pos_ap=_dyn_pos_all.ap(pattern=[[_n_cols, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                )
            if _pipe3 and _MOE_DYN_PIPE3_CPOS2 and _MOE_DYN_ROW_PF:
                kernel_assert(
                    _MOE_DYN_ROW_PF in ("pre", "body")
                    and _MOE_DYN_PIPE3_EARLY_NEXT
                    and dynamism_cfg.blk_n_T_tiles == 1,
                    f"MOE_DYN_ROW_PF=pre|body needs MOE_DYN_PIPE3=7|8 and one T tile per block; got MOE_DYN_ROW_PF="
                    f"{_MOE_DYN_ROW_PF!r}, MOE_DYN_PIPE3={_MOE_DYN_PIPE3_MODE!r}, "
                    f"blk_n_T_tiles={dynamism_cfg.blk_n_T_tiles}",
                )
                _n_cols = _dyn_pos_all.shape[1]
                if _MOE_DYN_ROW_PF == "pre":
                    # dynamic block 0's rows (column 0; all -1 on ranks without dynamic blocks: skipped DMA)
                    _pf_rows[0] = _prequant_gather_rows(
                        input_tensors,
                        dims,
                        dynamism_cfg,
                        None,
                        f"e{expert_idx}_bdyn_pre",
                        0,
                        pos_ap=_dyn_pos_all.ap(pattern=[[_n_cols, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                    )
                else:
                    _H_pack, _row_w, _, _ = _prequant_row_layout(input_tensors, dims, dynamism_cfg)
                    _pf_rows[0] = nl.ndarray(
                        (dynamism_cfg.blk_tile_T, _H_pack),
                        dtype=input_tensors.hidden_input.dtype,
                        buffer=nl.sbuf,
                        name=_uniq_name(f"dynpf_rows_e{expert_idx}"),
                    )
                    # loop-carried tiles need a def outside the loop (NCC_IGCA108): the pad columns (never gathered into)
                    kernel_assert(
                        _row_w < _H_pack,
                        f"MOE_DYN_ROW_PF=body needs a padded prequant row (QUANT_AG_DROP_PAD): "
                        f"row width {_row_w} must be < {_H_pack}",
                    )
                    nisa.memset(_pf_rows[0][:, _row_w:_H_pack], 0, name=inst_name(f"dynpf_pad_memset_e{expert_idx}"))
                    _pf_own[0] = nl.ndarray(
                        (dynamism_cfg.blk_tile_T, 1),
                        dtype=nl.int32,
                        buffer=nl.sbuf,
                        name=_uniq_name(f"dynpf_own_pos_e{expert_idx}"),
                    )
                    nisa.tensor_copy(
                        dst=_pf_own[0],
                        src=_dyn_pos_all[:, 0:1],
                        engine=nisa.engine.vector,
                        name=inst_name(f"dynpf_own_pos_init_e{expert_idx}"),
                    )
            _abs = [None, None]
            if _ACT_BODY_SPLIT and _pipe3 and _MOE_DYN_PIPE3_CPOS2:
                _abs[0] = nl.ndarray(
                    (dynamism_cfg.blk_tile_T, 1),
                    dtype=nl.float32,
                    buffer=nl.sbuf,
                    name=_uniq_name(f"act_body_split_src_e{expert_idx}"),
                )
                nisa.memset(
                    _abs[0], 0, engine=nisa.vector_engine, name=inst_name(f"act_body_split_src_memset_e{expert_idx}")
                )
                if _ACT_BODY_SPLIT == "store":
                    _abs[1] = nl.ndarray(
                        (1, 1),
                        dtype=nl.float32,
                        buffer=nl.private_hbm,
                        name=_uniq_name(f"act_body_split_hbm_e{expert_idx}"),
                    )
            _abs_holder[0] = _abs
            nl.fori_loop(0, dynamic_iteration_count_reg, _dynamic_block_body)
            # MOE_DYN_PIPE3=2: the last dynamic block's output (positions all -1 for a zero-trip loop -> nothing written)
            # is scattered after static block 0 (program order), so it does not delay the static gathers on the Pool queue
            _pipe3_last = [_pipe3 and _MOE_DYN_PIPE3_DEFER and _R4_PROBE != "nolast"]

            def _last_scatter_g0():
                # "g0": inside static block 0, right after its input gathers / transposes (program order)
                _pipe3_scatter(_pipe3_pprev[0], "last")
                _pipe3_last[0] = False

            # MOE_DYN_LAST_SCATTER_AT (r4_dyn): where the deferred last-block scatter goes in program order:
            # "post0" (default: after static block 0), "pre" (right after the loop), "post1" (after the last static block)
            if _pipe3_last[0] and _MOE_DYN_LAST_SCATTER_AT == "pre":
                _pipe3_scatter(_pipe3_pprev[0], "last")
                _pipe3_last[0] = False
            if _dyn_pipe is not None and _dyn_pipe.defer_scatter and _dyn_pipe.carried_pos:
                # last dynamic block's deferred scatter: pos_prev holds block n-1 (all -1 for a zero-trip loop)
                _dyn_pipe.scatter(input_tensors, dims, dynamism_cfg, _dyn_pipe.pos_prev, "last")
            elif _dyn_pipe is not None and _dyn_pipe.defer_scatter:
                # last dynamic block's deferred scatter: column trip_count (0 -> the all -1 lead column)
                # The trip count as a uint32 SBUF scalar (the dynamic-src copy's offset operand must be uint32;
                # the count is >= 0 so the int32 bits are the same value).
                kernel_assert(
                    not _DLOC_SKIP_DYNAMIC_BLOCKS, "MOE_DYN_DEFER_SCATTER is not supported with DLOC_STATIC_ONLY"
                )
                _, _pos_last = _select_dynamic_block_position(
                    dynamism_cfg, _dyn_pos_all, dyn_iter_count_sb.view(nl.uint32)[0:1, 0:1], f"e{expert_idx}_last"
                )
                _dyn_pipe.scatter(input_tensors, dims, dynamism_cfg, _pos_last, "last")

            if _MOE_PIN_AFFINITY:
                # Trivial read placed AFTER the fori_loop: extends the affinity buffer's live range
                # across the in-loop weight DMA so the allocator cannot reuse its bytes.
                _aff_pin = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(
                    src=_aff_sb[0:1, 0:1],
                    dst=_aff_pin,
                    name=inst_name(f"moe_aff_pin_e{expert_idx}"),
                )

            # Load the deferred (up and/or down) weights for the static blocks. Static block is
            # outside the fori_loop so a plain static DMA is fine. Writes the same shared buffers.
            # Nothing to do when everything was loaded up front by _load_expert.
            if _defer_up_at_sites or _defer_down or _MOE_DEFER_GATE:
                if _MOE_W_STATIC_ANCHOR:
                    # Tie the static-block weight loads to the hidden AllGather: a one-row HWDGE read of
                    # the gathered hidden input on the Sync queue has to wait for the collective, and the
                    # queue issues in order, so the 4.5 MiB weight loads no longer overlap the collective.
                    # The destination is the first 32 bytes of the live up-weight buffer (a dead scratch
                    # tile is eliminated at trace time); the weight DMA below overwrites them (WAW keeps
                    # the order).
                    _anchor_dst = weights.up_weight_sb.reinterpret_cast(input_tensors.hidden_input.dtype)
                    _anchor_dst = _anchor_dst[0:1, 0:1, 0:32] if len(_anchor_dst.shape) == 3 else _anchor_dst[0:1, 0:32]
                    nisa.dma_copy(
                        src=input_tensors.hidden_input.ap(
                            pattern=[[input_tensors.hidden_input.shape[-1], 1], [1, 32]], offset=0
                        ),
                        dst=_anchor_dst,
                        dge_mode=nisa.dge_mode.hwdge,
                        engine=nisa.engine.sync,
                        name=dma_name(f"moe_w_static_anchor_e{expert_idx}"),
                    )
                _dma_expert_weights(
                    input_tensors=input_tensors,
                    dims=dims,
                    weights=weights,
                    expert_idx=expert_idx,
                    dma_dge_mode=nisa.dge_mode.none,
                    load_up=_defer_up_at_sites,
                    load_down=_defer_down,
                    name_suffix="_static",
                    load_gate=_MOE_DEFER_GATE,
                )

            if _HELP[0] is not None:
                # MOE_HELP: helpers (0/1 trips) rewrite their static blocks' positions with the hot's block halves
                _HELP[0]["regather_dst"] = _s_pre.get(0)  # (MOE_HELP_UD_GATE=raw reads one word of the regathered rows)
                _regather = None
                if 0 in _s_pre:
                    # MOE_S0_PREGATHER (r30): a helper's block-0 positions change inside the help loop, so it re-gathers
                    # block 0's rows there, into the pre-gathered tile (the pad columns keep the pre-loop memset)
                    def _regather():
                        _prequant_gather_rows(
                            input_tensors,
                            dims,
                            dynamism_cfg,
                            _static_pos[0][1],
                            f"e{expert_idx}_b0_help",
                            0,
                            dst=_s_pre[0],
                            pad_memset=False,
                        )

                help_loop(_static_pos, dynamism_cfg, f"e{expert_idx}", regather=_regather)
                help_static_reload()  # MOE_HELP_RELOAD_AT=split: a helper's up / down reloads stream under block 0
            # Step 2.3: Compute static blocks (now after the dynamic loop; before it with MOE_STATIC_FIRST)
            _eplb_on = _EP_RS_SPLIT and _EPLB[0] is not None
            for static_block_idx in nl.sequential_range(dynamism_cfg.n_static_blocks) if not _MOE_STATIC_FIRST else ():
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=local_routed_token_indices_with_count_sb,
                    arange_4H=arange_4H,
                    expert_idx=expert_idx,
                    block_idx=static_block_idx,
                    is_dynamic_block=False,
                    output_indices_hbm=output_indices_hbm,
                    precomputed_pos=_static_pos.get(static_block_idx),
                    pregathered_rows=_s_pre.get(static_block_idx),
                    after_inputs_fn=(
                        _last_scatter_g0
                        if (_pipe3_last[0] and _MOE_DYN_LAST_SCATTER_AT == "g0" and static_block_idx == 0)
                        else None
                    ),
                    scatter_override=(
                        (
                            _EPRS2_OUT[0][static_block_idx],
                            _eprs2_half_index(
                                _static_pos[static_block_idx][1], None, f"e{expert_idx}_b{static_block_idx}"
                            ),
                        )
                        if _EP_RS_SPLIT
                        else None
                    ),
                    aff_src=_EPLB[0]["col_b"] if _eplb_on else None,
                )
                if _pipe3_last[0] and _MOE_DYN_LAST_SCATTER_AT not in ("post1", "g0"):
                    _pipe3_scatter(_pipe3_pprev[0], "last")
                    _pipe3_last[0] = False
            if _pipe3_last[0]:
                _pipe3_scatter(_pipe3_pprev[0], "last")

    return input_tensors.output


def _all_expert_mx_dynamic_shard_on_E(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    routed_token_counter: Optional[nl.NkiTensor] = None,
) -> nl.NkiTensor:
    """
    All-expert MoE computation with dynamic control flow (DLoC), shard on expert
    to reduce the number of DLoC loops are invoked to E_L // 2.

    Please see the comment at the dispatch logic between shard on I and E for the trade
    offs of different sharding schemes.

    Processes all experts sequentially, with tokens split into blocks for each expert.
    When a block contains routed tokens, we compute MLP(block tokens).
    A portion of the blocks for each expert are dynamically skipped at runtime if none
    of the tokens in a dynamic block are routed to the expert.
    Dynamism can provide performance improvements relative to _all_expert_mx_static
    when T is large. For reference, with GPT-OSS and EP-only sharding, benefits start
    around T=128-256, but the optimal threshold is model-dependent and should be tuned
    for peak performance.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.

    Returns:
        nl.NkiTensor: Output tensor with MoE computation results.
    """
    kernel_assert(dims.E_L % 2 == 0, "DLoC shard-on-E requires even number of experts")
    kernel_assert(
        dims.sharding_strategy == MoELNCShardingStrategy.SHARD_E,
        "LOGIC FAULT: sharding config is not set to shard_E while shard_on_E is invoked",
    )

    # Step 1: Prepare buffers shared across all experts
    # Step 1.1: Memset output to 0, using u32 memset for 2x perf
    _, n_prgs, prg_id = get_verified_program_sharding_info()
    # FIXME[perf]: the following buffer zeroing is a conservative, unsharded zeroing for correctness,
    # we might want to shard this to 2 LNC cores if necessary.
    zero_sb = nl.ndarray((dims.tile_T, dims.H // BF16_PER_INT32), dtype=nl.uint32, buffer=nl.sbuf)
    nisa.memset(zero_sb, 0, engine=nisa.vector_engine, name=inst_name("dloc_e_output_zero_memset"))
    with nl.no_reorder():
        for t_tile in nl.sequential_range(dims.n_tiles_in_T):
            tile_T_actual = min(dims.tile_T, dims.T_local - dims.tile_T * t_tile)
            nisa.dma_copy(
                src=zero_sb[:tile_T_actual, :],
                dst=input_tensors.output.ap(
                    [[dims.H // 2, tile_T_actual], [1, dims.H // 2]],
                    offset=t_tile * dims.tile_T * (dims.H // 2),
                    dtype=nl.uint32,
                ),
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_e_output_zero_t{t_tile}"),
            )
    nisa.core_barrier(input_tensors.output, cores=[0, 1], name=inst_name("dloc_e_core_barrier"))

    # Step 1.2: Arange [0, 1, 2, 3] for token indices broadcast, when input is not prequantized
    # MOE_NO_DEAD_4H: the 4_H-broadcast index path only feeds the bf16 hidden load; a prequant (fp8)
    # hidden_input never reads it. The new NKI keeps the dead iota/STT/transposes, and the GpSimd iota
    # then blocks the in-order GpSimd queue (RS 5L+1 trigger ~4 us late), so skip the whole path.
    _skip_4h = (
        _os.environ.get("VLLM_NEURON_MEGA_MOE_NO_DEAD_4H") == "1" and _dtype_size(input_tensors.hidden_input.dtype) == 1
    )
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        # Allocate even when skipped: unnamed SBUF tensors get counter names, so dropping an allocation
        # renumbers later tensors and breaks --sbuf-alloc-file pins.
        arange_4H = nl.ndarray((1, _q_width), dtype=nl.float32, buffer=nl.sbuf)
        if not _skip_4h:
            nisa.iota(arange_4H, [[1, _q_width]], offset=0, name=inst_name("dloc_e_arange_iota"))
    else:
        arange_4H = None

    # Step 1.3: When using A2A-v, copy token indices from input buffer to output buffer
    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PACK_OUTPUT_ROWS:
        # When packing output rows, indices are copied with indirection, during index mapping
        output_indices_hbm = _build_output_indices(input_tensors, dims, dynamism_cfg)
    elif dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PRESERVE_ROW_ORDER:
        # When preserving row order, direct copy with sharding on T
        T_local = dims.T // dims.n_prgs
        T_offset = dims.prg_id * T_local
        num_input_fp8_cols = input_tensors.hidden_input.shape[1]
        input_int32_view = (
            input_tensors.hidden_input.slice(dim=0, start=T_offset, end=T_offset + T_local)
            .slice(dim=1, start=num_input_fp8_cols - FP8_PER_INT32, end=num_input_fp8_cols)
            .view(nl.bfloat16)
        )
        output_int32_view = input_tensors.output.slice(dim=0, start=T_offset, end=T_offset + T_local).slice(
            dim=1, start=dims.H, end=dims.H + BF16_PER_INT32
        )
        nisa.dma_copy(
            src=input_int32_view,
            dst=output_int32_view,
            dge_mode=nisa.dge_mode.none,
            name=dma_name("dloc_e_preserve_row_order_copy"),
        )
        output_indices_hbm = None
    else:
        output_indices_hbm = None

    kernel_assert(dims.E_L % n_prgs == 0, "Shard on E DLoC MoE must have E divisible by core count")
    # Process experts in groups of 4 to vectorize the _find_expert_routed_tokens
    for expert_grp in range(div_ceil(dims.E_L, 4)):
        # Step 2.2: (Vectorized) Find indices of tokens routed to current expert group
        # partition 0, 32, 64, 96 contains the results for experts 0-3 respectively.
        routed_token_indices_with_count_sb, dynamic_decision_sb, _aff_sb = _find_expert_routed_tokens(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            dynamism_cfg=dynamism_cfg,
            expert_4_tile_idx=expert_grp,
        )

        # Compute the number of dynamic iterations
        dynamic_iteration_count_sb = nl.ndarray((dims.pmax, 1), dtype=dynamic_decision_sb.dtype, buffer=nl.sbuf)
        nisa.memset(dynamic_iteration_count_sb, 0, name=inst_name(f"dloc_e_dyn_iter_count_memset_g{expert_grp}"))
        nisa.tensor_reduce(
            dynamic_iteration_count_sb,
            nl.add,
            dynamic_decision_sb,
            axis=1,
            name=inst_name(f"dloc_e_dyn_iter_count_reduce_g{expert_grp}"),
        )
        # Find the maximum number of the iterations.
        # 1. [TODO]perf: this could be done in one instruction for both 2 expert group. We need to reorder the
        # expert to be 0, 2, 1, 3 in the _find_expert_routed_tokens. This is probably not an perf bottleneck.
        # using 2 instructions for now.
        # 2. In addition: tensor_tensor requires the start partiton of operand to align. It is not possible to vectorize the following
        # unless we do split the dynamic_decision_sb into 2 tensors.
        # 3. tensor_scalar does not support Int32
        nisa.tensor_partition_reduce(
            dynamic_iteration_count_sb[0, 0],
            nl.max,
            dynamic_iteration_count_sb[0:33, 0],
            name=inst_name(f"dloc_e_dyn_iter_pmax_reduce0_g{expert_grp}"),
        )
        nisa.tensor_partition_reduce(
            dynamic_iteration_count_sb[64, 0],
            nl.max,
            dynamic_iteration_count_sb[0:97, 0],
            name=inst_name(f"dloc_e_dyn_iter_pmax_reduce1_g{expert_grp}"),
        )

        # Step 2: Compute expert MLPs sequentially.
        # We are sharding on E, in LNC=2, PNC core would take consecutive experts
        current_expert_grp_LNC2_total_count = min(4, dims.E_L - 4 * expert_grp)
        for expert_lnc_grp in nl.sequential_range(current_expert_grp_LNC2_total_count // 2):
            expert_idx = expert_lnc_grp * 2 + prg_id
            global_expert_idx = expert_grp * 4 + expert_idx

            # Step 2.1: Load weights for current expert
            weights = _load_expert(
                input_tensors=input_tensors, kernel_cfg=kernel_cfg, dims=dims, expert_idx=global_expert_idx
            )
            local_routed_token_indices_with_count_sb = nl.ndarray(
                (dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf
            )
            nisa.tensor_copy(
                local_routed_token_indices_with_count_sb[0, :],
                routed_token_indices_with_count_sb[expert_idx * 32, :],
                name=inst_name(f"dloc_e_local_routed_copy_e{global_expert_idx}"),
            )
            if routed_token_counter is not None:
                _accumulate_routed_token_count(
                    routed_token_counter,
                    local_routed_token_indices_with_count_sb,
                    dims.T,
                    f"dloc_e_token_count_e{global_expert_idx}",
                )

            # Step 2.4: Compute dynamic blocks FIRST (moved ahead of the static block).
            # Static and dynamic blocks of an expert write disjoint token positions (static = the
            # first n_static_tokens, dynamic = the rest) and is_first/is_last_expert are per-expert,
            # so the order between them is numerically neutral.
            # Step 2.4.1: Move index vector to HBM, so that each dynamic block's indices can be indirect reloaded
            n_static_tokens = dynamism_cfg.n_static_blocks * dynamism_cfg.block_size
            n_dynamic_tokens = dynamism_cfg.n_dynamic_blocks * dynamism_cfg.block_size
            dynamic_block_token_indices_hbm = nl.ndarray(
                (1, n_dynamic_tokens),
                dtype=routed_token_indices_with_count_sb.dtype,
                buffer=nl.private_hbm,
                name=_uniq_name(f'dynamic_block_token_indices_hbm_e{global_expert_idx}'),
            )
            nisa.dma_copy(
                src=local_routed_token_indices_with_count_sb[0, nl.ds(n_static_tokens, n_dynamic_tokens)],
                dst=dynamic_block_token_indices_hbm[0, :],
                dge_mode=nisa.dge_mode.none,
                name=dma_name(f"dloc_e_dyn_block_indices_store_e{global_expert_idx}"),
            )
            dynamic_block_token_indices_hbm = dynamic_block_token_indices_hbm.reshape(
                (dynamism_cfg.n_dynamic_blocks, dynamism_cfg.block_size)
            )

            dynamic_iteration_count_reg = nisa.register_alloc()
            nisa.register_load(src=dynamic_iteration_count_sb[expert_lnc_grp * 64, 0], dst=dynamic_iteration_count_reg)

            # Step 2.4.3: Dynamic loop over dynamic blocks
            def _dynamic_block_body(dynamic_block_idx):
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=dynamic_block_token_indices_hbm,
                    arange_4H=arange_4H,
                    expert_idx=global_expert_idx,
                    block_idx=dynamic_block_idx,
                    is_dynamic_block=True,
                    output_indices_hbm=output_indices_hbm,
                    is_first_expert=(global_expert_idx == 0),
                    is_last_expert=((global_expert_idx // n_prgs) == (dims.E_L // 2 - 1)),
                )

            nl.fori_loop(0, dynamic_iteration_count_reg, _dynamic_block_body)

            # Step 2.3: Compute static blocks (now after the dynamic loop)
            for static_block_idx in nl.sequential_range(dynamism_cfg.n_static_blocks):
                _compute_block(
                    input_tensors=input_tensors,
                    kernel_cfg=kernel_cfg,
                    dims=dims,
                    dynamism_cfg=dynamism_cfg,
                    weights=weights,
                    output_local=input_tensors.output,
                    routed_token_indices=local_routed_token_indices_with_count_sb,
                    arange_4H=arange_4H,
                    expert_idx=global_expert_idx,
                    block_idx=static_block_idx,
                    is_dynamic_block=False,
                    output_indices_hbm=output_indices_hbm,
                    is_first_expert=(global_expert_idx == 0),
                    is_last_expert=((global_expert_idx // n_prgs) == (dims.E_L // 2 - 1)),
                )
    return input_tensors.output


def _build_output_indices(input_tensors, dims, dynamism_cfg):
    """
    Build unpermute index mapping and gather sparse input token ids into packed rows in output buffer.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.

    Returns:
        output_indices_hbm (nl.NkiTensor): [T, 1], Maps input_position -> unpermuted output position.
    """

    # Step 1: Allocations
    token_indices_sb = nl.ndarray((dims.pmax, dims.T), dtype=nl.int32, buffer=nl.sbuf)
    routed_indices_sb = nl.ndarray((dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf)
    iota_sb = nl.ndarray((dims.tile_T, dims.n_tiles_in_T), dtype=nl.int32, buffer=nl.sbuf)
    routed_indices_T_sb = nl.ndarray((dims.tile_T, dims.n_tiles_in_T), dtype=nl.float32, buffer=nl.sbuf)
    routed_indices_T_psum = nl.ndarray((dims.tile_T, dims.n_tiles_in_T), dtype=nl.float32, buffer=nl.psum)
    output_indices_hbm = nl.ndarray((dims.T, 1), dtype=nl.int32, buffer=nl.private_hbm)

    # Step 2: Find indices of routed tokens
    # Step 2.1: Load token_idx from end of input buffer: bitcast fp8[T,4] -> bf1632[T,2] -> reshape [1, T, 2]
    # NOTE: we use bf16 reinterpret because input is not always 4B aligned
    token_idx_col_offset_fp8 = dims.H + dims.H // _q_width + dims.E_L * FP8_PER_BF16
    token_idx_col_offset_bf16 = token_idx_col_offset_fp8 // FP8_PER_BF16
    src_view = (
        input_tensors.hidden_input.view(nl.bfloat16)
        .slice(dim=1, start=token_idx_col_offset_bf16, end=token_idx_col_offset_bf16 + BF16_PER_INT32)
        .expand_dim(dim=0)
    )  # shape (1, T, BF16_PER_INT32) bf16
    dst_view = (
        token_indices_sb.view(nl.bfloat16)
        .reshape_dim(dim=1, shape=(dims.T, BF16_PER_INT32))
        .slice(dim=0, start=0, end=1)
    )  # shape (1, T, BF16_PER_INT32) bf16
    nisa.dma_copy(src=src_view, dst=dst_view, dge_mode=nisa.dge_mode.none, name=dma_name("build_out_idx_token_load"))

    # Step 2.2: Find routed token indices using NonzeroWithCount
    nisa.nonzero_with_count(
        src=token_indices_sb[...],
        padding_val=NONZERO_WITH_COUNT_PAD_VAL,
        dst=routed_indices_sb[...],
        name=inst_name("build_out_idx_nonzero"),
    )

    # Step 3: Build output indicies buffer in private HBM
    # Step 3.1: Build iota [pmax, n_free_tiles]: value[p, f] = p + f * pmax = sequential index 0..T-1
    nisa.iota(
        dst=iota_sb,
        pattern=[[dims.tile_T, dims.n_tiles_in_T]],
        offset=0,
        channel_multiplier=1,
        name=inst_name("build_out_idx_iota"),
    )

    # Step 3.2: Transpose routed_indices_sb[0, 0:T] from [1, T] to [pmax, n_free_tiles] for use as vector_offset
    for tile_T_idx in range(dims.n_tiles_in_T):
        nisa.nc_transpose(
            data=routed_indices_sb.view(nl.float32)[0, nl.ds(dims.tile_T * tile_T_idx, dims.tile_T)],
            dst=routed_indices_T_psum[:, tile_T_idx],
            name=inst_name(f"build_out_idx_routed_transpose_t{tile_T_idx}"),
        )
    nisa.tensor_copy(src=routed_indices_T_psum, dst=routed_indices_T_sb, name=inst_name("build_out_idx_routed_copy"))
    routed_indices_T_int32_sb = routed_indices_T_sb.view(nl.int32)

    # Step 3.3: Scatter iota into output_indices_hbm using routed_positions as vector_offset
    for tile_T_idx in range(dims.n_tiles_in_T):
        nisa.dma_copy(
            src=iota_sb[:, tile_T_idx : tile_T_idx + 1],
            dst=output_indices_hbm.ap(
                pattern=[[1, dims.tile_T], [1, 1]],
                offset=0,
                vector_offset=routed_indices_T_int32_sb.ap(
                    pattern=[[dims.n_tiles_in_T, dims.tile_T], [1, 1]],
                    offset=tile_T_idx,
                ),
                indirect_dim=0,
            ),
            # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"build_out_idx_scatter_t{tile_T_idx}"),
        )

    # Step 4: Gather token indices from input buffer and pack into output buffer
    # Tiles are sharded on T with ping-pong style across NCs for load balancing
    _, n_prgs, prg_id = get_verified_program_sharding_info()
    n_tiles_per_nc = div_ceil(dims.n_tiles_in_T, n_prgs)
    for local_tile_idx in range(n_tiles_per_nc):
        global_tile_idx = n_prgs * local_tile_idx + prg_id
        token_idx_tile_sb = nl.ndarray(
            (dims.tile_T, FP8_PER_INT32), dtype=input_tensors.hidden_input.dtype, buffer=nl.sbuf
        )
        if global_tile_idx < dims.n_tiles_in_T:
            # Initialize to 0 so skipped positions (padding) write 0 to output trailing columns
            # FIXME[perf]: We can potentially skip this memset or move it to GPSIMD
            nisa.memset(
                token_idx_tile_sb,
                0,
                engine=nisa.vector_engine,
                name=inst_name(f"build_out_idx_tokidx_memset_gt{global_tile_idx}"),
            )
            # Gather token indices from input at routed positions for this tile
            nisa.dma_copy(
                src=input_tensors.hidden_input.ap(
                    pattern=[[FP8_PER_INT32, dims.tile_T], [1, FP8_PER_INT32]],
                    offset=token_idx_col_offset_fp8,
                    vector_offset=routed_indices_T_int32_sb.ap(
                        pattern=[[dims.n_tiles_in_T, dims.tile_T], [1, 1]],
                        offset=global_tile_idx,
                    ),
                    indirect_dim=0,
                ),
                dst=token_idx_tile_sb,
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.swdge,
                name=dma_name(f"build_out_idx_gather_gt{global_tile_idx}"),
            )
            # Spill token indices into contiguous rows in output
            nisa.dma_copy(
                src=token_idx_tile_sb.ap(
                    pattern=[[BF16_PER_INT32, dims.tile_T], [1, BF16_PER_INT32]],
                    offset=0,
                    dtype=input_tensors.output.dtype,
                ),
                dst=input_tensors.output[
                    nl.ds(global_tile_idx * dims.tile_T, dims.tile_T), nl.ds(dims.H, BF16_PER_INT32)
                ],
                name=dma_name(f"build_out_idx_spill_gt{global_tile_idx}"),
            )

    return output_indices_hbm


def _nmkw(base, pb):
    """name= kwargs for a tensor of the MOE_EPLB cx merge (pb != 0) only: the base program's unnamed tensors keep their
    counter names (pins / locks key on them)."""
    return {"name": _uniq_name(base)} if pb else {}


def _eprs2_merge_routed_row(dims, dynamism_cfg, routed_sb, local_sb, name_tag, pb=0):
    """EPRS2: build this expert's routed-token row in local_sb[0, :] from the per-half lists (routed_sb partition 0 = half A,
    partition 32 = half B; -1 padded, count in column T):
      [A[0:bs] | B[0:bs] | A[bs:nA] ++ B[bs:nB] (-1 padded) | count = 2 * bs + ovA + ovB]
    so static block 0 = the first bs half-A tokens, block 1 = the first bs half-B tokens and the dynamic loop gets the
    combined overflow. Returns the [1, n_dyn + 1] dynamic-block decision row for that count."""
    T = dims.T
    # (the MOE_EPLB cx merge, pb = 64, must stay on DVE too: it reads partitions 64 / 96 into partition 0, and a GpSimd
    # cross-partition copy gave wrong output on device, r21e4_bc)
    _eng = nisa.vector_engine
    bs = dynamism_cfg.block_size
    kernel_assert(dynamism_cfg.n_static_blocks == 2, "EP_RS_SPLIT needs MOE_STATIC_BLOCKS=2")
    half = T // 2
    ovmax = half - bs
    dyn_len = T - 2 * bs
    kernel_assert(0 < ovmax <= dyn_len, "EP_RS_SPLIT: unexpected T / block size")
    nisa.tensor_copy(
        dst=local_sb[0:1, 0:bs],
        src=routed_sb[pb : pb + 1, 0:bs],
        engine=_eng,
        name=inst_name(f"eprs2_a0_copy_{name_tag}"),
    )
    nisa.tensor_copy(
        dst=local_sb[0:1, bs : 2 * bs],
        src=routed_sb[pb + 32 : pb + 33, 0:bs],
        engine=_eng,
        name=inst_name(f"eprs2_b0_copy_{name_tag}"),
    )
    # B overflow, left-padded with ovmax x -1: bpad[ovmax + i] = B[bs + i]
    bpad = nl.ndarray((1, ovmax + dyn_len), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eprs2_bpad_{name_tag}"))
    nisa.memset(bpad, NONZERO_WITH_COUNT_PAD_VAL, engine=_eng, name=inst_name(f"eprs2_bpad_memset_{name_tag}"))
    nisa.tensor_copy(
        dst=bpad[0:1, ovmax : 2 * ovmax],
        src=routed_sb[pb + 32 : pb + 33, bs:half],
        engine=_eng,
        name=inst_name(f"eprs2_bov_copy_{name_tag}"),
    )
    _spec_cnt = _HELP[0].get("own_cnt") if (_HELP[0] is not None and pb == 0) else None
    if _spec_cnt is None:
        cnt = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf, **_nmkw(f"eprs2_cnt_{name_tag}", pb))
        c_a, c_b = cnt[0:1, 0:1], cnt[0:1, 1:2]
    else:
        # MOE_HELP_SPEC (r37): the own counts live in the help arena (pinned, live until the miss slot reads them again)
        cnt, c_a, c_b = _spec_cnt
    nisa.tensor_copy(
        dst=c_a,
        src=routed_sb[pb : pb + 1, T : T + 1],
        engine=_eng,
        name=inst_name(f"eprs2_cnta_copy_{name_tag}"),
    )
    nisa.tensor_copy(
        dst=c_b,
        src=routed_sb[pb + 32 : pb + 33, T : T + 1],
        engine=_eng,
        name=inst_name(f"eprs2_cntb_copy_{name_tag}"),
    )
    ov = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf, **_nmkw(f"eprs2_ov_{name_tag}", pb))
    nisa.tensor_scalar(
        dst=ov,
        data=cnt,
        op0=nl.subtract,
        operand0=bs,
        op1=nl.maximum,
        operand1=0,
        engine=_eng,
        name=inst_name(f"eprs2_ov_{name_tag}"),
    )
    off = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, **_nmkw(f"eprs2_off_{name_tag}", pb))
    # CHAIN_CUT=dve: the same ovmax - ovA as one reversed subtract on Vector (the int32 multiply-add form dispatches to
    # GpSimd's address ALU, two engine hops in the routing chain); values in [0, ovmax], exact in the fp32 ALU
    _dve = chain_cut("dve")
    nisa.tensor_scalar(
        dst=off,
        data=ov[0:1, 0:1],
        **(
            dict(op0=nl.subtract, operand0=ovmax, reverse0=True)
            if _dve
            else dict(op0=nl.multiply, operand0=-1, op1=nl.add, operand1=ovmax)
        ),
        engine=_eng,
        name=inst_name(f"eprs2_off_{name_tag}"),
    )
    bsh = nl.ndarray((1, dyn_len), dtype=nl.int32, buffer=nl.sbuf, **_nmkw(f"eprs2_bsh_{name_tag}", pb))
    # register-offset copy: unnamed (it lowers to more than one BIR instruction, see _select_dynamic_block_position)
    nisa.tensor_copy(
        dst=bsh,
        src=bpad.ap(
            pattern=[[ovmax + dyn_len, 1], [1, 1], [1, dyn_len]],
            offset=0,
            scalar_offset=off.view(nl.uint32)[0:1, 0:1],
            indirect_dim=1,
        ),
        engine=nisa.vector_engine,  # register-offset copies: Vector only (ACT lowers to an invalid DGE type)
    )
    # A[bs + i] is -1 for i >= ovA and bsh[i] is -1 for i < ovA: the merged overflow is their elementwise max
    _aov = routed_sb[pb : pb + 1, bs : bs + dyn_len]
    if pb:
        # MOE_EPLB cx merge: two-operand DVE ops need equal partition starts -> stage A[bs:] on partition 0
        _aov0 = nl.ndarray((1, dyn_len), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"eprs2_aov_{name_tag}"))
        nisa.tensor_copy(dst=_aov0, src=_aov, engine=_eng, name=inst_name(f"eprs2_aov_copy_{name_tag}"))
        _aov = _aov0
    nisa.tensor_tensor(
        dst=local_sb[0:1, 2 * bs : T],
        data1=_aov,
        data2=bsh,
        op=nl.maximum,
        engine=_eng,
        name=inst_name(f"eprs2_ov_merge_{name_tag}"),
    )
    tot = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, **_nmkw(f"eprs2_tot_{name_tag}", pb))
    nisa.tensor_reduce(
        tot, nl.add, ov, axis=1, name=inst_name(f"eprs2_cnt_sum_{name_tag}"), **(reduce_engine_kw(_eng) if _dve else {})
    )
    nisa.tensor_scalar(
        dst=local_sb[0:1, T : T + 1],
        data=tot,
        op0=nl.add,
        operand0=2 * bs,
        engine=_eng,
        name=inst_name(f"eprs2_cnt_{name_tag}"),
    )
    cnt_f = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, **_nmkw(f"eprs2_cnt_f_{name_tag}", pb))
    nisa.tensor_copy(dst=cnt_f, src=local_sb[0:1, T : T + 1], engine=_eng, name=inst_name(f"eprs2_cnt_f_{name_tag}"))
    dec = nl.ndarray(
        (1, dynamism_cfg.n_dynamic_blocks_plus_1), dtype=nl.int32, buffer=nl.sbuf, **_nmkw(f"eprs2_dec_{name_tag}", pb)
    )
    nisa.iota(
        dst=dec,
        pattern=[[bs, dynamism_cfg.n_dynamic_blocks_plus_1]],
        offset=2 * bs,
        name=inst_name(f"eprs2_cond_iota_{name_tag}"),
    )
    nisa.tensor_scalar(data=dec, op0=nl.less, operand0=cnt_f, dst=dec, name=inst_name(f"eprs2_cond_less_{name_tag}"))
    return dec


def _find_expert_routed_tokens(input_tensors, kernel_cfg, dims, dynamism_cfg, expert_4_tile_idx):
    """
    Find indices of tokens routed to a specific expert and build dynamic block decision vector,
    in 4 expert increment, i.e. find expert expert_4_tile_idx*4:min(dims.E_L, expert_4_tile_idx+4)

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        expert_4_tile_idx (int): Index of the tile of the expert to find routed tokens for.

    Returns:
        routed_token_indices_with_count_sb (nl.NkiTensor): [pmax, T+1], Output from nonzero_with_count in SBUF.
            Partition 0  contains routed token indices with count in final element for expert 0.
            Partition 32 contains routed token indices with count in final element for expert 1.
            Partition 64 and 96 contain results for experts 2 and 3 respectively.
        dynamic_conditions_sb (nl.NkiTensor): [pmax, n_dynamic_blocks+1], Decision vector indicating
            which dynamic blocks need computation. Expert e_id's decision is at partition e_id*32.
    """

    # Allocations
    expert_affinities_masked_T_f32_sb = nl.ndarray((dims.pmax, dims.T), dtype=nl.float32, buffer=nl.sbuf)
    # Zero-init: only partitions e_id*32 are loaded below. The shard-on-E path reduces the
    # per-partition routed-token counts across partition ranges (tensor_partition_reduce over
    # [0:33]/[0:97]) to compute the DLoC iteration count. Unloaded partitions must read 0 so
    # they contribute count=0 to the max; otherwise garbage differs per LNC core, producing
    # divergent dynamic-loop trip counts and an out-of-bounds scalar-DGE indirect access.
    nisa.memset(expert_affinities_masked_T_f32_sb, 0, name=inst_name(f"find_routed_aff_memset_g{expert_4_tile_idx}"))
    routed_token_indices_with_count_sb = nl.ndarray((dims.pmax, dynamism_cfg.T_plus_1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(
        routed_token_indices_with_count_sb[:, dims.T],
        0,
        name=inst_name(f"find_routed_count_memset_g{expert_4_tile_idx}"),
    )
    dynamic_conditions_sb = nl.ndarray(
        (dims.pmax, dynamism_cfg.n_dynamic_blocks_plus_1), dtype=nl.int32, buffer=nl.sbuf
    )
    count_nonzero_f32 = nl.ndarray((dims.pmax, 1), dtype=nl.float32, buffer=nl.sbuf)

    actual_iteration = min(4, dims.E_L - expert_4_tile_idx * 4)

    # Load expert affinities from [T, E_L] -> [1, T] with cast to fp32
    from . import moe_tkg_affinity_masking as _aff_mask

    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED and _aff_mask.DIRECT_AFF_SRC is not None:
        # DIRECT_AFF_FIND: column (expert_offset + e) of the gathered [T, E] affinities -> [1, T]
        _aff_full, _aff_off = _aff_mask.DIRECT_AFF_SRC
        _E = _aff_full.shape[1]
        for e_id in range(actual_iteration):
            nisa.dma_copy(
                src=_aff_full.ap(
                    pattern=[[_E * dims.T, 1], [_E, dims.T], [1, 1]],
                    offset=expert_4_tile_idx * 4 + e_id,
                    scalar_offset=_aff_off,
                    indirect_dim=1,  # tensor dim (E), as in _slice_affinities_hbm
                ),
                dst=expert_affinities_masked_T_f32_sb[nl.ds(e_id * 32, 1), :],
                name=dma_name(f"find_routed_affinity_g{expert_4_tile_idx}_e{e_id}"),
            )
    elif dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        # AFF_FIND_DIRECT_EM (r28): read the column straight from the EP-gathered expert-major buffer (no wait for the
        # HBM slice); src AP = the slice's own pattern, dst = the [1, T] row (same element order, cast to fp32)
        _dem = _aff_mask.DIRECT_AFF_EM_SRC if (_aff_mask._AFF_FIND_DIRECT_EM and dims.E_L == 1) else None
        _dem_kw = {}
        if _dem is not None:
            _dmode = _aff_mask._AFF_FIND_DIRECT_EM
            _dem_kw = {
                "1": dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync),
                "hwdge": dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync),
                "hwdge_act": dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar),
                "none": dict(dge_mode=nisa.dge_mode.none),
                "swdge": dict(dge_mode=nisa.dge_mode.swdge),
                "unknown": dict(dge_mode=nisa.dge_mode.unknown),
            }.get(_dmode)
            kernel_assert(_dem_kw is not None, f"VLLM_NEURON_MEGA_AFF_FIND_DIRECT_EM: unknown mode {_dmode!r}")

        def _dem_src():
            _a, _o, _w, _t, _n, _c = _dem
            return _a.ap(
                pattern=[[_w * _t * _n, 1], [_w * _t, _n], [1, _t]], offset=_c, scalar_offset=_o, indirect_dim=1
            )

        for e_id in range(actual_iteration):
            affinity_view = input_tensors.expert_affinities_masked.slice(
                dim=1, start=expert_4_tile_idx * 4 + e_id, end=expert_4_tile_idx * 4 + e_id + 1
            ).reshape((1, dims.T))
            # Load with cast to fp32
            nisa.dma_copy(
                src=_dem_src() if _dem is not None else affinity_view,
                dst=expert_affinities_masked_T_f32_sb[nl.ds(e_id * 32, 1), :],
                **(_dem_kw if _dem is not None else dict(dge_mode=ref_dge_mode(nisa.dge_mode.none))),
                name=dma_name(f"find_routed_affinity_g{expert_4_tile_idx}_e{e_id}"),
            )
        if _EP_RS_SPLIT:
            # EPRS2: partition 0 = half-A tokens only, partition 32 = half-B tokens only (one nonzero_with_count for both)
            kernel_assert(dims.E_L == 1, "EP_RS_SPLIT supports E_L == 1 only")
            _ts = _EPRS2_OUT[1]
            _nr = dims.T // _ts
            nisa.dma_copy(
                src=_dem_src() if _dem is not None else affinity_view,
                dst=expert_affinities_masked_T_f32_sb[nl.ds(32, 1), :],
                **(_dem_kw if _dem is not None else dict(dge_mode=ref_dge_mode(nisa.dge_mode.none))),
                name=dma_name(f"find_routed_affinity_g{expert_4_tile_idx}_eprs2b"),
            )
            _eplb_ctx = _EPLB[0]
            if _eplb_ctx is not None:
                # MOE_EPLB: the table's cx expert column -> partition 64 (half A only) and 96 (half B only)
                # p64 = cx column (half B zeroed below), p96 = cx column (half A zeroed below)
                # (strided half loads instead gave wrong output on device, r21e4_bc / r21e5_bc)
                _ax = _eplb_ctx["aff_x"].reshape((1, dims.T))
                for _p in (64, 96):
                    nisa.dma_copy(
                        src=_ax,
                        dst=expert_affinities_masked_T_f32_sb[nl.ds(_p, 1), :],
                        dge_mode=ref_dge_mode(nisa.dge_mode.none),
                        name=dma_name(f"find_routed_affinity_g{expert_4_tile_idx}_eplb{_p}"),
                    )
            for _p, _off in ((0, _ts // 2), (32, 0)) + (((64, _ts // 2), (96, 0)) if _eplb_ctx is not None else ()):
                nisa.memset(
                    expert_affinities_masked_T_f32_sb[nl.ds(_p, 1), :].reshape((1, _nr, _ts))[
                        :, :, nl.ds(_off, _ts // 2)
                    ],
                    0,
                    engine=nisa.vector_engine,
                    name=inst_name(f"find_routed_eprs2_mask_g{expert_4_tile_idx}_p{_p}"),
                )
    else:
        # A2A-v: expert affinities are bitcast as fp8 and located at col offset H + H/4
        # performance note: it is not faster to write a strided access pattern in this case because the stride is too large.
        for e_id in range(actual_iteration):
            affinities_col_offset_bf16 = (dims.H + dims.H // _q_width) // FP8_PER_BF16 + expert_4_tile_idx * 4 + e_id
            affinity_view = (
                input_tensors.hidden_input.view(kernel_cfg.expert_affinities_dtype)
                .slice(dim=1, start=affinities_col_offset_bf16, end=affinities_col_offset_bf16 + 1)
                .reshape((1, dims.T))
            )
            # Load with cast to fp32
            nisa.dma_copy(
                src=affinity_view,
                dst=expert_affinities_masked_T_f32_sb[nl.ds(e_id * 32, 1), :],
                name=dma_name(f"find_routed_affinity_a2av_g{expert_4_tile_idx}_e{e_id}"),
            )

    # Find nonzero indices, with count
    # NOTE: partitions 1, ..., pmax are padding from nonzero_with_count output shape requirement
    nisa.nonzero_with_count(
        src=expert_affinities_masked_T_f32_sb[...],
        padding_val=NONZERO_WITH_COUNT_PAD_VAL,
        dst=routed_token_indices_with_count_sb[...],
        name=inst_name(f"find_routed_nonzero_g{expert_4_tile_idx}"),
    )

    """
    Build boolean dynamic block decision vector per expert, with final element 0 to ensure loop terminates
    when all dynamic blocks are computed. Uses partitions 0, 32, 64, 96 (valid engine start partitions).
    Example: iota=[129, 257, 385, 513], count=[483], less(iota, count)=[1, 1, 1, 0]
    """
    nisa.tensor_copy(
        src=routed_token_indices_with_count_sb[:, dims.T],
        dst=count_nonzero_f32,
        engine=freeze_engine(nisa.scalar_engine),
        name=inst_name(f"find_routed_count_copy_g{expert_4_tile_idx}"),
    )
    nisa.iota(
        dst=dynamic_conditions_sb[...],
        pattern=[[dynamism_cfg.block_size, dynamism_cfg.n_dynamic_blocks_plus_1]],
        offset=dynamism_cfg.n_static_blocks * dynamism_cfg.block_size,
        name=inst_name(f"find_routed_cond_iota_g{expert_4_tile_idx}"),
    )
    nisa.tensor_scalar(
        data=dynamic_conditions_sb[...],
        op0=nl.less,
        operand0=count_nonzero_f32,
        dst=dynamic_conditions_sb[...],
        name=inst_name(f"find_routed_cond_less_g{expert_4_tile_idx}"),
    )

    return routed_token_indices_with_count_sb, dynamic_conditions_sb, expert_affinities_masked_T_f32_sb


def _get_block_token_position_to_id(
    dynamism_cfg,
    routed_token_indices,
    arange_4H,
    block_idx,
    is_dynamic_block,
    name_tag=None,
    skip_4h=False,
):
    """
    Build token position-to-ID mapping vectors for a specific block.

    Creates index vectors used for indirect DMAs to load hidden states and spill expert outputs for the current block.

    Args:
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        routed_token_indices (nl.NkiTensor): Token indices from nonzero_with_count. Shape depends on context:
            - Static blocks: [pmax, T+1] in SBUF, with count in final element
            - Dynamic blocks: [n_dynamic_blocks, block_size] in HBM
        arange_4H (nl.NkiTensor): [1, 4], Arange vector for 4_H broadcast.
        block_idx: Block index. Static: int literal. Dynamic: [1, 1] SBUF tensor.
        is_dynamic_block (bool): Whether this is a dynamic block (affects indexing pattern).

    Returns:
        token_position_to_id_4_H_T_sb (nl.NkiTensor): [blk_tile_T_x4, blk_n_T_x4_tiles], Transposed indices
            with 4_H broadcast for hidden state loading.
        token_position_to_id_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Transposed indices
            for expert affinity loading and output spilling.
    """

    # Step 1: Allocations
    # Token position to id with 4_H broadcast (hidden load). Always allocated: unnamed SBUF tensors get
    # counter names, so a conditional allocation would rename later tensors and break --sbuf-alloc-file pins.
    _need_4h = arange_4H is not None and not skip_4h  # skip_4h: MOE_NO_DEAD_4H + fp8 prequant input (unread)
    token_position_to_id_4_H_sb = nl.ndarray((1, dynamism_cfg.block_size, _q_width), dtype=nl.int32, buffer=nl.sbuf)
    token_position_to_id_4_H_T_psum = nl.ndarray(
        (dynamism_cfg.blk_tile_T_x4, dynamism_cfg.blk_n_T_x4_tiles), dtype=nl.float32, buffer=nl.psum
    )
    token_position_to_id_4_H_T_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T_x4, dynamism_cfg.blk_n_T_x4_tiles), dtype=nl.float32, buffer=nl.sbuf
    )

    # Token position to id (expert affinity load + expert MLP out spill)
    token_position_to_id_T_psum = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.psum
    )
    token_position_to_id_T_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.sbuf
    )

    # Step 2: Get indices
    # Dynamic: indirect load indices from HBM [n_dynamic_blocks, block_size] -> SBUF [1, block_size]
    if is_dynamic_block:
        token_position_to_id_sb = nl.ndarray((1, dynamism_cfg.block_size), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            src=routed_token_indices.ap(
                pattern=[[dynamism_cfg.block_size, 1], [1, dynamism_cfg.block_size]],
                offset=0,
                scalar_offset=block_idx,
                indirect_dim=0,
            ),
            dst=token_position_to_id_sb,
            dge_mode=nisa.dge_mode.hwdge,
            name=dma_name(f"block_pos_id_indices_load_{name_tag}"),
        )
        indices_src = token_position_to_id_sb
        indices_pattern = [[dynamism_cfg.block_size, 1], [1, dynamism_cfg.block_size], [0, _q_width]]
        indices_offset = 0
    # Static: directly index indices in SBUF
    else:
        indices_src = routed_token_indices
        indices_pattern = [[dynamism_cfg.T_plus_1, 1], [1, dynamism_cfg.block_size], [0, _q_width]]
        indices_offset = dynamism_cfg.block_size * block_idx

    if _need_4h:
        # Step 3: Broadcast indices from [1, block_size] -> [1, block_size, 4] to load interleaved T * 4_H dim
        nisa.scalar_tensor_tensor(
            data=indices_src.ap(
                pattern=indices_pattern,  # step=0 broadcasts across the _q_width dim
                offset=indices_offset,
            ),
            op0=nl.multiply,
            operand0=float(_q_width),  # TensorScalar operand must be f32
            op1=nl.add,
            operand1=arange_4H.ap(
                pattern=[
                    [_q_width, 1],
                    [0, dynamism_cfg.block_size],
                    [1, _q_width],
                ],  # step=0 broadcasts across the block_size dim
                offset=0,
            ),
            dst=token_position_to_id_4_H_sb,
            name=inst_name(f"block_pos_id_bcast_stt_{name_tag}"),
        )

        # Step 4: Transpose 4H broadcast indices
        # Step 4.1: Flatten to [1, block_size * _q_width], reinterpret to fp32 for tranpose
        token_position_to_id_4_H_sb = token_position_to_id_4_H_sb.reshape((1, dynamism_cfg.blk_T_x4))
        token_position_to_id_4_H_sb = token_position_to_id_4_H_sb.view(nl.float32)

        # Step 4.2: PE transpose in fp32, then reinterpret to int32. We do this because PE does not support int32 dtypes.
        for tile_in in range(dynamism_cfg.blk_n_T_x4_tiles):
            nisa.nc_transpose(
                data=token_position_to_id_4_H_sb[
                    0, nl.ds(dynamism_cfg.blk_tile_T_x4 * tile_in, dynamism_cfg.blk_tile_T_x4)
                ],
                dst=token_position_to_id_4_H_T_psum[:, tile_in],
                name=inst_name(f"block_pos_id_4h_transpose_{name_tag}_t{tile_in}"),
            )
        nisa.tensor_copy(
            src=token_position_to_id_4_H_T_psum[...],
            dst=token_position_to_id_4_H_T_sb[...],
            name=inst_name(f"block_pos_id_4h_copy_{name_tag}"),
        )
        token_position_to_id_4_H_T_sb = token_position_to_id_4_H_T_sb.view(nl.int32)
    else:
        token_position_to_id_4_H_T_sb = None

    # Step 5: Transpose non-broadcast indices
    # Step 5.1: Reinterpret to fp32 for transpose
    if not is_dynamic_block:
        token_position_to_id_sb = routed_token_indices[
            0, nl.ds(dynamism_cfg.block_size * block_idx, dynamism_cfg.block_size)
        ]
    token_position_to_id_sb = token_position_to_id_sb.view(nl.float32)

    # Step 5.2: PE transpose in fp32, then reinterpret to int32. We do this because PE does not support int32 dtypes.
    for tile_out in range(dynamism_cfg.blk_n_T_tiles):
        nisa.nc_transpose(
            data=token_position_to_id_sb[0, nl.ds(dynamism_cfg.blk_tile_T * tile_out, dynamism_cfg.blk_tile_T)],
            dst=token_position_to_id_T_psum[:, tile_out],
            name=inst_name(f"block_pos_id_t_transpose_{name_tag}_t{tile_out}"),
        )
    nisa.tensor_copy(
        src=token_position_to_id_T_psum[...],
        dst=token_position_to_id_T_sb[...],
        engine=ref_engine(nisa.engine.vector),
        name=inst_name(f"block_pos_id_t_copy_{name_tag}"),
    )
    token_position_to_id_T_sb = token_position_to_id_T_sb.view(nl.int32)

    return token_position_to_id_4_H_T_sb, token_position_to_id_T_sb


def _build_dynamic_block_positions(dynamism_cfg, routed_token_indices, name_tag, pad_col=False, lead_col=False):
    """MOE_DYN_POS_PRELOOP: transpose every dynamic block's indices once, before the dynamic loop.

    routed_token_indices: [pmax, T+1] SBUF nonzero_with_count output (row 0 = this expert).
    Returns [blk_tile_T, n_dynamic_blocks] int32 SBUF; column b = dynamic block b's token ids, the same
    values _get_block_token_position_to_id builds per iteration from the HBM copy of the same row.
    """
    kernel_assert(dynamism_cfg.blk_n_T_tiles == 1, "MOE_DYN_POS_PRELOOP needs block_size <= 128")
    n_dyn = dynamism_cfg.n_dynamic_blocks
    bs = dynamism_cfg.block_size
    n_static_tokens = dynamism_cfg.n_static_blocks * bs
    # pad_col / lead_col: one extra all -1 column after / before the blocks (no block -> skipped DMAs)
    lead = 1 if lead_col else 0
    n_cols = n_dyn + lead + (1 if pad_col else 0)
    pos_psum = nl.ndarray((dynamism_cfg.blk_tile_T, n_dyn), dtype=nl.float32, buffer=nl.psum)
    pos_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, n_cols), dtype=nl.float32, buffer=nl.sbuf, name=_uniq_name(f"dyn_pos_all_{name_tag}")
    )
    idx_row = routed_token_indices[0, nl.ds(n_static_tokens, n_dyn * bs)].view(nl.float32)
    for b in range(n_dyn):
        nisa.nc_transpose(
            data=idx_row[0, nl.ds(b * bs, bs)],
            dst=pos_psum[:, b],
            name=inst_name(f"dyn_pos_pre_transpose_{name_tag}_b{b}"),
        )
    nisa.tensor_copy(
        src=pos_psum[...],
        dst=pos_sb[:, lead : lead + n_dyn],
        engine=ref_engine(nisa.engine.vector),
        name=inst_name(f"dyn_pos_pre_copy_{name_tag}"),
    )
    pos_i32 = pos_sb.view(nl.int32)
    if pad_col:
        nisa.memset(
            pos_i32[:, lead + n_dyn : lead + n_dyn + 1],
            NONZERO_WITH_COUNT_PAD_VAL,
            name=inst_name(f"dyn_pos_pad_memset_{name_tag}"),
        )
    if lead_col:
        nisa.memset(pos_i32[:, 0:1], NONZERO_WITH_COUNT_PAD_VAL, name=inst_name(f"dyn_pos_lead_memset_{name_tag}"))
    return pos_i32


def _select_dynamic_block_position(dynamism_cfg, pos_all_sb, dynamic_block_idx, name_tag, col_offset=0, dst=None):
    """Column `dynamic_block_idx` (+ col_offset) (loop register) of the pre-built positions -> (None, [blk_tile_T, 1]).
    dst: write into this [blk_tile_T, 1] AP instead of a new tile."""
    n_cols = pos_all_sb.shape[1]
    pos_T_sb = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.int32, buffer=nl.sbuf) if dst is None else dst
    nisa.tensor_copy(
        src=pos_all_sb.ap(
            pattern=[[n_cols, dynamism_cfg.blk_tile_T], [1, 1]],
            offset=col_offset,
            scalar_offset=dynamic_block_idx,
            indirect_dim=1,
        ),
        dst=pos_T_sb,
        engine=nisa.engine.vector,
        # unnamed: the register-offset copy lowers to more than one BIR instruction, and a name= is
        # copied onto each of them (BIR emission: duplicate instruction name)
    )
    return None, pos_T_sb


class _DynPipeBuffers:
    """MOE_DYN_PIPELINE loop-carried SBUF state for the next dynamic block: raw gathered rows, affinities and the
    transposed quant / scale tiles the gate/up matmuls read. Allocated once per expert, outside the loop."""

    def __init__(self, input_tensors, dims, dynamism_cfg, tag, defer_scatter=False, carried_pos=False):
        kernel_assert(dynamism_cfg.blk_n_T_tiles == 1, "MOE_DYN_PIPELINE needs block_size <= 128")
        # position table column of dynamic block j is j + lead (lead column = all -1, only with defer_scatter)
        self.defer_scatter = defer_scatter
        self.lead = 1 if (defer_scatter and not carried_pos) else 0
        self.carried_pos = carried_pos
        self.pos_next = None  # carried_pos: positions of the block the current iteration computes (then: k+1)
        self.pos_prev = None  # carried_pos + defer_scatter: positions of the previous block (deferred scatter)
        self.idx_hbm = None
        self.out_fp8 = None
        if defer_scatter:
            kernel_assert(
                _dtype_size(input_tensors.output.dtype) == 1
                and _os.environ.get("VLLM_NEURON_MEGA_DOWN_FP8_EVICT") == "1",
                "MOE_DYN_DEFER_SCATTER needs fp8 MoE output with DOWN_FP8_EVICT=1",
            )
            self.out_fp8 = nl.ndarray(
                (dynamism_cfg.blk_tile_T, 1, dims.H),
                dtype=input_tensors.output.dtype,
                buffer=nl.sbuf,
                name=_uniq_name(f"dynpipe_out_{tag}"),
            )
            # defined (zeroed) before the loop: a loop-carried tensor must have its first write outside the loop
            # (NCC_IGCA108); the zero-trip / first-iteration scatter of it uses the all -1 column anyway
            nisa.memset(self.out_fp8, 0, engine=nisa.vector_engine, name=inst_name(f"dynpipe_out_memset_{tag}"))
        self.H_pack = dims.H + dims.H // _q_width
        self.row_pitch = dims.H_concat if dynamism_cfg.prequant_packed_affinity else self.H_pack
        self.x4_dtype = MXFP8_UNPACKED_PACKED_MAP[input_tensors.hidden_input.dtype]
        self.raw = nl.ndarray(
            (dynamism_cfg.blk_tile_T, self.H_pack),
            dtype=input_tensors.hidden_input.dtype,
            buffer=nl.sbuf,
            name=_uniq_name(f"dynpipe_raw_{tag}"),
        )
        self.quant = nl.ndarray(
            (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
            dtype=FP8X4_TP_VIEW_DTYPE,
            buffer=nl.sbuf,
            name=_uniq_name(f"dynpipe_quant_{tag}"),
        )
        self.scale = nl.ndarray(
            (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
            dtype=UINT8_TP_VIEW_DTYPE,
            buffer=nl.sbuf,
            name=_uniq_name(f"dynpipe_scale_{tag}"),
        )
        self.tag = tag

    def gather(self, input_tensors, dims, dynamism_cfg, pos_ap, expert_idx, stage):
        """Indirect gather of the block's packed hidden rows (pos_ap: [blk_tile_T, 1] int32 AP)."""
        nisa.dma_copy(
            src=input_tensors.hidden_input.ap(
                pattern=[[self.row_pitch, dynamism_cfg.blk_tile_T], [1, self.H_pack]],
                offset=0,
                vector_offset=pos_ap,
                indirect_dim=0,
            ),
            dst=self.raw,
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"dynpipe_block_gather_{self.tag}_{stage}"),
        )

    def init_carried_positions(self, dynamism_cfg, routed_token_indices):
        """carried_pos: [n_dyn + 1, bs] private-HBM index table (dynamic blocks + one all -1 row), dyn block 0's
        positions into pos_next (PE transpose of the SBUF row, as for a static block), pos_prev = all -1."""
        bs = dynamism_cfg.block_size
        n_dyn = dynamism_cfg.n_dynamic_blocks
        n_static_tokens = dynamism_cfg.n_static_blocks * bs
        tile_T = dynamism_cfg.blk_tile_T
        self.idx_hbm = nl.ndarray(
            (1, (n_dyn + 1) * bs),
            dtype=nl.int32,
            buffer=nl.private_hbm,
            name=_uniq_name(f"dynpipe_idx_hbm_{self.tag}"),
        )
        nisa.dma_copy(
            src=routed_token_indices[0, nl.ds(n_static_tokens, n_dyn * bs)],
            dst=self.idx_hbm[0, nl.ds(0, n_dyn * bs)],
            dge_mode=nisa.dge_mode.none,
            name=dma_name(f"dynpipe_idx_store_{self.tag}"),
        )
        pad_sb = nl.ndarray((1, bs), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(pad_sb, NONZERO_WITH_COUNT_PAD_VAL, name=inst_name(f"dynpipe_idx_pad_memset_{self.tag}"))
        nisa.dma_copy(
            src=pad_sb[0, :],
            dst=self.idx_hbm[0, nl.ds(n_dyn * bs, bs)],
            dge_mode=nisa.dge_mode.none,
            name=dma_name(f"dynpipe_idx_pad_store_{self.tag}"),
        )
        self.idx_hbm = self.idx_hbm.reshape((n_dyn + 1, bs))
        self.pos_next = nl.ndarray(
            (tile_T, 1), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"dynpipe_pos_{self.tag}")
        )
        self._transpose_row(routed_token_indices[0, nl.ds(n_static_tokens, bs)].view(nl.float32), dynamism_cfg, "pre")
        if self.defer_scatter:
            self.pos_prev = nl.ndarray(
                (tile_T, 1), dtype=nl.int32, buffer=nl.sbuf, name=_uniq_name(f"dynpipe_pos_prev_{self.tag}")
            )
            nisa.memset(
                self.pos_prev, NONZERO_WITH_COUNT_PAD_VAL, name=inst_name(f"dynpipe_pos_prev_memset_{self.tag}")
            )

    def _transpose_row(self, row_f32, dynamism_cfg, stage):
        """[1, bs] index row (fp32 view) -> pos_next [bs, 1] int32 (the per-block PE transpose + copy)."""
        pos_psum = nl.ndarray((dynamism_cfg.blk_tile_T, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(
            data=row_f32[0, nl.ds(0, dynamism_cfg.blk_tile_T)],
            dst=pos_psum[:, 0:1],
            name=inst_name(f"dynpipe_pos_transpose_{self.tag}_{stage}"),
        )
        nisa.tensor_copy(
            src=pos_psum[...],
            dst=self.pos_next.view(nl.float32),
            engine=ref_engine(nisa.engine.vector),
            name=inst_name(f"dynpipe_pos_copy_{self.tag}_{stage}"),
        )

    def load_next_positions(self, dynamism_cfg, dynamic_block_idx):
        """carried_pos: pos_next <- dynamic block (k + 1)'s positions (HWDGE scalar-offset row load + PE transpose)."""
        bs = dynamism_cfg.block_size
        row_sb = nl.ndarray((1, bs), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            src=self.idx_hbm.ap(
                pattern=[[bs, 1], [1, bs]],
                offset=bs,  # row k + 1
                scalar_offset=dynamic_block_idx,
                indirect_dim=0,
            ),
            dst=row_sb,
            dge_mode=nisa.dge_mode.hwdge,
            name=dma_name(f"dynpipe_idx_load_{self.tag}"),
        )
        self._transpose_row(row_sb.view(nl.float32), dynamism_cfg, "pf")

    def scatter(self, input_tensors, dims, dynamism_cfg, pos_T_sb, stage):
        """Scatter the loop-carried fp8 output tile to its token rows (the down_out_blockwise_1core_fp8 DMA)."""
        nisa.dma_copy(
            src=self.out_fp8[:, 0:1, : dims.H],
            dst=input_tensors.output.ap(
                pattern=[[dims.H, dynamism_cfg.blk_tile_T], [1, dims.H]],
                offset=0,
                vector_offset=pos_T_sb.ap(pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"dynpipe_scatter_{self.tag}_{stage}"),
        )

    def transpose(self, dims, dynamism_cfg, stage):
        """raw [T, H_pack] -> quant/scale [128_H, H/512, T]; the same PE transposes + copies as
        _layout_adapter_prequant_mx_hbm (blk_n_T_tiles == 1)."""
        tile_T = dynamism_cfg.blk_tile_T
        n_q_per_group = nl.tile_size.psum_fmax // dims.tile_H
        for g in range(div_ceil(dims.n_H512_tiles, n_q_per_group)):
            n_act = min(n_q_per_group, dims.n_H512_tiles - n_q_per_group * g)
            q_psum = nl.ndarray((dims.tile_H, n_act, tile_T), dtype=nl.float32, buffer=nl.psum)
            for j in range(n_act):
                h = g * n_q_per_group + j
                nisa.nc_transpose(
                    data=self.raw.ap(
                        pattern=[[self.H_pack // FP8_PER_FP8X4, tile_T], [1, dims.tile_H]],
                        offset=h * dims.tile_H,
                        dtype=FP8X4_TP_VIEW_DTYPE,
                    ),
                    dst=q_psum[:, j, :],
                    name=inst_name(f"dynpipe_quant_transpose_{self.tag}_{stage}_h{h}"),
                )
            nisa.tensor_copy(
                src=q_psum,
                dst=self.quant[:, nl.ds(g * n_q_per_group, n_act), nl.ds(0, tile_T)],
                engine=ref_engine(nisa.engine.vector),
                name=inst_name(f"dynpipe_quant_copy_{self.tag}_{stage}_g{g}"),
            )
        n_s_per_group = nl.tile_size.psum_fmax * BF16_PER_FP32 // dims.tile_H
        for g in range(div_ceil(dims.n_H512_tiles, n_s_per_group)):
            n_act = min(n_s_per_group, dims.n_H512_tiles - n_s_per_group * g)
            s_psum = nl.ndarray((dims.tile_H, n_act, tile_T, FP8_PER_BF16), dtype=UINT8_TP_VIEW_DTYPE, buffer=nl.psum)
            for j in range(n_act):
                h = g * n_s_per_group + j
                nisa.nc_transpose(
                    data=self.raw.ap(
                        pattern=[[self.H_pack, tile_T], [1, dims.tile_H]],
                        offset=dims.H + h * dims.tile_H,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    ),
                    dst=s_psum[:, j, :, 0],
                    name=inst_name(f"dynpipe_scale_transpose_{self.tag}_{stage}_h{h}"),
                )
            nisa.tensor_copy(
                src=s_psum[:, :, :, 0],
                dst=self.scale[:, nl.ds(g * n_s_per_group, n_act), nl.ds(0, tile_T)],
                engine=ref_engine(nisa.engine.vector),
                name=inst_name(f"dynpipe_scale_copy_{self.tag}_{stage}_g{g}"),
            )


def _pipelined_dynamic_block_body(
    input_tensors,
    kernel_cfg,
    dims,
    dynamism_cfg,
    weights,
    expert_idx,
    dynamic_block_idx,
    pos_all_sb,
    pipe,
    output_indices_hbm,
):
    """MOE_DYN_PIPELINE body for dynamic block k (= dynamic_block_idx): compute k from the loop-carried buffers,
    prefetch k+1 into them."""
    tag = f"e{expert_idx}_bdyn"
    lead = pipe.lead
    if pipe.carried_pos:
        tile_T = dynamism_cfg.blk_tile_T
        pos_k = nl.ndarray((tile_T, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=pos_k, src=pipe.pos_next, engine=nisa.engine.vector, name=inst_name(f"dynpipe_pos_k_{tag}")
        )
        if pipe.defer_scatter:
            pos_prev = nl.ndarray((tile_T, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=pos_prev, src=pipe.pos_prev, engine=nisa.engine.vector, name=inst_name(f"dynpipe_pos_p_{tag}")
            )
            nisa.tensor_copy(
                dst=pipe.pos_prev, src=pos_k, engine=nisa.engine.vector, name=inst_name(f"dynpipe_pos_carry_{tag}")
            )
            pipe.scatter(input_tensors, dims, dynamism_cfg, pos_prev, "prev")
        pipe.load_next_positions(dynamism_cfg, dynamic_block_idx)
        pos_k1 = pipe.pos_next
    else:
        # positions of block k (output scatter) and k+1 (prefetch gathers)
        _, pos_k = _select_dynamic_block_position(dynamism_cfg, pos_all_sb, dynamic_block_idx, tag, col_offset=lead)
        _, pos_k1 = _select_dynamic_block_position(
            dynamism_cfg, pos_all_sb, dynamic_block_idx, tag + "1", col_offset=lead + 1
        )
    if pipe.defer_scatter and not pipe.carried_pos:
        # block k-1's output (column k: the all -1 lead column for k = 0), before block k's evictions overwrite it
        _, pos_prev = _select_dynamic_block_position(dynamism_cfg, pos_all_sb, dynamic_block_idx, tag + "p")
        pipe.scatter(input_tensors, dims, dynamism_cfg, pos_prev, "prev")
    # block k's affinities are only read by the down-projection epilogue, so they are gathered in-iteration
    # (issued first on the Pool queue, ~20 us before use) instead of being carried over
    aff_k = _load_block_expert_affinities(
        input_tensors=input_tensors,
        dims=dims,
        dynamism_cfg=dynamism_cfg,
        token_position_to_id_T_sb=pos_k,
        expert_idx=expert_idx,
        name_tag=tag,
    )
    pipe.gather(
        input_tensors,
        dims,
        dynamism_cfg,
        pos_k1.ap(pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]], offset=0),
        expert_idx,
        "pf",
    )
    _compute_block(
        input_tensors=input_tensors,
        kernel_cfg=kernel_cfg,
        dims=dims,
        dynamism_cfg=dynamism_cfg,
        weights=weights,
        output_local=input_tensors.output,
        routed_token_indices=None,
        arange_4H=None,
        expert_idx=expert_idx,
        block_idx=dynamic_block_idx,
        is_dynamic_block=True,
        output_indices_hbm=output_indices_hbm,
        precomputed_pos=(None, pos_k),
        precomputed_inputs=(pipe.quant.view(pipe.x4_dtype), pipe.scale.view(MX_SCALE_DTYPE), aff_k),
        deferred_out_fp8=pipe.out_fp8,
    )
    # block k+1's transposes: WAR on quant/scale after block k's gate/up matmuls (program order)
    pipe.transpose(dims, dynamism_cfg, "pf")


def _get_block_token_position_to_id_a2av(
    dynamism_cfg,
    routed_token_indices,
    block_idx,
    is_dynamic_block,
    name_tag=None,
):
    """
    Build token position-to-ID mapping vector for a specific block (A2A-v variant).

    Like _get_block_token_position_to_id but only creates the T-dimension index vector
    (no 4_H broadcast), since A2A-v loads the concatenated buffer without interleaved T * 4_H layout.

    Args:
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        routed_token_indices (nl.NkiTensor): Token indices from nonzero_with_count.
        block_idx: Block index. Static: int literal. Dynamic: [1, 1] SBUF tensor.
        is_dynamic_block (bool): Whether this is a dynamic block.

    Returns:
        token_position_to_id_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Transposed indices
            for indirect loading and output spilling.
    """
    # Token position to id (load + spill)
    token_position_to_id_T_psum = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.psum
    )
    token_position_to_id_T_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.float32, buffer=nl.sbuf
    )

    # Load indices to SBUF
    if is_dynamic_block:
        token_position_to_id_sb = nl.ndarray((1, dynamism_cfg.block_size), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(
            src=routed_token_indices.ap(
                pattern=[[dynamism_cfg.block_size, 1], [1, dynamism_cfg.block_size]],
                offset=0,
                scalar_offset=block_idx,
                indirect_dim=0,
            ),
            dst=token_position_to_id_sb,
            dge_mode=nisa.dge_mode.hwdge,
            name=dma_name(f"block_pos_id_a2av_indices_load_{name_tag}"),
        )
    else:
        token_position_to_id_sb = routed_token_indices[
            0, nl.ds(dynamism_cfg.block_size * block_idx, dynamism_cfg.block_size)
        ]

    # Transpose indices, reinterpreting to fp32 since PE doesn't support int32 input
    token_position_to_id_sb = token_position_to_id_sb.view(nl.float32)
    for tile_out in range(dynamism_cfg.blk_n_T_tiles):
        nisa.nc_transpose(
            data=token_position_to_id_sb[0, nl.ds(dynamism_cfg.blk_tile_T * tile_out, dynamism_cfg.blk_tile_T)],
            dst=token_position_to_id_T_psum[:, tile_out],
            name=inst_name(f"block_pos_id_a2av_transpose_{name_tag}_t{tile_out}"),
        )
    nisa.tensor_copy(
        src=token_position_to_id_T_psum[...],
        dst=token_position_to_id_T_sb[...],
        name=inst_name(f"block_pos_id_a2av_copy_{name_tag}"),
    )
    token_position_to_id_T_sb = token_position_to_id_T_sb.view(nl.int32)

    return token_position_to_id_T_sb


def _layout_adapter_qmx_hbm(
    input: nl.NkiTensor,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig = None,
    input_indices_T_sb: nl.NkiTensor = None,
    output_dtype: nki.dtype = nl.float8_e4m3fn_x4,
    name_tag: str = None,
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Load input from HBM, transform tensor into swizzled layout, and perform quantization to MXFP8.

    Args:
        input (nl.NkiTensor): [T, 4_H * H/512 * 16_H * 8_H], Input tensor in HBM.
        dims (AllExpertMXDimensions): Dimension parameters. Uses full-T tiling when input_indices_T_sb is None,
            otherwise uses per-block tiling. Uses dims.t32_tile_offset for T-sharding.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters. Required when input_indices_T_sb is provided.
        input_indices_T_sb (nl.NkiTensor): [32_T * 4_H, T/32] Optional indices for indirect load from HBM.
        output_dtype (nki.dtype): MXFP8 dtype to quantize to.

    Returns:
        output_quant_sb (nl.NkiTensor): [16_H * 8_H, H/512, T], Quantized output in SBUF
            (4_H packed in x4 dtype).
        output_scale_sb (nl.NkiTensor): [16_H * 8_H, H/512, T], Scales in SBUF
            (located in leading 4P of each SBUF quadrant).
    """

    # Validate inputs, extract shapes
    is_blockwise = input_indices_T_sb != None
    n_T32_load_tiles = dynamism_cfg.blk_n_T32_tiles if is_blockwise else dims.n_T32_tiles
    T_load = dynamism_cfg.block_size if is_blockwise else dims.T_local
    T_x4_load = dynamism_cfg.blk_tile_T_x4 if is_blockwise else dims.T32_H4
    kernel_assert(
        output_dtype in SUPPORTED_QMX_OUTPUT_DTYPES,
        f"Got {output_dtype=}, expected output_x4_dtype in {SUPPORTED_QMX_OUTPUT_DTYPES}",
    )

    # Shapes + allocations
    # If using blockwise algorithm, flatten T * 4_H dim for indirect load
    n_T32_tiles_global = div_ceil(dims.T, NUM_H4_FOLDS_PER_COLUMN)
    input_hbm_shape = (
        (n_T32_tiles_global * dims.T32_H4, dims.n_H512_tiles, dims.tile_H)
        if is_blockwise
        else (n_T32_tiles_global, dims.T32_H4, dims.n_H512_tiles, dims.tile_H)
    )
    input_sb_shape = (T_x4_load, n_T32_load_tiles, dims.n_H512_tiles, dims.tile_H)
    swizzle_shape = (dims.tile_H, dims.n_H512_tiles, n_T32_load_tiles, T_x4_load)
    out_quantized_shape = (dims.tile_H, dims.n_H512_tiles, T_load)
    input_sb = nl.ndarray(input_sb_shape, dtype=input.dtype, buffer=nl.sbuf)
    input_swizzled_sb = nl.ndarray(swizzle_shape, dtype=input_sb.dtype, buffer=nl.sbuf)
    output_quant_sb = nl.ndarray(out_quantized_shape, dtype=output_dtype, buffer=nl.sbuf)
    output_scale_sb = nl.ndarray(out_quantized_shape, dtype=MX_SCALE_DTYPE, buffer=nl.sbuf)

    # Reshape input
    input = input.reshape(input_hbm_shape)

    # Load interleaved T * 4_H, then transpose to achieve swizzled layout
    for t32_tile_idx in nl.affine_range(n_T32_load_tiles):
        if is_blockwise:
            nisa.dma_copy(
                src=input.ap(
                    pattern=[
                        [dims.n_H512_tiles * dims.tile_H, T_x4_load],
                        [1, 1],
                        [dims.tile_H, dims.n_H512_tiles],
                        [1, dims.tile_H],
                    ],
                    offset=0,
                    vector_offset=input_indices_T_sb.ap(
                        pattern=[[n_T32_load_tiles, T_x4_load], [1, 1]],
                        offset=t32_tile_idx,
                    ),
                    indirect_dim=0,
                ),
                dst=input_sb[:, t32_tile_idx, :, :],
                # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
                oob_mode=nisa.oob_mode.skip,
                dge_mode=nisa.dge_mode.swdge,
                name=dma_name(f"qmx_block_gather_{name_tag}_t{t32_tile_idx}"),
            )
        else:
            nisa.dma_copy(
                src=input[t32_tile_idx + dims.t32_tile_offset, :, :, :],
                dst=input_sb[:, t32_tile_idx, :, :],
                name=dma_name(f"qmx_input_load_t{t32_tile_idx}"),
            )
        for h512_tile_idx in nl.affine_range(dims.n_H512_tiles):
            input_transposed_psum = nl.ndarray((dims.tile_H, T_x4_load), dtype=input_sb.dtype, buffer=nl.psum)
            nisa.nc_transpose(
                data=input_sb[:, t32_tile_idx, h512_tile_idx, :],
                dst=input_transposed_psum[...],
                name=inst_name(f"qmx_input_transpose_{name_tag}_t{t32_tile_idx}_h{h512_tile_idx}"),
            )
            nisa.tensor_copy(
                src=input_transposed_psum[...],
                dst=input_swizzled_sb[:, h512_tile_idx, t32_tile_idx, :],
                name=inst_name(f"qmx_input_swizzle_copy_{name_tag}_t{t32_tile_idx}_h{h512_tile_idx}"),
            )

    # Quantize to MXFP8
    nisa.quantize_mx(
        src=input_swizzled_sb,
        dst=output_quant_sb,
        dst_scale=output_scale_sb,
        name=inst_name(f"qmx_quantize_{name_tag}"),
    )

    return output_quant_sb, output_scale_sb


def _layout_adapter_a2av_hbm(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    input_indices_T_sb: nl.NkiTensor,
    expert_idx: Optional[Union[int, nl.NkiTensor]],
    name_tag: str = None,
):
    """
    Load concatenated A2A-v input from HBM, unpack into separate SBUF tensors for expert MLP.

    Input is a concatenated fp8 buffer [T, H_concat] where H_concat = H + H/4 + E_L*2 + 4,
    representing [hidden_quant | hidden_scale | expert_affinities | token_index] bitcast to fp8.

    Args:
        input_tensors (AllExpertMXInputTensors): Contains hidden_input [T, H_concat] in HBM.
        kernel_cfg (AllExpertMXKernelConfig): Kernel configuration (expert_affinities_dtype).
        dims (AllExpertMXDimensions): Dimension parameters (H, H_concat, E_L, tile_H, n_H512_tiles).
        dynamism_cfg (AllExpertMXDynamismConfig): Block tiling parameters (blk_tile_T, blk_n_T_tiles, block_size).
        input_indices_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Token indices for indirect DMA gather.
        expert_idx (int or nl.NkiTensor): Index of the current expert for affinity extraction.

    Returns:
        input_quant_sb (nl.NkiTensor): [128_H, H/512, T], Quantized hidden states in SBUF (4_H packed in x4 dtype).
        input_scale_sb (nl.NkiTensor): [128_H, H/512, T], MX scales in SBUF (uint8).
        expert_affinities_masked_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles, 1], Per-token expert affinities in fp32.
    """
    # Step 1: shapes, allocations
    input_quant_x4_dtype = MXFP8_UNPACKED_PACKED_MAP[input_tensors.hidden_input.dtype]

    input_quant_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=FP8X4_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )
    input_scale_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=UINT8_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )
    expert_affinities_masked_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles, 1),
        dtype=nl.float32,
        buffer=nl.sbuf,
    )

    # Step 2: Load entire concatenated buffer, except for global token indices, in tiles of [128_T, H_concat - 4]
    # NOTE[perf]: may be better to do load as a loop and then compute as a loop due to strided TensorCopy
    for tile_T_idx in range(dynamism_cfg.blk_n_T_tiles):
        # Step 2.1: Load indirect
        # NOTE: we need to pad to multiple of 4 for f8->f32 reinterpret
        H_concat_without_indices = dims.H_concat - FP8_PER_INT32
        H_concat_4B_aligned = div_ceil(H_concat_without_indices, FP8_PER_FP32) * FP8_PER_FP32
        input_concat_tile_sb = nl.ndarray(
            (dynamism_cfg.blk_tile_T, H_concat_4B_aligned),
            dtype=input_tensors.hidden_input.dtype,
            buffer=nl.sbuf,
        )
        nisa.dma_copy(
            src=input_tensors.hidden_input.ap(
                pattern=[[dims.H_concat, dynamism_cfg.blk_tile_T], [1, H_concat_4B_aligned]],
                offset=0,
                vector_offset=input_indices_T_sb.ap(
                    pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                    offset=tile_T_idx,
                ),
                indirect_dim=0,
            ),
            dst=input_concat_tile_sb,
            # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"a2av_block_gather_{name_tag}_t{tile_T_idx}"),
        )

        # Step 2.2: Transpose input_quant from [T, H/512 * 128_H * 4_H] to [128_H, H/512, T] with 4_H packed in dtype
        # Reinterpret f8 -> f32 to preserve 4_H as innermost dim. We reinterpret to f32 since PE transpose does not allow f8x4.
        n_H512_fp32_tiles_per_group = nl.tile_size.psum_fmax // dims.tile_H
        n_H512_fp32_groups = div_ceil(dims.n_H512_tiles, n_H512_fp32_tiles_per_group)
        for H512_group_idx in range(n_H512_fp32_groups):
            n_H512_tiles_actual = min(
                n_H512_fp32_tiles_per_group, dims.n_H512_tiles - (n_H512_fp32_tiles_per_group * H512_group_idx)
            )
            input_quant_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T), dtype=nl.float32, buffer=nl.psum
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp32_tiles_per_group + H512_tile_idx
                nisa.nc_transpose(
                    data=input_concat_tile_sb.ap(
                        pattern=[[H_concat_4B_aligned // FP8_PER_FP8X4, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=global_H512_tile_idx * dims.tile_H,
                        dtype=FP8X4_TP_VIEW_DTYPE,
                    ),
                    dst=input_quant_tile_psum[:, H512_tile_idx, :],
                    name=inst_name(f"a2av_quant_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_quant_tile_psum,
                dst=input_quant_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp32_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                name=inst_name(f"a2av_quant_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

        # Step 2.3: Transpose input_scale from [T, H/512 * 128_H] to [128_H, H/512, T]
        # Reinterpret u8 -> f8_e5 since PE transpose does not allow u8.
        fp8_transpose_interleave = FP8_PER_BF16
        n_H512_fp8_tiles_per_group = nl.tile_size.psum_fmax * BF16_PER_FP32 // dims.tile_H
        n_H512_fp8_groups = div_ceil(dims.n_H512_tiles, n_H512_fp8_tiles_per_group)
        for H512_group_idx in range(n_H512_fp8_groups):
            n_H512_tiles_actual = min(
                n_H512_fp8_tiles_per_group, dims.n_H512_tiles - (n_H512_fp8_tiles_per_group * H512_group_idx)
            )
            input_scale_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T, fp8_transpose_interleave),
                dtype=UINT8_TP_VIEW_DTYPE,
                buffer=nl.psum,
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp8_tiles_per_group + H512_tile_idx
                nisa.nc_transpose(
                    data=input_concat_tile_sb.ap(
                        pattern=[[H_concat_4B_aligned, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=dims.H + global_H512_tile_idx * dims.tile_H,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    ),
                    dst=input_scale_tile_psum[:, H512_tile_idx, :, 0],
                    name=inst_name(f"a2av_scale_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_scale_tile_psum[:, :, :, 0],
                dst=input_scale_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp8_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                name=inst_name(f"a2av_scale_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

        # Step 2.4: TensorCopy expert affinities, with upcast from bf16 -> fp32. Fp32 is used in down
        # projection to run affinity scaling on ACT.
        hidden_quant_scale_col_offset_fp8 = dims.H + dims.H // _q_width
        affinities_offset_fp8 = dims.E_L * FP8_PER_BF16
        nisa.tensor_copy(
            src=input_concat_tile_sb.ap(
                pattern=[[H_concat_4B_aligned // FP8_PER_BF16, dynamism_cfg.blk_tile_T], [1, 1]],
                offset=hidden_quant_scale_col_offset_fp8 // FP8_PER_BF16 + expert_idx,
                dtype=kernel_cfg.expert_affinities_dtype,
            ),
            dst=expert_affinities_masked_sb[:, tile_T_idx, :],
            name=inst_name(f"a2av_affinity_copy_{name_tag}_t{tile_T_idx}"),
        )

    # Reinterpret quantized hidden states to f8x4 and u8
    input_quant_sb = input_quant_sb.view(input_quant_x4_dtype)
    input_scale_sb = input_scale_sb.view(MX_SCALE_DTYPE)

    return input_quant_sb, input_scale_sb, expert_affinities_masked_sb


# Scales per H512 tile in the compact-scale prequant row (4 quadrants x 4 leading partitions); must match
# rmsnorm_mx_quantize_tkg._COMPACT_SCALES_PER_H512.
_COMPACT_SCALES_PER_H512 = 16
# Engine of the per-block compact-scale re-expansion copy, by VLLM_NEURON_MEGA_QUANT_AG_COMPACT_SCALE value.
_SCALE_EXPAND_ENGINE = {
    "1": nisa.scalar_engine,
    "act": nisa.scalar_engine,
    "dve": nisa.vector_engine,
    "pool": nisa.gpsimd_engine,
}


def _prequant_row_layout(input_tensors, dims, dynamism_cfg):
    """(H_pack, row_w, row_pitch, scale_compact) of the prequant hidden_input rows (see _layout_adapter_prequant_mx_hbm)."""
    H_pack = dims.H + dims.H // _q_width
    _H_cs = dims.n_H512_tiles * _COMPACT_SCALES_PER_H512
    row_w = input_tensors.hidden_input.shape[-1]
    scale_compact = (
        not dynamism_cfg.prequant_packed_affinity
        and _H_cs < row_w <= dims.H + _H_cs
        and (row_w - _H_cs) % FP8_PER_FP32 == 0
    )
    if scale_compact:
        H_pack = dims.H + _H_cs
    else:
        row_w = H_pack
    row_pitch = dims.H_concat if dynamism_cfg.prequant_packed_affinity else row_w
    return H_pack, row_w, row_pitch, scale_compact


def _prequant_gather_rows(
    input_tensors, dims, dynamism_cfg, input_indices_T_sb, name_tag, tile_T_idx, dst=None, pos_ap=None, pad_memset=True
):
    """Indirect gather of one block tile's packed [blk_tile_T, H_pack] prequant rows (+ the pad-column memset).
    dst: gather into this [blk_tile_T, H_pack] tile (MOE_DYN_PIPE3 loop-carried rows); pos_ap: [blk_tile_T, 1] index AP
    (instead of column tile_T_idx of input_indices_T_sb)."""
    H_pack, row_w, row_pitch, _ = _prequant_row_layout(input_tensors, dims, dynamism_cfg)
    if dst is not None:
        input_packed_tile_sb = dst
    else:
        input_packed_tile_sb = nl.ndarray(
            (dynamism_cfg.blk_tile_T, H_pack),
            dtype=input_tensors.hidden_input.dtype,
            buffer=nl.sbuf,
        )
    if pos_ap is None:
        pos_ap = input_indices_T_sb.ap(
            pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
            offset=tile_T_idx,
        )
    if row_w < H_pack and pad_memset:
        nisa.memset(
            input_packed_tile_sb[:, row_w:H_pack],
            0,
            name=inst_name(f"prequant_pad_memset_{name_tag}_t{tile_T_idx}"),
        )
    nisa.dma_copy(
        src=input_tensors.hidden_input.ap(
            pattern=[[row_pitch, dynamism_cfg.blk_tile_T], [1, row_w]],
            offset=0,
            vector_offset=pos_ap,
            indirect_dim=0,
        ),
        dst=input_packed_tile_sb[:, 0:row_w] if row_w < H_pack else input_packed_tile_sb,
        # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
        oob_mode=nisa.oob_mode.skip,
        dge_mode=nisa.dge_mode.swdge,
        name=dma_name(f"prequant_block_gather_{name_tag}_t{tile_T_idx}"),
    )
    return input_packed_tile_sb


def _layout_adapter_prequant_mx_hbm(
    input_tensors: AllExpertMXInputTensors,
    dims: AllExpertMXDimensions,
    dynamism_cfg: AllExpertMXDynamismConfig,
    input_indices_T_sb: nl.NkiTensor,
    name_tag: str = None,
    pregathered=None,
    gather_pos_ap=None,
    expand_engine=None,
):
    """
    Load pre-quantized MX hidden states from HBM for the DISABLED dynamic (DLoC) path.

    pregathered (MOE_S0_PREGATHER): the block's packed rows already gathered by _prequant_gather_rows
    (blk_n_T_tiles == 1); only the transposes run here.
    expand_engine (MOE_S0_EXPAND_ENGINE): _SCALE_EXPAND_ENGINE key for this block's scale-expand copies (None =
    the QUANT_AG_COMPACT_SCALE engine).

    This is the fp8-input twin of _layout_adapter_qmx_hbm: instead of gathering bf16 and
    running quantize_mx per block, it gathers an ALREADY-MX-quantized packed buffer and only
    transposes it into the swizzled layout the expert MLP expects. Unlike _layout_adapter_a2av_hbm,
    it reads only quant + scale (hidden_quant | hidden_scale) and does NOT load affinities -- the
    DISABLED path loads those separately via _load_block_expert_affinities.

    Row pitch: normally H_pack (buffer is exactly [T, H_pack]). When the buffer is a fused
    EP-AllGather output [T, quant | scale | aff] (dynamism_cfg.prequant_packed_affinity), the row
    pitch is dims.H_concat (> H_pack): the indirect gather still reads only the H_pack quant/scale
    columns per token, striding over the trailing affinity columns -- so quant/scale are consumed in
    place with no separate unpack, and affinities flow through the dense masked-affinity path.

        hidden_input : [T, H_pack] fp8,  H_pack = H + H/4  (quant[:, :H] | scale[:, H:H+H/4])
                   or  [T, H_concat] fp8 packed with trailing affinity columns (prequant_packed_affinity)

    Args:
        input_tensors (AllExpertMXInputTensors): Contains hidden_input [T, H_pack] packed fp8 in HBM.
        dims (AllExpertMXDimensions): Dimension parameters (H, tile_H, n_H512_tiles).
        dynamism_cfg (AllExpertMXDynamismConfig): Block tiling parameters (blk_tile_T, blk_n_T_tiles).
        input_indices_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Token indices for indirect gather.

    Returns:
        input_quant_sb (nl.NkiTensor): [128_H, H/512, T], Quantized hidden states in SBUF (4_H packed in x4 dtype).
        input_scale_sb (nl.NkiTensor): [128_H, H/512, T], MX scales in SBUF (uint8).
    """
    # H_pack is the packed row pitch (quant H fp8 cols + scale H/4 u8 cols). H is a multiple of
    # 512 so H_pack is a multiple of 4 -> already 4B-aligned for the f8->f32 transpose reinterpret.
    H_pack = dims.H + dims.H // _q_width
    # Compact-scale row [scale (H/32) | quant (H)] (VLLM_NEURON_MEGA_QUANT_AG_COMPACT_SCALE, recognised by
    # its width): scale col h*16 + q*4 + r holds scale tile row q*32 + r of H512 tile h, the only rows
    # nc_matmul_mx reads (leading 4 partitions of each 32-partition quadrant).
    # A narrower compact row [scale (H/32) | quant[:, :Hq]] (VLLM_NEURON_MEGA_QUANT_AG_DROP_PAD) omits the quant tail
    # Hq..H, which is the hidden padding (H512 tile n-1, partitions >= Hq/4 - (n-1)*128; zero gate/up weights there):
    # the tile keeps its full width and those columns are zero-filled per block (finite, so x * 0 = 0 in the matmul).
    _H_cs = dims.n_H512_tiles * _COMPACT_SCALES_PER_H512
    row_w = input_tensors.hidden_input.shape[-1]
    scale_compact = (
        not dynamism_cfg.prequant_packed_affinity
        and _H_cs < row_w <= dims.H + _H_cs
        and (row_w - _H_cs) % FP8_PER_FP32 == 0
    )
    if scale_compact:
        H_pack = dims.H + _H_cs
    else:
        row_w = H_pack
    kernel_assert(
        H_pack % FP8_PER_FP32 == 0,
        f"H_pack ({H_pack}) must be a multiple of {FP8_PER_FP32} for the prequant MX transpose",
    )
    # Row pitch of hidden_input: H_pack for a plain [T, H_pack] buffer, or the full packed width
    # dims.H_concat when affinities are packed after quant/scale (fused EP-AllGather output).
    row_pitch = dims.H_concat if dynamism_cfg.prequant_packed_affinity else row_w
    # Column (in 1-byte elements) where the quant starts: after the compact scales, else at 0.
    quant_col0 = _H_cs if scale_compact else 0
    input_quant_x4_dtype = MXFP8_UNPACKED_PACKED_MAP[input_tensors.hidden_input.dtype]

    input_quant_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=FP8X4_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )
    input_scale_sb = nl.ndarray(
        (dims.tile_H, dims.n_H512_tiles, dynamism_cfg.block_size),
        dtype=UINT8_TP_VIEW_DTYPE,
        buffer=nl.sbuf,
    )

    kernel_assert(pregathered is None or dynamism_cfg.blk_n_T_tiles == 1, "pregathered needs blk_n_T_tiles == 1")
    for tile_T_idx in range(dynamism_cfg.blk_n_T_tiles):
        # Step 1: Indirect gather the packed [blk_tile_T, H_pack] rows for this block's tokens.
        if pregathered is not None:
            input_packed_tile_sb = pregathered
        else:
            input_packed_tile_sb = _prequant_gather_rows(
                input_tensors, dims, dynamism_cfg, input_indices_T_sb, name_tag, tile_T_idx, pos_ap=gather_pos_ap
            )

        # Step 2: Transpose input_quant from [T, H/512 * 128_H * 4_H] to [128_H, H/512, T] with 4_H
        # packed in dtype. Reinterpret f8 -> f32 (PE transpose does not allow f8x4).
        n_H512_fp32_tiles_per_group = nl.tile_size.psum_fmax // dims.tile_H
        if _PREQUANT_QUANT_GROUPS > 1:
            n_H512_fp32_tiles_per_group = min(
                n_H512_fp32_tiles_per_group, div_ceil(dims.n_H512_tiles, _PREQUANT_QUANT_GROUPS)
            )
        n_H512_fp32_groups = div_ceil(dims.n_H512_tiles, n_H512_fp32_tiles_per_group)
        for H512_group_idx in range(n_H512_fp32_groups):
            n_H512_tiles_actual = min(
                n_H512_fp32_tiles_per_group, dims.n_H512_tiles - (n_H512_fp32_tiles_per_group * H512_group_idx)
            )
            input_quant_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T), dtype=nl.float32, buffer=nl.psum
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp32_tiles_per_group + H512_tile_idx
                nisa.nc_transpose(
                    data=input_packed_tile_sb.ap(
                        pattern=[[H_pack // FP8_PER_FP8X4, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=quant_col0 // FP8_PER_FP8X4 + global_H512_tile_idx * dims.tile_H,
                        dtype=FP8X4_TP_VIEW_DTYPE,
                    ),
                    dst=input_quant_tile_psum[:, H512_tile_idx, :],
                    name=inst_name(f"prequant_quant_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_quant_tile_psum,
                dst=input_quant_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp32_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                engine=ref_engine(nisa.engine.vector),
                name=inst_name(f"prequant_quant_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

        _H_scale = dims.H // _q_width
        scale_exp_sb = None
        if scale_compact:
            scale_exp_sb = nl.ndarray((dynamism_cfg.blk_tile_T, _H_scale), dtype=nl.uint8, buffer=nl.sbuf)

        def _scale_expand(h0, nh, sfx):
            # Re-expand the compact scales to the [T, H/512 * 128_H] layout the transposes below read, with one
            # copy whose source is an overlapping window: expanded col h*128 + q*32 + k <- compact col
            # h*16 + q*4 + k (k < 32). Cols k < 4 are exactly the scales nc_matmul_mx reads; cols k >= 4 get
            # neighbouring (initialised) bytes it never reads (max compact col 16*(n_H512-1) + 12 + 31 stays
            # inside the row). uint8 copy: exact. (The PE transpose itself only takes one free dimension.)
            # PREQUANT_SCALE_GROUPS > 1: one copy per transpose group (H512 tiles h0 .. h0 + nh - 1), same bytes.
            _q_step = dims.tile_H // 4
            nisa.tensor_copy(
                dst=scale_exp_sb.ap(
                    pattern=[
                        [_H_scale, dynamism_cfg.blk_tile_T],
                        [dims.tile_H, nh],
                        [_q_step, 4],
                        [1, _q_step],
                    ],
                    offset=h0 * dims.tile_H,
                ),
                src=input_packed_tile_sb.ap(
                    pattern=[
                        [H_pack, dynamism_cfg.blk_tile_T],
                        [_COMPACT_SCALES_PER_H512, nh],
                        [_COMPACT_SCALES_PER_H512 // 4, 4],
                        [1, _q_step],
                    ],
                    offset=h0 * _COMPACT_SCALES_PER_H512,
                    dtype=nl.uint8,
                ),
                engine=_SCALE_EXPAND_ENGINE[
                    expand_engine or _os.environ.get("VLLM_NEURON_MEGA_QUANT_AG_COMPACT_SCALE", "1")
                ],
                name=inst_name(f"prequant_scale_expand_{name_tag}_t{tile_T_idx}{sfx}"),
            )

        if scale_compact and _PREQUANT_SCALE_GROUPS <= 1:
            _scale_expand(0, dims.n_H512_tiles, "")

        # Step 3: Transpose input_scale from [T, H/512 * 128_H] to [128_H, H/512, T]. The scale
        # occupies cols [H : H+H/4] of the packed row. Reinterpret u8 -> f8_e5 (PE transpose does
        # not allow u8).
        fp8_transpose_interleave = FP8_PER_BF16
        n_H512_fp8_tiles_per_group = nl.tile_size.psum_fmax * BF16_PER_FP32 // dims.tile_H
        if _PREQUANT_SCALE_GROUPS > 1:
            n_H512_fp8_tiles_per_group = min(
                n_H512_fp8_tiles_per_group, div_ceil(dims.n_H512_tiles, _PREQUANT_SCALE_GROUPS)
            )
        n_H512_fp8_groups = div_ceil(dims.n_H512_tiles, n_H512_fp8_tiles_per_group)
        for H512_group_idx in range(n_H512_fp8_groups):
            n_H512_tiles_actual = min(
                n_H512_fp8_tiles_per_group, dims.n_H512_tiles - (n_H512_fp8_tiles_per_group * H512_group_idx)
            )
            if scale_compact and _PREQUANT_SCALE_GROUPS > 1:
                _scale_expand(H512_group_idx * n_H512_fp8_tiles_per_group, n_H512_tiles_actual, f"_g{H512_group_idx}")
            input_scale_tile_psum = nl.ndarray(
                (dims.tile_H, n_H512_tiles_actual, dynamism_cfg.blk_tile_T, fp8_transpose_interleave),
                dtype=UINT8_TP_VIEW_DTYPE,
                buffer=nl.psum,
            )
            for H512_tile_idx in range(n_H512_tiles_actual):
                global_H512_tile_idx = H512_group_idx * n_H512_fp8_tiles_per_group + H512_tile_idx
                if scale_compact:
                    _scale_src = scale_exp_sb.ap(
                        pattern=[[_H_scale, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=global_H512_tile_idx * dims.tile_H,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    )
                else:
                    _scale_src = input_packed_tile_sb.ap(
                        pattern=[[H_pack, dynamism_cfg.blk_tile_T], [1, dims.tile_H]],
                        offset=dims.H + global_H512_tile_idx * dims.tile_H,
                        dtype=UINT8_TP_VIEW_DTYPE,
                    )
                nisa.nc_transpose(
                    data=_scale_src,
                    dst=input_scale_tile_psum[:, H512_tile_idx, :, 0],
                    name=inst_name(f"prequant_scale_transpose_{name_tag}_t{tile_T_idx}_h{global_H512_tile_idx}"),
                )
            nisa.tensor_copy(
                src=input_scale_tile_psum[:, :, :, 0],
                dst=input_scale_sb[
                    :,
                    nl.ds(H512_group_idx * n_H512_fp8_tiles_per_group, n_H512_tiles_actual),
                    nl.ds(tile_T_idx * dynamism_cfg.blk_tile_T, dynamism_cfg.blk_tile_T),
                ],
                engine=ref_engine(nisa.engine.vector),
                name=inst_name(f"prequant_scale_copy_{name_tag}_t{tile_T_idx}_g{H512_group_idx}"),
            )

    # Reinterpret quantized hidden states to f8x4 and u8
    input_quant_sb = input_quant_sb.view(input_quant_x4_dtype)
    input_scale_sb = input_scale_sb.view(MX_SCALE_DTYPE)

    return input_quant_sb, input_scale_sb


def _load_block_expert_affinities(
    input_tensors, dims, dynamism_cfg, token_position_to_id_T_sb, expert_idx, name_tag=None, src=None
):
    """
    Load expert affinities for tokens in a block using indirect DMA.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        token_position_to_id_T_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles], Token position-to-ID mapping.
        expert_idx (int): Index of the expert to load affinities for.

    Returns:
        expert_affinities_masked_sb (nl.NkiTensor): [blk_tile_T, blk_n_T_tiles, 1], Expert affinities
            for the block's tokens in SBUF.
    """
    # Allocation
    expert_affinities_masked_sb = nl.ndarray(
        (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles, 1),
        dtype=input_tensors.expert_affinities_masked.dtype,
        buffer=nl.sbuf,
    )

    # Load expert affinities for this block
    for tile_T in range(dynamism_cfg.blk_n_T_tiles):
        nisa.dma_copy(
            src=(input_tensors.expert_affinities_masked if src is None else src).ap(
                pattern=[[dims.E_L, dynamism_cfg.blk_tile_T], [1, 1], [1, 1]],
                offset=expert_idx,
                vector_offset=token_position_to_id_T_sb.ap(
                    pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                    offset=tile_T,
                ),
                indirect_dim=0,
            ),
            # Always use 0 for innermost dim because we load 1x expert's affinities at a time
            dst=expert_affinities_masked_sb[:, tile_T, 0],
            # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
            oob_mode=nisa.oob_mode.skip,
            dge_mode=nisa.dge_mode.swdge,
            name=dma_name(f"block_affinity_load_{name_tag}_t{tile_T}"),
        )

    return expert_affinities_masked_sb


def _dma_expert_weights(
    input_tensors: AllExpertMXInputTensors,
    dims: AllExpertMXDimensions,
    weights: ExpertWeightsSBUF,
    expert_idx: int,
    dma_dge_mode,
    load_up: bool = True,
    load_down: bool = True,
    name_suffix: str = "",
    up_dge_mode=None,
    load_gate: bool = False,
) -> None:
    """Issue the deferred up and/or down projection WEIGHT DMAs into the pre-allocated SBUF buffers
    (weights.up_weight_sb / weights.down_weight_sb). The buffers + their scale/bias must already be
    set up by _load_expert(skip_up_weight_dma=..., skip_down_weight_dma=...); this defers only the
    weight DMA to the compute site so it can run conditionally (inside the dynamic loop) and/or via
    DGE. load_up / load_down select which of the two deferred DMAs to issue (they must match the
    skip_* flags passed to _load_expert). dma_dge_mode selects the DMA path (e.g.
    nisa.dge_mode.hwdge inside a fori_loop, nisa.dge_mode.none for a static block).
    up_dge_mode (diagnostic) overrides the DMA path for the UP weight only, leaving the down weight
    on dma_dge_mode. The two transfers are not alike: the up read is strided, partition stride 36864
    for 18432 elements, because gate and up are fused along dim 1 and selecting UP_FUSED_IDX skips
    the gate half; the down read is contiguous, stride equal to length. Only the strided one fails
    when issued in-loop through HW DGE, so this parameter isolates the DGE path from the pattern.
    Mirrors the weight-load slicing in load_gate_up_weight_scale_bias / load_broadcast_down_weight_scale_bias.
    """
    # --- gate projection weight (fused gate_up, GATE_FUSED_IDX) -- DIAGNOSTIC path only ---
    # Same strided source pattern as the up weight; deferring it isolates the pattern from the
    # tensor. Mirrors the up branch below exactly.
    if load_gate:
        I_buf_g = dims.I_local_padded if dims.I_local_padded > 0 else dims.I_local
        gate_view = (
            input_tensors.gate_up_weights.select(dim=0, index=expert_idx)
            .select(dim=1, index=GATE_FUSED_IDX)
            .slice(dim=2, start=dims.I_offset, end=dims.I_offset + dims.I_local)
        )
        dma_weight_sb(
            weights.gate_weight_sb,
            gate_view,
            dma_name(f"gu_w_load_e{expert_idx}_{GATE_FUSED_IDX}{name_suffix}"),
            f_cols=dims.I_local if I_buf_g > dims.I_local else None,
            **gate_up_weight_dma_kwargs(GATE_FUSED_IDX, default_dge_mode=dma_dge_mode),
        )

    # --- up projection weight (fused gate_up, UP_FUSED_IDX) ---
    if load_up:
        I_buf = dims.I_local_padded if dims.I_local_padded > 0 else dims.I_local
        needs_padding = I_buf > dims.I_local
        up_view = (
            input_tensors.gate_up_weights.select(dim=0, index=expert_idx)
            .select(dim=1, index=UP_FUSED_IDX)
            .slice(dim=2, start=dims.I_offset, end=dims.I_offset + dims.I_local)
        )
        _up_kw = gate_up_weight_dma_kwargs(
            UP_FUSED_IDX, default_dge_mode=dma_dge_mode if up_dge_mode is None else up_dge_mode
        )
        if _MOE_UPW_2DMA:
            # DIAGNOSTIC. Two DMAs over disjoint halves of the SAME up_weight_sb. Every failing
            # configuration so far has >= 2 in-loop weight DMAs *and* >= 2 live weight buffers
            # (SPLIT_WEIGHT_LOADS allocates one buffer per part), so DMA count and buffer count are
            # conflated. This path raises the DMA count to 2 while keeping ONE buffer, which
            # separates them: a failure implicates DMAs per loop body, a pass implicates live
            # weight buffers (SBUF pressure).
            kernel_assert(
                not isinstance(weights.up_weight_sb, SplitWeightSB),
                "MOE_UPW_2DMA needs a single up-weight buffer; unset SPLIT_WEIGHT_LOADS",
            )
            kernel_assert(dims.I_local % 2 == 0, f"MOE_UPW_2DMA needs an even I_local, got {dims.I_local}")
            _half = dims.I_local // 2
            for _h in range(2):
                _lo = _h * _half
                nisa.dma_copy(
                    src=(
                        input_tensors.gate_up_weights.select(dim=0, index=expert_idx)
                        .select(dim=1, index=UP_FUSED_IDX)
                        .slice(dim=2, start=dims.I_offset + _lo, end=dims.I_offset + _lo + _half)
                    ),
                    dst=weights.up_weight_sb[:, :, _lo : _lo + _half],
                    name=dma_name(f"gu_w_load_e{expert_idx}_{UP_FUSED_IDX}{name_suffix}_h{_h}"),
                    **_up_kw,
                )
        else:
            # VLLM_NEURON_MEGA_UP_W_DMA_ENGINE (if set) pins the engine and forces HW DGE; otherwise
            # the DMA uses dma_dge_mode as given.
            dma_weight_sb(
                weights.up_weight_sb,
                up_view,
                dma_name(f"gu_w_load_e{expert_idx}_{UP_FUSED_IDX}{name_suffix}"),
                f_cols=dims.I_local if needs_padding else None,
                **_up_kw,
            )

    if not load_down:
        return

    # --- down projection weight ---
    I_p_in_hbm = input_tensors.down_weights.shape[1]
    down_view = input_tensors.down_weights.select(dim=0, index=expert_idx).slice(
        dim=1, start=dims.tile_start, end=dims.tile_start + dims.n_I512_tiles_local
    )
    dma_weight_sb(
        weights.down_weight_sb,
        down_view,
        dma_name(f"down_w_load_e{expert_idx}{name_suffix}"),
        p_rows=I_p_in_hbm if I_p_in_hbm < nl.tile_size.pmax else None,
        dge_mode=dma_dge_mode,
    )


def _load_expert(
    input_tensors: AllExpertMXInputTensors,
    kernel_cfg: AllExpertMXKernelConfig,
    dims: AllExpertMXDimensions,
    expert_idx: int,
    skip_up_weight_dma: bool = False,
    skip_down_weight_dma: bool = False,
    skip_gate_weight_dma: bool = False,
) -> ExpertWeightsSBUF:
    """
    Load gate, up, and down projection weight, scale, and bias input_tensors for one expert.

    When skip_up_weight_dma / skip_down_weight_dma / skip_gate_weight_dma is True, the corresponding
    projection WEIGHT DMA is skipped (its SBUF buffer is still allocated and its scale/bias are still
    loaded); the caller issues the deferred weight DMA later at the compute site via
    _dma_expert_weights.

    skip_gate_weight_dma is DIAGNOSTIC. The gate weight has the SAME strided access pattern as the up
    weight (partition stride 36864 for 18432 elements, since gate and up are fused along dim 1), but
    it is normally loaded up front and never fails. Deferring the gate instead of the up weight
    therefore separates "any strided weight DMA issued inside the dynamic loop fails" from
    "something specific to the up weight fails".

    When LNC=2, the loaded input_tensors are sharded on I dimension (tile-based sharding).
    This ensures gate_up and down projections use the same I-sharding strategy.
    For down_bias, we broadcast to [tile_T, H]. When LNC=2, the first half of H is full
    of bias and second half of H is full of zeros on NC0; NC1 is the inverse.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        expert_idx (int): Expert index to load.

    Returns:
        ExpertWeightsSBUF: Expert weights, scales, and biases in SBUF.
    """

    is_software_quant = kernel_cfg.is_static_quant or kernel_cfg.is_row_quant

    # Load gate projection with tile-based I sharding
    gate_weight_sb, gate_weight_scale_sb, gate_bias_sb = load_gate_up_weight_scale_bias(
        weight=input_tensors.gate_up_weights,
        scale=input_tensors.gate_up_weights_scale,
        bias=input_tensors.gate_up_weights_bias,
        expert_idx=expert_idx,
        gate_or_up_idx=GATE_FUSED_IDX,
        H=dims.H,
        n_I512_tiles_local=dims.n_I512_tiles_local,
        I_local=dims.I_local,
        I_offset=dims.I_offset,
        I_local_padded=dims.I_local_padded,
        skip_scale_load=is_software_quant,
        skip_weight_dma=skip_gate_weight_dma,
    )

    # Load up projection with tile-based I sharding
    up_weight_sb, up_weight_scale_sb, up_bias_sb = load_gate_up_weight_scale_bias(
        weight=input_tensors.gate_up_weights,
        scale=input_tensors.gate_up_weights_scale,
        bias=input_tensors.gate_up_weights_bias,
        expert_idx=expert_idx,
        gate_or_up_idx=UP_FUSED_IDX,
        H=dims.H,
        n_I512_tiles_local=dims.n_I512_tiles_local,
        I_local=dims.I_local,
        I_offset=dims.I_offset,
        I_local_padded=dims.I_local_padded,
        skip_scale_load=is_software_quant,
        skip_weight_dma=skip_up_weight_dma,
    )

    # Load down projection, broadcast down projection bias
    # Pass pre-computed tile_start to ensure alignment with gate_up projection
    down_weight_sb, down_weight_scale_sb, down_bias_sb = load_broadcast_down_weight_scale_bias(
        weight=input_tensors.down_weights,
        scale=input_tensors.down_weights_scale,
        bias=input_tensors.down_weights_bias,
        expert_idx=expert_idx,
        H=dims.H,
        tile_I=nl.tile_size.pmax,
        n_I512_tiles=dims.n_I512_tiles_local,
        tile_offset=dims.tile_start,
        tile_T=dims.tile_T,
        activation_compute_dtype=kernel_cfg.activation_compute_dtype,
        use_PE_bias_broadcast=True,
        sharding_strategy=dims.sharding_strategy,
        skip_scale_load=is_software_quant,
        skip_weight_dma=skip_down_weight_dma,
    )

    # ROW_MX: compute dequant scales per expert
    gate_dequant_scale_sb = None
    up_dequant_scale_sb = None
    down_dequant_scale_sb = None
    if kernel_cfg.is_row_quant:
        # ROW_MX: load per-row weight dequant scales per expert
        # Reuse gate_dequant_scale_sb/up_dequant_scale_sb for weight scales (dispatch on shape downstream)
        pmax = nl.tile_size.pmax

        # gate/up weight scales from [E_L, 2, n_I512*4]
        gate_up_scale_cols = input_tensors.gate_up_weights_scale.shape[2]
        gate_dequant_scale_sb = nl.ndarray((pmax, gate_up_scale_cols), dtype=nl.float32, buffer=nl.sbuf)
        up_dequant_scale_sb = nl.ndarray((pmax, gate_up_scale_cols), dtype=nl.float32, buffer=nl.sbuf)

        # Load gate/up weight dequant scales with partition-dim broadcast
        gate_up_w_view = input_tensors.gate_up_weights_scale.select(dim=0, index=expert_idx)
        nisa.dma_copy(
            dst=gate_dequant_scale_sb,
            src=gate_up_w_view.slice(dim=0, start=0, end=1).broadcast(dim=0, size=pmax),
            name=dma_name(f"row_mx_gate_dequant_scale_e{expert_idx}"),
        )
        nisa.dma_copy(
            dst=up_dequant_scale_sb,
            src=gate_up_w_view.slice(dim=0, start=1, end=2).broadcast(dim=0, size=pmax),
            name=dma_name(f"row_mx_up_dequant_scale_e{expert_idx}"),
        )

        # Load down weight scale with partition-dim broadcast from [E_L, H//_pmax]
        down_scale_cols = input_tensors.down_weights_scale.shape[1]
        down_dequant_scale_sb = nl.ndarray((dims.tile_T, down_scale_cols), dtype=nl.float32, buffer=nl.sbuf)
        down_w_view = (
            input_tensors.down_weights_scale.select(dim=0, index=expert_idx)  # [down_scale_cols]
            .reshape_dim(dim=0, shape=(1, down_scale_cols))  # [1, down_scale_cols]
            .broadcast(dim=0, size=dims.tile_T)  # [tile_T, down_scale_cols]
        )
        nisa.dma_copy(
            dst=down_dequant_scale_sb, src=down_w_view, name=dma_name(f"row_mx_down_dequant_scale_e{expert_idx}")
        )

    return ExpertWeightsSBUF(
        gate_weight_sb=gate_weight_sb,
        up_weight_sb=up_weight_sb,
        down_weight_sb=down_weight_sb,
        gate_weight_scale_sb=gate_weight_scale_sb,
        up_weight_scale_sb=up_weight_scale_sb,
        down_weight_scale_sb=down_weight_scale_sb,
        gate_bias_sb=gate_bias_sb,
        up_bias_sb=up_bias_sb,
        down_bias_sb=down_bias_sb,
        gate_dequant_scale_sb=gate_dequant_scale_sb,
        up_dequant_scale_sb=up_dequant_scale_sb,
        down_dequant_scale_sb=down_dequant_scale_sb,
    )


def _compute_expert_mlp(
    input_quant: nl.NkiTensor,
    input_scale: nl.NkiTensor,
    weights: ExpertWeightsSBUF,
    kernel_cfg: AllExpertMXKernelConfig,
    expert_affinities_masked: nl.NkiTensor,
    output_sb: nl.NkiTensor,
    output_hbm: nl.NkiTensor,
    expert_idx: int,
    is_first_expert: bool,
    is_last_expert: bool,
    sharding_strategy: MoELNCShardingStrategy = MoELNCShardingStrategy.SHARD_I,
    T_offset: int = 0,
    token_position_to_id_T: nl.NkiTensor = None,
    input_dequant_scale_sb: nl.NkiTensor = None,
    output_t_offset: int = 0,
    is_software_quant: bool = False,
    T_physical: int = None,
    down_in_scale_sb: nl.NkiTensor = None,
    name_base: str | None = None,
    deferred_out_fp8: nl.NkiTensor = None,
    scatter_per_h: bool = False,
) -> nl.NkiTensor:
    """
    Compute expert MLP for one block of input.

    Args:
        input_quant (nl.NkiTensor): Quantized input tensor.
        input_scale (nl.NkiTensor): Input scale tensor.
        weights (ExpertWeightsSBUF): Expert weights, scales, and biases in SBUF.
        kernel_cfg (AllExpertMXKernelConfig): Kernel config parameters.
        expert_affinities_masked (nl.NkiTensor): Masked expert affinities.
        output_sb (nl.NkiTensor): Output tensor in SBUF.
        output_hbm (nl.NkiTensor): Output tensor in HBM.
        expert_idx (int): Expert index.
        is_first_expert (bool): Whether the current expert is the first expert.
        is_last_expert (bool): Whether the current expert is the last expert.
        sharding_strategy (MoELNCShardingStrategy): LNC sharding strategy.
        T_offset (int): Offset for T dimension in HBM output.
        token_position_to_id_T (nl.NkiTensor): Token position to ID mapping for blockwise DMA.
        input_dequant_scale_sb (nl.NkiTensor): Optional input dequantization scales for ROW_MX mode.
        is_software_quant (bool): When True, weight scales are 2D [128, F] dummy tiles indexed
            as [:, :slice] instead of the normal 3D [:, tile_idx, slice].
    Returns:
        output_sb: Output tensor in SBUF.
    """

    is_row_quant = kernel_cfg.is_row_quant
    is_static_mx = kernel_cfg.is_static_quant

    # Per-call op-name scope. In the DLoC/blockwise path this is invoked once per block, with all
    # blocks sharing the same expert_idx, so keying per-call names on e{expert_idx} alone collides
    # across blocks. Callers thread a block-unique tag via name_base (e.g. "e{expert_idx}_b{idx}");
    # when None (once-per-expert path) fall back to f"e{expert_idx}" to preserve the original names.
    _op_ns = name_base if name_base is not None else f"e{expert_idx}"

    # Step 1: Compute gate/up projection, projection clamping, activation function, and QMX
    act_quant_sb, act_scale_sb = gate_up_projection_mx(
        input_quant_sb=input_quant,
        input_scale_sb=input_scale,
        gate_weight_sb=weights.gate_weight_sb,
        up_weight_sb=weights.up_weight_sb,
        gate_weight_scale_sb=weights.gate_weight_scale_sb,
        up_weight_scale_sb=weights.up_weight_scale_sb,
        gate_bias_sb=weights.gate_bias_sb,
        up_bias_sb=weights.up_bias_sb,
        gate_clamp_upper_limit=kernel_cfg.gate_clamp_upper_limit,
        gate_clamp_lower_limit=kernel_cfg.gate_clamp_lower_limit,
        up_clamp_upper_limit=kernel_cfg.up_clamp_upper_limit,
        up_clamp_lower_limit=kernel_cfg.up_clamp_lower_limit,
        hidden_act_fn=kernel_cfg.hidden_act_fn,
        activation_compute_dtype=kernel_cfg.activation_compute_dtype,
        gate_dequant_scale=weights.gate_dequant_scale_sb,
        up_dequant_scale=weights.up_dequant_scale_sb,
        input_dequant_scale=input_dequant_scale_sb if is_row_quant else None,
        is_software_quant=is_software_quant,
        name_base=_op_ns,
    )

    # Step 2 (ROW_MX only): row-quantize intermediate gate*up output for down projection
    if is_row_quant:
        # act_quant_sb is bf16 [TILE_I, n_I512_tiles, T, I_4] for ROW_MX
        TILE_I = act_quant_sb.shape[0]
        n_I512_tiles = act_quant_sb.shape[1]
        T_act = act_quant_sb.shape[2]
        I_4 = act_quant_sb.shape[3]

        # Permute [TILE_I, n_I512, T, I_4] → [TILE_I, T, n_I512 * I_4] for per-token quantization
        act_permuted = nl.ndarray((TILE_I, T_act, n_I512_tiles * I_4), dtype=act_quant_sb.dtype, buffer=nl.sbuf)
        for i_tile in nl.affine_range(n_I512_tiles):
            for i_q in nl.affine_range(I_4):
                col = i_tile * I_4 + i_q
                if col % 2 == 0:
                    nisa.activation(
                        dst=act_permuted[:, :T_act, col],
                        data=act_quant_sb[:, i_tile, :T_act, i_q],
                        op=nl.copy,
                        name=inst_name(f"row_mx_act_permute_act_{_op_ns}_i{i_tile}_q{i_q}"),
                    )
                else:
                    nisa.tensor_copy(
                        dst=act_permuted[:, :T_act, col],
                        src=act_quant_sb[:, i_tile, :T_act, i_q],
                        engine=nisa.vector_engine,
                        name=inst_name(f"row_mx_act_permute_copy_{_op_ns}_i{i_tile}_q{i_q}"),
                    )

        quantized_inter, inter_dequant_scale = row_quantization(
            act_permuted,
            output_dtype=nl.float8_e4m3fn,
        )
        # inter_dequant_scale: [TILE_I, T, 1]

        # Swizzle fp8 back to [TILE_I, n_I512, T, I_4] layout, then reinterpret as fp8_x4
        swizzled_fp8 = nl.ndarray((TILE_I, n_I512_tiles, T_act, I_4), dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        for i_tile in nl.affine_range(n_I512_tiles):
            for i_q in nl.affine_range(I_4):
                col = i_tile * I_4 + i_q
                if col % 2 == 0:
                    nisa.activation(
                        dst=swizzled_fp8[:, i_tile, :T_act, i_q],
                        data=quantized_inter[:, :T_act, col],
                        op=nl.copy,
                        name=inst_name(f"row_mx_swizzle_act_{_op_ns}_i{i_tile}_q{i_q}"),
                    )
                else:
                    nisa.tensor_copy(
                        dst=swizzled_fp8[:, i_tile, :T_act, i_q],
                        src=quantized_inter[:, :T_act, col],
                        engine=nisa.vector_engine,
                        name=inst_name(f"row_mx_swizzle_copy_{_op_ns}_i{i_tile}_q{i_q}"),
                    )

        # Flatten to 2D, view as uint32 (packs 4 fp8 → 1 uint32), then view as fp8_x4
        total_fp8 = n_I512_tiles * T_act * I_4
        total_x4 = n_I512_tiles * T_act
        swizzled_flat = swizzled_fp8.reshape((TILE_I, total_fp8))
        temp_quant = nl.ndarray((TILE_I, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=temp_quant.view(nl.uint32),
            src=swizzled_flat.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"row_mx_quant_x4_copy_{_op_ns}"),
        )
        act_quant_sb = temp_quant.reshape((TILE_I, n_I512_tiles, T_act))

        # SW quant: reuse the hoisted 2D dummy scale [128, F] instead of per-tile 3D scale
        act_scale_sb = weights.dummy_scale_tile_sb

    # Step 2 (STATIC_MX only): static-quantize intermediate with down_in_scale before down projection
    elif is_static_mx:
        # act_quant_sb is bf16 [TILE_I, n_I512_tiles, T, I_4] from gate_up_projection_mx
        TILE_I = act_quant_sb.shape[0]
        n_I512_tiles = act_quant_sb.shape[1]
        T_act = act_quant_sb.shape[2]
        I_4 = act_quant_sb.shape[3]

        # Flatten and apply static_quantization (divides by down_in_scale, clips to FP8 range)
        total_free = n_I512_tiles * T_act * I_4
        act_flat = act_quant_sb.reshape((TILE_I, total_free))
        quantized_flat, _ = static_quantization(act_flat, down_in_scale_sb)

        # Cast bf16 to fp8, then reinterpret as fp8_x4
        quantized_fp8 = nl.ndarray(quantized_flat.shape, dtype=nl.float8_e4m3fn, buffer=nl.sbuf)
        nisa.tensor_copy(dst=quantized_fp8, src=quantized_flat, name=inst_name(f"static_mx_inter_fp8_copy_{_op_ns}"))
        total_x4 = n_I512_tiles * T_act
        temp_quant = nl.ndarray((TILE_I, total_x4), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf)
        nisa.tensor_copy(
            dst=temp_quant.view(nl.uint32),
            src=quantized_fp8.view(nl.uint32),
            engine=nisa.vector_engine,
            name=inst_name(f"static_mx_inter_x4_copy_{_op_ns}"),
        )
        act_quant_sb = temp_quant.reshape((TILE_I, n_I512_tiles, T_act))

        # Dummy 127 MX scales
        act_scale_sb = weights.dummy_scale_tile_sb

    # Step 3: Compute down projection, expert affinity scaling, expert add, LNC reduction, and SB->HBM spill
    down_projection_mx(
        act_sb=act_quant_sb[...],
        act_scale_sb=act_scale_sb[...],
        weight_sb=weights.down_weight_sb,
        weight_scale_sb=weights.down_weight_scale_sb,
        bias_sb=weights.down_bias_sb,
        expert_affinities_masked_sb=expert_affinities_masked,
        expert_idx=expert_idx,
        out_sb=output_sb,
        out_hbm=output_hbm,
        expert_affinities_scaling_mode=kernel_cfg.expert_affinities_scaling_mode,
        activation_compute_dtype=kernel_cfg.activation_compute_dtype,
        is_first_expert=is_first_expert,
        is_last_expert=is_last_expert,
        sharding_strategy=sharding_strategy,
        T_offset=T_offset,
        token_position_to_id_T=token_position_to_id_T,
        down_dequant_scale=weights.down_dequant_scale_sb,
        down_input_dequant_scale=inter_dequant_scale if is_row_quant else None,
        output_t_offset=output_t_offset,
        is_software_quant=is_software_quant,
        T_physical=T_physical,
        name_base=_op_ns,
        deferred_out_fp8=deferred_out_fp8,
        scatter_per_h=scatter_per_h,
    )

    return output_sb


def _compute_block(
    input_tensors,
    kernel_cfg,
    dims,
    dynamism_cfg,
    output_local,
    weights,
    routed_token_indices,
    arange_4H,
    expert_idx,
    block_idx,
    is_dynamic_block,
    output_indices_hbm=None,
    is_first_expert=None,
    is_last_expert=None,
    precomputed_pos=None,
    precomputed_inputs=None,
    deferred_out_fp8=None,
    pregathered_rows=None,
    after_inputs_fn=None,
    gather_pos_ap=None,
    scatter_override=None,
    aff_src=None,
):
    """
    Compute expert MLP for a single block of tokens.

    Builds block index mapping, loads and quantizes hidden states, loads expert affinities, and computes the expert MLP.

    Args:
        input_tensors (AllExpertMXInputTensors): Tensor parameters.
        kernel_cfg (AllExpertMXKernelConfig): Scalar parameters.
        dims (AllExpertMXDimensions): Dimension parameters.
        dynamism_cfg (AllExpertMXDynamismConfig): Dynamism parameters.
        weights (ExpertWeightsSBUF): Expert weights, scales, and biases in SBUF.
        routed_token_indices (nl.NkiTensor): Token indices from nonzero_with_count.
            - Static blocks: [pmax, T+1] in SBUF, with count in final element
            - Dynamic blocks: [n_dynamic_blocks, block_size] in HBM
        arange_4H (nl.NkiTensor): [1, 4], Arange vector for 4_H broadcast.
        expert_idx (int): Index of the current expert.
        block_idx: Block index. Static: int literal. Dynamic: [1, 1] SBUF tensor.
        is_dynamic_block (bool): Whether this is a dynamic block (affects indexing pattern).
        is_first_expert (Optional[bool]): Whether it is the first expert, affect accumulation behaviour,
            computed by is_first_expert=(expert_idx == 0) if not specified
        is_last_expert (Optional[bool]): Whether it is the last expert, affect accumulation behaviour,
            computed by is_last_expert=(expert_idx == dims.E_L - 1) if not specified
        precomputed_pos (Optional[tuple]): (token_position_to_id_4_H_T_sb, token_position_to_id_T_sb)
            already built by _get_block_token_position_to_id; skips building them here.

    Returns:
        None. Results are accumulated into input_tensors.output via _compute_expert_mlp.
    """
    if is_first_expert == None:
        is_first_expert = expert_idx == 0
    if is_last_expert == None:
        is_last_expert = expert_idx == dims.E_L - 1

    # Per-block DMA-name discriminator. block_idx is a runtime tensor for dynamic blocks (the loop
    # body is traced once per expert), so use a constant "dyn" tag there; static blocks carry their
    # compile-time int index. Combined with expert_idx this stays unique across the per-expert /
    # per-block DLoC iterations inside one layer scope.
    _block_tag = f"e{expert_idx}_bdyn" if is_dynamic_block else f"e{expert_idx}_b{block_idx}"

    if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED:
        # Build token_position_to_id vectors for load/spill for this block
        if precomputed_pos is not None:
            token_position_to_id_4_H_T_sb, token_position_to_id_T_sb = precomputed_pos
        else:
            token_position_to_id_4_H_T_sb, token_position_to_id_T_sb = _get_block_token_position_to_id(
                dynamism_cfg=dynamism_cfg,
                routed_token_indices=routed_token_indices,
                arange_4H=arange_4H,
                block_idx=block_idx,
                is_dynamic_block=is_dynamic_block,
                name_tag=_block_tag,
                skip_4h=(
                    _os.environ.get("VLLM_NEURON_MEGA_MOE_NO_DEAD_4H") == "1"
                    and _dtype_size(input_tensors.hidden_input.dtype) == 1
                ),
            )

        if precomputed_inputs is not None:
            # MOE_DYN_PIPELINE: (input_quant_sb, input_scale_sb, expert_affinities_masked_sb) already in SBUF
            input_quant_sb, input_scale_sb, expert_affinities_masked_sb = precomputed_inputs
        # Load hidden states for this block. A 1-byte (fp8) hidden_input means the input is ALREADY
        # MX-quantized with the scale packed alongside it as [T, H_pack] (prequant DLoC path):
        # gather+transpose the packed fp8 rows and skip quantize_mx. A 2-byte (bf16) hidden_input
        # is unquantized: gather bf16 and quantize per block. The prequant adapter uses the per-row
        # (non-4_H-broadcast) index vector.
        elif _dtype_size(input_tensors.hidden_input.dtype) == 1:
            input_quant_sb, input_scale_sb = _layout_adapter_prequant_mx_hbm(
                input_tensors=input_tensors,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                input_indices_T_sb=token_position_to_id_T_sb,
                name_tag=_block_tag,
                pregathered=pregathered_rows,
                gather_pos_ap=gather_pos_ap,
                expand_engine=(
                    (_MOE_DYN_EXPAND_ENGINE or None)
                    if is_dynamic_block
                    else (_MOE_S0_EXPAND_ENGINE or None)
                    if (block_idx == 0 and pregathered_rows is not None)
                    else None
                ),
            )
        else:
            # Load + quantize hidden states for this block
            input_quant_sb, input_scale_sb = _layout_adapter_qmx_hbm(
                input=input_tensors.hidden_input,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                input_indices_T_sb=token_position_to_id_4_H_T_sb,
                name_tag=_block_tag,
            )

        # Load expert affinities for this block
        if precomputed_inputs is None:
            expert_affinities_masked_sb = _load_block_expert_affinities(
                input_tensors=input_tensors,
                dims=dims,
                dynamism_cfg=dynamism_cfg,
                token_position_to_id_T_sb=token_position_to_id_T_sb,
                expert_idx=expert_idx,
                name_tag=_block_tag,
                src=aff_src,
            )

    else:
        # Build token_position_to_id vector for load for this block
        token_position_to_id_T_sb = _get_block_token_position_to_id_a2av(
            dynamism_cfg=dynamism_cfg,
            routed_token_indices=routed_token_indices,
            block_idx=block_idx,
            is_dynamic_block=is_dynamic_block,
            name_tag=_block_tag,
        )

        # Load and transpose pre-quantized hidden states for this block
        input_quant_sb, input_scale_sb, expert_affinities_masked_sb = _layout_adapter_a2av_hbm(
            input_tensors=input_tensors,
            kernel_cfg=kernel_cfg,
            dims=dims,
            dynamism_cfg=dynamism_cfg,
            input_indices_T_sb=token_position_to_id_T_sb,
            expert_idx=expert_idx,
            name_tag=_block_tag,
        )

        # Load output indices when output layout must be packed
        if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.PACK_OUTPUT_ROWS:
            spill_indices_sb = nl.ndarray(
                (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles), dtype=nl.int32, buffer=nl.sbuf
            )
            # Initialize to -1 so that unrouted tokens get skipped when spilling expert MLP output
            nisa.memset(spill_indices_sb, -1, name=inst_name(f"block_spill_indices_memset_{_block_tag}"))
            for tile_T_idx in range(dynamism_cfg.blk_n_T_tiles):
                nisa.dma_copy(
                    src=output_indices_hbm.ap(
                        pattern=[[1, dynamism_cfg.blk_tile_T], [1, 1]],
                        offset=0,
                        vector_offset=token_position_to_id_T_sb.ap(
                            pattern=[[dynamism_cfg.blk_n_T_tiles, dynamism_cfg.blk_tile_T], [1, 1]],
                            offset=tile_T_idx,
                        ),
                        indirect_dim=0,
                    ),
                    dst=spill_indices_sb[:, tile_T_idx : tile_T_idx + 1],
                    # When a token is not routed to a given expert, vector_offset[token] = -1 and we skip DMA
                    oob_mode=nisa.oob_mode.skip,
                    dge_mode=nisa.dge_mode.swdge,
                    name=dma_name(f"block_spill_indices_load_{_block_tag}_t{tile_T_idx}"),
                )
            token_position_to_id_T_sb = spill_indices_sb

    if after_inputs_fn is not None:
        # MOE_DYN_PIPE3: next block's row prefetch, in program order right after this block's input transposes
        after_inputs_fn()

    # Allocate SBUF result buffer for MLP(block)
    H_pad = 0 if dynamism_cfg.all_to_all_v_strategy == MoEAllToAllVStrategy.DISABLED else BF16_PER_INT32
    output_shape = (dynamism_cfg.blk_tile_T, dynamism_cfg.blk_n_T_tiles, dims.H + H_pad)
    output_sb = nl.ndarray(output_shape, dtype=kernel_cfg.activation_compute_dtype, buffer=nl.sbuf)
    # Zero output buffer to prevent uninitialized SBUF memory from leaking to HBM
    # for unrouted token positions via the indirect DMA scatter (oob_mode.skip does
    # not fully suppress writes when the source is a sub-tensor view).
    nisa.memset(output_sb, 0, engine=nisa.vector_engine, name=inst_name(f"block_output_memset_{_block_tag}"))

    # Compute expert MLP for this block
    _compute_expert_mlp(
        input_quant=input_quant_sb,
        input_scale=input_scale_sb,
        weights=weights,
        kernel_cfg=kernel_cfg,
        expert_affinities_masked=expert_affinities_masked_sb,
        output_sb=output_sb,
        output_hbm=(
            scatter_override[0]
            if scatter_override is not None
            else (input_tensors.output if (not kernel_cfg.output_in_sbuf) else None)
        ),
        expert_idx=expert_idx,
        is_first_expert=is_first_expert,
        is_last_expert=is_last_expert,
        sharding_strategy=dims.sharding_strategy,
        token_position_to_id_T=scatter_override[1] if scatter_override is not None else token_position_to_id_T_sb,
        name_base=_block_tag,
        deferred_out_fp8=deferred_out_fp8,
        scatter_per_h=(_static_scatter_per_h(block_idx) or False) if not is_dynamic_block else True,
    )


def _static_scatter_per_h(block_idx):
    """MOE_STATIC_SCATTER_PER_H (r18_K): "static[:<h order>]" if static block `block_idx` scatters per H tile, else None.

    Knob syntax: "all" or "+"-separated items "b<idx>[:<order>][@odd|@even]", e.g. "b0:120" = block 0, per-H scatters emitted
    after the block's last eviction in H-tile order 1, 2, 0 (indirect scatters into one tensor are WAW-chained in program
    order, so the emission order must follow the frozen eviction order); if <order> contains ".", it separates scatter groups
    and adjacent H tiles inside a group share one scatter (e.g. "12.0": tiles 1+2 in one DMA, then tile 0); "@odd" / "@even" restricts the item to
    odd / even layers (layer from the DMA name scope "L<i>_"). Without ":<order>" each scatter follows its eviction."""
    _m = _re.match(r"L(\d+)_", get_dma_name_scope() or "")
    _layer = int(_m.group(1)) if _m else None
    for _item in _MOE_STATIC_SCATTER_PER_H.split("+"):
        _item, _, _par = _item.strip().partition("@")
        if _par and (_layer is None or _layer % 2 != (1 if _par == "odd" else 0)):
            continue
        _b, _, _order = _item.partition(":")
        if _b == "all" or _b == f"b{block_idx}":
            return "static" + (":" + _order if _order else "")
    return None


def _static_mx_needs_shard_t(
    T: int, H: int, E_L: int, I: int, weight_dtype: "nki.dtype", input_dtype: "nki.dtype"
) -> bool:
    """Check if STATIC_MX all-expert bf16 input exceeds SBUF capacity with SHARD_I.

    STATIC_MX keeps bf16 input in SBUF for per-expert quantization. When T is large,
    the bf16 footprint (input + swizzled copy) may exceed SBUF capacity alongside
    weights and output. Returns True if SHARD_T is needed to halve T_local.

    Args:
        T: Total number of tokens (padded to multiple of 4).
        H: Hidden dimension size.
        E_L: Number of local experts.
        I: Intermediate dimension size.
        weight_dtype: Expert weight dtype (e.g., nl.float8_e4m3fn_x4).
        input_dtype: Input/activation dtype (e.g., nl.bfloat16).

    Returns:
        True if the estimated SBUF footprint exceeds capacity and SHARD_T is needed.
    """
    pmax = nl.tile_size.pmax
    H_free = H // pmax
    input_bytes = _dtype_size(input_dtype)
    # STATIC_MX requires trn3 (MX matmul engine), so use trn3 capacity
    sbuf_capacity = _SBUF_USABLE_PER_PARTITION["trn3"]

    # Weight footprint (same as _get_tile_size)
    n_I512 = div_ceil(I, 512)
    n_I512_local = div_ceil(n_I512, 2)  # LNC-2 sharding
    weight_bytes = _dtype_size(weight_dtype)
    weight_per_part = n_I512_local * H * weight_bytes + n_I512_local * H

    # bf16 input + swizzled copy (both live simultaneously during static_quantization)
    _NUM_CONCURRENT_INPUT_BUFFERS = 2
    input_per_part = T * H_free * input_bytes * _NUM_CONCURRENT_INPUT_BUFFERS

    # Affinities (float32) + output accumulator
    n_T128 = div_ceil(T, pmax)
    affinities_per_part = n_T128 * E_L * _dtype_size(nl.float32)
    output_per_part = n_T128 * H * input_bytes

    total_required_mem = weight_per_part + input_per_part + affinities_per_part + output_per_part
    return total_required_mem > sbuf_capacity
