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

"""MXFP8 blockwise dropless MoE forward body (shard-on-block), called by ``blockwise_mm_forward_mxfp8``.

Each LNC core runs the gate/up GEMMs, activation, affinity fold and down GEMM for the blocks it owns and stores
the layer output plus the gate/up checkpoint the MXFP8 MoE backward reads.
"""

from dataclasses import dataclass
from typing import Any, Optional

import nki.isa as nisa
import nki.language as nl

from ....core.utils.allocator import SbufManager, sizeinbytes
from ....core.utils.kernel_assert import kernel_assert
from ....core.utils.kernel_helpers import SBUF_QUADRANT_SIZE, apply_activation, div_ceil, get_program_sharding_info
from ....core.utils.stream_shuffle_broadcast import stream_shuffle_broadcast
from ...matmul_mxfp8._matmul_mxfp8_generic_api import _make_feature_schedules, generic_matmul_mxfp8_api
from ...matmul_mxfp8.matmul_mxfp8_config import MatmulMxfp8KernelConfig
from ...mlp_mxfp8._common_utils import (
    L_TILE_K,
    MATMUL_TILE_K_PHYSICAL,
    MAX_TILES_IN_LOAD_M,
    TILE_M,
    TILE_N,
    _allocate_spill_buffer,
    _build_matmul_params,
    _compute_load_tile_shape,
    apply_activation_clamp,
    build_tile_sizes,
    hbm_dma_transpose,
)
from ...moe.bwd.bwmm_bwd_dropless import _generate_dynamic_offsets
from ...moe.bwd.moe_bwd_parameters import SkipMode
from ...mxfp_utils.mxfp8_utils._common_utils import create_and_set_active_sbm, get_active_sbm, with_active_sbm
from ...mxfp_utils.mxfp8_utils._dyn_blocks import LNC_CORES, BlockRef, resolve_blocks, run_with_dyn_blocks
from ...mxfp_utils.mxfp8_utils._quantize_mxfp8_utils import (
    INTERLEAVE_FACTOR,
    MX_PARTITION_SIZE,
    TILE_SIZE_GEMM_MOVING_MAX,
)
from ...mxfp_utils.mxfp8_utils.common_dataclasses import (
    QuantScheme,
    SwizzleMode,
    TensorDescriptor,
    TensorOrientation,
    _fold_fast_dma,
)
from .._config_helpers import same_weight_layout

# Reuse the backward's block-orchestration primitives verbatim — same indirect
# DMA / DGT / per-expert offset semantics, so fwd and bwd stay byte-compatible.
from ..bwd.bwmm_bwd_dropless_mxfp8 import (
    _gather_block_tokens,
    _load_bias_broadcast,
    _load_block_expert_at,
    _load_token_indices_at,
    _load_token_indices_dgt,
    _set_expert_offset_on_td,
)
from ..config_helpers import ExecutionMode
from .config import MXFP8MOEFwdConfig

# A block's output rows larger than this per partition go through an HBM scratch instead of
# SBUF: the scatter is deferred behind the next block's gathers, so two blocks' rows can be
# live at once next to the GEMM buffers.
_OUT_ROWS_SBUF_BYTES = 32 * 1024


# =====================================================================================
# Top-level dropless forward orchestration
# =====================================================================================


@with_active_sbm
def blockwise_mm_fwd_dropless_mxfp8(
    # --- Input TensorDescriptors (passed flat — no tensor-bearing dataclasses across
    #     traced function boundaries) ---
    hidden_states_td: TensorDescriptor,
    gate_up_weight_td: TensorDescriptor,
    down_weight_td: TensorDescriptor,
    token_position_to_id_td: Optional[TensorDescriptor],
    block_to_expert_td: Optional[TensorDescriptor],
    expert_affinities_masked_td: Optional[TensorDescriptor],
    # --- Derived dimensions (plain ints) ---
    T: int,
    H: int,
    I_TP: int,
    E: int,
    N: int,
    block_size: int,
    # --- Config and output buffers ---
    config: MXFP8MOEFwdConfig,
    output_hidden_states: nl.NkiTensor,
    output_slabs: Optional[nl.NkiTensor],
    gate_up_proj_act_checkpoint_T: Optional[nl.NkiTensor] = None,
    num_valid_tokens_td: Optional[TensorDescriptor] = None,
    token_offset_td: Optional[TensorDescriptor] = None,
    gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
    down_proj_bias: Optional[nl.NkiTensor] = None,
    block_configs: Optional[dict[int, MXFP8MOEFwdConfig]] = None,
):
    """MXFP8 forward pass implementation for blockwise dropless MoE (shard-on-block).

    Orchestrates the per-block FFN and emits the checkpoints the backward consumes.

    Dimensions:
        T: Tokens (rows of hidden_states).
        H: Hidden size.
        I_TP: Intermediate size of this tensor-parallel shard.
        E: Experts (1 in the dense execution modes).
        N: Block slots.
        B: Tokens per block (``block_size``).

    Args:
        hidden_states_td (TensorDescriptor): [T, H] BF16 input hidden states.
        gate_up_weight_td (TensorDescriptor): Gate/up weights in the 2D view selected by
            the descriptor orientation: BF16 F_BY_K [E*I_TP, 2*H] ([gate | up] along K),
            BF16 K_BY_F [E*H, 2*I_TP] ([gate | up] along F), or pre-quantized x4
            [E*2*H/4, I_TP] (K-by-F) with scales. Routed WRAPX K_BY_F BF16 is transposed
            here into an F_BY_K [E*I_TP, 2*H] copy; routed 1x32 K_BY_F BF16 is read as is.
        down_weight_td (TensorDescriptor): Down weights in the 2D view selected by the
            descriptor orientation: BF16 F_BY_K [E*H, I_TP], BF16 K_BY_F [E*I_TP, H], or
            pre-quantized x4 [E*I_TP/4, H] (K-by-F) with scales. Routed WRAPX K_BY_F BF16 is
            transposed here into an F_BY_K [E*H, I_TP] copy.
        token_position_to_id_td (Optional[TensorDescriptor]): [N*B] int32 token index map
            (pad id = -1 under skip_dma). Read on the routed path only; None in
            ExecutionMode.MLP.
        block_to_expert_td (Optional[TensorDescriptor]): [N, 1] int32 expert per block.
            Read on the routed path only; None in ExecutionMode.MLP.
        expert_affinities_masked_td (Optional[TensorDescriptor]): [T*E, 1] fp32 affinities.
            None in ExecutionMode.MLP.
        T, H, I_TP, E, N (int): derived dims.
        block_size (int): tokens per block (B).
        config (MXFP8MOEFwdConfig): kernel configuration.
        block_configs (Optional[dict[int, MXFP8MOEFwdConfig]]): rows -> config for a
            shortened last block of that many rows; other blocks run ``config``.
        output_hidden_states (nl.NkiTensor): [T, H] final layer output (shared_hbm),
            written by the cross-shard reduce on the routed path and by each core's
            direct block stores in the dense execution modes.
        output_slabs (Optional[nl.NkiTensor]): [num_shards, T, H] per-shard scratch slabs
            (shared_hbm); each core scatter-accumulates into its own slab, then
            the slabs are summed into output_hidden_states. None in the dense
            execution modes, where each core writes disjoint rows straight into
            output_hidden_states (no slabs, zero-init, or reduce).
        gate_up_proj_act_checkpoint_T (Optional[nl.NkiTensor]): [N, 2, B, I_TP]
            config.compute_dtype, token-major (I_TP contiguous, last axis);
            slot[block, 0] = clamped gate pre-activation, slot[block, 1] = clamped
            up, both after the bias. When None, the store is skipped.
        num_valid_tokens_td (TensorDescriptor, optional): (1,) int32 count of leading
            hidden_states rows that hold real tokens, driving the dynamic block loop.
            None keeps the loop static.
        token_offset_td (TensorDescriptor, optional): (1,) int32 row to start at. The
            schedule is then a fully static window of ``config.num_static_block``
            blocks (at most N) starting at the block holding this row, clamped to stay
            in range.
        gate_and_up_proj_bias (Optional[nl.NkiTensor]): [E, 2, I_TP] gate/up bias,
            added before the clamp, so the checkpoint includes it.
        down_proj_bias (Optional[nl.NkiTensor]): [E, H] down bias, scaled by the
            token's affinity like the down projection itself.

    Returns:
        None. Results are written into output_hidden_states (through output_slabs on the
        routed path) and, when given, gate_up_proj_act_checkpoint_T.

    Notes:
        - Built from the same training helpers as the dense MLP forward
          (``generic_matmul_mxfp8_api`` + ``TensorDescriptor``) and reuses the backward's
          MoE orchestration primitives (``_load_token_indices_dgt``,
          ``_set_expert_offset_on_td``, ``_gather_block_tokens``); the EA gather
          (``_gather_block_affinities``) mirrors the backward's.
        - Sharding is SHARD_ON_BLOCK: each of the ``num_shards`` cores processes the
          strided block subset ``range(shard_id, N, num_shards)`` end-to-end. The routed
          path accumulates into its own output slab ``output_slabs[shard_id]`` and the
          slabs are summed by ``_reduce_output_shards``; the dense path writes its
          disjoint rows straight into ``output_hidden_states``. An odd block count in the
          static or the dynamic region has its last block split along the token axis
          across the two cores.
        - Activations stay BF16; only weights are MXFP8. Mode: AFFINITY_ON_I, SiLU or Swish,
          E4M3, LNC2, SHARD_ON_BLOCK.
        - Enforced here: LNC2 (``num_shards == LNC_CORES``), weight quant_scheme ==
          ``config.quant_scheme``, per phase tile_m == 128 and tile_k == 512 with tile_n a
          multiple of MX_PARTITION_SIZE and <= TILE_SIZE_GEMM_MOVING_MAX, and B a multiple
          of tile_m. The wrapper validates the input shapes.
          TODO: Specify intended usage range (T, H, I_TP, E, N).

    Pseudocode:
        Per block (one expert, ``B`` tokens):

            hidden_block = gather(hidden_states, token_ids)             # [B, H]  (dense: contiguous rows)
            gate         = hidden_block @ W_gate[e].T                   # [B, I_TP]
            up           = hidden_block @ W_up[e].T                     # [B, I_TP]
            (add the gate/up bias, clamp gate/up, then checkpoint gate/up pre-activations)
            intermediate = act(gate) * up                              # [B, I_TP]  (SiLU or Swish)
            scaled       = intermediate * affinity[token, e]           # [B, I_TP]  (AFFINITY_ON_I; not in MLP)
            (store scaled to a private-HBM [B, I_TP] scratch, the down GEMM's LHS)
            out_block    = scaled @ W_down[e].T + affinity * b_down[e]  # [B, H]  (bias optional)
            scatter(output_slabs[shard_id], out_block, token_ids)       # routed, adds when top_k > 1;
                                                                        # dense stores rows directly
        output_hidden_states = sum(output_slabs)                        # routed only
    """
    if get_active_sbm() == None:
        create_and_set_active_sbm()
    sbm = get_active_sbm()
    sbm.open_scope(name="MXFP8 MOE FWD")

    B = block_size
    NUM_B_TILES = B // TILE_M

    # SHARD_ON_BLOCK: each core owns the strided block subset range(shard_id, N, LNC_CORES).
    _, num_shards, shard_id = get_program_sharding_info()
    kernel_assert(num_shards == LNC_CORES, f"MXFP8 MoE forward is LNC{LNC_CORES}-only, got {num_shards} cores")
    gate_up_weight_td, down_weight_td = _canonicalize_routed_bf16_weight_tds(
        gate_up_weight_td=gate_up_weight_td,
        down_weight_td=down_weight_td,
        H=H,
        I_TP=I_TP,
        E=E,
        num_shards=num_shards,
        shard_id=shard_id,
        single_expert_dense=config.execution_mode.is_dense,
    )

    # How the N blocks divide into a statically unrolled prefix and a runtime-length
    # tail. Without num_valid_tokens this is the whole range, i.e. a fully static loop.
    # An odd count in either region has its last block halved along the token axis,
    # which needs B/2 to stay TILE_M-aligned.
    # With a token offset the schedule is a static window of num_static_block blocks,
    # which the block loop shifts at runtime.
    schedule = resolve_blocks(
        # A dynamic tail with a token offset schedules the whole buffer, shifted at runtime.
        n_blocks=N if token_offset_td == None or num_valid_tokens_td != None else min(config.num_static_block, N),
        block_size=B,
        num_static_block=config.num_static_block,
        has_dynamic=num_valid_tokens_td != None,
    )

    # Fast DGT: load the unswizzled-BF16 operands via the direct 4D access pattern
    # (skips the vector_offset_pattern SBUF buffers). Routed blocks select the expert
    # through f_scalar_offset, an F-row offset the fast loader applies on dim 0
    # (_set_expert_offset_on_td). Enable it on both weight RHS TDs here; the per-block
    # activation LHS TDs get it at construction below.
    #
    # 1x32 PE swizzle: the wrapper already built both weight RHS TDs with config.quant_scheme
    # (_1x32 -> swizzle_mode=PE); the activation LHS TDs get it per block. Routed blocks
    # select the expert through f_scalar_offset, or k_scalar_offset for a K-by-F weight
    # (_set_expert_offset_on_td). The shared
    # matmul does not check LHS vs RHS schemes, so a direct call must not mix them.
    kernel_assert(
        gate_up_weight_td.quant_scheme == config.quant_scheme and down_weight_td.quant_scheme == config.quant_scheme,
        f"gate_up / down weight quant_scheme ({gate_up_weight_td.quant_scheme}, {down_weight_td.quant_scheme}) "
        f"must match config.quant_scheme {config.quant_scheme}",
    )
    fast_dma_transpose = config.fast_dma_transpose and config.quant_scheme != QuantScheme._1x32
    if fast_dma_transpose:
        gate_up_weight_td.swizzle_mode = _fold_fast_dma(gate_up_weight_td.swizzle_mode, True)
        down_weight_td.swizzle_mode = _fold_fast_dma(down_weight_td.swizzle_mode, True)

    # The dense modes (E=1, top_k=1) give each core a disjoint set of blocks that
    # map to disjoint contiguous output rows, so every row is written exactly once
    # across cores. Write straight into output_hidden_states and skip the per-shard
    # slab, its zero-init, and the cross-shard reduce — those are only needed for the
    # top_k>1 indirect scatter, where cores can touch the same token row and must be
    # summed. output_slabs is None in this path (see wrapper).
    if config.execution_mode.is_dense:
        output_shard = output_hidden_states
    else:
        output_shard = output_slabs[shard_id]

    # --- One-time setup (mirrors the bwd) -------------------------------------------------
    if config.execution_mode.is_dense:
        expert_idx_broadcast = None
        token_indices_bufs = None
    else:
        # S1: bulk-load block_to_expert into SBUF and broadcast across partitions.
        expert_idx_bufs = sbm.alloc_stack((1, N), dtype=nl.int32, buffer=nl.sbuf, align=SBUF_QUADRANT_SIZE)
        block_to_expert_row = block_to_expert_td.data.reshape((1, N))
        nisa.dma_copy(expert_idx_bufs[0, 0:N], block_to_expert_row[0, 0:N])

        expert_idx_broadcast = sbm.alloc_stack(
            (TILE_M, N), dtype=nl.int32, buffer=nl.sbuf, name="fwd_expert_idx_broadcast", align=SBUF_QUADRANT_SIZE
        )
        stream_shuffle_broadcast(src=expert_idx_bufs, dst=expert_idx_broadcast)

        # S2: double-buffered token-index slots; prefetch this shard's first whole
        # block. A half block loads its own compact index buffer, so it is excluded.
        token_indices_bufs = [None, None]
        if shard_id < schedule.static_whole:
            token_indices_bufs[0] = _load_token_indices_dgt(token_position_to_id_td.data, shard_id, B, NUM_B_TILES, sbm)

    # S3: zero-init this shard's output slab (RMW scatter writes into it). The
    # dense path overwrites every owned row directly in output_hidden_states,
    # so there is nothing to pre-zero and no cross-core visibility to barrier on.
    if not config.execution_mode.is_dense:
        _zero_init_output(output_shard, T, H, sbm)
        nisa.core_barrier(output_shard, (0, 1))

    # Weight reuse: carry each phase's quantized weight spill buffer across the block
    # loop so only the first block this core loads+quantizes the weights; later blocks
    # read the copy from HBM scratch. Correct only because the wrapper allows it only in
    # the dense modes, which assert E == 1. Resolved per phase (not once) because the
    # autotune cache can override a phase's spill_reload, and without spilling there is
    # no buffer to carry.
    gate_up_reuse_weights = config.reuse_spilled_weights and config.gate_up_config.spill_reload
    down_reuse_weights = config.reuse_spilled_weights and config.down_config.spill_reload

    # The dense dynamic region addresses the hidden LHS by a runtime ROW offset; the
    # runner rewrites this buffer once per iteration.
    row_offset_buf = None
    if schedule.n_dynamic > 0 and config.execution_mode.is_dense:
        row_offset_buf = sbm.alloc_stack((1, 1), dtype=nl.int32, name="fwd_dyn_row", align=SBUF_QUADRANT_SIZE)

    runner = _FwdBlockRunner(
        hidden_states_td=hidden_states_td,
        gate_up_weight_td=gate_up_weight_td,
        down_weight_td=down_weight_td,
        token_position_to_id_td=token_position_to_id_td,
        expert_affinities_masked_td=expert_affinities_masked_td,
        output_shard=output_shard,
        gate_up_proj_act_checkpoint_T=gate_up_proj_act_checkpoint_T,
        expert_idx_broadcast=expert_idx_broadcast,
        H=H,
        I_TP=I_TP,
        E=E,
        config=config,
        sbm=sbm,
        fast_dma_transpose=fast_dma_transpose,
        gate_up_reuse_weights=gate_up_reuse_weights,
        down_reuse_weights=down_reuse_weights,
        row_offset_buf=row_offset_buf,
        token_index_bufs=token_indices_bufs,
        gate_and_up_proj_bias=gate_and_up_proj_bias.reshape((E, 2 * I_TP))
        if gate_and_up_proj_bias is not None
        else None,
        down_proj_bias=down_proj_bias,
        block_configs=block_configs,
        # Routed only: the dense MLP wrappers pass no block_to_expert.
        block_to_expert=block_to_expert_td.data if block_to_expert_td != None else None,
    )
    run_with_dyn_blocks(
        schedule=schedule,
        num_valid_tokens=num_valid_tokens_td.data if num_valid_tokens_td != None else None,
        shard_id=shard_id,
        sbm=sbm,
        runner=runner,
        token_offset=token_offset_td.data if token_offset_td != None else None,
        n_buffer_blocks=N,
    )

    # Final reduce of the per-shard output slabs into the returned [T, H] output.
    # Skipped in the dense modes: each core already wrote its disjoint rows straight
    # into output_hidden_states, so there are no slabs to sum.
    if not config.execution_mode.is_dense:
        _reduce_output_shards(output_hidden_states, output_slabs, num_shards, shard_id, T, H, sbm)

    sbm.close_scope()


# =====================================================================================
# Per-block phase helpers — each owns one stage of the per-block FFN. They take and
# return plain nl.NkiTensor / TensorDescriptor (no tensor-bearing dataclasses across
# boundaries) so they compose inside the traced block loop.
# =====================================================================================


def _resolve_tiles_in_load(configured_load: Optional[int], tiles_in_block: int, fallback: int) -> int:
    """Resolve a config's TILES_IN_LOAD_* against the post-clamp block size.

    ``auto_generate_default`` derives TILES_IN_LOAD_* as a DGT-legal divisor of
    the (pre-clamp) TILES_IN_BLOCK_*, but the phase bodies clamp TILES_IN_BLOCK_*
    down to the real tile count. ``generic_matmul_mxfp8_api`` integer-divides the
    block extent by the load factor (see load_block.load_lhs_and_rhs), so the
    effective load must still divide the clamped block and not exceed it. Reduce
    to the largest divisor of the clamped block that is <= the configured load
    (already DGT-capped by auto-gen) so the result stays DGT-legal.

    ``fallback`` is used only when the config carries no value (auto-gen skipped).
    """
    load = configured_load if configured_load else fallback
    load = min(load, tiles_in_block)
    while load > 1 and tiles_in_block % load != 0:
        load -= 1
    return max(1, load)


def _resolve_phase_tiles(phase_config: MatmulMxfp8KernelConfig) -> dict:
    """Build the matmul ``tiles`` dict for one GEMM phase from its config.

    Uses the config's ``tile_m`` / ``tile_k`` / ``tile_n`` (populated by
    ``auto_generate_default`` — from the autotune cache on a hit, else the
    heuristic) when set, and falls back to the pinned defaults
    (``TILE_M`` / ``L_TILE_K`` / ``TILE_N``) when a field is None.

    Two invariants are enforced because the forward drives
    ``generic_matmul_mxfp8_api`` directly and so bypasses ``validate_shapes``:

      - ``tile_m`` must stay ``TILE_M`` (128): the M dimension partitions the
        matmul accumulator (pmax = 128) and the affinity-fold epilogue indexes the
        EA columns by ``TILE_M`` (``b_tile = m_off // TILE_M``).
      - physical K (``tile_k // INTERLEAVE_FACTOR``) must be a legal MX contraction
        (<= 128 and a multiple of ``MX_PARTITION_SIZE``); e.g. ``tile_k`` must not
        collapse to 384 -> physical K 96, which matmul_mx rejects. The spill
        buffers also size K by the module ``MATMUL_TILE_K_PHYSICAL`` constant, so
        ``tile_k`` must stay ``L_TILE_K`` (512 -> physical 128).

    ``tile_n`` is free: it only needs ``tile_n % MX_PARTITION_SIZE == 0`` and
    ``tile_n <= TILE_SIZE_GEMM_MOVING_MAX`` — a moving-dim tile may span multiple
    PSUM banks on gen4 (e.g. a tuned ``tile_n`` of 768).
    """
    tile_m = phase_config.tile_m if phase_config.tile_m else TILE_M
    l_tile_k = phase_config.tile_k if phase_config.tile_k else L_TILE_K
    tile_n = phase_config.tile_n if phase_config.tile_n else TILE_N

    kernel_assert(
        tile_m == TILE_M,
        f"moe fwd requires tile_m == {TILE_M} (got {tile_m})",
    )
    kernel_assert(
        l_tile_k == L_TILE_K,
        f"moe fwd requires tile_k == {L_TILE_K} so physical K stays a legal 128 (got {l_tile_k})",
    )
    kernel_assert(
        tile_n % MX_PARTITION_SIZE == 0 and tile_n <= TILE_SIZE_GEMM_MOVING_MAX,
        f"moe fwd tile_n ({tile_n}) must be a multiple of {MX_PARTITION_SIZE} and <= {TILE_SIZE_GEMM_MOVING_MAX}",
    )
    return build_tile_sizes(tile_m=tile_m, l_tile_k=l_tile_k, tile_n=tile_n)


def _gather_block_affinities(
    expert_affinities_masked: nl.NkiTensor,
    token_indices: nl.NkiTensor,
    expert_idx_broadcast: nl.NkiTensor,
    block_idx: int,
    B: int,
    E: int,
    skip_dma: SkipMode,
    sbm: SbufManager,
    block_tag: Optional[str] = None,
):
    """Step 7a — gather the per-token expert-affinity scalar for this block.

    Mirrors the AFFINITY_ON_I EA pre-load in the backward's Phase 1: build the
    flat address ``token_id * E + expert_idx`` via :func:`_generate_dynamic_offsets`,
    then indirect ``dma_copy`` (``vector_offset`` + ``oob_mode.skip``) from
    ``expert_affinities_masked [T*E, 1]`` into a per-b-tile [TILE_M, 1] fp32 tile.
    The forward only needs the gather (no EA-grad accumulation — that is bwd-only).

    Returns:
        nl.NkiTensor: [TILE_M, NUM_B_TILES] fp32 EA scalars, column b_tile holds the
        per-token affinities for that b-tile (broadcast-multiplied across I_TP later).

    ``block_tag`` replaces ``block_idx`` in buffer names (a dynamic body reads column 0).
    """
    NUM_B_TILES = div_ceil(B, TILE_M)
    tag = block_tag if block_tag is not None else f"{block_idx}"
    ea_tiles_all = sbm.alloc_stack(
        (TILE_M, NUM_B_TILES), dtype=nl.float32, name=f"fwd_ea_{tag}", align=SBUF_QUADRANT_SIZE
    )
    ea_expert_idx_tensor = expert_idx_broadcast[0:TILE_M, block_idx : block_idx + 1]

    # Per b_tile: build the flat address token_id*E + expert_idx, indirect-gather
    # the per-token affinity scalar. Mirrors the routed EA pre-load in the backward's
    # _compute_phase1_down_proj_output_grad_mxfp8; the forward needs only the gather.
    for b_tile in range(NUM_B_TILES):
        token_off = sbm.alloc_stack(
            (TILE_M, 1), dtype=nl.int32, name=f"fwd_ea_off_{tag}_{b_tile}", align=SBUF_QUADRANT_SIZE
        )
        addr_tmp = sbm.alloc_stack(
            (TILE_M, 1), dtype=nl.int32, name=f"fwd_ea_addr_{tag}_{b_tile}", align=SBUF_QUADRANT_SIZE
        )
        _generate_dynamic_offsets(
            token_indices,
            ea_expert_idx_tensor,
            token_off,
            addr_tmp,
            b_tile,
            skip_dma,
            E,
        )
        ea_dst = sbm.alloc_stack(
            (TILE_M, 1), dtype=nl.float32, name=f"fwd_ea_load_{tag}_{b_tile}", align=SBUF_QUADRANT_SIZE
        )
        if skip_dma.skip_token:
            nisa.memset(ea_dst, value=0.0)
        nisa.dma_copy(
            dst=ea_dst,
            src=expert_affinities_masked.ap(
                pattern=[[expert_affinities_masked.shape[1], TILE_M], [1, 1]],
                offset=0,
                vector_offset=token_off,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error,
        )
        nisa.tensor_copy(dst=ea_tiles_all[:, b_tile], src=ea_dst)
    return ea_tiles_all


def _load_block_affinities_contiguous(
    expert_affinities_masked: nl.NkiTensor,
    block_idx: int,
    B: int,
    sbm: SbufManager,
    full_block_size: Optional[int] = None,
    m_base: int = 0,
    block_scalar_offset: Optional[nl.NkiTensor] = None,
    block_tag: Optional[str] = None,
):
    """Load per-token affinities for the directly packed single expert.

    The epilogue multiplies SBUF activation tiles by these row scalars, so the
    affinities still need a direct HBM -> SBUF load even though token routing is
    already contiguous.

    Partial block (a block half shared with the other core, or a shortened last
    block): ``B`` is this call's token count, ``full_block_size`` is the full block
    size used to locate the block's rows, and ``m_base`` is the token offset of
    these rows within the block. The packed rows
    start at ``block_idx * full_block_size + m_base``. Defaults
    (``full_block_size=None`` -> B, ``m_base=0``) reproduce the whole-block load.

    ``block_scalar_offset`` (dynamic block loop) carries the block index as a runtime
    value instead of ``block_idx``; the read then goes through a block-major view whose
    dim-0 stride is one block. ``block_tag`` replaces ``block_idx`` in buffer names,
    which a once-traced dynamic body needs.
    """
    full_B = full_block_size if full_block_size is not None else B
    NUM_B_TILES = div_ceil(B, TILE_M)
    tag = block_tag if block_tag is not None else f"{block_idx}"
    ea_tiles_all = sbm.alloc_stack(
        (TILE_M, NUM_B_TILES), dtype=nl.float32, name=f"fwd_ea_direct_{tag}", align=SBUF_QUADRANT_SIZE
    )
    # E == 1 on this path, so [T*E, 1] is [T, 1] and T is a whole number of blocks
    # (the entry asserts T % block_size == 0).
    ea_blocks = expert_affinities_masked.reshape((expert_affinities_masked.shape[0] // full_B, full_B))
    block_offset = block_idx * full_B + m_base
    for b_tile_idx in range(NUM_B_TILES):
        b_off = b_tile_idx * TILE_M
        actual_b = min(TILE_M, B - b_off)
        nisa.dma_copy(
            dst=ea_tiles_all[0:actual_b, b_tile_idx : b_tile_idx + 1],
            src=ea_blocks.ap(
                pattern=[[1, actual_b], [1, 1]],
                offset=block_offset + b_off,
                scalar_offset=block_scalar_offset,
                indirect_dim=0,
            ),
        )
    return ea_tiles_all


# --- Checkpoint store ------------------------------------------------------------
# Block granularity (not per-tile) is deliberate and is the whole point of this
# layer: a per-(m_tile, n_tile) store writes only `tile_n` of each token row, so
# every row is an isolated `tile_n * dtype` island on an `I_TP * dtype` pitch and
# the DMA cannot coalesce past it (a 128x512 bf16 tile degenerated into 128 x 1KiB
# packets, ~62% of each packet's time being fixed per-packet overhead). Storing the
# full [B, I_TP] block instead makes consecutive token rows adjacent, so the whole
# region is one contiguous run and the engines emit max-size packets.


def _store_block_token_major(
    src_block: nl.NkiTensor,
    dst: nl.NkiTensor,
    dst_base: int,
    row_pitch: int,
    num_m_tiles: int,
    rows_per_tile: int,
    width: int,
    sbuf_step_p: int,
    src_tile_stride: int,
    dst_scalar_offset: Optional[nl.NkiTensor] = None,
):
    """Emit ONE DMA moving a whole [num_m_tiles * rows_per_tile, width] SBUF block
    into a token-major (row-pitch ``row_pitch``) HBM region starting at ``dst_base``.

    Shared single-DMA worker behind the scaled-intermediate and checkpoint stores;
    the two differ only in ``dst``/``dst_base``.

    Geometry. The gate/up/scaled block buffers are all [rows_per_tile,
    num_m_tiles * src_tile_stride]: an m_tile advances the FREE dim by
    ``src_tile_stride`` while the token rows within it sit across the 128
    partitions (partition stride ``sbuf_step_p``). So SBUF element (p, t, n) holds
    token ``t * rows_per_tile + p``, column n — which lands at HBM offset
    ``dst_base + (t * rows_per_tile + p) * row_pitch + n``. Both sides are
    therefore 3-D patterns over (p, t, n), which is what lets one instruction
    cover the block.

    When ``width == row_pitch`` (the block spans the full row) the destination
    strides tile the region exactly and the whole [rows, width] area is ONE
    contiguous run, so the DMA emits max-size packets. A narrower ``width`` still
    coalesces each row's ``width`` elements, just with a gap between rows.

    ``dst_scalar_offset`` (dynamic block loop) adds a runtime multiple of ``dst``'s
    dim-0 stride, so a block-major destination can be indexed at runtime. None
    reproduces the plain static address.
    """
    nisa.dma_copy(
        dst=dst.ap(
            pattern=[[row_pitch, rows_per_tile], [rows_per_tile * row_pitch, num_m_tiles], [1, width]],
            offset=dst_base,
            scalar_offset=dst_scalar_offset,
            indirect_dim=0,
        ),
        src=src_block.ap(
            pattern=[[sbuf_step_p, rows_per_tile], [src_tile_stride, num_m_tiles], [1, width]],
            offset=0,
        ),
        # A static store takes a static DMA: the default software DGE builds its descriptors on
        # GpSimd, which also runs the routed token gathers and scatters, and the hardware DGE
        # rejects this 3-D pattern at wide I_TP (NCC_IBIR098).
        **({"dge_mode": nisa.dge_mode.none} if dst_scalar_offset is None else {}),
    )


def _store_checkpoint_block(
    src_block: nl.NkiTensor,
    ckpt: nl.NkiTensor,
    block_idx: int,
    half: int,
    n_halves: int,
    m_off: int,
    n_off: int,
    num_m_tiles: int,
    rows_per_tile: int,
    width: int,
    I_TP: int,
    ckpt_B: int,
    sbuf_step_p: int,
    src_tile_stride: int,
    block_scalar_offset: Optional[nl.NkiTensor] = None,
):
    """Store one whole per-block gate or up accumulator token-major to ``ckpt``.

    ``src_block`` is the block-wide SBUF gate/up accumulator; ``num_m_tiles``/
    ``rows_per_tile``/``width`` describe the region of it to store, and
    ``sbuf_step_p``/``src_tile_stride`` its geometry (see
    :func:`_store_block_token_major`).

    ``ckpt`` is the token-major gate/up checkpoint [N, n_halves=2, ckpt_B, I_TP]
    (I_TP contiguous); ``half`` selects its gate(0)/up(1) plane.

    ``ckpt_B`` is the checkpoint slot's B-axis extent (the full block size) while
    ``m_off`` is this store's token offset within that slot — already including a
    partial block's ``m_base``, so a core's half writes its rows into the correct
    half of the shared slot. ``n_off`` is the I_TP-axis offset of this n_block.
    """
    block_base = (block_idx * n_halves * ckpt_B * I_TP) + (half * ckpt_B * I_TP)
    _store_block_token_major(
        src_block=src_block,
        dst=ckpt,
        dst_base=block_base + m_off * I_TP + n_off,
        row_pitch=I_TP,
        num_m_tiles=num_m_tiles,
        rows_per_tile=rows_per_tile,
        width=width,
        sbuf_step_p=sbuf_step_p,
        src_tile_stride=src_tile_stride,
        dst_scalar_offset=block_scalar_offset,
    )


def _gate_up_swiglu_affinity_block(
    hidden_block_td: TensorDescriptor,
    gate_up_weight_td: TensorDescriptor,
    ea_tiles_all: Optional[nl.NkiTensor],
    block_idx: int,
    expert_idx_broadcast: Optional[nl.NkiTensor],
    B: int,
    H: int,
    I_TP: int,
    E: int,
    gate_up_proj_act_checkpoint_T: Optional[nl.NkiTensor],
    config: MXFP8MOEFwdConfig,
    sbm: SbufManager,
    hidden_m_offset: int = 0,
    full_block_size: Optional[int] = None,
    m_base: int = 0,
    gate_wq_td: Optional[TensorDescriptor] = None,
    up_wq_td: Optional[TensorDescriptor] = None,
    reuse_weights: bool = False,
    block_scalar_offset: Optional[nl.NkiTensor] = None,
    block_tag: Optional[str] = None,
    lhs_m_scalar_offset: Optional[nl.NkiTensor] = None,
    gate_up_bias: Optional[nl.NkiTensor] = None,
):
    """Steps 4-8 — gate/up GEMMs, clamp+checkpoint, SwiGLU, affinity fold, checkpoint.

    Implements the dense forward compute inside the per-block loop with three substitutions:
      - LHS is ``hidden_block_td`` with ``lhs_m_offset=hidden_m_offset``. On the routed
        path and the static dense non-1x32 path the TD is this block's [B, H] rows and
        ``hidden_m_offset=0``. On the static dense 1x32 PE-swizzle path the TD is the full
        [T, H] hidden and ``hidden_m_offset`` is the block's row start (the 1x32 loader
        mishandles an offset slice-view, so the block is selected via the loader's
        f_offset instead). On the dense dynamic path the TD is also the full hidden,
        ``hidden_m_offset`` is the row offset within the block and
        ``lhs_m_scalar_offset`` adds the runtime block row start (see
        ``_FwdBlockRunner._contiguous_block_inputs``).
      - RHS is the per-expert ``gate_up_weight_td``. F_BY_K uses an
        [E*I_TP, 2*H] view and selects gate/up via ``rhs_k_offset`` 0/H;
        K_BY_F uses [E*H, 2*I_TP] and selects them via ``rhs_n_offset`` 0/I_TP.
      - Quantize the gathered hidden tile once (empty ``lhs_sbuf_td =
        TensorDescriptor(is_quantized=True)``) and reuse it across gate & up.

    Ordering (matches the golden + the bwd's checkpoint expectations):
      gate/up GEMM -> (bias) -> clamp via :func:`apply_activation_clamp`
      -> store clamped gate_pre & up to gate_up_proj_act_checkpoint_T[block, {0,1}]
      -> act(gate) (SiLU or Swish) -> * up -> * affinity (AFFINITY_ON_I)
      -> return the scaled intermediate (HBM [B, I_TP]) for the down GEMM.

    The gate/up checkpoint store is optional: when ``gate_up_proj_act_checkpoint_T``
    is None the store is skipped (the clamp and SwiGLU compute still run,
    since they feed the FFN).

    Partial block (a block half shared with the other core, or a shortened last
    block): ``B`` is the number of tokens this call actually computes, while
    ``full_block_size`` is the checkpoint slot's B-axis extent (the full block
    size). The compute (GEMMs,
    SwiGLU, EA fold, scaled_intermediate scratch) works on the ``B`` tokens with
    block-relative ``m_off``, but the checkpoint stores use ``full_block_size``
    as the row stride and ``m_off + m_base`` as the token offset, so these rows
    land at tokens [m_base : m_base + B] of the full slot. Defaults
    (``full_block_size=None`` -> B, ``m_base=0``) reproduce the whole-block
    behavior exactly.

    Args:
        full_block_size (int, optional): Checkpoint B-axis extent. None -> B (the
            whole block is this call's tokens, no split).
        m_base (int): Token offset of these rows within the full block (0 for a
            whole block; shard_id * B for a block shared by the two cores).
        gate_wq_td / up_wq_td (TensorDescriptor, optional): Quantized weight spill
            buffers from an earlier block. None = not yet populated: this call
            allocates them and the GEMMs load+quantize+spill as usual. Non-None =
            already in HBM scratch, fed straight in as the RHS (no load/quantize/spill).
        reuse_weights (bool): Carry the weight buffers across blocks. Set only when
            the phase spills and E == 1.
        gate_up_bias (nl.NkiTensor, optional): [TILE_M, 2*I_TP] broadcast block-expert
            bias ([gate | up]), added to the GEMM results before the clamp.

    Returns:
        tuple: (scaled_intermediate_td, gate_wq_td, up_wq_td) — the [B, I_TP]
        EA-scaled intermediate (down-projection LHS) plus the weight spill buffers
        for the next block to reuse (None when not reusing).
    """
    # Checkpoint B-axis stride: the full block size, which equals B for whole
    # blocks and stays the full size for a partial block so the two halves
    # reassemble into one contiguous [.., .., B_full] slot (see backward read).
    ckpt_B = full_block_size if full_block_size is not None else B
    # block_tag replaces block_idx under the dynamic loop, whose body is traced once.
    block_name = block_tag if block_tag is not None else f"{block_idx}"
    # Per-expert gate/up weight [E,I_TP,2,H] -> 2D [E*I_TP, 2*H] (F=I_TP, K=2*H); per channel
    # 2*H = [gate(H), up(H)], both contract H at rhs_k_offset 0 (gate)/H (up). Stride unchanged.
    if gate_up_weight_td.scales is None:
        gate_up_expert_stride_in_vs = (2 * I_TP * H) // MATMUL_TILE_K_PHYSICAL
        gate_up_scales_stride = None
        # Per-expert dim-0 rows: F = I_TP forward-natural, K = H for a 1x32 K-by-F weight.
        gate_up_effective_f_dim = I_TP if gate_up_weight_td.is_f_by_k else H
    else:
        # Pre-quantized gate/up is the forward-natural x4 layout [E, 2*H/4, I_TP]
        # (K-by-F, K=2*H the stored contraction = [gate(H), up(H)], F=I_TP). Per-expert
        # the x4 data has 2*H/4 rows on dim 0, so effective_f_dim (the per-expert dim-0
        # extent the load clamps to) is 2*H/4. The H-wide gate/up K-slice is applied on
        # top via effective_k_dim=H + rhs_k_offset=0/H (set on the TD at construction).
        gate_up_expert_stride_in_vs = gate_up_weight_td.data.shape[0] // E
        gate_up_scales_stride = gate_up_weight_td.scales.shape[0] // E
        gate_up_effective_f_dim = 2 * H // INTERLEAVE_FACTOR
    # Routed BF16: one per-expert offset on the shared weight (gate/up = a K-slice on dim-1 of a
    # forward-natural weight, an N-slice of a 1x32 K-by-F one).
    # Routed pre-quantized sets the offset per gate/up half below (each half needs its own
    # per-expert dim-0 K-window via effective_f_dim); the dense modes need no offset.
    if not config.execution_mode.is_dense and gate_up_weight_td.scales is None:
        _set_expert_offset_on_td(
            td=gate_up_weight_td,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            expert_stride=gate_up_expert_stride_in_vs,
            scales_stride=gate_up_scales_stride,
            effective_f_dim=gate_up_effective_f_dim,
            name_prefix=f"fwd_gate_up_{block_name}",
            sbm=sbm,
        )

    # Single source of truth for the activation/checkpoint buffer dtype, so we
    # can't accidentally allocate an activation buffer in the wrong precision.
    # (The matmul accumulators stay explicit nl.float32 — that is accumulation
    # precision, deliberately not the buffer dtype.)
    buffer_dtype = config.compute_dtype

    # Block-local buffer, used by one core only.
    scaled_intermediate = sbm.alloc(
        (B, I_TP),
        dtype=buffer_dtype,
        buffer=nl.private_hbm,
        name=f"fwd_scaled_intermediate_{block_name}",
    )

    clamp = config.clamp_limits
    # clamp_limits=None is normalized to a ClampLimits() with all-None fields in
    # config __post_init__, so test the fields, not the object. Matches the no-op
    # condition inside apply_activation_clamp.
    clamp_active = (
        clamp.non_linear_clamp_upper_limit is not None
        or clamp.non_linear_clamp_lower_limit is not None
        or clamp.linear_clamp_upper_limit is not None
        or clamp.linear_clamp_lower_limit is not None
    )

    # Tile sizes for the gate/up GEMM: M->B, N->I_TP (per gate/up half), K->H.
    # Take tile_m/tile_k/tile_n from the phase config (autotune cache or heuristic),
    # defaulting to the pinned TILE_M/L_TILE_K/TILE_N. tile_m/tile_k are held to
    # their defaults so physical K stays a legal 128 and the EA-fold M indexing
    # holds; only tile_n varies (see _resolve_phase_tiles). The real tile counts
    # come from the actual B/I_TP/H below.
    gate_up_cfg = config.gate_up_config
    gate_psum_copy_in_schedule, gate_lhs_loader_schedule, gate_rhs_loader_schedule = _make_feature_schedules(
        gate_up_cfg
    )
    up_psum_copy_in_schedule, up_lhs_loader_schedule, up_rhs_loader_schedule = _make_feature_schedules(gate_up_cfg)
    tiles = _resolve_phase_tiles(gate_up_cfg)
    tile_m = tiles['tile_m']
    tile_n = tiles['tile_n']
    l_tile_k = tiles['l_tile_k']

    NUM_M_TILES = div_ceil(B, tile_m)
    NUM_N_TILES = div_ceil(I_TP, tile_n)
    NUM_K_TILES = div_ceil(H, l_tile_k)
    TILES_IN_BLOCK_M = max(1, min(gate_up_cfg.TILES_IN_BLOCK_M, NUM_M_TILES))
    TILES_IN_BLOCK_N = max(1, min(gate_up_cfg.TILES_IN_BLOCK_N, NUM_N_TILES))
    TILES_IN_BLOCK_K = max(1, min(gate_up_cfg.TILES_IN_BLOCK_K, NUM_K_TILES))
    BLOCK_N = TILES_IN_BLOCK_N * tile_n

    # Load factors from the auto-generated config, reconciled with the clamped
    # blocks. Fall back to fixed defaults if auto-gen was skipped.
    TILES_IN_LOAD_M = _resolve_tiles_in_load(
        gate_up_cfg.TILES_IN_LOAD_M, TILES_IN_BLOCK_M, min(TILES_IN_BLOCK_M, MAX_TILES_IN_LOAD_M)
    )
    TILES_IN_LOAD_N = _resolve_tiles_in_load(gate_up_cfg.TILES_IN_LOAD_N, TILES_IN_BLOCK_N, 1)

    # Weight reuse: a non-None gate_wq_td means an earlier block already spilled the
    # quantized weights, so the RHS is the x4 spill buffer, not the BF16 tensor. That
    # changes the RHS load tile shape, so resolve it before building the bd.
    weights_cached = reuse_weights and gate_wq_td != None
    rhs_shape_td = gate_wq_td if weights_cached else gate_up_weight_td

    # Pre-quantized dense (E=1): the x4 weight [2*H/4, I_TP] holds the gate and up
    # halves contiguously on dim-0 (K = [gate(H) | up(H)]), and the halves were quantized/swizzled
    # independently offline, so slice them into two standalone K=H x4 weights. Each GEMM then reads
    # its own dim-0 window (rhs_k_offset=0) and the ordinary partial-last-tile num_k clamp handles a
    # non-512 H — the same path the standalone K-sweep matmul tests validate — so no K-slice read cap
    # is needed. Routed (E>1) keeps the shared weight + rhs_k_offset K-slice (rows are expert-folded).
    slice_gate_up = gate_up_weight_td.scales is not None and config.execution_mode.is_dense
    routed_prequant = gate_up_weight_td.scales is not None and not config.execution_mode.is_dense
    if slice_gate_up:
        half = gate_up_weight_td.data.shape[0] // 2
        half_scales = gate_up_weight_td.scales.shape[0] // 2
        gate_rhs_td = TensorDescriptor(
            data=gate_up_weight_td.data[nl.ds(0, half), :],
            scales=gate_up_weight_td.scales[nl.ds(0, half_scales), :],
            quant_scheme=gate_up_weight_td.quant_scheme,
            swizzle_mode=gate_up_weight_td.swizzle_mode,
        )
        up_rhs_td = TensorDescriptor(
            data=gate_up_weight_td.data[nl.ds(half, half), :],
            scales=gate_up_weight_td.scales[nl.ds(half_scales, half_scales), :],
            quant_scheme=gate_up_weight_td.quant_scheme,
            swizzle_mode=gate_up_weight_td.swizzle_mode,
        )
    elif routed_prequant:
        # Routed (E>1): experts are folded on dim-0, so the gate/up halves can't be sliced into
        # contiguous 2D tensors. Instead give each half its OWN descriptor over the shared weight
        # with a distinct per-expert K-window via effective_f_dim: gate reads the first H/4 x4
        # rows of the [2*H/4, I_TP] per-expert block (rhs_k_offset=0), up reads the second half
        # (rhs_k_offset=H, effective_f_dim=2*H/4 = the per-expert end). This lands the num_k clamp
        # on the gate/up split for non-512 H too, without a physical read cap. Each half gets its
        # own per-expert scalar_offset (same expert base) via _set_expert_offset_on_td.
        gate_rhs_td = TensorDescriptor(
            data=gate_up_weight_td.data,
            scales=gate_up_weight_td.scales,
            quant_scheme=gate_up_weight_td.quant_scheme,
            swizzle_mode=gate_up_weight_td.swizzle_mode,
        )
        up_rhs_td = TensorDescriptor(
            data=gate_up_weight_td.data,
            scales=gate_up_weight_td.scales,
            quant_scheme=gate_up_weight_td.quant_scheme,
            swizzle_mode=gate_up_weight_td.swizzle_mode,
        )
        _set_expert_offset_on_td(
            td=gate_rhs_td,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            expert_stride=gate_up_expert_stride_in_vs,
            scales_stride=gate_up_scales_stride,
            effective_f_dim=H // INTERLEAVE_FACTOR,
            name_prefix=f"fwd_gate_{block_name}",
            sbm=sbm,
        )
        _set_expert_offset_on_td(
            td=up_rhs_td,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            expert_stride=gate_up_expert_stride_in_vs,
            scales_stride=gate_up_scales_stride,
            effective_f_dim=2 * H // INTERLEAVE_FACTOR,
            name_prefix=f"fwd_up_{block_name}",
            sbm=sbm,
        )
    else:
        gate_rhs_td = gate_up_weight_td
        up_rhs_td = gate_up_weight_td
    # Raw BF16 K_BY_F stores [gate|up] on the free/N axis; pre-quantized x4 is
    # also physically K_BY_F but keeps [gate|up] on K, so distinguish it by the
    # absence of scales. On reuse each spill TD contains only one half.
    gate_up_bf16_k_by_f = gate_up_weight_td.scales is None and not gate_up_weight_td.is_f_by_k
    if gate_up_bf16_k_by_f:
        kernel_assert(
            gate_up_weight_td.logical_shape[1] == 2 * I_TP,
            f"K_BY_F gate_up weight logical F ({gate_up_weight_td.logical_shape[1]}) must be 2*I_TP ({2 * I_TP})",
        )
    up_rhs_n_offset = I_TP if (gate_up_bf16_k_by_f and not weights_cached) else 0
    up_rhs_k_offset = 0 if (gate_up_bf16_k_by_f or weights_cached or slice_gate_up) else H

    lhs_load_tile_shape = _compute_load_tile_shape(hidden_block_td, tiles, tile_m)
    rhs_load_tile_shape = _compute_load_tile_shape(rhs_shape_td, tiles, tile_n)
    bd = _build_matmul_params(
        TILES_IN_BLOCK_M,
        TILES_IN_BLOCK_N,
        TILES_IN_BLOCK_K,
        lhs_load_tile_shape=lhs_load_tile_shape,
        rhs_load_tile_shape=rhs_load_tile_shape,
        tiles=tiles,
    )

    NUM_M_BLOCKS = div_ceil(NUM_M_TILES, TILES_IN_BLOCK_M)
    NUM_N_BLOCKS = div_ceil(NUM_N_TILES, TILES_IN_BLOCK_N)
    NUM_K_BLOCKS = div_ceil(NUM_K_TILES, TILES_IN_BLOCK_K)

    # Spill/reload scratch for the dense-forward gate/up phase. Gate and up GEMMs
    # share ONE quantized-hidden LHS buffer (hiddenq_td) and each gets its own weight
    # RHS buffer. Only BF16 operands are spilled; the `is_quantized` guard skips
    # pre-quantized ones. data_buffer is private_hbm (LNC2 asserted on).
    #
    # The LHS buffer is always fresh per block (its F extent is sized by B, which a
    # partial block changes). The weight RHS buffers are sized only by H / I_TP and
    # the phase config, so under `reuse_weights` they are allocated on the first block
    # and carried in on later ones (weights_cached), skipping the load+quantize+spill.
    hiddenq_td = None
    if gate_up_cfg.spill_reload:
        data_buffer = nl.private_hbm
        if not hidden_block_td.is_quantized:
            hiddenq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_M_BLOCKS,
                block_f_logical=bd.BLOCK_M_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=hidden_block_td.quant_scheme,
            )
        if not gate_up_weight_td.is_quantized and not weights_cached:
            gate_wq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_N_BLOCKS,
                block_f_logical=bd.BLOCK_N_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=gate_up_weight_td.quant_scheme,
            )
            up_wq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_N_BLOCKS,
                block_f_logical=bd.BLOCK_N_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=gate_up_weight_td.quant_scheme,
            )

    for m_block_idx in nl.sequential_range(NUM_M_BLOCKS):
        m_block_start = m_block_idx * TILES_IN_BLOCK_M
        for n_block_idx in range(NUM_N_BLOCKS):
            n_block_start = n_block_idx * TILES_IN_BLOCK_N
            acc_cols = TILES_IN_BLOCK_M * BLOCK_N
            # With a single K block there is no cross-block accumulation into these
            # buffers — the one matmul reduces the whole K in fp32 PSUM and writes
            # once (initialize_accumulator is always True) — so they can be the bf16
            # buffer_dtype, halving their SBUF footprint. With NUM_K_BLOCKS > 1 they
            # hold the fp32 running sum across K blocks and must stay fp32.
            acc_dtype = buffer_dtype if NUM_K_BLOCKS == 1 else nl.float32
            gate_sbuf = sbm.alloc_stack(shape=(tile_m, acc_cols), dtype=acc_dtype, buffer=nl.sbuf)
            up_sbuf = sbm.alloc_stack(shape=(tile_m, acc_cols), dtype=acc_dtype, buffer=nl.sbuf)
            gate_output_td = TensorDescriptor(data=gate_sbuf)
            up_output_td = TensorDescriptor(data=up_sbuf)

            for k_block_idx in nl.sequential_range(NUM_K_BLOCKS):
                # Empty TD: the gate call quantizes hidden and fills it; the up
                # call reuses the same quantized hidden tile (gate/up share LHS).
                hidden_sbuf_td = TensorDescriptor(is_quantized=True)

                # Gate GEMM: hidden[B,H] @ W_gate -> [B,I_TP], gate half (first H of each 2*H
                # row) via rhs_k_offset=0. On reuse the RHS is the x4 spill buffer (rhsq_td=None).
                generic_matmul_mxfp8_api(
                    psum_copy_in_schedule=gate_psum_copy_in_schedule,
                    lhs_strided_copy_swizzle_1x32_schedule=gate_lhs_loader_schedule,
                    rhs_strided_copy_swizzle_1x32_schedule=gate_rhs_loader_schedule,
                    lhs_hbm_td=hidden_block_td,
                    rhs_hbm_td=gate_wq_td if weights_cached else gate_rhs_td,
                    bd=bd,
                    output_td=gate_output_td,
                    block_idx_m=(m_block_idx, m_block_idx + 1),
                    block_idx_n=(n_block_idx, n_block_idx + 1),
                    block_idx_k=(k_block_idx, k_block_idx + 1),
                    lhs_sbuf_td=hidden_sbuf_td,
                    lhs_m_offset=hidden_m_offset,
                    lhs_m_scalar_offset=lhs_m_scalar_offset,
                    rhs_n_offset=0,
                    rhs_k_offset=0,
                    TILES_IN_LOAD_M=TILES_IN_LOAD_M,
                    TILES_IN_LOAD_N=TILES_IN_LOAD_N,
                    TILES_IN_LOAD_K=gate_up_cfg.TILES_IN_LOAD_K,
                    lhs_matmul_tile_shape_physical=tiles['lhs_matmul_tile_physical'],
                    rhs_matmul_tile_shape_physical=tiles['rhs_matmul_tile_physical'],
                    lhs_load_tile_shape=lhs_load_tile_shape or tiles['lhs_load_tile'],
                    rhs_load_tile_shape=rhs_load_tile_shape or tiles['rhs_load_tile'],
                    lhs_quantize_tile_shape=tiles['lhs_quantize_tile'],
                    rhs_quantize_tile_shape=tiles['rhs_quantize_tile'],
                    spill_reload=gate_up_cfg.spill_reload,
                    lhsq_td=hiddenq_td,
                    rhsq_td=None if weights_cached else gate_wq_td,
                    use_scale_packing=gate_up_cfg.enable_scale_packing,
                    initialize_accumulator=(k_block_idx == 0),
                )

                # Up GEMM: reuses the quantized hidden. The offsets select the
                # free-axis half for BF16 K_BY_F or the K-axis half otherwise.
                generic_matmul_mxfp8_api(
                    psum_copy_in_schedule=up_psum_copy_in_schedule,
                    lhs_strided_copy_swizzle_1x32_schedule=up_lhs_loader_schedule,
                    rhs_strided_copy_swizzle_1x32_schedule=up_rhs_loader_schedule,
                    lhs_hbm_td=hidden_block_td,
                    rhs_hbm_td=up_wq_td if weights_cached else up_rhs_td,
                    bd=bd,
                    output_td=up_output_td,
                    block_idx_m=(m_block_idx, m_block_idx + 1),
                    block_idx_n=(n_block_idx, n_block_idx + 1),
                    block_idx_k=(k_block_idx, k_block_idx + 1),
                    lhs_sbuf_td=hidden_sbuf_td,
                    lhs_m_offset=hidden_m_offset,
                    lhs_m_scalar_offset=lhs_m_scalar_offset,
                    rhs_n_offset=up_rhs_n_offset,
                    rhs_k_offset=up_rhs_k_offset,
                    TILES_IN_LOAD_M=TILES_IN_LOAD_M,
                    TILES_IN_LOAD_N=TILES_IN_LOAD_N,
                    TILES_IN_LOAD_K=gate_up_cfg.TILES_IN_LOAD_K,
                    lhs_matmul_tile_shape_physical=tiles['lhs_matmul_tile_physical'],
                    rhs_matmul_tile_shape_physical=tiles['rhs_matmul_tile_physical'],
                    lhs_load_tile_shape=lhs_load_tile_shape or tiles['lhs_load_tile'],
                    rhs_load_tile_shape=rhs_load_tile_shape or tiles['rhs_load_tile'],
                    lhs_quantize_tile_shape=tiles['lhs_quantize_tile'],
                    rhs_quantize_tile_shape=tiles['rhs_quantize_tile'],
                    spill_reload=gate_up_cfg.spill_reload,
                    lhsq_td=hiddenq_td,
                    rhsq_td=None if weights_cached else up_wq_td,
                    use_scale_packing=gate_up_cfg.enable_scale_packing,
                    initialize_accumulator=(k_block_idx == 0),
                )

            # Epilogue. Compute stays per (m_tile, n_tile) — the clamp / SiLU /
            # affinity-fold ops are tile-shaped and their cost does not depend on
            # tiling — but every HBM STORE is hoisted out of both tile loops and
            # issued once for the whole [rows, BLOCK_N] block (see
            # _store_block_token_major for why: a per-tile store writes only tile_n
            # of each token row, so each row is an isolated island on an I_TP pitch
            # and the DMA cannot coalesce past it).
            #
            # The gate/up accumulators are already block-wide — gate_sbuf/up_sbuf are
            # [tile_m, TILES_IN_BLOCK_M * BLOCK_N] with m_tile at free-dim offset
            # m_tile_idx * BLOCK_N — so their checkpoint stores read them directly and
            # need no staging buffer at all. Only the SwiGLU result needs a new
            # block-wide buffer (`scaled_block`) so its rows are contiguous too; the
            # per-tile `scaled` result writes into a view of it instead of a private
            # tile, which costs no extra copy.
            sbuf_step_p = TILES_IN_BLOCK_M * BLOCK_N
            num_m_tiles_in_block = min(TILES_IN_BLOCK_M, div_ceil(B - m_block_start * tile_m, tile_m))
            num_n_tiles_in_block = min(TILES_IN_BLOCK_N, div_ceil(I_TP - n_block_start * tile_n, tile_n))

            # Rows/width this n_block actually covers. The single-DMA store walks the
            # m_tiles with one uniform stride, so every m_tile must hold the same row
            # count — true here because B is always a multiple of tile_m (block_size is
            # a multiple of 128 and tile_m is pinned to TILE_M=128; a core's half of a
            # block and a shortened last block are whole 128-row tiles too). A ragged last
            # m_tile would need the tail stored separately, so assert rather than
            # silently truncate.
            block_m_off = m_block_start * tile_m
            kernel_assert(
                B % tile_m == 0,
                f"moe fwd block-granular checkpoint store requires B ({B}) to be a multiple of tile_m ({tile_m})",
            )
            rows_per_tile = tile_m
            n_off = n_block_start * tile_n
            # The n_tiles sit at consecutive free-dim offsets k*tile_n, so even a short
            # last n_tile leaves the covered region contiguous and exactly block_width wide.
            block_width = min(BLOCK_N, I_TP - n_off)

            # Block-wide SwiGLU result, same [tile_m, TILES_IN_BLOCK_M * BLOCK_N]
            # geometry as the accumulators so one DMA covers it.
            #
            # buffer_dtype (bf16), NOT fp32: this buffer is block-sized, so in fp32 it
            # is as large as a whole gate/up accumulator (e.g. 8*1536*4 = 48 KiB per
            # partition) and a third co-resident 48 KiB buffer pushed the epilogue past
            # what the SBUF allocator could hold, spilling it to HBM — which cost far
            # more than the store coalescing saved. bf16 halves it and loses nothing:
            # its consumer (the scaled_intermediate down-GEMM LHS) is compute_dtype, so
            # an fp32 buffer would be rounded to bf16 by the store DMA anyway. The
            # SiLU/affinity math still runs in fp32 and only the result is narrowed.
            scaled_block = sbm.alloc_stack(
                shape=(tile_m, TILES_IN_BLOCK_M * BLOCK_N), dtype=buffer_dtype, buffer=nl.sbuf
            )

            for m_tile_idx in range(num_m_tiles_in_block):
                for n_tile_idx in range(num_n_tiles_in_block):
                    m_off = block_m_off + m_tile_idx * tile_m
                    i_off = (n_block_start + n_tile_idx) * tile_n
                    actual_m = min(tile_m, B - m_off)
                    actual_n = min(tile_n, I_TP - i_off)
                    sbuf_offset = m_tile_idx * BLOCK_N + n_tile_idx * tile_n

                    gate_tile = gate_sbuf.ap(pattern=[[sbuf_step_p, actual_m], [1, actual_n]], offset=sbuf_offset)
                    up_tile = up_sbuf.ap(pattern=[[sbuf_step_p, actual_m], [1, actual_n]], offset=sbuf_offset)

                    # Bias goes in place, before the clamp and the checkpoint store
                    # that reads these accumulator views.
                    if gate_up_bias is not None:
                        nisa.tensor_tensor(
                            dst=gate_tile,
                            data1=gate_tile,
                            data2=gate_up_bias[0:actual_m, nl.ds(i_off, actual_n)],
                            op=nl.add,
                        )
                        nisa.tensor_tensor(
                            dst=up_tile,
                            data1=up_tile,
                            data2=gate_up_bias[0:actual_m, nl.ds(I_TP + i_off, actual_n)],
                            op=nl.add,
                        )

                    # Clamp gate (non-linear) and up (linear) BEFORE checkpoint+SiLU,
                    # matching the golden + the backward's no-re-clamp assumption.
                    #
                    # Clamp is in-place, so when it is active it must write back into
                    # the accumulator view itself (not a private tile): the gate/up
                    # checkpoint store below reads the whole block straight out of
                    # gate_sbuf/up_sbuf, so a clamped copy parked elsewhere would not
                    # be seen by it. Clamping the view in place also needs no
                    # tensor_copy per tile. When clamp is inactive the accumulators
                    # are already what we want to store.
                    if clamp_active:
                        apply_activation_clamp(
                            gate_tile, clamp.non_linear_clamp_upper_limit, clamp.non_linear_clamp_lower_limit
                        )
                        apply_activation_clamp(up_tile, clamp.linear_clamp_upper_limit, clamp.linear_clamp_lower_limit)

                    # scaled = (act(gate) * ea) * up, fusing the affinity fold
                    # (AFFINITY_ON_I) into the up-multiply via one scalar_tensor_tensor.
                    # ea_col is the per-token EA scalar (per-partition [actual_m,1],
                    # broadcast over I_TP); b_tile index = which TILE_M block.
                    # Both write into views of the block-wide buffers.
                    gate_act = sbm.alloc_stack(shape=(actual_m, actual_n), dtype=nl.float32, buffer=nl.sbuf)
                    apply_activation(gate_act, gate_tile, config.activation_type)
                    scaled = scaled_block.ap(pattern=[[sbuf_step_p, actual_m], [1, actual_n]], offset=sbuf_offset)
                    if config.execution_mode == ExecutionMode.MLP:
                        nisa.tensor_tensor(dst=scaled, data1=gate_act, data2=up_tile, op=nl.multiply)
                    else:
                        b_tile = m_off // TILE_M
                        ea_col = ea_tiles_all[0:actual_m, b_tile : b_tile + 1]
                        nisa.scalar_tensor_tensor(
                            dst=scaled,
                            data=gate_act,
                            op0=nl.multiply,
                            operand0=ea_col,
                            op1=nl.multiply,
                            operand1=up_tile,
                        )

            # --- Block-granular stores (one DMA each, outside the tile loops) -------
            # Checkpoint the clamped gate pre-activation and up at
            # gate_up_proj_act_checkpoint_T[block_idx, {0,1}], token-major
            # [N, 2, ckpt_B, I_TP]. Skipped when the checkpoint is disabled (None).
            #
            # Store order: the gate/up checkpoints go first because they read the
            # accumulators, which are dead after this point, whereas scaled_block is
            # still being read by the scaled_intermediate store below. Issuing the
            # accumulator stores first therefore frees their SBUF earlier and shortens
            # the window in which all three block buffers are live.
            if gate_up_proj_act_checkpoint_T is not None:
                _store_checkpoint_block(
                    src_block=gate_sbuf,
                    ckpt=gate_up_proj_act_checkpoint_T,
                    block_idx=block_idx,
                    half=0,
                    n_halves=2,
                    m_off=block_m_off + m_base,
                    n_off=n_off,
                    num_m_tiles=num_m_tiles_in_block,
                    rows_per_tile=rows_per_tile,
                    width=block_width,
                    I_TP=I_TP,
                    ckpt_B=ckpt_B,
                    sbuf_step_p=sbuf_step_p,
                    src_tile_stride=BLOCK_N,
                    block_scalar_offset=block_scalar_offset,
                )
                _store_checkpoint_block(
                    src_block=up_sbuf,
                    ckpt=gate_up_proj_act_checkpoint_T,
                    block_idx=block_idx,
                    half=1,
                    n_halves=2,
                    m_off=block_m_off + m_base,
                    n_off=n_off,
                    num_m_tiles=num_m_tiles_in_block,
                    rows_per_tile=rows_per_tile,
                    width=block_width,
                    I_TP=I_TP,
                    ckpt_B=ckpt_B,
                    sbuf_step_p=sbuf_step_p,
                    src_tile_stride=BLOCK_N,
                    block_scalar_offset=block_scalar_offset,
                )

            # Scaled intermediate -> the down GEMM's LHS [B, I_TP] (row pitch I_TP).
            _store_block_token_major(
                src_block=scaled_block,
                dst=scaled_intermediate,
                dst_base=block_m_off * I_TP + n_off,
                row_pitch=I_TP,
                num_m_tiles=num_m_tiles_in_block,
                rows_per_tile=rows_per_tile,
                width=block_width,
                sbuf_step_p=sbuf_step_p,
                src_tile_stride=BLOCK_N,
            )

    # Hand the weight buffers back for the next block to reuse (None unless reusing).
    return TensorDescriptor(data=scaled_intermediate), gate_wq_td, up_wq_td


def _down_projection_block(
    scaled_intermediate_td: TensorDescriptor,
    down_weight_td: TensorDescriptor,
    block_idx: int,
    expert_idx_broadcast: Optional[nl.NkiTensor],
    B: int,
    H: int,
    I_TP: int,
    E: int,
    config: MXFP8MOEFwdConfig,
    sbm: SbufManager,
    direct_output_shard: Optional[nl.NkiTensor] = None,
    full_block_size: Optional[int] = None,
    m_base: int = 0,
    downq_td: Optional[TensorDescriptor] = None,
    reuse_weights: bool = False,
    block_scalar_offset: Optional[nl.NkiTensor] = None,
    block_tag: Optional[str] = None,
    down_bias: Optional[nl.NkiTensor] = None,
    ea_tiles_all: Optional[nl.NkiTensor] = None,
):
    """Step 9 — down projection: out[B, H] = scaled_intermediate[B, I_TP] @ W_down[e].T.

    Routed blocks set a per-expert slice on ``down_weight_td`` via
    :func:`_set_expert_offset_on_td`. The expert stride is (I_TP*H)//MATMUL_TILE_K_PHYSICAL
    DGT vector units for legacy-DGT WRAPX BF16, H F-rows for 1x32 or fast-DGT F-by-K BF16,
    I_TP K-rows for 1x32 K-by-F BF16, and data.shape[0]//E rows (scales.shape[0]//E scale
    rows) for a pre-quantized weight. Then one :func:`generic_matmul_mxfp8_api` call per
    (M, N) block runs with the scaled intermediate as LHS (quantized on the fly) and the
    per-expert down weight as RHS.

    When ``direct_output_shard`` is provided (the dense path, where
    each block maps to a disjoint contiguous output-row range written exactly once),
    each result tile is DMA'd straight into ``direct_output_shard`` at row
    ``block_idx*full_B + m_base + m_off`` (``full_B`` = ``full_block_size`` or ``B``)
    and the function returns ``None`` for the block output. When it is ``None`` (the
    indirect scatter path), the result stays in SBUF as token rows ``[TILE_M,
    num_m_tiles, >= H]`` (B-tile t, partition p is token ``t * TILE_M + p``) and is
    returned for :func:`_scatter_output_block`, so the scatter reads it without an HBM
    round trip. When one accumulator holds the whole block it already has that layout
    and is returned as is; otherwise each result tile is copied into a rows buffer.
    Rows over _OUT_ROWS_SBUF_BYTES per partition go to a ``[B, H]`` HBM scratch instead.

    Partial block (a block half shared with the other core, or a shortened last
    block): ``B`` is this call's token count, ``full_block_size`` the full block size,
    ``m_base`` the offset of these rows within the block, so the two cores write
    disjoint contiguous row ranges (defaults reproduce the whole block).

    ``downq_td`` / ``reuse_weights`` mirror the gate/up phase: a non-None ``downq_td``
    is an earlier block's spilled down weight, fed straight in as the RHS. See
    :func:`_gate_up_swiglu_affinity_block` for the full contract.

    ``down_bias`` ([TILE_M, H] broadcast block-expert bias) is scaled by the per-token
    affinity in ``ea_tiles_all`` before it is added: the intermediate already carries
    the affinity (AFFINITY_ON_I), so ``aff * (x @ W + b) = (aff * x) @ W + aff * b``.

    Returns:
        tuple: (out_rows, downq_td) — the per-block output contribution as SBUF token
        rows (pre-scatter, or ``None`` under ``direct_output_shard``), plus the weight
        spill buffer for the next block to reuse (None when not reusing).
    """
    write_direct = direct_output_shard is not None
    # Direct-store row base: block_idx * full_block_size + m_base, so a partial
    # block lands at its own disjoint contiguous rows (full_B == B for whole
    # blocks and m_base == 0, reproducing the plain block store).
    full_B = full_block_size if full_block_size is not None else B
    block_name = block_tag if block_tag is not None else f"{block_idx}"
    # Forward-natural down weight is [E, H, I_TP] -> 2D [E*H, I_TP] (F-by-K,
    # F = H per expert, K = I_TP), so the down GEMM contracts over I_TP.
    if down_weight_td.scales is None:
        down_expert_stride_in_vs = (H * I_TP) // MATMUL_TILE_K_PHYSICAL
        down_scales_stride = None
        # Per-expert dim-0 rows: F = H forward-natural, K = I_TP for a 1x32 K-by-F weight.
        down_effective_f_dim = H if down_weight_td.is_f_by_k else I_TP
    else:
        # Pre-quantized down is the forward-natural x4 layout [E, I_TP/4, H]
        # (K-by-F, K=I_TP the contraction, F=H). Per-expert dim-0 extent is I_TP/4.
        down_expert_stride_in_vs = down_weight_td.data.shape[0] // E
        down_scales_stride = down_weight_td.scales.shape[0] // E
        down_effective_f_dim = I_TP // INTERLEAVE_FACTOR
    if not config.execution_mode.is_dense:
        _set_expert_offset_on_td(
            td=down_weight_td,
            expert_idx_broadcast=expert_idx_broadcast,
            block_idx=block_idx,
            expert_stride=down_expert_stride_in_vs,
            scales_stride=down_scales_stride,
            effective_f_dim=down_effective_f_dim,
            name_prefix=f"fwd_down_{block_name}",
            sbm=sbm,
        )

    buffer_dtype = config.compute_dtype

    # Down GEMM: scaled_intermediate[B, I_TP] @ W_down[I_TP, H] -> [B, H].
    # M->B, N->H, K->I_TP. Take tile_m/tile_k/tile_n from the phase config (autotune
    # cache or heuristic), defaulting to the pinned TILE_M/L_TILE_K/TILE_N; tile_m/
    # tile_k are held to their defaults so physical K stays a legal 128 even when
    # I_TP is not a multiple of 512 (see _resolve_phase_tiles).
    if not config.dma_transpose_enabled:
        scaled_intermediate_td.disable_dma_transpose = True
    down_cfg = config.down_config
    psum_copy_in_schedule, lhs_loader_schedule, rhs_loader_schedule = _make_feature_schedules(down_cfg)
    tiles = _resolve_phase_tiles(down_cfg)
    NUM_M_TILES = div_ceil(B, tiles['tile_m'])
    NUM_N_TILES = div_ceil(H, tiles['tile_n'])
    NUM_K_TILES = div_ceil(I_TP, tiles['l_tile_k'])
    TILES_IN_BLOCK_M = max(1, min(down_cfg.TILES_IN_BLOCK_M, NUM_M_TILES))
    TILES_IN_BLOCK_N = max(1, min(down_cfg.TILES_IN_BLOCK_N, NUM_N_TILES))
    TILES_IN_BLOCK_K = max(1, min(down_cfg.TILES_IN_BLOCK_K, NUM_K_TILES))

    # Load factors from the auto-generated config, reconciled with the clamped
    # blocks. Fall back to fixed defaults if auto-gen was skipped.
    TILES_IN_LOAD_M = _resolve_tiles_in_load(
        down_cfg.TILES_IN_LOAD_M, TILES_IN_BLOCK_M, min(TILES_IN_BLOCK_M, MAX_TILES_IN_LOAD_M)
    )
    TILES_IN_LOAD_N = _resolve_tiles_in_load(down_cfg.TILES_IN_LOAD_N, TILES_IN_BLOCK_N, 1)

    # See the gate/up phase: a carried-over downq_td makes the RHS an x4 spill buffer,
    # changing the RHS load tile shape, so resolve it before the bd.
    weights_cached = reuse_weights and downq_td != None

    lhs_load_tile_shape = _compute_load_tile_shape(scaled_intermediate_td, tiles, tiles['tile_m'])
    rhs_load_tile_shape = _compute_load_tile_shape(
        downq_td if weights_cached else down_weight_td, tiles, tiles['tile_n']
    )
    bd = _build_matmul_params(
        TILES_IN_BLOCK_M,
        TILES_IN_BLOCK_N,
        TILES_IN_BLOCK_K,
        lhs_load_tile_shape=lhs_load_tile_shape,
        rhs_load_tile_shape=rhs_load_tile_shape,
        tiles=tiles,
    )
    NUM_M_BLOCKS = div_ceil(NUM_M_TILES, TILES_IN_BLOCK_M)
    NUM_N_BLOCKS = div_ceil(NUM_N_TILES, TILES_IN_BLOCK_N)
    NUM_K_BLOCKS = div_ceil(NUM_K_TILES, TILES_IN_BLOCK_K)
    tile_m = tiles['tile_m']
    tile_n = tiles['tile_n']
    BLOCK_N = TILES_IN_BLOCK_N * tile_n
    # The scatter reads the block as SBUF token rows, unless they would take more than
    # _OUT_ROWS_SBUF_BYTES per partition; then they go through an HBM scratch. One
    # accumulator for the whole block ([p, m_tile * BLOCK_N + col], bf16 with a single K
    # block) already is the SBUF layout; otherwise each result tile is copied out.
    rows_in_sbuf = not write_direct and div_ceil(B, TILE_M) * H * sizeinbytes(buffer_dtype) <= _OUT_ROWS_SBUF_BYTES
    rows_in_place = rows_in_sbuf and NUM_M_BLOCKS == 1 and NUM_N_BLOCKS == 1 and NUM_K_BLOCKS == 1
    out_rows = None
    if rows_in_sbuf and not rows_in_place:
        out_rows = sbm.alloc_stack((TILE_M, div_ceil(B, TILE_M), H), dtype=buffer_dtype, buffer=nl.sbuf)
    elif not write_direct and not rows_in_sbuf:
        # Block-local buffer, used by one core only.
        out_rows = sbm.alloc((B, H), dtype=buffer_dtype, buffer=nl.private_hbm, name=f"fwd_out_block_{block_name}")

    # Spill/reload scratch for the down GEMM (mirrors dense-fwd Phase-2). The LHS
    # (scaled_intermediate) is always BF16, so intq_td is always allocated when
    # spilling; the RHS down-weight buffer is skipped when prequant. The LHS buffer
    # stays per-block (F extent sized by B); only the weight RHS buffer is carried.
    intq_td = None
    if down_cfg.spill_reload:
        data_buffer = nl.private_hbm
        intq_td = _allocate_spill_buffer(
            num_k_blocks=NUM_K_BLOCKS,
            num_f_blocks=NUM_M_BLOCKS,
            block_f_logical=bd.BLOCK_M_LOGICAL,
            tiles_in_block_k=TILES_IN_BLOCK_K,
            data_buffer=data_buffer,
            quant_scheme=scaled_intermediate_td.quant_scheme,
        )
        if not down_weight_td.is_quantized and not weights_cached:
            downq_td = _allocate_spill_buffer(
                num_k_blocks=NUM_K_BLOCKS,
                num_f_blocks=NUM_N_BLOCKS,
                block_f_logical=bd.BLOCK_N_LOGICAL,
                tiles_in_block_k=TILES_IN_BLOCK_K,
                data_buffer=data_buffer,
                quant_scheme=down_weight_td.quant_scheme,
            )

    if down_weight_td.scales is None and not down_weight_td.is_f_by_k:
        kernel_assert(
            down_weight_td.logical_shape[1] == H,
            f"K_BY_F down weight logical F ({down_weight_td.logical_shape[1]}) must be H ({H})",
        )

    # Drive M and N explicitly. The down weight TD is the full stacked-expert
    # [E*H, I_TP] view, so its logical N = E*H. We write each GEMM block into a
    # fixed-size SBUF accumulator (not directly to HBM): a direct HBM output_td
    # would make the API's store clamp against the weight's N_LOGICAL (=E*H) and
    # overrun the per-expert [B, H] output. The SBUF block then feeds the scatter as
    # token rows, clamped to the actual H. Mirrors the backward Phase-2.
    for idx_m in range(NUM_M_BLOCKS):
        for idx_n in range(NUM_N_BLOCKS):
            # bf16 accumulator for the single-K-block case, as in the gate/up phase
            # (see the acc_dtype comment there).
            acc_dtype = buffer_dtype if NUM_K_BLOCKS == 1 else nl.float32
            output_sbuf = sbm.alloc_stack(shape=(tile_m, TILES_IN_BLOCK_M * BLOCK_N), dtype=acc_dtype, buffer=nl.sbuf)
            output_sbuf_td = TensorDescriptor(data=output_sbuf)
            generic_matmul_mxfp8_api(
                psum_copy_in_schedule=psum_copy_in_schedule,
                lhs_strided_copy_swizzle_1x32_schedule=lhs_loader_schedule,
                rhs_strided_copy_swizzle_1x32_schedule=rhs_loader_schedule,
                lhs_hbm_td=scaled_intermediate_td,
                rhs_hbm_td=downq_td if weights_cached else down_weight_td,
                bd=bd,
                output_td=output_sbuf_td,
                block_idx_m=(idx_m, idx_m + 1),
                block_idx_n=(idx_n, idx_n + 1),
                lhs_m_offset=0,
                rhs_n_offset=0,
                TILES_IN_LOAD_M=TILES_IN_LOAD_M,
                TILES_IN_LOAD_N=TILES_IN_LOAD_N,
                TILES_IN_LOAD_K=down_cfg.TILES_IN_LOAD_K,
                lhs_matmul_tile_shape_physical=tiles['lhs_matmul_tile_physical'],
                rhs_matmul_tile_shape_physical=tiles['rhs_matmul_tile_physical'],
                lhs_load_tile_shape=lhs_load_tile_shape or tiles['lhs_load_tile'],
                rhs_load_tile_shape=rhs_load_tile_shape or tiles['rhs_load_tile'],
                lhs_quantize_tile_shape=tiles['lhs_quantize_tile'],
                rhs_quantize_tile_shape=tiles['rhs_quantize_tile'],
                spill_reload=down_cfg.spill_reload,
                lhsq_td=intq_td,
                rhsq_td=None if weights_cached else downq_td,
                use_scale_packing=down_cfg.enable_scale_packing,
            )

            # Store the SBUF accumulator block, clamped to the real per-block M (B)
            # and N (H) extents.
            sbuf_step_p = TILES_IN_BLOCK_M * BLOCK_N
            n_off_base = idx_n * BLOCK_N
            actual_n = min(BLOCK_N, H - n_off_base)
            num_m_tiles_in_block = min(TILES_IN_BLOCK_M, div_ceil(B - idx_m * TILES_IN_BLOCK_M * tile_m, tile_m))
            for m_tile_idx in range(num_m_tiles_in_block):
                m_off = (idx_m * TILES_IN_BLOCK_M + m_tile_idx) * tile_m
                actual_m = min(tile_m, B - m_off)
                if actual_m <= 0 or actual_n <= 0:
                    continue
                src_block = output_sbuf.ap(
                    pattern=[[sbuf_step_p, actual_m], [1, actual_n]], offset=m_tile_idx * BLOCK_N
                )
                if down_bias is not None:
                    b_tile = m_off // TILE_M
                    nisa.scalar_tensor_tensor(
                        dst=src_block,
                        data=down_bias[0:actual_m, nl.ds(n_off_base, actual_n)],
                        op0=nl.multiply,
                        operand0=ea_tiles_all[0:actual_m, b_tile : b_tile + 1],
                        op1=nl.add,
                        operand1=src_block,
                    )
                if write_direct:
                    # Dense path: block_idx maps to a disjoint contiguous
                    # output-row range written exactly once, so store straight from
                    # SBUF into the output slab — no per-block out_block round-trip.
                    # Addressed through a block-major view so the dynamic loop can
                    # supply the block index at runtime (T % full_B == 0 per the entry).
                    out_blocks = direct_output_shard.reshape((direct_output_shard.shape[0] // full_B, full_B * H))
                    row_off = block_idx * full_B + m_base + m_off
                    nisa.dma_copy(
                        dst=out_blocks.ap(
                            pattern=[[H, actual_m], [1, actual_n]],
                            offset=row_off * H + n_off_base,
                            scalar_offset=block_scalar_offset,
                            indirect_dim=0,
                        ),
                        src=src_block,
                    )
                elif rows_in_sbuf and not rows_in_place:
                    nisa.dma_copy(
                        dst=out_rows[0:actual_m, m_off // TILE_M, n_off_base : n_off_base + actual_n],
                        src=src_block,
                    )
                elif not rows_in_sbuf:
                    nisa.dma_copy(
                        dst=out_rows[m_off : m_off + actual_m, n_off_base : n_off_base + actual_n],
                        src=src_block,
                    )
    if rows_in_place:
        out_rows = output_sbuf.reshape((tile_m, TILES_IN_BLOCK_M, BLOCK_N))
    return out_rows, downq_td


def _scatter_output_block(
    out_rows: nl.NkiTensor,
    output_shard: nl.NkiTensor,
    token_indices: nl.NkiTensor,
    B: int,
    H: int,
    skip_dma: SkipMode,
    is_accumulating: bool,
    sbm: SbufManager,
):
    """Step 10 — indirect scatter of the block's token rows into this shard's output slab.

    ``out_rows`` is either SBUF token rows ``[TILE_M, num_b_tiles, >= H]`` or, for a
    block too large for SBUF, a ``[B, H]`` HBM scratch read one B-tile at a time.

    Inverse of the gather: ``token_indices`` index destination rows of
    ``output_shard [T, H]``. When ``is_accumulating`` (top_k > 1), do a
    read-modify-write so multiple blocks of the same shard contributing to the
    same token sum; otherwise overwrite. ``-1`` pads are dropped via
    ``oob_mode.skip``. Mirrors the routed hidden-grad scatter in the backward's
    ``_compute_phase2_hidden_states_grad_mxfp8``.
    """
    NUM_B_TILES = div_ceil(B, TILE_M)
    oob = nisa.oob_mode.skip if skip_dma.skip_token else nisa.oob_mode.error

    for b_tile_idx in range(NUM_B_TILES):
        b_off = b_tile_idx * TILE_M
        actual_b = min(TILE_M, B - b_off)
        # One int32 token index per partition for this B-tile.
        token_indices_col = token_indices[:, b_tile_idx : b_tile_idx + 1]

        # One indirect DMA per B-tile over the whole row: an indirect DMA costs about the
        # same however wide its rows are.
        if out_rows.buffer == nl.sbuf:
            result_tile = out_rows[0:actual_b, b_tile_idx, 0:H]
        else:
            result_tile = sbm.alloc_stack(shape=(actual_b, H), dtype=out_rows.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=result_tile, src=out_rows[b_off : b_off + actual_b, 0:H])
        dst = output_shard.ap(
            pattern=[[H, actual_b], [1, H]],
            offset=0,
            vector_offset=token_indices_col,
            indirect_dim=0,
        )
        if is_accumulating:
            # Read-modify-write in the DMA engine: one indirect DMA instead of gather + add + scatter.
            nisa.dma_compute(dst=dst, srcs=[dst, result_tile], reduce_op=nl.add, oob_mode=oob)
        else:
            nisa.dma_copy(dst=dst, src=result_tile, oob_mode=oob)


def _zero_init_output(dst: nl.NkiTensor, T: int, H: int, sbm: SbufManager):
    """Zero an [T, H] HBM tensor in TILE_M-row chunks (memset SBUF -> DMA out).

    Required before the RMW scatter accumulates into the per-shard slab.
    """
    NUM_T_TILES = div_ceil(T, TILE_M)
    NUM_F_TILES = div_ceil(H, TILE_N)
    for t_idx in range(NUM_T_TILES):
        t_off = t_idx * TILE_M
        actual_t = min(TILE_M, T - t_off)
        for f_idx in range(NUM_F_TILES):
            f_off = f_idx * TILE_N
            actual_f = min(TILE_N, H - f_off)
            ztile = sbm.alloc_stack(shape=(actual_t, actual_f), dtype=dst.dtype, buffer=nl.sbuf)
            nisa.memset(ztile, value=0)
            nisa.dma_copy(dst=dst[t_off : t_off + actual_t, f_off : f_off + actual_f], src=ztile)


def _reduce_output_shards(
    output_hidden_states: nl.NkiTensor,
    output_slabs: nl.NkiTensor,
    num_shards: int,
    shard_id: int,
    T: int,
    H: int,
    sbm: SbufManager,
):
    """Final reduce — sum the per-shard slabs output_slabs[shard, T, H] into output_hidden_states[T, H].

    SHARD_ON_BLOCK gives each core a disjoint set of blocks writing into its own
    slab; the layer output is the elementwise sum across slabs. A core_barrier
    makes every shard's writes visible before the reduce. Each shard reduces a
    disjoint T-tile range so the cores share the reduce work without colliding.
    """
    # core_barrier's rank arg must be a literal tuple; LNC2 (num_shards==2) is
    # required, so (0, 1) is correct (matches the backward).
    for shard_idx in range(num_shards):
        nisa.core_barrier(output_slabs[shard_idx], (0, 1))

    NUM_T_TILES = div_ceil(T, TILE_M)
    NUM_F_TILES = div_ceil(H, TILE_N)
    for t_idx in range(NUM_T_TILES):
        # Partition the reduce across cores by T-tile to avoid redundant work.
        if num_shards > 1 and (t_idx % num_shards) != shard_id:
            continue
        t_off = t_idx * TILE_M
        actual_t = min(TILE_M, T - t_off)
        for f_idx in range(NUM_F_TILES):
            f_off = f_idx * TILE_N
            actual_f = min(TILE_N, H - f_off)
            acc = sbm.alloc_stack(shape=(actual_t, actual_f), dtype=output_slabs.dtype, buffer=nl.sbuf)
            nisa.dma_copy(src=output_slabs[0][t_off : t_off + actual_t, f_off : f_off + actual_f], dst=acc)
            for shard_idx in range(1, num_shards):
                other = sbm.alloc_stack(shape=(actual_t, actual_f), dtype=output_slabs.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    src=output_slabs[shard_idx][t_off : t_off + actual_t, f_off : f_off + actual_f], dst=other
                )
                # The last add casts the FP32 slab sum to the output dtype.
                dst = acc
                if shard_idx == num_shards - 1 and output_hidden_states.dtype != acc.dtype:
                    dst = sbm.alloc_stack(shape=(actual_t, actual_f), dtype=output_hidden_states.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=dst, op=nl.add, data1=acc, data2=other)
                acc = dst
            nisa.dma_copy(dst=output_hidden_states[t_off : t_off + actual_t, f_off : f_off + actual_f], src=acc)


@dataclass
class _BlockInputs:
    """Everything one (sub-)block needs before its GEMMs can run.

    Attributes:
        hidden_td: LHS TensorDescriptor for this block's tokens.
        hidden_m_offset: Compile-time M offset to apply to hidden_td.
        row_offset: (1, 1) SBUF row index for the runtime M window, else None.
        ea_tiles: [TILE_M, rows // TILE_M] fp32 per-token affinities.
        token_indices: Routed path only -- compact gather index buffer, else None.
        expert_bcast: Routed path only -- [TILE_M, cols] int32 block experts, else None.
        expert_col: The column of ``expert_bcast`` holding this block's expert.
    """

    hidden_td: Any
    hidden_m_offset: int
    row_offset: Any
    ea_tiles: Any
    token_indices: Any
    expert_bcast: Any = None
    expert_col: int = 0


class _FwdBlockRunner:
    """Per-block work for the MXFP8 MoE forward, in the shape dyn_blocks expects.

    Holds everything constant across blocks (tensors, dims, config, resolved load
    modes) plus the three pieces of state that must survive from one block to the
    next -- the quantized weight spill buffers, the token-index double buffer and the
    scatter a static block defers -- so ``prep_inputs`` takes only a BlockRef and
    ``process_block`` a BlockRef plus its ``_BlockInputs``.

    The weight cache is why blocks are not independent: only the first block a core
    runs loads and quantizes the weights, and later blocks reload the spilled copy.
    That is correct only under E == 1 (the wrapper allows reuse_spilled_weights only
    in the dense execution modes, which have one expert). It is trace-time state, so the once-traced dynamic body
    simply reads an already-populated cache -- there is no "first block" runtime
    branch to express, which is also why the dynamic path must not write it back.
    """

    def __init__(
        self,
        hidden_states_td: TensorDescriptor,
        gate_up_weight_td: TensorDescriptor,
        down_weight_td: TensorDescriptor,
        token_position_to_id_td: Optional[TensorDescriptor],
        expert_affinities_masked_td: Optional[TensorDescriptor],
        output_shard: nl.NkiTensor,
        gate_up_proj_act_checkpoint_T: Optional[nl.NkiTensor],
        expert_idx_broadcast: Optional[nl.NkiTensor],
        H: int,
        I_TP: int,
        E: int,
        config: MXFP8MOEFwdConfig,
        sbm: SbufManager,
        fast_dma_transpose: bool,
        gate_up_reuse_weights: bool,
        down_reuse_weights: bool,
        row_offset_buf: Optional[nl.NkiTensor],
        token_index_bufs: Optional[list],
        gate_and_up_proj_bias: Optional[nl.NkiTensor] = None,
        down_proj_bias: Optional[nl.NkiTensor] = None,
        block_configs: Optional[dict[int, MXFP8MOEFwdConfig]] = None,
        block_to_expert: Optional[nl.NkiTensor] = None,
    ):
        self.hidden_states_td = hidden_states_td
        self.gate_up_weight_td = gate_up_weight_td
        self.down_weight_td = down_weight_td
        self.token_position_to_id_td = token_position_to_id_td
        self.expert_affinities_masked_td = expert_affinities_masked_td
        self.output_shard = output_shard
        self.gate_up_proj_act_checkpoint_T = gate_up_proj_act_checkpoint_T
        self.expert_idx_broadcast = expert_idx_broadcast
        self.H = H
        self.I_TP = I_TP
        self.E = E
        self.config = config
        self.sbm = sbm
        self.fast_dma_transpose = fast_dma_transpose
        self.gate_up_reuse_weights = gate_up_reuse_weights
        self.down_reuse_weights = down_reuse_weights
        # Runtime row offset for the dynamic region; None when fully static.
        self.row_offset_buf = row_offset_buf
        # Routed path: double-buffered token-index slots and the live slot index.
        self.token_index_bufs = token_index_bufs
        self.token_ring = 0
        self._pending_scatter = None
        # [E, 2*I_TP] / [E, H] biases, or None.
        self.gate_and_up_proj_bias = gate_and_up_proj_bias
        self.down_proj_bias = down_proj_bias
        # Configs for shortened last blocks, keyed by the rows the block covers.
        self.block_configs = {} if block_configs is None else block_configs
        # Weight spill buffers, filled by the first block this core runs.
        self.gate_wq_td = None
        self.up_wq_td = None
        self.downq_td = None
        # Routed: [N, 1] HBM block experts, for blocks indexed at runtime.
        self.block_to_expert = block_to_expert

    def flush(self):
        """Issue the scatter a static block deferred (see process_block)."""
        if self._pending_scatter is not None:
            args = self._pending_scatter
            self._pending_scatter = None
            _scatter_output_block(*args)

    def prep_inputs(self, ref: BlockRef) -> _BlockInputs:
        """Steps 3 + 7a -- load this (sub-)block's tokens and per-token affinities.

        Three input shapes, selected by compile-time facts on ``ref`` and config:

          - Dense + dynamic ref: tokens are contiguous but the
            block index is only known at runtime, so the LHS is the FULL hidden
            tensor plus a runtime row offset, with ``effective_f_dim`` declaring
            the window so a partial M tile clamps to this (sub-)block.
          - Dense + static ref: the block's rows are a
            compile-time slice. The 1x32 loader mishandles an offset slice-view
            (it collapses the token axis), so that mode passes the full tensor and
            selects rows via the loader's f_offset instead.
          - Routed: gather the block's scattered tokens through an index buffer.

        Returns:
            _BlockInputs: the LHS descriptor plus affinities (and gather indices).
        """
        # The loaders take a ROW offset, so scale the runtime block index. The loop
        # body is traced once and reuses one buffer; each shifted static block gets
        # its own, so the next block's offset neither waits on nor overwrites it.
        row_offset = None
        if ref.is_dynamic and self.config.execution_mode.is_dense:
            row_offset = self.row_offset_buf
            if ref.static_ordinal != None:
                row_offset = self.sbm.alloc_stack(
                    (1, 1), dtype=nl.int32, name=f"fwd_row_{ref.tag}", align=SBUF_QUADRANT_SIZE
                )
            nisa.tensor_scalar(dst=row_offset, data=ref.index, op0=nl.multiply, operand0=ref.block_size)

        if self.config.execution_mode.is_dense:
            return self._contiguous_block_inputs(ref, row_offset)
        return self._gather_routed_block_inputs(ref, row_offset)

    def _contiguous_block_inputs(self, ref: BlockRef, row_offset: Optional[nl.NkiTensor]) -> _BlockInputs:
        """Dense modes: this block's tokens are already contiguous rows."""
        use_1x32 = self.config.quant_scheme == QuantScheme._1x32
        hidden_td = TensorDescriptor(data=self.hidden_states_td.data)
        if ref.is_dynamic:
            hidden_td.effective_f_dim = ref.row_base + ref.rows
            hidden_m_offset = ref.row_base
        elif use_1x32:
            hidden_m_offset = ref.index * ref.block_size + ref.row_base
        else:
            hidden_td = TensorDescriptor(
                data=self.hidden_states_td.data[nl.ds(ref.index * ref.block_size + ref.row_base, ref.rows), 0 : self.H]
            )
            hidden_m_offset = 0
        if use_1x32:
            hidden_td.quant_scheme = QuantScheme._1x32
            hidden_td.swizzle_mode = SwizzleMode.PE
        else:
            hidden_td.swizzle_mode = _fold_fast_dma(hidden_td.swizzle_mode, self.fast_dma_transpose)

        ea_tiles = None
        if not (self.config.execution_mode == ExecutionMode.MLP):
            ea_tiles = _load_block_affinities_contiguous(
                self.expert_affinities_masked_td.data,
                0 if ref.is_dynamic else ref.index,
                ref.rows,
                self.sbm,
                full_block_size=ref.block_size,
                m_base=ref.row_base,
                block_scalar_offset=ref.index if ref.is_dynamic else None,
                block_tag=ref.tag,
            )
        return _BlockInputs(hidden_td, hidden_m_offset, row_offset, ea_tiles, None)

    def _gather_routed_block_inputs(self, ref: BlockRef, row_offset: Optional[nl.NkiTensor]) -> _BlockInputs:
        """Routed: gather this block's scattered tokens through an index buffer.

        The index buffer must be a compact [TILE_M, rows // TILE_M] tensor, NOT a
        slice of a wider one -- a slice keeps the wider row stride and mis-addresses
        the gather. Whole blocks read from the double buffer and prefetch the next
        block this core owns; a half block needs its own half-width buffer.
        """
        num_b_tiles = ref.rows // TILE_M
        expert_bcast, expert_col = self.expert_idx_broadcast, ref.index
        if ref.is_dynamic:
            # One body for every iteration, so each reads its block's indices and expert.
            token_indices = _load_token_indices_at(
                self.token_position_to_id_td.data,
                ref.index,
                ref.block_size,
                num_b_tiles,
                self.sbm,
                ref.tag,
                src_token_offset=ref.row_base,
            )
            expert_bcast, expert_col = _load_block_expert_at(self.block_to_expert, ref.index, self.sbm, ref.tag), 0
        elif ref.is_half:
            token_indices = _load_token_indices_dgt(
                self.token_position_to_id_td.data,
                ref.index,
                ref.block_size,
                num_b_tiles,
                self.sbm,
                src_token_offset=ref.row_base,
            )
        else:
            token_indices = self.token_index_bufs[self.token_ring]
            if ref.next_index is not None:
                self.token_index_bufs[1 - self.token_ring] = _load_token_indices_dgt(
                    self.token_position_to_id_td.data,
                    ref.next_index,
                    ref.block_size,
                    num_b_tiles,
                    self.sbm,
                )
            self.token_ring = 1 - self.token_ring

        # Step 3: indirect-gather this block's tokens (``-1`` pads skipped under skip_dma) into a
        # block-local [B, H] HBM tile, used by one core only; a fresh unswizzled-BF16
        # TensorDescriptor over it is the gate/up LHS.
        hidden_block = self.sbm.alloc(
            (ref.rows, self.H),
            dtype=self.config.compute_dtype,
            buffer=nl.private_hbm,
            name=f"fwd_hidden_block_{ref.tag}",
        )
        _gather_block_tokens(
            src=self.hidden_states_td.data,
            dst=hidden_block,
            token_indices=token_indices,
            B=ref.rows,
            feature_dim=self.H,
            skip_dma=self.config.skip_dma,
            sbm=self.sbm,
        )
        hidden_td = TensorDescriptor(data=hidden_block)
        # The gathered block must share the weights' K permutation (it is WRAPX/DGT as built).
        if self.config.quant_scheme == QuantScheme._1x32:
            hidden_td.quant_scheme = QuantScheme._1x32
            hidden_td.swizzle_mode = SwizzleMode.PE
        else:
            hidden_td.swizzle_mode = _fold_fast_dma(hidden_td.swizzle_mode, self.fast_dma_transpose)
        ea_tiles = _gather_block_affinities(
            self.expert_affinities_masked_td.data,
            token_indices,
            expert_bcast,
            expert_col,
            ref.rows,
            self.E,
            self.config.skip_dma,
            self.sbm,
            block_tag=ref.tag,
        )
        return _BlockInputs(hidden_td, 0, row_offset, ea_tiles, token_indices, expert_bcast, expert_col)

    def process_block(self, ref: BlockRef, block_inputs: _BlockInputs):
        """Steps 4-10 -- run the FFN for one (sub-)block and store its output.

        gate/up GEMMs -> clamp + checkpoint -> SwiGLU -> affinity fold -> down GEMM
        -> output. The middle is identical for every path; only the output step
        differs: the dense path stores each result tile straight into its
        contiguous output rows, while the routed path keeps the block as token rows
        for the indirect scatter, which it defers behind the next block's gathers.

        For a half block compute runs on ``ref.rows`` tokens while the checkpoint
        and output stores keep ``ref.block_size`` as the B-axis stride and shift by
        ``ref.row_base``, so the two cores' halves reassemble into one contiguous
        slot -- invisible to the backward.
        """
        if not self.config.dma_transpose_enabled:
            block_inputs.hidden_td.disable_dma_transpose = True
        self.flush()
        block_scalar_offset = ref.index if ref.is_dynamic else None
        static_idx = 0 if ref.is_dynamic else ref.index
        routed = not self.config.execution_mode.is_dense
        expert_bcast = block_inputs.expert_bcast if routed else self.expert_idx_broadcast
        expert_col = block_inputs.expert_col if routed else static_idx

        # Rows the block covers across both cores. A shortened tail with its own config
        # reads the carried quantized weights of each phase that lays them out like the
        # other blocks' phase, and quantizes its own for any other phase.
        computed_rows = ref.rows * LNC_CORES if ref.is_half else ref.rows
        block_config = self.block_configs.get(computed_rows)
        config = self.config if block_config is None else block_config
        gate_wq_td, up_wq_td, downq_td = self.gate_wq_td, self.up_wq_td, self.downq_td
        if block_config is not None:
            if not same_weight_layout(config.gate_up_config, self.config.gate_up_config):
                gate_wq_td, up_wq_td = None, None
            if not same_weight_layout(config.down_config, self.config.down_config):
                downq_td = None

        # generic_matmul_mxfp8_api does not check that LHS and RHS share a scheme.
        kernel_assert(
            block_inputs.hidden_td.quant_scheme == self.config.quant_scheme,
            f"hidden_states block quant_scheme {block_inputs.hidden_td.quant_scheme} must match "
            f"config.quant_scheme {self.config.quant_scheme}",
        )
        gate_up_bias = None
        if self.gate_and_up_proj_bias is not None:
            # Scoped with the gate/up phase so the bias and that phase's buffers are
            # freed before the down phase allocates.
            self.sbm.open_scope(name=f"fwd_gate_up_bias_{ref.tag}")
            gate_up_bias = _load_bias_broadcast(
                self.gate_and_up_proj_bias,
                expert_bcast,
                expert_col,
                self.config.skip_dma,
                self.sbm,
                f"fwd_gate_up_bias_{ref.tag}",
            )
        # The expert column and the checkpoint block are both 0 on a runtime-indexed
        # block, whose checkpoint store adds block_scalar_offset instead.
        scaled_intermediate_td, gate_wq_td, up_wq_td = _gate_up_swiglu_affinity_block(
            hidden_block_td=block_inputs.hidden_td,
            hidden_m_offset=block_inputs.hidden_m_offset,
            gate_up_weight_td=self.gate_up_weight_td,
            ea_tiles_all=block_inputs.ea_tiles,
            block_idx=static_idx,
            expert_idx_broadcast=expert_bcast,
            B=ref.rows,
            H=self.H,
            I_TP=self.I_TP,
            E=self.E,
            gate_up_proj_act_checkpoint_T=self.gate_up_proj_act_checkpoint_T,
            config=config,
            sbm=self.sbm,
            full_block_size=ref.block_size,
            m_base=ref.row_base,
            gate_wq_td=gate_wq_td,
            up_wq_td=up_wq_td,
            reuse_weights=self.gate_up_reuse_weights,
            block_scalar_offset=block_scalar_offset,
            block_tag=ref.tag,
            lhs_m_scalar_offset=block_inputs.row_offset,
            gate_up_bias=gate_up_bias,
        )
        if gate_up_bias is not None:
            self.sbm.close_scope()

        # The scaled intermediate is the down GEMM's LHS (unswizzled BF16, no expert
        # offset), so it can also take the fast DGT path (or the 1x32 PE swizzle).
        scaled_intermediate_td.swizzle_mode = _fold_fast_dma(
            scaled_intermediate_td.swizzle_mode, self.fast_dma_transpose
        )
        if self.config.quant_scheme == QuantScheme._1x32:
            scaled_intermediate_td.quant_scheme = QuantScheme._1x32
            scaled_intermediate_td.swizzle_mode = SwizzleMode.PE

        down_bias = None
        if self.down_proj_bias is not None:
            down_bias = _load_bias_broadcast(
                self.down_proj_bias,
                expert_bcast,
                expert_col,
                self.config.skip_dma,
                self.sbm,
                f"fwd_down_bias_{ref.tag}",
            )
        out_rows, downq_td = _down_projection_block(
            scaled_intermediate_td,
            self.down_weight_td,
            static_idx,
            expert_bcast,
            ref.rows,
            self.H,
            self.I_TP,
            self.E,
            config,
            self.sbm,
            direct_output_shard=self.output_shard if self.config.execution_mode.is_dense else None,
            full_block_size=ref.block_size,
            m_base=ref.row_base,
            downq_td=downq_td,
            reuse_weights=self.down_reuse_weights,
            block_scalar_offset=block_scalar_offset,
            block_tag=ref.tag,
            down_bias=down_bias,
            ea_tiles_all=block_inputs.ea_tiles,
        )

        # Dense cores write identical rows; a routed core adds into its own slab.
        if routed and not ref.discard_output:
            scatter_args = (
                out_rows,
                self.output_shard,
                block_inputs.token_indices,
                ref.rows,
                self.H,
                self.config.skip_dma,
                self.config.is_tensor_update_accumulating,
                self.sbm,
            )
            if ref.static_ordinal != None and not ref.is_dynamic:
                # The DMA queues run in program order: deferring this scatter, which waits on
                # the down GEMM, lets the next block's gathers (traced first) go ahead of it.
                self._pending_scatter = scatter_args
            else:
                _scatter_output_block(*scatter_args)

        # The dynamic body is traced once, so it has no next iteration to hand the
        # cache to -- and writing it back there would be meaningless.
        if ref.static_ordinal != None and block_config is None:
            self.gate_wq_td = gate_wq_td
            self.up_wq_td = up_wq_td
            self.downq_td = downq_td


def _canonicalize_routed_bf16_weight_tds(
    gate_up_weight_td: TensorDescriptor,
    down_weight_td: TensorDescriptor,
    H: int,
    I_TP: int,
    E: int,
    num_shards: int,
    shard_id: int,
    single_expert_dense: bool,
):
    """Convert routed WRAPX K-by-F BF16 weights to shared forward-natural views.

    The views keep the weight's quant_scheme and load via DGT. 1x32 weights stay K-by-F:
    the 1x32 K-by-F loaders read them directly and select the expert with a K-row
    k_scalar_offset (_set_expert_offset_on_td).
    """
    if single_expert_dense:
        return gate_up_weight_td, down_weight_td

    H_PER_SHARD = H // num_shards
    H_SHARD_OFFSET = shard_id * H_PER_SHARD

    def _transposed(td: TensorDescriptor) -> bool:
        return not td.is_quantized and not td.is_f_by_k and td.quant_scheme == QuantScheme.WRAPX

    if _transposed(gate_up_weight_td):
        gate_up_canonical = get_active_sbm().alloc(
            (E * I_TP, 2 * H),
            dtype=gate_up_weight_td.data.dtype,
            buffer=nl.shared_hbm,
            name="gate_up_weight_forward_natural",
        )
        for expert_idx in range(E):
            src_row_offset = expert_idx * H + H_SHARD_OFFSET
            dst_row_offset = expert_idx * I_TP
            hbm_dma_transpose(
                src_hbm=gate_up_weight_td.data,
                dst_hbm=gate_up_canonical,
                M=H_PER_SHARD,
                N=I_TP,
                src_row_offset=src_row_offset,
                dst_row_offset=dst_row_offset,
                dst_col_offset=H_SHARD_OFFSET,
            )
            hbm_dma_transpose(
                src_hbm=gate_up_weight_td.data,
                dst_hbm=gate_up_canonical,
                M=H_PER_SHARD,
                N=I_TP,
                src_row_offset=src_row_offset,
                src_col_offset=I_TP,
                dst_row_offset=dst_row_offset,
                dst_col_offset=H + H_SHARD_OFFSET,
            )
        if num_shards > 1:
            nisa.core_barrier(gate_up_canonical, (0, 1))
        gate_up_weight_td = TensorDescriptor(
            data=gate_up_canonical,
            effective_k_dim=H,
            swizzle_mode=SwizzleMode.DGT,
            quant_scheme=gate_up_weight_td.quant_scheme,
            orientation=TensorOrientation.F_BY_K,
        )

    if _transposed(down_weight_td):
        down_canonical = get_active_sbm().alloc(
            (E * H, I_TP),
            dtype=down_weight_td.data.dtype,
            buffer=nl.shared_hbm,
            name="down_weight_forward_natural",
        )
        for expert_idx in range(E):
            hbm_dma_transpose(
                src_hbm=down_weight_td.data,
                dst_hbm=down_canonical,
                M=I_TP,
                N=H_PER_SHARD,
                src_row_offset=expert_idx * I_TP,
                src_col_offset=H_SHARD_OFFSET,
                dst_row_offset=expert_idx * H + H_SHARD_OFFSET,
            )
        if num_shards > 1:
            nisa.core_barrier(down_canonical, (0, 1))
        down_weight_td = TensorDescriptor(
            data=down_canonical,
            swizzle_mode=SwizzleMode.DGT,
            quant_scheme=down_weight_td.quant_scheme,
            orientation=TensorOrientation.F_BY_K,
        )

    return gate_up_weight_td, down_weight_td
