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

"""Multi-LoRA for the MLP CTE kernel, where each token uses its own adapter (``adapter_ids[t]``).

The gate/up deltas are accumulated into the base projection PSUM and the down delta is added to the output.
"""

import nki.isa as nisa
import nki.language as nl

from ...lora.lora_parameters import LoRAParameters
from ...lora.lora_routing import _load_adapter_rows, _slot_masks
from ...utils.common_types import QuantizationType
from ...utils.kernel_assert import kernel_assert
from ...utils.kernel_helpers import div_ceil
from ...utils.tiled_range import TiledRange, TiledRangeIterator
from ..mlp_parameters import MLPParameters, _mlpp_has_lora, is_mlp_tkg
from .basic.mlp_cte_basic_tile_info import MLPCTEBasicTileInfo
from .mlp_cte_constants import MlpBxsIndices, MLPCTEConstants


def _lora_selections(lora: LoRAParameters, num_slots: int, name: str) -> list[tuple[nl.NkiTensor, int | None]]:
    """
    The adapters a CTE LoRA call applies, as (slot id in SBUF [1, 1] int32, static slot or None).

    With ``lora.shared_adapter`` (one request, e.g. a prefill) one selection, the runtime adapter of
    ``adapter_ids[0]`` (no mask). Otherwise one selection per non-base slot s in [1, num_slots), whose
    rank intermediate is masked to the tokens routed to s, so each token receives exactly its own
    adapter's delta. Slot 0 is the all-zero base adapter and needs no selection.
    """
    if lora.shared_adapter:
        slot_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_aid")
        nisa.dma_copy(dst=slot_sb, src=lora.adapter_ids[0:1, 0:1])
        return [(slot_sb, None)]
    selections = []
    for slot in range(1, num_slots):
        slot_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_slot{slot}")
        nisa.memset(slot_sb, value=slot)
        selections.append((slot_sb, slot))
    return selections


def _subtile_masks(
    lora: LoRAParameters,
    num_slots: int,
    rank: int,
    mlp_params: MLPParameters,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    bxs_subtile: TiledRangeIterator,
) -> dict[int, nl.NkiTensor] | None:
    """Per-slot 0/1 token masks [rank tile, subtile tokens] of one BxS subtile; None with a shared adapter."""
    if lora.shared_adapter:
        return None
    token_offset = indices.batch_idx * mlp_params.sequence_len + constants.get_bxs_offset() + bxs_subtile.start_offset
    # The CTE rank tiles are 128 rows and a remainder, so a mask needs min(rank, 128) rows.
    return _slot_masks(
        num_slots, bxs_subtile.size, rank, lora.adapter_ids, token_offset, mask_rows=min(rank, nl.tile_size.pmax)
    )


def _evict_inter(
    dst: nl.NkiTensor, inter_psum: nl.NkiTensor, masks: dict[int, nl.NkiTensor] | None, slot: int | None
) -> None:
    """Copy a rank intermediate [r, T] from PSUM to SBUF, zeroing the tokens of other slots when masked."""
    r_size, t_size = dst.shape
    if masks == None:
        nisa.tensor_copy(dst=dst, src=inter_psum[0:r_size, 0:t_size])
    else:
        nisa.tensor_tensor(
            dst=dst, data1=inter_psum[0:r_size, 0:t_size], data2=masks[slot][0:r_size, 0:t_size], op=nl.multiply
        )


def _prepare_cte_gate_up_lora(mlp_params: MLPParameters) -> dict | None:
    """
    Select the gate/up LoRA adapters and load their B once.

    Args:
        mlp_params (MLPParameters): MLP parameters; LoRA weights and adapter_ids come from
            ``mlp_params.lora_params``. Must be a CTE (non-TKG), non-quantized configuration.

    Returns:
        dict | None: None without LoRA. Otherwise the state consumed by
            ``_compute_cte_gate_up_lora_inter`` and the gate/up projection, with keys:
            "selections": list of (slot id SBUF tensor, static slot or None), see ``_lora_selections``;
            "gate_A"/"up_A": per selection, per-128-row SBUF blocks of A [H, rank], loaded here for a
            shared adapter and per BxS tile otherwise (None here);
            "gate_B"/"up_B": per selection, per-128-row SBUF blocks of B [rank, I];
            "rank", "I", "num_slots": LoRA rank, intermediate size and slot count.

    Notes:
        A/B are loaded as contiguous blocks (the dynamic adapter select and slice on dim 0 only,
        the free dim taken whole) and then sliced statically in SBUF. A reshape/permute under the
        dynamic offset builds a wrong indirect descriptor on hardware, although the simulator
        tolerates it. Per-slot A is reloaded for each BxS tile rather than kept resident, to bound
        SBUF use with many slots.
    """
    if not _mlpp_has_lora(mlp_params):
        return None

    lora = mlp_params.lora_params
    lora_gate_A, lora_gate_B = lora.weights("gate").A, lora.weights("gate").B
    lora_up_A, lora_up_B = lora.weights("up").A, lora.weights("up").B
    kernel_assert(lora.adapter_ids != None, "MLP LoRA requires adapter_ids, got None")
    quantization_type = mlp_params.quant_params.quantization_type
    # Fail loud rather than silently producing base-only output when LoRA is passed on a quantized path.
    if quantization_type != QuantizationType.NONE:
        raise NotImplementedError(f"MLP LoRA is only supported with quantization_type=NONE, got {quantization_type}")
    num_slots = lora_gate_A.shape[0]
    H_lora = lora_gate_A.shape[1]
    rank = lora_gate_A.shape[2]
    I_lora = lora_gate_B.shape[2]

    # Decode-sized batches with T <= the TKG threshold compute gate/up LoRA inside mlp_tkg.
    kernel_assert(not is_mlp_tkg(mlp_params), "TKG gate/up LoRA is computed inside mlp_tkg")

    selections = _lora_selections(lora, num_slots, "gate_up_lora")
    state = {"selections": selections, "rank": rank, "I": I_lora, "num_slots": num_slots}
    # A blocks of gate and up first, then B, as in the single-adapter kernel.
    for key, A in (("gate", lora_gate_A), ("up", lora_up_A)):
        state[f"{key}_A"] = [
            _load_adapter_rows(A, slot_sb, 0, H_lora, rank) if slot == None else None for slot_sb, slot in selections
        ]
    for key, B in (("gate", lora_gate_B), ("up", lora_up_B)):
        state[f"{key}_B"] = [_load_adapter_rows(B, slot_sb, 0, rank, I_lora) for slot_sb, _ in selections]
    return state


def _compute_cte_gate_up_lora_inter(
    state: dict,
    hidden_tile_sbuf_list: list[nl.NkiTensor],
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
) -> dict:
    """
    Compute x @ A for gate and up, for each adapter selection and BxS subtile of the current tile.

    Args:
        state (dict): State returned by ``_prepare_cte_gate_up_lora``.
        hidden_tile_sbuf_list (list[nl.NkiTensor]): Gate/up projection input (after the optional fused
            add and normalization), one SBUF tensor per BxS subtile; column block k holds
            x^T[128 k : 128 (k + 1), tokens].
        mlp_params (MLPParameters): MLP parameters.
        tile_info (MLPCTEBasicTileInfo): CTE tiling info; the hidden tile size must be 128.
        constants (MLPCTEConstants): CTE constants (BxS size and offset).
        indices (MlpBxsIndices): Current batch and BxS tile indices.

    Returns:
        dict: ``{"gate": inter, "up": inter}``, where ``inter[selection][subtile][rank_tile]`` is the
            SBUF tile (x @ A)^T [rank_tile, subtile tokens], masked to the selection's tokens, the
            stationary operand of ``_accumulate_cte_gate_up_lora``.
    """
    P_MAX = nl.tile_size.pmax
    lora = mlp_params.lora_params
    rank = state["rank"]
    n_r_tiles = div_ceil(rank, P_MAX)
    bxs_dim_tile = tile_info.bxs_dim_tile
    kernel_assert(
        tile_info.src_proj_hidden_dim_tile.tile_size == P_MAX,
        f"prefill gate/up LoRA expects 128-row hidden tiles, got {tile_info.src_proj_hidden_dim_tile.tile_size}",
    )
    hidden_tiles = TiledRange(mlp_params.hidden_size, tile_info.src_proj_hidden_dim_tile.tile_size)
    current_bxs_tile = TiledRange(constants.get_bxs_size(mlp_params), bxs_dim_tile.tile_size)[indices.bxs_tile_idx]
    subtiles = list(TiledRange(current_bxs_tile, bxs_dim_tile.subtile_dim_info.tile_size))
    inter_dtype = mlp_params.hidden_tensor.dtype
    masks = [
        _subtile_masks(lora, state["num_slots"], rank, mlp_params, constants, indices, bxs_subtile)
        for bxs_subtile in subtiles
    ]

    selections = state["selections"]
    # Shared adapter: the same order as before per-token routing (subtile outer, gate/up inner), so
    # that the prefill schedule does not change. Per token: adapter outer, so each slot's A is loaded
    # once per BxS tile.
    if lora.shared_adapter:
        order = [(key, 0, bxs_subtile) for bxs_subtile in subtiles for key in ("gate", "up")]
    else:
        order = [
            (key, sel_idx, bxs_subtile)
            for key in ("gate", "up")
            for sel_idx in range(len(selections))
            for bxs_subtile in subtiles
        ]
    inter = {key: [[None] * len(subtiles) for _ in selections] for key in ("gate", "up")}
    a_loaded = {}
    for key, sel_idx, bxs_subtile in order:
        a_tiles = state[f"{key}_A"][sel_idx]
        if a_tiles == None:
            if (key, sel_idx) not in a_loaded:
                lora_A = lora.weights(key).A
                a_loaded[(key, sel_idx)] = _load_adapter_rows(lora_A, selections[sel_idx][0], 0, lora_A.shape[1], rank)
            a_tiles = a_loaded[(key, sel_idx)]
        t_size = bxs_subtile.size
        x_sb = hidden_tile_sbuf_list[bxs_subtile.index]
        # x @ A -> inter^T [rank, t_size] (stationary=A, moving=x^T).
        inter_psum = [
            nl.ndarray((min(P_MAX, rank - rank_tile_idx * P_MAX), t_size), dtype=nl.float32, buffer=nl.psum)
            for rank_tile_idx in range(n_r_tiles)
        ]
        for hidden_tile in hidden_tiles:
            h_size = hidden_tile.size
            x_t = x_sb[0:h_size, nl.ds(hidden_tile.start_offset, t_size)]
            for rank_tile_idx in range(n_r_tiles):
                rank_start = rank_tile_idx * P_MAX
                r_size = min(P_MAX, rank - rank_start)
                nisa.nc_matmul(
                    inter_psum[rank_tile_idx][0:r_size, 0:t_size],
                    a_tiles[hidden_tile.index][0:h_size, rank_start : rank_start + r_size],
                    x_t,
                    accumulate=(hidden_tile.index > 0),
                )
        subtile_inter = []
        for rank_tile_idx in range(n_r_tiles):
            r_size = min(P_MAX, rank - rank_tile_idx * P_MAX)
            inter_tile = nl.ndarray((r_size, t_size), dtype=inter_dtype, buffer=nl.sbuf)
            _evict_inter(inter_tile, inter_psum[rank_tile_idx], masks[bxs_subtile.index], selections[sel_idx][1])
            subtile_inter.append(inter_tile)
        inter[key][sel_idx][bxs_subtile.index] = subtile_inter
    return inter


def _accumulate_cte_gate_up_lora(
    psum_tile: nl.NkiTensor,
    inter_tiles: list[nl.NkiTensor],
    b_tiles: list[nl.NkiTensor],
    rank: int,
    t_size: int,
    int_col: int,
    i_size: int,
) -> None:
    """
    Accumulate one selection's gate or up LoRA delta (x @ A) @ B into the base projection PSUM tile.

    Call after the last base matmul of the tile and before its eviction, so that the delta is added
    before the activation (gate) or the gate * up multiply (up).

    Args:
        psum_tile (nl.NkiTensor): Base projection PSUM [t_size, i_size], already written by matmuls.
        inter_tiles (list[nl.NkiTensor]): (x @ A)^T per rank tile, [rank_tile, t_size], from
            ``_compute_cte_gate_up_lora_inter``.
        b_tiles (list[nl.NkiTensor]): B per rank tile, [rank_tile, I].
        rank (int): LoRA rank.
        t_size (int): Number of tokens in the subtile.
        int_col (int): Global intermediate column of the tile (includes the I-shard offset).
        i_size (int): Number of intermediate columns in the tile.

    Returns:
        None: The delta is accumulated into ``psum_tile``.
    """
    P_MAX = nl.tile_size.pmax
    for rank_tile_idx in range(div_ceil(rank, P_MAX)):
        r_size = min(P_MAX, rank - rank_tile_idx * P_MAX)
        nisa.nc_matmul(
            dst=psum_tile[0:t_size, 0:i_size],
            stationary=inter_tiles[rank_tile_idx][0:r_size, 0:t_size],
            moving=b_tiles[rank_tile_idx][0:r_size, nl.ds(int_col, i_size)],
            # Left unset, as in the base projection: the compiler requires one mode for the whole
            # accumulation group, and infers accumulate for every write after the first.
        )


def _perform_down_lora_contribution(
    mlp_params: MLPParameters,
    tile_info: MLPCTEBasicTileInfo,
    constants: MLPCTEConstants,
    indices: MlpBxsIndices,
    source_tile_sbuf_list: list[nl.NkiTensor],
    output_tile_sbuf_list: list[nl.NkiTensor],
) -> None:
    """
    Add the CTE down-projection LoRA delta (intermediate @ down_A[a_t]) @ down_B[a_t] to the output.

    Each token t uses its own adapter a_t, applied as the adapter selections of ``_lora_selections``
    (one selection for a shared adapter, else one masked selection per non-base slot). Slot 0 is the
    reserved all-zero adapter (base output).

    Args:
        mlp_params (MLPParameters): MLP parameters; the down LoRA (A [num_slots, I, rank],
            B [num_slots, rank, H]) and adapter_ids come from ``mlp_params.lora_params``.
            Non-quantized path only.
        tile_info (MLPCTEBasicTileInfo): CTE tiling info.
        constants (MLPCTEConstants): CTE constants (BxS size and offset, this program's I-shard offset).
        indices (MlpBxsIndices): Current batch and BxS tile indices, also used for tensor names.
        source_tile_sbuf_list (list[nl.NkiTensor]): Transposed [I, T] SiLU(gate) * up intermediate,
            one SBUF tensor per BxS subtile.
        output_tile_sbuf_list (list[nl.NkiTensor]): Down-projection output [T, H] per BxS subtile,
            updated in place.

    Returns:
        None: The delta is added into ``output_tile_sbuf_list``.

    Notes:
        Call before ``sync_down_proj_results_across_int_dim``: the delta is linear in the sharded
        I dim, so the programs' partials sum correctly. A/B are loaded as contiguous blocks (the
        dynamic adapter select and slice on dim 0 only) and sliced statically in SBUF, because a
        reshape/permute or partial free-dim slice under the dynamic offset builds a wrong indirect
        descriptor on hardware, although the simulator tolerates it.
    """
    lora = mlp_params.lora_params
    lora_down_A_hbm, lora_down_B_hbm = lora.weights("down").A, lora.weights("down").B
    kernel_assert(lora.adapter_ids != None, "down LoRA requires adapter_ids, got None")
    P_MAX = nl.tile_size.pmax
    bxs_dim_tile = tile_info.bxs_dim_tile
    BXS_SUBTILE_SIZE = bxs_dim_tile.subtile_dim_info.tile_size
    I_SHARD_OFFSET = constants.get_intermediate_offset()
    num_slots = lora_down_A_hbm.shape[0]
    down_rank = lora_down_A_hbm.shape[2]
    down_hidden_size = min(lora_down_B_hbm.shape[2], mlp_params.hidden_size)
    I_shard_size = mlp_params.intermediate_size

    tensor_bxs_size = constants.get_bxs_size(mlp_params)
    current_bxs_tile = TiledRange(tensor_bxs_size, bxs_dim_tile.tile_size)[indices.bxs_tile_idx]
    subtiles = list(TiledRange(current_bxs_tile, BXS_SUBTILE_SIZE))
    selections = _lora_selections(lora, num_slots, indices.get_tensor_name("down_lora", ""))
    masks = [
        _subtile_masks(lora, num_slots, down_rank, mlp_params, constants, indices, bxs_subtile)
        for bxs_subtile in subtiles
    ]

    for sel_idx, (slot_sb, slot) in enumerate(selections):
        # down_A rows for this program's I shard ([I_shard, rank]) and down_B ([rank, H]) do not depend
        # on the token subtile: load once per selection and reuse for every BxS subtile.
        down_a_tiles = _load_adapter_rows(
            lora_down_A_hbm,
            slot_sb,
            I_SHARD_OFFSET,
            I_shard_size,
            down_rank,
            indices.get_tensor_name("down_lora_A", f"sel{sel_idx}"),
        )
        down_b_tiles = _load_adapter_rows(
            lora_down_B_hbm,
            slot_sb,
            0,
            down_rank,
            down_hidden_size,
            indices.get_tensor_name("down_lora_B", f"sel{sel_idx}"),
        )

        for bxs_subtile in subtiles:
            T = bxs_subtile.size
            source_view = source_tile_sbuf_list[bxs_subtile.index]

            # Step 1: intermediate[I, T] @ down_A[a][I, rank] -> inter^T [rank, T]. Using down_A as the
            # stationary operand yields the transpose directly, which Step 2 needs as its stationary operand.
            inter_t_psum = [
                nl.ndarray(
                    (r_tile.size, T),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    name=indices.get_tensor_name(
                        "down_lora_inter_t_psum", f"sel{sel_idx}__sub{bxs_subtile.index}__r{r_tile.index}"
                    ),
                )
                for r_tile in TiledRange(down_rank, P_MAX)
            ]
            for int_tile in TiledRange(I_shard_size, P_MAX):
                down_a_tile = down_a_tiles[int_tile.index]
                for r_tile in TiledRange(down_rank, P_MAX):
                    nisa.nc_matmul(
                        dst=inter_t_psum[r_tile.index][0 : r_tile.size, 0:T],
                        stationary=down_a_tile[0 : int_tile.size, nl.ds(r_tile.start_offset, r_tile.size)],
                        moving=source_view.ap(
                            [[source_view.shape[1], int_tile.size], [1, T]],
                            offset=int_tile.start_offset,
                        ),
                    )
            inter_t_sb = []
            for r_tile in TiledRange(down_rank, P_MAX):
                inter_t = nl.ndarray((r_tile.size, T), dtype=source_view.dtype, buffer=nl.sbuf)
                _evict_inter(inter_t, inter_t_psum[r_tile.index], masks[bxs_subtile.index], slot)
                inter_t_sb.append(inter_t)

            # Step 2: per hidden tile, inter^T [rank, T] (stationary) @ down_B[a][rank, H] and add to the output.
            for hidden_tile in TiledRange(down_hidden_size, P_MAX):
                out_psum = nl.ndarray(
                    (P_MAX, hidden_tile.size),
                    dtype=nl.float32,
                    buffer=nl.psum,
                    name=indices.get_tensor_name(
                        "down_lora_out_psum", f"sel{sel_idx}__sub{bxs_subtile.index}__h{hidden_tile.index}"
                    ),
                )
                for r_tile in TiledRange(down_rank, P_MAX):
                    down_b_tile = down_b_tiles[r_tile.index][
                        0 : r_tile.size, nl.ds(hidden_tile.start_offset, hidden_tile.size)
                    ]
                    nisa.nc_matmul(
                        dst=out_psum[0:T, 0 : hidden_tile.size],
                        stationary=inter_t_sb[r_tile.index][0 : r_tile.size, 0:T],
                        moving=down_b_tile,
                    )
                out_add = nl.ndarray(
                    (T, hidden_tile.size), dtype=output_tile_sbuf_list[bxs_subtile.index].dtype, buffer=nl.sbuf
                )
                nisa.tensor_copy(dst=out_add, src=out_psum[0:T, 0 : hidden_tile.size])
                out_view = output_tile_sbuf_list[bxs_subtile.index][
                    0:T, nl.ds(hidden_tile.start_offset, hidden_tile.size)
                ]
                nisa.tensor_tensor(dst=out_view, data1=out_view, data2=out_add[0:T, 0 : hidden_tile.size], op=nl.add)
